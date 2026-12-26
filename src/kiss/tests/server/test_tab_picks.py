# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A chat's folder pick and model pick are its tab's, on every page.

The folder picked in a chat's header (``pickWorkDir``) and the model
picked in its composer (``selectModel``) are kept on the tab's row of
the daemon's tab registry: ``pickedWorkDir``, ``pickedModel`` and
``pickedModelMachine``, each present only while it is set.  So every
page is shown them in ``tabs_state``, they are saved in ``tabs.json``
with the tab, and a task whose command names no folder or model takes
them.  Tested with the connections of two pages to one real daemon;
every task here is a command's help, which the daemon answers itself
(no model).  The model half of a run's rule is in ``test_projects.py``.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
from functools import partial
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.persistence import _load_model_usage
from kiss.core.user_config import recent_work_dirs
from kiss.server.tab_registry import TabRegistry
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.pause import Pause, Pauses, noted
from kiss.tests.server.two_client_harness import Client, TwoClientHarness

_HELP = {
    "prompt": "/sh help", "useWorktree": False, "autoCommit": False, "classifyTasks": False,
}
_NEW = {
    "tabId": "t1", "chatId": "", "title": "new chat", "workDir": "", "scopeWorkDir": "",
    "taskId": "",
}


def _always(_locals: dict[str, Any]) -> bool:
    """Hold whichever thread enters."""
    return True


def _drops_the_picks(frame_locals: dict[str, Any]) -> bool:
    """Hold the ``TabRegistry.pick`` that drops a tab's folder and model, as a new chat does."""
    return (frame_locals["work_dir"], frame_locals["model"]) == ("", "")


class TestATabsPicks(TwoClientHarness):
    """Two pages of one daemon, and the tab ``t1`` that one of them opened."""

    def setUp(self) -> None:
        super().setUp()
        assert sea_commands.get_command("sh") is not None, "the runs would be tasks for a model"
        self.desk, self.phone = self.open_client("desk"), self.open_client("phone")
        self.registry = self.server._agent_server.tab_registry
        self.folder = str(Path(self.tmpdir) / "picked")
        Path(self.folder).mkdir()
        self.model = self.server._agent_server._default_model
        self.picked = _NEW | {"pickedWorkDir": self.folder, "pickedModel": self.model}
        self.acks = 0
        self._send(self.desk, type="openTab", tabId="t1", title="new chat")

    def _answered(self, page: Client, ack: str) -> list[dict[str, Any]]:
        """The snapshots *page* received that answer the command sent with *ack*."""
        return [e for e in page.of_type("tabs_state") if ack in e["acks"]]

    def _send(self, page: Client, **cmd: Any) -> dict[str, str] | None:
        """Send *cmd* from *page*; return the row of ``t1`` that answers it on both pages."""
        self.acks += 1
        ack = f"ack-{self.acks}"
        page.send(cmd | {"ack": ack})
        rows = []
        for viewer in (self.desk, self.phone):
            snapshot = self.wait_for(
                partial(self._answered, viewer, ack),
                what=f"{viewer.name}: the snapshot that answers {cmd}",
            )[0]
            rows.append(next((row for row in snapshot["tabs"] if row["tabId"] == "t1"), None))
        assert rows[0] == rows[1]
        return rows[0]

    def _pick_both(self) -> None:
        """Pick the folder and the model in ``t1``, from the desk."""
        self._send(self.desk, type="pickWorkDir", tabId="t1", workDir=self.folder)
        self._send(self.desk, type="selectModel", tabId="t1", model=self.model)
        assert self.registry.picks("t1") == (self.folder, self.model)

    def _told_the_end(self, page: Client, tab_id: str) -> bool:
        """Whether *page* was told that a task of *tab_id* started and, after that, ended."""
        running = [event.get("running") for event in page.of_type("status", tabId=tab_id)]
        return True in running and False in running[running.index(True):]

    def _run_help(self, page: Client, tab_id: str, **fields: Any) -> dict[str, Any]:
        """Run a command's help in *tab_id* from *page*; return the ``clear`` of the run.

        The run has ended with the ``status`` that follows its start: one sent
        before it began (the tab's state, told to a page being greeted) is not
        taken for its end.  A test sends the tasks of a tab from one page, which
        has then seen the end of the task before.
        """
        page.events.clear()
        page.send({"type": "run", "tabId": tab_id} | _HELP | fields)
        self.wait_for(partial(self._told_the_end, page, tab_id), what=f"{page.name}: the run")
        return page.of_type("clear", tabId=tab_id)[-1]

    def _counted(self, uses: dict[str, int]) -> bool:
        """Whether the models picked were counted as *uses* (a pick is answered, then counted)."""
        return {model: count for model, (count, _last) in _load_model_usage().items()} == uses

    def _chat_of(self, tab_id: str) -> str:
        """The chat that *tab_id* shows."""
        return next(row["chatId"] for row in self.registry.snapshot() if row["tabId"] == tab_id)

    def _shown_without_picks(self, page: Client) -> bool:
        """Whether the last snapshot *page* received shows ``t1`` with no pick."""
        snapshots = page.of_type("tabs_state")
        return bool(snapshots) and not any(
            key.startswith("picked") for row in snapshots[-1]["tabs"] for key in row)

    def _page_of_a_daemon_started_again(self) -> Client:
        """Stop the daemon and start another one on the same home; return a page of it."""
        for client in self.clients:
            client.close()
        asyncio.run_coroutine_threadsafe(self.server.stop_async(), self.loop).result(timeout=30)
        self.server = RemoteAccessServer(
            local_endpoint_file=self.endpoint_file,
            certfile=str(Path(self.tmpdir) / "cert.pem"),
            keyfile=str(Path(self.tmpdir) / "key.pem"),
            work_dir=self.repo,
        )
        asyncio.run_coroutine_threadsafe(
            self.server.start_private_async(), self.loop,
        ).result(timeout=30)
        page = self.open_client("after")
        page.ready()
        return page

    def test_a_pick_is_the_tabs_on_every_page_and_decides_a_task_sent_from_another(self) -> None:
        assert self._send(self.desk, type="pickWorkDir", tabId="t1", workDir=self.folder) == (
            _NEW | {"pickedWorkDir": self.folder})
        assert self._send(self.desk, type="selectModel", tabId="t1", model=self.model) == (
            self.picked)
        # The folder joins the folder lists of both pages, and the model is counted once.
        for page in (self.desk, self.phone):
            (listed,) = page.of_type("recentWorkDirs")
            assert [row["path"] for row in listed["dirs"]] == [self.folder]
        self.wait_for(partial(self._counted, {self.model: 1}), what="the pick counted once")
        # The picks are on disk with the tab: a daemon started on this home has them.
        assert TabRegistry(self.registry._path).snapshot() == [self.picked]
        # A task sent from the other page names no folder: it runs in the tab's.
        assert self._run_help(self.phone, "t1")["workDir"] == self.folder
        # That was the first task of the tab's chat, which keeps the picks made for it.
        row = self.registry.snapshot()[0]
        assert row["chatId"] and self.registry.picks("t1") == (self.folder, self.model)
        assert row | {"chatId": "", "title": "new chat", "workDir": ""} == self.picked
        # The folder a command names itself comes first, also one that is gone
        # since it was picked: the task is started there (its agent creates
        # the folder again), not refused and not moved.
        gone = str(Path(self.tmpdir) / "gone")
        assert self._run_help(self.phone, "t1", type="submit", workDir=gone)["workDir"] == gone
        assert not self.phone.of_type("error")
        assert self.registry.snapshot()[0]["workDir"] == gone
        # The picked folder is used like one a command names: gone since it
        # was picked, it is still where the tab's next task is started.
        shutil.rmtree(self.folder)
        assert self._run_help(self.phone, "t1")["workDir"] == self.folder

    def test_a_daemon_started_again_shows_the_picks_and_starts_the_tabs_tasks_with_them(
        self,
    ) -> None:
        self._pick_both()
        page = self._page_of_a_daemon_started_again()
        shown = self.wait_for(partial(page.of_type, "tabs_state"), what="the new daemon's tabs")
        assert shown[-1]["tabs"] == [self.picked]
        assert self.server._agent_server.tab_registry.picks("t1") == (self.folder, self.model)
        assert self._run_help(page, "t1")["workDir"] == self.folder

    def test_the_picks_go_with_the_chat_they_were_made_for(self) -> None:
        # Two chats of the history, each made in a tab of its own.
        self._run_help(self.phone, "t2")
        self._run_help(self.phone, "t3")
        first, second = self._chat_of("t2"), self._chat_of("t3")
        # A chat opened from the list in a tab that showed none, then another one.
        for chat in (first, second):
            self._pick_both()
            self.phone.events.clear()
            self.desk.send({"type": "resumeSession", "tabId": "t1", "chatId": chat})
            self.wait_for(partial(self._shown_without_picks, self.phone), what="the picks dropped")
            assert (self._chat_of("t1"), self.registry.picks("t1")) == (chat, ("", ""))
        # The next task of the chat the tab shows keeps them.
        self._pick_both()
        self._run_help(self.desk, "t1")
        assert (self._chat_of("t1"), self.registry.picks("t1")) == (
            second, (self.folder, self.model))
        # A new chat in the tab does not, and both pages are told.
        self.phone.events.clear()
        self.desk.send({"type": "newChat", "tabId": "t1"})
        self.wait_for(partial(self._shown_without_picks, self.phone), what="the picks dropped")
        assert self.registry.picks("t1") == ("", "")
        # A closed tab takes its picks with it.
        self._pick_both()
        assert self._send(self.phone, type="closeTab", tabId="t1") is None
        assert self._send(self.phone, type="openTab", tabId="t1", title="new chat") == _NEW

    def test_a_new_chat_asked_for_once_a_task_runs_in_the_tab_leaves_the_task_its_tab(self) -> None:
        """The ``newChat`` of the page that opened ``t1`` is handled once the phone's task runs.

        A page asks for the new chat of a tab right after the ``openTab``
        that showed the tab on both pages, and the phone's task was
        admitted in between: its run is held as it starts (``Pause``),
        the desk's ``newChat`` is handled (the ``pong`` after it) and
        the run is let go.  Put back to a blank chat then, the tab lost
        the chat and the picks of the task running in it (and, of a
        task that streams, every event it had still to send: the tab's
        subscriptions go with its view).
        """
        self._pick_both()
        server = self.server._agent_server
        held = Pause(type(server)._run_task_inner.__code__, _always)
        with held:
            self.phone.send({"type": "run", "tabId": "t1"} | _HELP)
            assert held.paused.wait(30.0), "the phone's task was admitted"
            self.desk.send({"type": "newChat", "tabId": "t1"})
            self.desk.send({"type": "ping"})
            self.wait_event(self.desk, "pong")
            held.release()
            for page in (self.desk, self.phone):
                self.wait_for(partial(self._told_the_end, page, "t1"), what=f"{page.name}: the run")
        assert self._chat_of("t1") and server._tab_chat_views.get("t1") == self._chat_of("t1")
        assert self.registry.picks("t1") == (self.folder, self.model)
        assert not self.desk.of_type("showWelcome") + self.phone.of_type("showWelcome")

    def _task_started_while_a_new_chat_is_held(self, held: Pause, admitted: bool) -> str:
        """Hold the desk's ``newChat`` of ``t1`` at *held*; the phone picks and runs a task then.

        Both pages have the phone's picks before its task is sent.  The
        task is *admitted* while the new chat is held, or it is not: its
        ``run`` reached the daemon's command handler while the held
        thread owns the daemon's state lock (probed from here without
        waiting), so the run cannot start until the hold ends.  The new
        chat then goes on to its end, and the task to its.

        Returns:
            The folder the task ran in.
        """
        server = self.server._agent_server
        started = Pause(type(server)._run_task_inner.__code__, _always)
        run_dispatched = threading.Event()
        dispatch = Pause(type(server)._cmd_run.__code__, partial(noted, run_dispatched))
        with Pauses(held, started, dispatch):
            self.desk.send({"type": "newChat", "tabId": "t1"})
            assert held.paused.wait(30.0), "the desk's new chat got as far as the hold"
            self._send(self.phone, type="pickWorkDir", tabId="t1", workDir=self.folder)
            self._send(self.phone, type="selectModel", tabId="t1", model=self.model)
            for page in (self.desk, self.phone):
                page.events.clear()
            self.phone.send({"type": "run", "tabId": "t1"} | _HELP)
            if admitted:
                assert started.paused.wait(30.0), "the phone's task was admitted under the hold"
            else:
                assert run_dispatched.wait(30.0), "the phone's run reached the daemon"
                probe = server._state_lock.acquire(blocking=False)
                if probe:
                    server._state_lock.release()
                assert not probe, "the held new chat owns the daemon's state lock"
                assert not started.paused.is_set(), "the phone's task was admitted under the hold"
            held.release()
            assert started.paused.wait(30.0), "the phone's task was admitted"
            self.desk.send({"type": "ping"})
            self.wait_event(self.desk, "pong")
            started.release()
            for page in (self.desk, self.phone):
                self.wait_for(partial(self._told_the_end, page, "t1"), what=f"{page.name}: the run")
        assert self._chat_of("t1") and server._tab_chat_views.get("t1") == self._chat_of("t1")
        folder: str = self.phone.of_type("clear", tabId="t1")[-1]["workDir"]
        return folder

    def test_a_new_chat_drops_no_pick_of_a_task_admitted_since_it_put_the_tab_back(self) -> None:
        """Sweep 2026-12-13, V5-R4: the picks were dropped after the step that put the tab back.

        The phone's task, admitted between the two, lost the picks it
        was started with.  Dropped in that one step, they are dropped
        before the task is admitted or not at all: the tab's picks are
        those its task ran with.
        """
        ran_in = self._task_started_while_a_new_chat_is_held(
            Pause(TabRegistry.pick.__code__, _drops_the_picks), admitted=False,
        )
        kept = self.registry.picks("t1") == (self.folder, self.model)
        assert kept is (ran_in == self.folder)

    def test_a_new_chat_sends_no_welcome_over_a_task_admitted_while_the_model_was_read(
        self,
    ) -> None:
        """Sweep 2026-12-13, V5-R4: the welcome of the blank chat came once the model was read."""
        server = self.server._agent_server
        ran_in = self._task_started_while_a_new_chat_is_held(
            Pause(type(server)._refresh_default_model.__code__, _always), admitted=True,
        )
        assert (ran_in, self.registry.picks("t1")) == (self.folder, (self.folder, self.model))
        assert not self.desk.of_type("showWelcome") + self.phone.of_type("showWelcome")

    def test_a_folder_that_cannot_be_picked_is_refused_to_the_page_that_picked_it(self) -> None:
        self._pick_both()
        a_file = Path(self.tmpdir) / "a_file"
        a_file.write_text("")
        missing = str(Path(self.tmpdir) / "missing")
        # A folder that is there, named from where the daemon was started:
        # the name would mean another folder to a daemon started elsewhere.
        relative = os.path.relpath(self.folder)
        for unusable, reason in (
            (missing, f"{missing} is not a folder"),
            (str(a_file), f"{a_file} is not a folder"),
            (relative, f"{relative} is not a folder"),
            (str(Path(self.tmpdir).anchor), "A file-system root cannot be"),
        ):
            self.desk.events.clear()
            self.phone.events.clear()
            # Both pages are answered with the tab as it was.
            assert self._send(
                self.desk, type="pickWorkDir", tabId="t1", workDir=unusable) == self.picked
            (refusal,) = self.desk.of_type("notification")
            assert refusal["severity"] == "error" and refusal["message"].startswith(reason)
            assert not self.phone.of_type("notification")
            assert not self.phone.of_type("recentWorkDirs")
        assert [row["path"] for row in recent_work_dirs()] == [self.folder]
        # A payload of the wrong shape, as a caller inside the daemon could send it.
        for junk in ({"tabId": "t1", "workDir": 7}, {"tabId": 7, "workDir": self.folder}, {}):
            self.server._agent_server._handle_command({"type": "pickWorkDir"} | junk)
        assert self.registry.picks("t1") == (self.folder, self.model)

    def test_a_pick_of_the_default_is_no_pick_and_a_tab_without_a_row_has_none(self) -> None:
        self._pick_both()
        other = str(Path(self.tmpdir) / "other")
        Path(other).mkdir()
        # The folder the chat's defaults give is no pick, and is listed all the
        # same.  Sent again it changes nothing, and is answered.
        for _ in range(2):
            assert self._send(
                self.desk, type="pickWorkDir", tabId="t1", workDir=other, isDefault=True,
            ) == _NEW | {"pickedModel": self.model}
        assert [row["path"] for row in recent_work_dirs()] == [other, self.folder]
        # Nor is the default model, whose use is counted like any other pick's.
        assert self._send(
            self.desk, type="selectModel", tabId="t1", model="the-default", isDefault=True,
        ) == _NEW
        self.wait_for(
            partial(self._counted, {self.model: 1, "the-default": 1}), what="the default counted",
        )
        # A model picked for a registered machine is the tab's, for that machine:
        # that machine's daemon counts it, and a task of this one (or of
        # another machine) does not run on it.
        assert self._send(
            self.desk, type="selectModel", tabId="t1", model="its-model", machine="elsewhere",
        ) == _NEW | {"pickedModel": "its-model", "pickedModelMachine": "elsewhere"}
        assert self.registry.picks("t1") == self.registry.picks("t1", "another") == ("", "")
        assert self.registry.picks("t1", "elsewhere") == ("", "its-model")
        # A tab the registry does not hold (a sub-agent's) gets no row and no pick.
        assert self._send(self.desk, type="pickWorkDir", tabId="sub-1", workDir=other) == (
            _NEW | {"pickedModel": "its-model", "pickedModelMachine": "elsewhere"})
        self._send(self.desk, type="selectModel", tabId="sub-1", model=self.model)
        # (Read once the page's later commands were answered: a pick is counted after its answer.)
        assert "its-model" not in _load_model_usage()
        assert [row["tabId"] for row in self.registry.snapshot()] == ["t1"]
        assert self.registry.picks("sub-1") == ("", "")
        # A command that names no tab or no model is ignored.
        for junk in ({"tabId": "t1"}, {"model": self.model}, {"tabId": "t1", "model": 7}):
            self.server._agent_server._handle_command({"type": "selectModel"} | junk)
        assert self.registry.picks("t1") == ("", "")

    def test_the_stored_picks_are_read_back_cleaned_and_never_taken_from_a_page(self) -> None:
        self._pick_both()
        path = Path(self.tmpdir) / "tabs.json"
        shutil.copy(self.registry._path, path)
        assert TabRegistry(path).picks("t1") == (self.folder, self.model)
        # A file edited by hand: a root, a blank, a value of another type and
        # a machine without a model are no picks.
        root = str(Path(self.tmpdir).anchor)
        rows = [
            _NEW | {"pickedWorkDir": root, "pickedModel": " ", "pickedModelMachine": "m"},
            _NEW | {"tabId": "t2", "pickedWorkDir": 7, "pickedModel": ["x"]},
            _NEW | {"tabId": "t3", "pickedModel": " m1 ", "pickedModelMachine": " far "},
        ]
        path.write_text(json.dumps({"tabs": rows}))
        assert TabRegistry(path).snapshot() == [
            _NEW, _NEW | {"tabId": "t2"},
            _NEW | {"tabId": "t3", "pickedModel": "m1", "pickedModelMachine": "far"},
        ]
        # The tabs a page announces (``restoredTabs``) seed a registry that
        # has no file, without the picks the page names.
        seeded = TabRegistry(Path(self.tmpdir) / "none.json")
        assert seeded.merge_if_empty([self.picked])
        assert seeded.snapshot() == [_NEW]

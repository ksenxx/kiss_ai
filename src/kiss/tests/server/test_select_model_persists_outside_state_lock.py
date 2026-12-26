# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a ``selectModel`` waiting for the history database does not stall the daemon.

``_cmd_select_model`` counts the pick with ``_record_model_usage``,
which takes the database's writer lock.  It used to do so while
holding ``STATE_LOCK``, and ``STATE_LOCK`` is on the path of every
tab's commands: while a long ``getHistory`` held the reader lock, one
model pick froze every connection's ``newChat`` / ``getModels`` (V3-3).
Now the pick sets its tab's model under the lock and is counted after
releasing it.

The default model is not the pick's business: ``_refresh_default_model``
re-reads it from ``config.json`` under the lock a ``saveConfig`` writes
the file under (never under ``STATE_LOCK``), so a default read before
a save is never adopted after it.

The pick itself is kept on its tab's row of the tab registry, which
writes ``tabs.json`` under its own lock.  Nothing asks the registry
while holding ``STATE_LOCK``: a run that starts or ends in another tab
while the file is being written waits for the registry alone.

Real daemon over its local WSS endpoint, two real client connections;
the reader holding the database lock is a thread holding the very
``_rw_lock`` the daemon's write waits on, and a write of ``tabs.json``
is held at its entry (``Pause``).
"""

from __future__ import annotations

import functools
import json
import threading
from collections.abc import Callable
from typing import Any

from kiss.agents.sorcar import channel_workspace, persistence, sea_commands
from kiss.core import user_config, utils
from kiss.core.models import model_info
from kiss.server.server import AgentServer
from kiss.server.tab_registry import TabRegistry
from kiss.tests.server.pause import CallSeen, Pause, Pauses, any_call, on_thread
from kiss.tests.server.two_client_harness import Client, TwoClientHarness

HOLD = 120.0
"""Seconds at most the reader holds the lock: past every bounded wait of the test."""

_HELP = {"prompt": "/sh help", "useWorktree": False, "autoCommit": False, "classifyTasks": False}
"""A task the daemon answers itself (a command's help): a real run that asks no model."""


def _entered_under_the_save_lock(thread: threading.Thread, _locals: dict[str, Any]) -> bool:
    """Whether *thread* entered the function holding the settings lock (nobody else takes it)."""
    return threading.current_thread() is thread and AgentServer._save_config_lock.locked()


def _held_noting_thread(threads: list[threading.Thread], _locals: dict[str, Any]) -> bool:
    """Hold whichever thread enters, noted in *threads*: a *matching* of :class:`Pause`."""
    threads.append(threading.current_thread())
    return True


def _logs_ask(
    asks: list[tuple[threading.Thread, bool]], state_lock: Any, _locals: dict[str, Any]
) -> bool:
    """Log who asks the registry for a pick, and whether it holds *state_lock*; let it go on."""
    asks.append((threading.current_thread(), state_lock._is_owned()))
    return False


def _asks_of(
    thread: threading.Thread, asks: list[tuple[threading.Thread, bool]], since: int
) -> list[bool]:
    """For each ask *thread* made from ``asks[since]`` on: whether it held ``STATE_LOCK``."""
    return [owned for asker, owned in asks[since:] if asker is thread]


def _saves_pick(model: str, entered: dict[str, Any]) -> bool:
    """Whether the ``atomic_write_text`` just entered writes a ``tabs.json`` with *model* picked."""
    return f'"pickedModel": "{model}"' in str(entered.get("content"))


def _writes_tabs_without(text: str, entered: dict[str, Any]) -> bool:
    """Whether the ``atomic_write_text`` just entered writes a ``tabs.json`` lacking *text*.

    The write a command makes, not the late one of a change before it
    (which still holds *text*).
    """
    return str(entered.get("target")).endswith("tabs.json") and text not in str(
        entered.get("content")
    )


def _file_lacks(path: Any, text: str) -> bool:
    """Whether the file at *path* lacks *text*."""
    return text not in path.read_text(encoding="utf-8")


class SelectModelOutsideStateLockTest(TwoClientHarness):
    """Another tab's ``newChat`` is answered while the pick waits for the writer lock."""

    def _show_a_tab(self, page: Client) -> None:
        """Announce *page* and register the tab it shows, as ``main.js`` does at boot.

        A pick is kept on its tab's row of the registry (``openTab``
        makes the row).  Both are over when this returns: a
        connection's frames are handled in order, so the ``pong`` comes
        once what was sent before the ``ping`` is done.  ``models`` is
        only the first reply to ``ready``: ``getInputHistory`` and
        ``getSeaCommands`` then read the database, and such a read
        arriving behind a pick's pending write would wait with it.
        """
        pongs = len(page.of_type("pong"))
        page.ready()
        page.send({"type": "openTab", "tabId": page.tab_id, "title": "new chat"})
        page.send({"type": "ping"})
        self.wait_for(lambda: len(page.of_type("pong")) > pongs, what=f"{page.name}: its tab shown")

    def _state_lock_is_free(self) -> bool:
        """Whether a command that needs ``STATE_LOCK`` gets it (a busy daemon frees it at once)."""
        lock = self.server._agent_server._state_lock
        free = lock.acquire(timeout=2.0)
        if free:
            lock.release()
        return free

    def test_new_chat_is_answered_while_a_pick_waits_for_the_database(self) -> None:
        agent_server = self.server._agent_server
        default = agent_server._default_model
        a = self.open_client("a")
        b = self.open_client("b")
        self._show_a_tab(a)
        self._show_a_tab(b)

        release = threading.Event()
        held = threading.Event()
        expired = threading.Event()

        def hold_reader() -> None:
            with persistence._rw_lock.read_lock():
                held.set()
                if not release.wait(HOLD):
                    expired.set()

        reader = threading.Thread(target=hold_reader, name="history-reader", daemon=True)
        reader.start()
        self.addCleanup(reader.join, 5.0)
        self.addCleanup(release.set)
        self.assertTrue(held.wait(5.0))

        a.send({"type": "selectModel", "tabId": a.tab_id, "model": "gpt-4o-mini"})
        self.wait_for(
            lambda: persistence._rw_lock._any_alive(persistence._rw_lock._pending_refs),
            what="the pick waiting for the writer lock",
        )

        b.send({"type": "newChat", "tabId": b.tab_id})
        welcome = self.wait_event(b, "showWelcome", tabId=b.tab_id)
        # Answered with the reader still holding the lock: the new chat
        # did not wait for the pick's database write.
        self.assertFalse(expired.is_set(), "the reader let go before newChat was answered")
        # The pick is its tab's already, and its tab's alone: the new
        # chat of the other page starts on the default model.
        self.assertEqual(agent_server._tab_model(a.tab_id), "gpt-4o-mini")
        self.assertEqual(welcome.get("model"), default)
        self.assertNotEqual(default, "gpt-4o-mini")

        release.set()
        self.wait_for(
            lambda: persistence._load_model_usage().get("gpt-4o-mini", (0, 0))[0] == 1,
            what="the pick counted once the reader left",
        )

    def test_a_run_starts_and_ends_while_another_tabs_picks_are_being_saved(self) -> None:
        """A slow write of ``tabs.json`` holds up nothing that waits for ``STATE_LOCK``.

        The registry writes the file under its own lock.  A run asked
        it for its tab's pick while holding ``STATE_LOCK``, for the
        model it runs on (``_tab_model``) and at its end (the hand-back
        of the tab's model picker): a pick of ANOTHER tab being written
        then made every command that needs ``STATE_LOCK`` wait for the
        disk.  Here b's run is held before each of the two, a pick of
        a's tab is held in its write each time, and the run is let go:
        it waits for the registry, with ``STATE_LOCK`` free.
        """
        self.assertIsNotNone(sea_commands.get_command("sh"), "the run would be a task for a model")
        agent_server = self.server._agent_server
        a = self.open_client("a")
        b = self.open_client("b")
        self._show_a_tab(a)
        self._show_a_tab(b)
        b.events.clear()
        write = utils.atomic_write_text.__code__
        worker: list[threading.Thread] = []  # the run's thread
        asks: list[tuple[threading.Thread, bool]] = []
        entered = functools.partial(_held_noting_thread, worker)
        steps = (
            (Pause(AgentServer._run_task_inner.__code__, entered), "gpt-4o-mini"),
            (Pause(channel_workspace.held_workspace.__code__, any_call), "gpt-5.5"),
        )
        saves = [Pause(write, functools.partial(_saves_pick, model)) for _at, model in steps]
        asking = Pause(
            TabRegistry.picks.__code__,
            functools.partial(_logs_ask, asks, agent_server._state_lock),
        )
        with Pauses(*(at for at, _model in steps), *saves, asking):
            # The run is admitted (the ``pong``) before a write is held:
            # what is left of it is its worker thread's.
            b.send({"type": "run", "tabId": b.tab_id} | _HELP)
            b.send({"type": "ping"})
            self.wait_event(b, "pong")
            for (at, model), saving in zip(steps, saves, strict=True):
                self.assertTrue(at.paused.wait(30.0), "the run of b's tab")
                a.send({"type": "selectModel", "tabId": a.tab_id, "model": model})
                self.assertTrue(saving.paused.wait(30.0), "the pick being written")
                asked = len(asks)
                at.release()
                ran = functools.partial(_asks_of, worker[0], asks, asked)
                self.wait_for(ran, what="the run asking the registry for its tab's pick")
                self.assertNotIn(True, ran(), "the run asked the registry under STATE_LOCK")
                self.assertTrue(self._state_lock_is_free(), f"waited for the write of {model}")
                saving.release()
            self.wait_event(b, "status", tabId=b.tab_id, running=False)
        self.assertEqual(agent_server._tab_model(a.tab_id), "gpt-5.5")
        self.assertEqual(agent_server._tab_model(b.tab_id), agent_server._default_model)

    def test_a_new_chat_and_a_close_write_the_registry_with_the_state_lock_free(self) -> None:
        """``newChat`` and ``closeTab`` write the registry's file with ``STATE_LOCK`` free.

        Both wrote ``tabs.json`` inside that lock section: a slow disk
        then held up every tab's commands, a Stop included (V5-RR3).
        """
        registry = self.server._agent_server.tab_registry
        a = self.open_client("a")
        self._show_a_tab(a)
        a.send({"type": "selectModel", "tabId": a.tab_id, "model": "gpt-4o-mini"})
        self.wait_for(lambda: registry.picks(a.tab_id)[1] == "gpt-4o-mini", what="the pick kept")
        # The pick is reset, then the tab removed.
        for command, gone in (("newChat", "gpt-4o-mini"), ("closeTab", a.tab_id)):
            write = Pause(
                utils.atomic_write_text.__code__, functools.partial(_writes_tabs_without, gone)
            )
            with Pauses(write):
                a.send({"type": command, "tabId": a.tab_id})
                self.assertTrue(write.paused.wait(30.0), f"{command} wrote no tabs.json")
                self.assertTrue(self._state_lock_is_free(), f"{command} writes under STATE_LOCK")
                write.release()
            self.wait_for(
                functools.partial(_file_lacks, registry._path, gone),
                what=f"the file after {command}",
            )

    def test_a_row_changed_under_the_state_lock_waits_for_no_write_of_the_registry(self) -> None:
        """Neither another tab's write of ``tabs.json`` nor its own is waited for in ``STATE_LOCK``.

        The registry wrote the file with its own lock held.  Every
        command asks the registry whose its tab is as it is dispatched,
        on the daemon's event loop, and a new chat resets its tab's
        pick inside ``STATE_LOCK``: both waited for the write of
        ANOTHER tab's pick, and every connection's commands with them.
        And an unpin (a share taken back) and the close of a displaced
        tab wrote the file inside ``STATE_LOCK`` itself.  The registry
        now writes with its lock free (V5-RR3): the new chat is
        answered while the other tab's write is still under way.
        """
        agent_server = self.server._agent_server
        registry = agent_server.tab_registry
        a = self.open_client("a")
        b = self.open_client("b")
        self._show_a_tab(a)
        self._show_a_tab(b)
        saving = Pause(
            utils.atomic_write_text.__code__, functools.partial(_saves_pick, "gpt-4o-mini")
        )
        with Pauses(saving):
            a.send({"type": "selectModel", "tabId": a.tab_id, "model": "gpt-4o-mini"})
            self.assertTrue(saving.paused.wait(30.0), "the pick being written")
            b.send({"type": "newChat", "tabId": b.tab_id})
            self.wait_event(b, "showWelcome", tabId=b.tab_id)
            self.assertFalse(saving.expired, "the write was let go before the new chat")
            saving.release()
        registry.update_tab(a.tab_id, task_id="task-1")
        changes: tuple[tuple[Callable[..., None], tuple[Any, ...], str], ...] = (
            (agent_server._unpin, (a.tab_id, "task-1"), "task-1"),
            (
                agent_server._close_tab_if_generation,
                (b.tab_id, registry.generation(b.tab_id)),
                b.tab_id,
            ),
        )
        for change, args, gone in changes:
            changing = threading.Thread(target=change, args=args, daemon=True)
            saving = Pause(
                utils.atomic_write_text.__code__, functools.partial(_writes_tabs_without, gone)
            )
            with Pauses(saving):
                changing.start()
                self.assertTrue(saving.paused.wait(30.0), f"{change.__name__} wrote no tabs.json")
                self.assertTrue(self._state_lock_is_free(), f"{change.__name__}: in STATE_LOCK")
                saving.release()
            changing.join(30.0)
            self.assertFalse(changing.is_alive(), f"{change.__name__} did not end")
        saved = registry._path.read_text(encoding="utf-8")
        self.assertNotIn("task-1", saved)
        self.assertNotIn(b.tab_id, saved)

    def test_a_default_read_before_a_save_is_not_adopted_after_it(self) -> None:
        """A refresh holding what it read from the file ends before a save writes a new default.

        The refresh is held right after its file read (``Pause`` on the
        ``sanitize_config`` of what it read under the lock; its model
        list read the file before, with the lock free) while the Settings
        sheet saves another default model.  Were the save to write meanwhile,
        the refresh would wake up with the OLD default in hand and
        adopt it after the save's own.  It cannot: the save waits for
        the refresh, then its ``models`` reply names the new default.
        """
        agent_server = self.server._agent_server
        a = self.open_client("a")
        a.ready()
        listed = [model["name"] for model in self.wait_event(a, "models")["models"]]
        if len(listed) < 3:
            self.skipTest("the daemon lists models only with a provider credential")
        usual = listed[-3]
        self.assertNotEqual(usual, agent_server._default_model)
        refresh = threading.Thread(target=agent_server._refresh_default_model, daemon=True)
        held = Pause(
            user_config.sanitize_config.__code__,
            functools.partial(_entered_under_the_save_lock, refresh),
        )
        lock = AgentServer._save_config_lock
        locking = CallSeen(AgentServer._cmd_save_config.__code__, type(lock).__enter__, lock)
        with held, locking:
            refresh.start()
            self.assertTrue(held.paused.wait(5.0), "the refresh read the file")
            a.send({"type": "saveConfig", "config": {"default_model": usual}, "generation": 7})
            # The save is at the lock the refresh holds: it writes only after it.
            self.assertTrue(locking.seen.wait(30.0), "the save asked for the settings lock")
            self.assertNotIn("default_model", json.loads(user_config.CONFIG_PATH.read_text()))
            held.release()
            refresh.join(5.0)
            self.assertFalse(refresh.is_alive())
        self.assertEqual(self.wait_event(a, "models", generation=7)["selected"], usual)
        self.assertEqual(agent_server._default_model, usual)

    def _answered(self, page: Client, save: dict[str, Any], generation: int) -> None:
        """Send *page*'s *save*, stamped *generation*, and wait for the last reply to it."""
        page.send(save | {"generation": generation})
        reply = "models" if save["type"] == "saveConfig" else "myModelsData"
        self.wait_event(page, reply, generation=generation)

    def test_a_list_built_before_a_save_does_not_bring_back_the_default_it_removed(self) -> None:
        """A models list older than a save adopts no default that the save took away.

        The default model is a custom one: the custom endpoint's, then
        one of the Custom Models list.  A listing is held once it has
        read the model (``Pause`` on the next thing it reads) while the
        Settings sheet takes the model away: the endpoint is cleared,
        the custom model deleted.  The held list still holds the model.
        Were the stored default checked against it, the listing would
        wake up and make the model the daemon's default, for every
        task that names no model: again after the save's own list
        passed it over, or still after the delete.
        """
        agent_server = self.server._agent_server
        a = self.open_client("a")
        a.ready()
        self.wait_event(a, "models")
        self.addCleanup(model_info.delete_custom_model, "mine")  # the tests' home is one
        url = "http://127.0.0.1:9/v1"
        steps: tuple[tuple[str, dict[str, Any], Callable[..., object], dict[str, Any]], ...] = (
            ("custom/v1", {"type": "saveConfig", "config": {"custom_endpoint": url}},
             model_info.list_custom_models,
             {"type": "saveConfig", "config": {"custom_endpoint": ""}}),
            ("mine", {"type": "saveMyModel", "name": "mine", "endpoint": url},
             model_info.get_model_prices, {"type": "deleteMyModel", "name": "mine"}),
        )
        for step, (model, added, read_next, removed) in enumerate(steps):
            self._answered(a, added, 3 * step + 1)
            default = {"type": "saveConfig", "config": {"default_model": model}}
            self._answered(a, default, 3 * step + 2)
            self.assertEqual(agent_server._default_model, model)
            listing = threading.Thread(target=agent_server._get_models, daemon=True)
            held = Pause(read_next.__code__, functools.partial(on_thread, listing))
            with held:
                listing.start()
                self.assertTrue(held.paused.wait(5.0), f"the listing read {model}")
                self._answered(a, removed, 3 * step + 3)
                held.release()
                listing.join(5.0)
                self.assertFalse(listing.is_alive())
            self.assertNotEqual(agent_server._default_model, model)

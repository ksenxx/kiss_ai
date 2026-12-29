# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the settings sheet of a registered machine.

A real local daemon and a real remote daemon (:mod:`kiss.tests.remote_daemon`)
registered as machine ``box``, and a client on the local connection:

* ``getConfig`` / ``saveConfig`` stamped ``machine`` are answered by
  the machine's daemon -- its config, API keys and working directory,
  never this daemon's -- with the reply stamped ``machine`` and
  ``forwarded``, and a save lands in the machine's config;
* ``getMyModels`` / ``saveMyModel`` / ``deleteMyModel`` stamped
  ``machine`` read and write the machine's custom models, which this
  daemon's own list never shows;
* ``getTunnelStatus`` / ``setTunnelMode`` / ``startTunnelLogin`` /
  ``cancelTunnelLogin`` stamped ``machine`` are answered by the machine's
  daemon (the sheet's "Access my machine from the Internet" subpanel);
* an unknown machine answers with an ``error`` reply of the right type.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from websockets.sync.client import connect as ws_connect

from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar.sea_commands import MODEL_CHECK_TIMEOUT_SECONDS
from kiss.core.locked import locked_call
from kiss.server import sidebar_panels
from kiss.server.sorcar import ServerApi
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import wait_for
from kiss.tests.local_ws import LocalReader, _generate_self_signed_cert, open_local_connection
from kiss.tests.remote_daemon import forget_machines, start_remote_daemon
from kiss.tests.server.pause import Pause, Pauses

# How long a test waits for a reply: twice the longest a machine's answer
# is waited for by the daemon (its app probe, 53 s), far below the test
# run's own timeout.
REPLY_SECONDS = 120.0

# A SEA that is a model-picker entry and takes ``{seconds}`` to say so.
_PICKER_SEA = (
    "import time\n\n"
    "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
    "class Sea(BaseSea):\n"
    "    def description(self):\n        return 'a model-picker entry'\n\n"
    "    def register_as_model(self):\n        time.sleep({seconds})\n        return True\n"
)


def _sends(kind: str, local: dict[str, Any]) -> bool:
    """Pause matcher at ``MachineLink.request`` or ``_exchange``: the link's *kind* command."""
    return bool(local["cmd"].get("type") == kind)


def _pings_for(generation: int) -> bool:
    """Whether the calling thread is a worker of the ping pool of the ``machines`` report
    made for the command of *generation* (not of a registry push's report)."""
    name = threading.current_thread().name
    for frame in sys._current_frames().values():
        report = None
        while frame is not None:
            if frame.f_code is sidebar_panels.machines_report.__code__:
                report = frame
            elif frame.f_code is ServerApi._machines_event.__code__ and report is not None:
                pool = report.f_locals.get("pool")
                # The pool's workers are named before they start (put in ``_threads`` after).
                if frame.f_locals.get("generation") == generation and pool is not None:
                    return name.startswith(f"{pool._thread_name_prefix}_")
                break
            frame = frame.f_back  # type: ignore[assignment]
    return False


def _sends_first(
    kind: str, held: list[tuple[threading.Thread, Any]], claim: threading.Lock,
    local: dict[str, Any],
) -> bool:
    """Pause matcher at ``MachineLink.request``: the first *kind* command of the report
    for generation 5 alone, whose thread and link are noted in *held*."""
    with claim:
        if held or not _sends(kind, local) or not _pings_for(5):
            return False
        held.append((threading.current_thread(), local["self"]))
        return True


def _waits_in_acquire(thread: threading.Thread, lock: object) -> bool:
    """Whether *thread* is parked in ``locked_call``'s ``lock.acquire`` of *lock*."""
    lines, first = inspect.getsourcelines(locked_call)
    at = first + next(i for i, line in enumerate(lines) if "lock.acquire(" in line)
    frame = sys._current_frames().get(thread.ident or 0)
    return (
        frame is not None and frame.f_code is locked_call.__code__
        and frame.f_lineno == at and frame.f_locals.get("lock") is lock
    )


def _as_another_client(url: str, commands: list[dict[str, Any]], reply_type: str) -> None:
    """Send *commands* to the daemon at *url* as a password-authenticated client, each answered."""
    import ssl

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with ws_connect(mach.ws_url(url), ssl=ctx, open_timeout=30) as ws:
        ws.send(json.dumps({"type": "auth", "password": "pw-remote"}))
        assert json.loads(ws.recv(timeout=30))["type"] == "auth_ok"
        for cmd in commands:
            ws.send(json.dumps({**cmd, "password": "pw-remote"}))
            # One deadline for the answer, however many heartbeats and pushes come first.
            deadline = time.monotonic() + 30
            try:
                while json.loads(
                    ws.recv(timeout=max(0.0, deadline - time.monotonic()))
                ).get("type") != reply_type:
                    pass
            except TimeoutError:
                raise AssertionError(f"no {reply_type} answer to {cmd['type']} in 30 s") from None


def _save_models_as_another_client(url: str, names: list[str]) -> None:
    """Add custom models *names* on the daemon at *url* through another client."""
    _as_another_client(
        url, [{"type": "saveMyModel", "name": name} for name in names], "myModelsData",
    )


class RemoteMachineCase(IsolatedAsyncioTestCase):
    """One local daemon, one remote daemon registered as ``box``, a client on the local socket."""

    def seed(self, root: Path) -> dict[str, Any]:
        """Fill ``box_work`` and ``home_work`` under *root* before the daemons start.

        Returns:
            The keyword arguments of the box's :func:`start_remote_daemon`
            beyond its home and password: its config and environment.
        """
        return {"config": {"work_dir": str(self.box_work), "max_budget": 11.0}}

    async def asyncSetUp(self) -> None:
        # Cleanups, each registered as its resource starts, not asyncTearDown:
        # unittest skips the tear-down when the set-up fails.
        # realpath: a ``listDir`` reply names the resolved directory, and
        # macOS's ``/var/folders`` is a symlink to ``/private/var/...``.
        self.tmpdir = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        forget_machines()
        self.addCleanup(forget_machines)  # the pins of machines a test registers, too
        root = Path(self.tmpdir)
        self.box_work = root / "box-work"
        self.box_work.mkdir()
        self.home_work = root / "home-work"
        self.home_work.mkdir()
        self.skipped: list[dict[str, Any]] = []
        self.remote = await asyncio.to_thread(
            start_remote_daemon, root / "remote-home", password="pw-remote", **self.seed(root),
        )
        self.addCleanup(self.remote.stop)
        self.certfile = root / "cert.pem"
        keyfile = root / "key.pem"
        _generate_self_signed_cert(self.certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=0, certfile=str(self.certfile),
            keyfile=str(keyfile), url_file=root / "remote-url.json",
            local_endpoint_file=root / "sorcar-local.json",
        )
        # Registered before the start: one that fails part-way is stopped too.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)
        await self._ask({"type": "setWorkDir", "workDir": str(self.home_work)}, "workDirChanged")
        # The registry that the add wrote is pushed as it is, before the add is answered
        # with the machines pinged: the answer is the event that names the action.  One
        # deadline for the add, however many registry pushes come first.
        try:
            async with asyncio.timeout(REPLY_SECONDS):
                added = await self._ask({
                    "type": "machineAction", "action": "add", "name": "box",
                    "address": self.remote.url, "machinePassword": "pw-remote",
                }, "machines")
                while added["action"] != "add":
                    added = await self._next("machines")
        except TimeoutError:
            raise AssertionError(f"the add was not answered in {REPLY_SECONDS:g} s") from None
        self.assertEqual(added["error"], "")

    async def _send(self, cmd: dict[str, Any]) -> None:
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()

    async def _ask(self, cmd: dict[str, Any], reply_type: str) -> dict[str, Any]:
        """Send *cmd* and return the first *reply_type* message; ``skipped`` keeps the others."""
        self.skipped = []
        await self._send(cmd)
        return await self._next(reply_type)

    async def _next(
        self, reply_type: str, forwarded: bool | None = None,
        reader: LocalReader | None = None,
    ) -> dict[str, Any]:
        """The next *reply_type* message (with the given ``forwarded`` stamp, when asked),
        of this client or of another local connection's *reader*.

        It is waited for :data:`REPLY_SECONDS` in all, whatever else
        arrives meanwhile.  The wait was a minute for each message, of
        300: the daemon's heartbeats and registry pushes kept it going
        for a reply that never came (a handler that raised), until the
        test run's own timeout killed the process and the tests after
        this one with it.
        """
        try:
            async with asyncio.timeout(REPLY_SECONDS):
                while True:
                    line = await (reader or self.reader).readline()
                    assert line, "local connection closed"
                    msg: dict[str, Any] = json.loads(line.decode("utf-8"))
                    if msg.get("type") == reply_type and (
                        forwarded is None or bool(msg.get("forwarded")) == forwarded
                    ):
                        return msg
                    self.skipped.append(msg)
        except TimeoutError:
            raise AssertionError(f"no {reply_type} reply within {REPLY_SECONDS:g} s") from None

    async def _ask_box(self, cmd: dict[str, Any], reply_type: str) -> dict[str, Any]:
        """Send *cmd* for ``box`` and return its forwarded *reply_type* reply."""
        await self._send({"machine": "box", **cmd})
        return await self._next(reply_type, forwarded=True)


class TestRemoteMachineSettings(RemoteMachineCase):
    """The settings sheet's commands stamped ``machine`` are the machine's."""

    async def test_get_and_save_config_are_the_machines(self) -> None:
        reply = await self._ask_box({"type": "getConfig"}, "configData")
        self.assertEqual(reply.get("error", ""), "")
        self.assertEqual(reply["machine"], "box")
        self.assertIs(reply["forwarded"], True)
        self.assertEqual(reply["config"]["work_dir"], str(self.box_work))
        self.assertEqual(reply["config"]["max_budget"], 11.0)
        self.assertEqual(reply["config"]["remote_password"], "pw-remote")
        self.assertIn("apiKeys", reply)

        saved = await self._ask_box(
            {"type": "saveConfig", "config": {"max_budget": 77.0}}, "configData",
        )
        self.assertEqual(saved["machine"], "box")
        self.assertIs(saved["forwarded"], True)
        self.assertEqual(saved["config"]["max_budget"], 77.0)
        # The save landed on the machine, not here.
        again = await self._ask_box({"type": "getConfig"}, "configData")
        self.assertEqual(again.get("error", ""), "")
        self.assertEqual(again["config"]["max_budget"], 77.0)
        mine = await self._ask({"type": "getConfig"}, "configData")
        self.assertNotIn("forwarded", mine)
        self.assertEqual(mine["config"]["work_dir"], str(self.home_work))
        self.assertNotEqual(mine["config"].get("max_budget"), 77.0)

    async def test_a_save_sets_the_machines_default_folder_model_and_budget(self) -> None:
        """The sheet's three defaults of ``box``: a forwarded save changes
        them on the box and none of them here, and a folder or a model
        the box cannot use is not adopted."""
        other = Path(self.tmpdir) / "box-other"
        other.mkdir()
        await self._ask_box(
            {"type": "saveMyModel", "name": "box-model", "endpoint": "http://box:1/v1"},
            "myModelsData",
        )
        await self._send({"type": "getModels"})
        mine = await self._next("models", forwarded=False)
        saved = await self._ask_box({
            "type": "saveConfig",
            "config": {"work_dir": str(other), "default_model": "box-model", "max_budget": 21.0},
        }, "configData")
        self.assertEqual((saved.get("error", ""), saved.get("notice", "")), ("", ""))
        config = saved["config"]
        self.assertEqual(
            (config["work_dir"], config["default_model"], config["max_budget"]),
            (str(other), "box-model", 21.0),
        )
        self.assertIn(str(other), [row["path"] for row in config["recent_work_dirs"]])
        # What the chats headed to the box start with: its model list
        # names the new default, its folders the new folder and budget.
        models = await self._ask_box({"type": "getModels"}, "models")
        self.assertEqual(models["selected"], "box-model")
        dirs = await self._ask(
            {"type": "getMachineWorkDirs", "machine": "box"}, "machineWorkDirs",
        )
        self.assertEqual((dirs["workDir"], dirs["maxBudget"]), (str(other), 21.0))
        # This daemon keeps its own three.
        here = await self._ask({"type": "getConfig"}, "configData")
        self.assertEqual(here["config"]["work_dir"], str(self.home_work))
        self.assertNotEqual(here["config"].get("max_budget"), 21.0)
        await self._send({"type": "getModels"})
        after = await self._next("models", forwarded=False)
        self.assertEqual(after["selected"], mine["selected"])

        # The box tells its own pages of a refusal with a ``notice``
        # frame, which the link skips: the forwarded reply says it.
        kept = await self._ask_box({
            "type": "saveConfig",
            "config": {"work_dir": str(other / "gone"), "default_model": "no-such-model"},
        }, "configData")
        self.assertEqual(
            (kept["config"]["work_dir"], kept["config"]["default_model"]),
            (str(other), "box-model"),
        )
        self.assertEqual(
            kept["notice"],
            f"{other / 'gone'} cannot be used as the working directory; keeping {other}."
            ' No model is available under the name "no-such-model".',
        )
        # A save whose settings are no object, and one no machine answered.
        empty = await self._ask_box({"type": "saveConfig", "config": []}, "configData")
        self.assertEqual((empty["config"]["work_dir"], "notice" in empty), (str(other), False))
        lost = await self._ask(
            {"type": "saveConfig", "machine": "nowhere", "config": {"work_dir": str(other)}},
            "configData",
        )
        self.assertIn("no machine named 'nowhere'", lost["error"])
        self.assertNotIn("notice", lost)

    async def test_custom_models_are_the_machines(self) -> None:
        empty = await self._ask_box({"type": "getMyModels"}, "myModelsData")
        self.assertEqual(empty["machine"], "box")
        self.assertEqual(empty["models"], [])
        saved = await self._ask_box(
            {"type": "saveMyModel", "name": "box-model", "endpoint": "http://box:1/v1"},
            "myModelsData",
        )
        self.assertIs(saved["forwarded"], True)
        self.assertEqual([m["name"] for m in saved["models"]], ["box-model"])
        mine = await self._ask({"type": "getMyModels"}, "myModelsData")
        self.assertNotIn("forwarded", mine)
        self.assertNotIn("box-model", [m["name"] for m in mine["models"]])
        gone = await self._ask_box(
            {"type": "deleteMyModel", "name": "box-model"}, "myModelsData",
        )
        self.assertEqual(gone["models"], [])

    async def test_a_refused_model_save_is_an_error_reply_not_a_timeout(self) -> None:
        """The box answers a rejected name with an ``error`` frame: the
        link returns it as the reply (no 8 s wait, no back-off), and the
        box still answers the next request."""
        refused = await self._ask_box(
            {"type": "saveMyModel", "name": "_reserved", "generation": 5}, "myModelsData",
        )
        self.assertTrue(refused["error"], refused)
        self.assertNotIn("did not answer", refused["error"])
        # The reply type is the one of a read of the list too: the page
        # is told that a save failed, and which of its saves.
        self.assertEqual((refused["command"], refused["generation"]), ("saveMyModel", 5))
        again = await self._ask_box({"type": "getMyModels"}, "myModelsData")
        self.assertEqual(again.get("error", ""), "")
        self.assertEqual(again["models"], [])
        self.assertNotIn("command", again)
        # A read no machine answered names itself, and no save.
        lost = await self._ask({"type": "getMyModels", "machine": "nowhere"}, "myModelsData")
        self.assertIn("no machine named 'nowhere'", lost["error"])
        self.assertEqual((lost["command"], "generation" in lost), ("getMyModels", False))

    async def test_broadcasts_queued_on_the_link_do_not_answer_a_later_request(self) -> None:
        """Edits by another client of the box push ``myModelsData`` to
        every connection, the link's included: a later forwarded request
        gets the box's current list, not a queued one."""
        # Open the link (and its socket) first, then edit on the box
        # through another client while the link sits idle.
        await self._ask_box({"type": "getMyModels"}, "myModelsData")
        await asyncio.to_thread(_save_models_as_another_client, self.remote.url, ["one", "two"])
        listed = await self._ask_box({"type": "getMyModels"}, "myModelsData")
        self.assertEqual(sorted(m["name"] for m in listed["models"]), ["one", "two"])
        saved = await self._ask_box({"type": "saveMyModel", "name": "three"}, "myModelsData")
        self.assertEqual(sorted(m["name"] for m in saved["models"]), ["one", "three", "two"])

    async def _box_with_picker_seas(self, *names: str) -> list[Path]:
        """Give the box SEAs *names*, each a model-picker entry, and return their scripts
        once the box offers them: they are in its registry then, and its verdict on
        every other script is cached."""
        seas = Path(self.tmpdir) / "box-seas"
        scripts = [seas / name / f"{name}_sea.py" for name in names]
        for script in scripts:
            script.parent.mkdir(parents=True)
            script.write_text(_PICKER_SEA.format(seconds=0), encoding="utf-8")
        (self.remote.home / "SEAS.md").write_text(f"{seas}\n", encoding="utf-8")
        async with asyncio.timeout(REPLY_SECONDS):
            while True:
                models = await self._ask_box({"type": "getModels"}, "models")
                offered = [model["name"] for model in models["models"]]
                if set(names) <= set(offered):
                    return scripts
                if not offered and not models.get("error"):
                    # Only on a machine with no model credential (no test double puts one there).
                    self.skipTest("the box can run no model: it asks no SEA whether it is one")
                await asyncio.sleep(0.5)

    async def test_a_save_is_answered_before_the_machine_lists_its_models(self) -> None:
        """Two SEAs of the box take 13 s each to say whether they are a
        model: a listing takes 26 s, past the 23 s a save's answer is
        waited for.  A save is answered before the listing, so what it
        saved (a new password, here) comes back sooner than one SEA
        answers.  Answered after it, the save the box had applied was
        reported as unanswered.  A save that names one of
        the SEAs as the default model waits for that SEA alone, past the
        usual budget, and never for the other.  The box lists on the
        connection the save came in on: the link's next request, one
        that waited for the link's turn while the save had it too,
        travels on another connection and is answered meanwhile."""
        scripts = await self._box_with_picker_seas("pickone", "picktwo")
        # Another revision of each script: the box asks both again at its next listing.
        slow = MODEL_CHECK_TIMEOUT_SECONDS - 2
        for script in scripts:
            script.write_text(_PICKER_SEA.format(seconds=slow), encoding="utf-8")
        clock = asyncio.get_running_loop().time
        # A save while the Machines panel's ping waits for the
        # link's turn.  Sent on the save's connection, the ping waited
        # behind the box's listing: the box was reported as not
        # answering and backed off, which failed the sheet's next
        # request too.
        held: list[tuple[threading.Thread, Any]] = []
        pinging = Pause(
            mach.MachineLink.request.__code__,
            functools.partial(_sends_first, "ping", held, threading.Lock()),
        )
        saving = Pause(mach.MachineLink._exchange.__code__, functools.partial(_sends, "saveConfig"))
        started = clock()
        with Pauses(pinging, saving):
            await self._send({"type": "getMachines", "refresh": True, "generation": 5})
            self.assertTrue(await asyncio.to_thread(pinging.paused.wait, REPLY_SECONDS))
            await self._send(
                {"type": "saveConfig", "machine": "box", "config": {"max_budget": 77.0}},
            )
            self.assertTrue(await asyncio.to_thread(saving.paused.wait, REPLY_SECONDS))
            # The save, let go as the block ends, gives the link's turn up only once
            # the held ping waits in the acquisition of that link's lock, still held.
            pinger, link = held[0]
            pinging.release()
            self.assertTrue(await asyncio.to_thread(
                wait_for, functools.partial(_waits_in_acquire, pinger, link._lock),
                REPLY_SECONDS,
            ))
            free = link._lock.acquire(blocking=False)
            if free:
                link._lock.release()
            self.assertFalse(free, "the link's turn was free while the save was held")
        self.assertFalse(pinging.expired or saving.expired)
        saved = await self._next("configData", forwarded=True)
        again = await self._ask_box({"type": "getConfig"}, "configData")
        self.assertEqual((saved.get("error", ""), again.get("error", "")), ("", ""))
        self.assertEqual(again["config"]["max_budget"], 77.0)
        # The refresh's own report: the rows of the ping that waited.
        report = next((
            m for m in self.skipped if m.get("type") == "machines" and m.get("generation") == 5
        ), None)
        async with asyncio.timeout(REPLY_SECONDS):
            while report is None:
                msg = await self._next("machines")
                report = msg if msg.get("generation") == 5 else None
        self.assertEqual(
            [(row["status"], row["error"]) for row in report["machines"] if row["name"] == "box"],
            [("reachable", "")],
        )
        self.assertLess(clock() - started, mach.REQUEST_TIMEOUT)
        started = clock()
        saved = await self._ask_box(
            {"type": "saveConfig", "config": {"remote_password": "pw-new"}}, "configData",
        )
        self.assertEqual(saved.get("error", ""), "")
        self.assertLess(clock() - started, slow)
        self.assertEqual(saved["config"]["remote_password"], "pw-new")
        started = clock()
        saved = await self._ask_box({
            "type": "saveConfig",
            "config": {"remote_password": "pw-newer", "default_model": "picktwo"},
        }, "configData")
        self.assertEqual((saved.get("error", ""), saved.get("notice", "")), ("", ""))
        self.assertEqual(saved["config"]["default_model"], "picktwo")
        self.assertGreater(clock() - started, mach.REQUEST_TIMEOUT)
        self.assertEqual(saved["config"]["remote_password"], "pw-newer")

    async def test_a_slow_listing_of_the_machines_models_is_waited_for(self) -> None:
        """A SEA of the box takes a second longer than a request is
        waited for to say whether it is a model, as all of them
        together do on a busy box that has just started.  The picker's
        ``getModels`` comes back with the list all the same, and the
        sheet's request is answered while that one has its link's
        turn: a listing travels on a link lane of its own.  Given up
        on when the usual 8 s were up, the box was reported as not
        answering and backed off for every request."""
        (script,) = await self._box_with_picker_seas("pickslow")
        script.write_text(
            _PICKER_SEA.format(seconds=mach.REQUEST_TIMEOUT + 1), encoding="utf-8",
        )
        sheet, writer = await open_local_connection(self.server)
        self.addCleanup(writer.close)
        listing = Pause(mach.MachineLink._exchange.__code__, functools.partial(_sends, "getModels"))
        clock = asyncio.get_running_loop().time
        started = clock()
        with listing:
            await self._send({"type": "getModels", "machine": "box"})
            self.assertTrue(await asyncio.to_thread(listing.paused.wait, REPLY_SECONDS))
            writer.write(json.dumps({"type": "getConfig", "machine": "box"}).encode() + b"\n")
            await writer.drain()
            config = await self._next("configData", forwarded=True, reader=sheet)
        self.assertEqual(config.get("error", ""), "")
        models = await self._next("models", forwarded=True)
        self.assertEqual(models.get("error", ""), "")
        self.assertIn("pickslow", [model["name"] for model in models["models"]])
        self.assertGreater(clock() - started, mach.REQUEST_TIMEOUT)

    async def test_a_password_changed_behind_the_link_changes_nothing_for_it(self) -> None:
        """The box's password changes through another client (not the
        sheet): the box admits the link by this machine's key, so the
        socket the link holds still answers, and so does the one it
        dials next."""
        await self._ask_box({"type": "getConfig"}, "configData")
        await asyncio.to_thread(
            _as_another_client, self.remote.url,
            [{"type": "saveConfig", "config": {"remote_password": "pw-other"}}], "configData",
        )
        kept = await self._ask_box({"type": "getConfig"}, "configData")
        self.assertEqual(kept.get("error", ""), "")
        self.assertEqual(kept["config"]["remote_password"], "pw-other")
        (box,) = [m for m in mach.load_machines() if m.name == "box"]
        await asyncio.to_thread(mach.link_for(box).close)
        dialled = await self._ask_box({"type": "getConfig"}, "configData")
        self.assertEqual(dialled.get("error", ""), "")
        self.assertEqual(dialled["config"]["remote_password"], "pw-other")

    async def test_unknown_machine_answers_with_an_error_of_the_right_type(self) -> None:
        await self._send({"type": "getConfig", "machine": "nowhere"})
        reply = await self._next("configData", forwarded=True)
        self.assertEqual(reply["machine"], "nowhere")
        self.assertIn("no machine named 'nowhere'", reply["error"])
        await self._send({"type": "getMyModels", "machine": "nowhere"})
        models = await self._next("myModelsData", forwarded=True)
        self.assertIn("no machine named 'nowhere'", models["error"])
        await self._send({"type": "startTunnelLogin", "provider": "google", "machine": "nowhere"})
        login = await self._next("tunnelLogin", forwarded=True)
        self.assertIn("no machine named 'nowhere'", login["error"])
        await self._send({"type": "cancelTunnelLogin", "machine": "nowhere"})
        cancelled = await self._next("tunnelStatus", forwarded=True)
        self.assertIn("no machine named 'nowhere'", cancelled["error"])

    async def test_tunnel_commands_are_the_machines(self) -> None:
        """The tunnel subpanel of ``box`` asks the box: its status, its mode and its sign-in."""
        no_tunnel = "This server runs without a tunnel."  # as the box's daemon is started
        status = await self._ask_box({"type": "getTunnelStatus"}, "tunnelStatus")
        self.assertEqual((status["machine"], status["forwarded"]), ("box", True))
        self.assertEqual((status["url"], status["locked"]), ("", no_tunnel))
        self.assertIn("cloudflare", [mode["id"] for mode in status["modes"]])
        refused = await self._ask_box(
            {"type": "setTunnelMode", "mode": "tailscale"}, "tunnelStatus",
        )
        self.assertEqual((refused["machine"], refused["error"]), ("box", no_tunnel))
        login = await self._ask_box(
            {"type": "startTunnelLogin", "provider": "google", "generation": 6}, "tunnelLogin",
        )
        self.assertEqual(
            (login["machine"], login["error"], login["generation"]), ("box", no_tunnel, 6)
        )
        cancelled = await self._ask_box({"type": "cancelTunnelLogin"}, "tunnelStatus")
        self.assertEqual(
            (cancelled["machine"], cancelled["forwarded"], cancelled["login"]), ("box", True, "")
        )
        # A status repeats the number its command carried (not the link's
        # own), 0 for none: the sheet tells the answer to its poll's
        # question from the answer to a Cancel that was on its way before.
        self.assertEqual((status["generation"], cancelled["generation"]), (0, 0))
        asked = await self._ask_box({"type": "getTunnelStatus", "generation": 7}, "tunnelStatus")
        self.assertEqual((asked["generation"], asked.get("error", "")), (7, ""))
        # So does a CLI login status: the sheet drops an older probe's late answer.
        codex = await self._ask_box({"type": "getCodexStatus", "generation": 8}, "codexStatus")
        self.assertEqual((codex["machine"], codex["generation"]), ("box", 8))
        signed_out = await self._ask_box({"type": "tunnelLogout"}, "tunnelStatus")
        self.assertEqual((signed_out["machine"], signed_out["account"]), ("box", ""))
        # Two modes picked one right after the other reach the box in that
        # order: the first is held on its way and the second waits for its
        # answer, while a status asked meanwhile is answered.  (The box
        # refuses both; a refusal names the pick by its ``generation``.)
        pick = {"type": "setTunnelMode", "machine": "box"}
        sending = functools.partial(_sends, "setTunnelMode")
        with Pause(mach.MachineLink.request.__code__, sending) as first:
            await self._send({**pick, "mode": "tailscale", "generation": 1})
            self.assertTrue(await asyncio.to_thread(first.paused.wait, REPLY_SECONDS))
            await self._send({**pick, "mode": "cloudflare", "generation": 2})
            status = await self._ask_box({"type": "getTunnelStatus"}, "tunnelStatus")
            self.assertNotIn("error", status)
            first.release()
            answers = [await self._next("tunnelStatus", forwarded=True) for _ in range(2)]
        self.assertEqual([answer["generation"] for answer in answers], [1, 2])
        # So does a sign-out that follows a pick (the sheet's "Stop" of the
        # free tunnel its owner has just turned on): sent to the box on a
        # queue apart from the picks, it was there first, and the box took
        # up last the pick that the stop was to take back.  The pick goes
        # to the box with the remote password it was made with, which the
        # box holds against the one it has: its save to the box may have
        # failed on the way.
        carried: list[dict[str, Any]] = []

        def sending_the_choice(local: dict[str, Any]) -> bool:
            """Pause matcher at ``MachineLink.request``: the pick, which is kept in *carried*."""
            if not _sends("setTunnelMode", local):
                return False
            carried.append(dict(local["cmd"]))
            return True

        with Pause(mach.MachineLink.request.__code__, sending_the_choice) as first:
            await self._send({
                **pick, "mode": "cloudflare", "passwordOnly": True, "remotePassword": "pw-typed",
                "generation": 1,
            })
            self.assertTrue(await asyncio.to_thread(first.paused.wait, REPLY_SECONDS))
            await self._send({"type": "tunnelLogout", "machine": "box", "generation": 2})
            await self._send({"type": "getTunnelStatus", "machine": "box", "generation": 3})
            answers = [await self._next("tunnelStatus", forwarded=True)]
            while answers[-1]["generation"] != 3:
                answers.append(await self._next("tunnelStatus", forwarded=True))
            first.release()
            while len(answers) < 3:
                answers.append(await self._next("tunnelStatus", forwarded=True))
        self.assertEqual([answer["generation"] for answer in answers], [3, 1, 2])
        self.assertEqual(
            [(sent["mode"], sent["passwordOnly"], sent["remotePassword"]) for sent in carried],
            [("cloudflare", True, "pw-typed")],
        )

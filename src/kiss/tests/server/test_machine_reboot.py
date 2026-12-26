# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of restarting a machine (``machineAction`` with the action ``reboot``).

No test restarts anything.  The ``KISS_REBOOT_COMMAND`` each test sets
before its daemon starts (the session's of the root ``conftest.py``,
``MARKING_REBOOT``, set again for a run without that file) appends a
line to ``kiss-reboot-marker`` in the KISS home of the daemon that ran
it, and every daemon a test starts inherits it; a reboot that fails is
a command of the test's own that fails.  The variable is never unset
or made blank here: either would bring the platform's real command
back.

The commands of each platform (:func:`reboot_commands`) are tested by
what the function returns, never by running them.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect
from websockets.sync.server import ServerConnection, serve

from kiss.agents.sorcar import local_endpoint, machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.server import machine_reboot, users
from kiss.server.machine_reboot import reboot, reboot_commands, run_commands
from kiss.server.web_server import RemoteAccessServer
from kiss.tests import link_stand_in
from kiss.tests.conftest import find_free_port
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.remote_daemon import (
    FAILING_REBOOT,
    MARKING_REBOOT,
    SLEEPING_REBOOT,
    require_harmless_reboot,
    require_test_home,
    start_remote_daemon,
)
from kiss.tests.server.conftest import EntryGate, Relay, environ, sign_in

ANSWER_SECONDS = 90.0
"""How long an action's answer is waited for, whatever else the daemon sends meanwhile."""

MARKER = "kiss-reboot-marker"
"""The file the session's command appends a line to, in the home of the daemon that ran it."""

NO_PERMISSION = "sudo: a password is required"
"""What the harness's ``FAILING_REBOOT`` writes, as ``sudo -n`` does without the right."""


def _says(text: str, code: int, stream: str = "stderr") -> list[str]:
    """Return a command that writes *text* to *stream* and exits with *code*."""
    return [sys.executable, "-c", f"import sys; sys.{stream}.write({text!r}); sys.exit({code})"]


def test_each_platform_has_its_commands_and_the_variable_replaces_them() -> None:
    """What would be run, per platform; a command of the variable is run alone."""
    assert reboot_commands("linux", "") == [
        ["sudo", "-n", "systemctl", "reboot"], ["systemctl", "reboot"],
    ]
    assert reboot_commands("darwin", " ") == [["sudo", "-n", "shutdown", "-r", "now"]]
    assert reboot_commands("win32", "") == [["shutdown", "/r", "/t", "5"]]
    assert reboot_commands("linux", "restart-me --now 'in a minute'") == [
        ["restart-me", "--now", "in a minute"],
    ]
    with pytest.raises(ValueError):
        reboot_commands("linux", "sh -c 'a quote left open")
    # A machine asked to reboot is listened to for as long as every
    # command it may try can take, each its whole time.
    most = max(len(reboot_commands(platform, "")) for platform in ("linux", "darwin", "win32"))
    assert machine_reboot.REBOOT_OUTCOME_SECONDS > (
        machine_reboot.REBOOT_DELAY_SECONDS
        + most * machine_reboot.REBOOT_COMMAND_TIMEOUT_SECONDS
    )


def test_commands_are_tried_in_order_until_one_works(tmp_path: Path) -> None:
    """A command that fails is followed by the next; none is run after one that worked.

    Nor after one that did not end in time: it may have been taken,
    and the next would ask for the restart a second time.
    """
    ran = tmp_path / "ran"
    works = [sys.executable, "-c", f"open({str(ran)!r}, 'a').write('x')"]
    assert run_commands([_says(NO_PERMISSION, 1), works, works], 60.0) == ""
    assert ran.read_text(encoding="utf-8") == "x"
    # The sleeper comes first: the short deadline is each command's,
    # and an interpreter that took longer to start would spend it.
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    assert run_commands([sleeper, works], 0.3) == (
        f"{shlex.join(sleeper)} did not end within 0.3s"
    )
    assert ran.read_text(encoding="utf-8") == "x"


def test_a_command_given_up_on_ends_with_the_processes_it_started() -> None:
    """A wrapper's own command dies with it at the deadline: it restarts nothing later.

    The wrapper's child holds a connection to this test for as long as
    it lives; the deadline is raised until the child got to connect
    before it (two interpreters start within the first on an idle
    machine).
    """
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(0)
        child = (
            "import socket, time; "
            f"held = socket.create_connection({server.getsockname()!r}); time.sleep(120)"
        )
        wrapper = [
            sys.executable, "-c",
            "import subprocess, sys; subprocess.run([sys.executable, '-c', sys.argv[1]])", child,
        ]
        held = None
        for timeout in (1.0, 6.0, 30.0):
            assert run_commands([wrapper], timeout) == (
                f"{shlex.join(wrapper)} did not end within {timeout:g}s"
            )
            with contextlib.suppress(BlockingIOError):
                held, _ = server.accept()
                break
        assert held is not None, "the wrapper's child never started"
        with held:
            held.settimeout(10.0)
            # Windows resets the connections of a process that was killed, POSIX closes them.
            with contextlib.suppress(ConnectionResetError):
                assert held.recv(1) == b"", "the wrapper's child outlived the deadline"


def test_commands_that_all_fail_say_why_each_did() -> None:
    """Its standard error, else its output, else its exit code; not started.

    A command that cannot be started is told in the operating system's words
    (their language and wording differ from one system to another).
    """
    silent = _says("", 3)
    with pytest.raises(FileNotFoundError) as missing:
        subprocess.run(["/no/such/reboot-command"], check=False)
    not_found = missing.value.strerror
    assert run_commands(
        [
            _says(NO_PERMISSION + "\n", 1), _says("only on its output", 2, "stdout"), silent,
            ["/no/such/reboot-command"],
        ],
        60.0,
    ) == (
        f"{NO_PERMISSION}; only on its output; {shlex.join(silent)} exited with 3; "
        f"/no/such/reboot-command: {not_found}"
    )


def test_a_variable_that_is_no_command_line_is_said(monkeypatch: pytest.MonkeyPatch) -> None:
    """A quote left open in ``KISS_REBOOT_COMMAND`` runs nothing and says so."""
    monkeypatch.setenv("KISS_REBOOT_COMMAND", "sh -c 'a quote left open")
    assert reboot() == "KISS_REBOOT_COMMAND is not a command line: No closing quotation"


_BARE_REPLIES = {
    "ping": "pong", "machineIntroduce": "machineIntroduced", "machineForget": "machineForgotten",
}


def _bare(cmd: dict[str, Any]) -> list[dict[str, Any]]:
    """What every stand-in here answers a ping and a registry change with."""
    reply = _BARE_REPLIES.get(cmd.get("type", ""))
    return [{"type": reply, "generation": cmd.get("generation")}] if reply else []


def _refusal(cmd: dict[str, Any], error: str) -> dict[str, Any]:
    """The ``machines`` event that answers the ``machineAction`` *cmd* with *error*."""
    return {
        "type": "machines", "machines": [], "action": cmd["action"], "name": cmd["name"],
        "error": error,
    }


def _old_daemon(cmd: dict[str, Any]) -> list[Any]:
    """A stand-in's script: a daemon from before the reboot, to which the action is unknown."""
    if cmd.get("type") != "machineAction":
        return _bare(cmd)
    return [_refusal(cmd, f"unknown action {cmd['action']!r}")]


def _refusing_daemon(cmd: dict[str, Any]) -> list[Any]:
    """A stand-in's script: a daemon that refuses, in the middle of what else it sends.

    A frame that is no event, a list it pushes of its own, then the
    refusal as two parts of one frame.
    """
    if cmd.get("type") != "machineAction":
        return _bare(cmd)
    text = json.dumps(_refusal(cmd, "not from this machine"))
    return [
        ["no", "event"], {"type": "machines", "machines": [], "action": "", "error": ""},
        {"type": "part", "seq": 0, "data": text[:20], "more": True},
        {"type": "part", "seq": 1, "data": text[20:]},
    ]


def _mute_daemon(cmd: dict[str, Any]) -> list[Any]:
    """A stand-in's script: a daemon that never answers the request."""
    return _bare(cmd)


def _noting_daemon(asked: list[dict[str, Any]], cmd: dict[str, Any]) -> list[Any]:
    """A stand-in's script: a daemon that never answers the request, and notes it in *asked*."""
    if cmd.get("type") == "machineAction":
        asked.append(cmd)
    return _bare(cmd)


def _abrupt_daemon(cmd: dict[str, Any]) -> list[Any]:
    """A stand-in's script: a daemon that hangs up on the request."""
    if cmd.get("type") == "machineAction":
        raise ConnectionError("the stand-in hangs up")
    return _bare(cmd)


def _push_then_answer(queued: threading.Event, ws: ServerConnection) -> None:
    """A machine's end of a connection: two lists it pushes of its own, then its answer.

    *queued* is set once the other end holds all three unread.  It
    answers a ping when it has read what came before, and queues what
    it read before it reads on: the second answer says both are done.
    """
    push = {"type": "machines", "machines": [], "action": "", "error": ""}
    for frame in (push, push, {**push, "action": "reboot"}):
        ws.send(json.dumps(frame))
    if ws.ping().wait(10.0) and ws.ping().wait(10.0):
        queued.set()
    with contextlib.suppress(ConnectionClosed):
        ws.recv()  # until the test hangs up


def _note_next_answer(answers: list[dict[str, Any]], ws: Any, timeout: float) -> None:
    """Note in *answers* the answer to a reboot that *ws* brings within *timeout* seconds."""
    answers.append(machine_reboot._next_answer(ws, local_endpoint.FrameJoiner(), timeout))


def test_an_answer_is_waited_for_no_longer_than_its_time() -> None:
    """What a machine pushes meanwhile does not extend the wait for its answer.

    The answer is behind two lists the machine pushes of its own, and
    all three have arrived when the wait starts.  The first list is
    looked at for longer than the answer is waited for (the reader is
    held where it joins the parts of a frame).  A wait that had run out
    still took every frame that had arrived: a machine that pushed
    without pause was listened to without end, and the worker with it.
    The second list and the answer now stay unread.
    """
    queued = threading.Event()
    held = EntryGate(local_endpoint.FrameJoiner.feed.__code__)
    answers: list[dict[str, Any]] = []
    server = serve(partial(_push_then_answer, queued), "127.0.0.1", 0)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    try:
        with connect(f"ws://127.0.0.1:{server.socket.getsockname()[1]}") as ws:
            assert queued.wait(10.0), "the machine's frames did not arrive"
            reader = held.start(_note_next_answer, answers, ws, 1.0)
            assert held.reached.wait(10.0), "the first list was not read"
            time.sleep(1.1)  # the reader set its deadline before it got here: it has passed
            held.release.set()
            reader.join(10.0)
            assert answers == [{}]
            unread = [json.loads(ws.recv(timeout=10.0))["action"] for _ in range(2)]
            assert unread == ["", "reboot"]
    finally:
        threading.setprofile(None)
        held.release.set()
        server.shutdown()
        serving.join(10.0)
        assert not serving.is_alive(), "the machine's server did not stop"
        # websockets leaves both ends of its shutdown pipe open, where it has one.
        for end in ("shutdown_watcher", "shutdown_notifier"):
            if isinstance(descriptor := getattr(server, end, None), int):
                os.close(descriptor)


async def _marked(marker: Path, lines: int) -> None:
    """Wait until *marker* holds *lines* lines: that many reboot commands ran in its home."""
    for _ in range(200):
        if marker.exists() and len(marker.read_text(encoding="utf-8").splitlines()) == lines:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"{marker} never held {lines} line(s)")


class TestReboot(IsolatedAsyncioTestCase):
    """One local daemon (in this process) and the page of its owner."""

    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        # Set before the daemon starts and restored after it stopped: a
        # run without the root conftest (``python -m unittest``) would
        # otherwise leave the platform's real command in place.
        self.enterContext(environ(KISS_REBOOT_COMMAND=MARKING_REBOOT))
        require_harmless_reboot(os.environ)
        mach.save_machines([])
        self.addCleanup(mach.save_machines, [])
        self.marker = require_test_home() / MARKER
        self.marker.unlink(missing_ok=True)
        self.addCleanup(self.marker.unlink, missing_ok=True)
        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=find_free_port(), certfile=str(certfile),
            keyfile=str(keyfile), url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)

    async def _send(self, cmd: dict[str, Any]) -> None:
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()

    async def _answer(self, action: str) -> dict[str, Any]:
        """Return the next ``machines`` event that answers the action *action*."""
        return (await self._machines_until(action, ""))[-1]

    async def _removed(self, name: str) -> list[dict[str, Any]]:
        """Remove the machine *name*; return the answers to reboots read before the removal's."""
        await self._send({"type": "machineAction", "action": "remove", "name": name})
        *reboots, removed = await self._machines_until("remove", "reboot")
        self.assertEqual(removed["error"], "")
        return reboots

    async def _machines_until(self, action: str, noted: str) -> list[dict[str, Any]]:
        """Read ``machines`` events until one answers *action*, within ``ANSWER_SECONDS`` in all.

        Returns:
            The answers to *noted* read on the way (none when it is
            ``""``), then the answer to *action*.
        """
        seen: list[dict[str, Any]] = []
        try:
            async with asyncio.timeout(ANSWER_SECONDS):
                while True:
                    line = await self.reader.readline()
                    assert line, "local connection closed"
                    msg: dict[str, Any] = json.loads(line.decode("utf-8"))
                    if msg.get("type") != "machines":
                        continue
                    if msg.get("action") == action:
                        return [m for m in seen if noted and m.get("action") == noted] + [msg]
                    seen.append(msg)
        except TimeoutError:
            raise AssertionError(f"no answer to {action!r}; read meanwhile: {seen}") from None

    async def _pinged(self, name: str) -> None:
        """Wait for the list this daemon pushes once it pinged *name*, a machine just registered.

        The daemon sees the registry change and pings the machine
        (``RemoteAccessServer`` watches ``machines.json``): after this,
        no dial of that ping is still to come.
        """
        async with asyncio.timeout(ANSWER_SECONDS):
            while True:
                line = await self.reader.readline()
                assert line, "local connection closed"
                msg = json.loads(line.decode("utf-8"))
                if msg.get("type") != "machines" or msg.get("action") != "":
                    continue
                rows = {row["name"]: row for row in msg["machines"]}
                if rows.get(name, {}).get("status", "checking") != "checking":
                    return

    def _unused_address(self) -> str:
        """Return the address of a loopback port nothing listens at, kept so for the test."""
        holder = socket.socket()
        self.addCleanup(holder.close)
        holder.bind(("127.0.0.1", 0))  # bound, never listening: a dial is refused
        return f"https://127.0.0.1:{holder.getsockname()[1]}"

    async def _reboot(self, name: str) -> dict[str, Any]:
        """Ask for the reboot of *name* and return the first answer."""
        await self._send({"type": "machineAction", "action": "reboot", "name": name})
        return await self._answer("reboot")

    async def _add(self, name: str, daemon: Any, password: str) -> None:
        await self._send({
            "type": "machineAction", "action": "add", "name": name,
            "address": daemon.url, "machinePassword": password,
        })
        self.assertEqual((await self._answer("add"))["error"], "")

    def _set_command(self, command: str) -> None:
        """Make *command* this process's reboot command for the rest of the test."""
        harmless = os.environ["KISS_REBOOT_COMMAND"]
        self.addCleanup(os.environ.__setitem__, "KISS_REBOOT_COMMAND", harmless)
        os.environ["KISS_REBOOT_COMMAND"] = command

    async def test_this_machine_answers_first_and_then_runs_the_command(self) -> None:
        """Named by nothing or by its own name: "is rebooting", then the command, then its end."""
        host = mach.local_machine_name()
        for count, name in enumerate(("", host), 1):
            first = await self._reboot(name)
            self.assertEqual(
                (first["name"], first["error"], first["info"]),
                (name, "", f"{host} is rebooting."),
            )
            self.assertEqual([row["name"] for row in first["machines"]], [host])
            ran = self.marker.read_text(encoding="utf-8") if self.marker.exists() else ""
            self.assertEqual(ran, "rebooted\n" * (count - 1), "the answer left before the command")
            second = await self._answer("reboot")
            self.assertEqual((second["name"], second["error"]), (name, ""))
            self.assertEqual(self.marker.read_text(encoding="utf-8"), "rebooted\n" * count)

    async def test_a_command_that_fails_is_answered_with_what_it_wrote(self) -> None:
        """No permission to restart: the second answer says what the command said."""
        self._set_command(FAILING_REBOOT)
        first = await self._reboot("")
        self.assertEqual(first["error"], "")
        second = await self._answer("reboot")
        self.assertEqual(second["error"], f"The reboot command failed: {NO_PERMISSION}")
        self.assertNotIn("info", second)
        self.assertFalse(self.marker.exists())

    async def test_a_machine_restarts_only_for_one_it_could_tell(self) -> None:
        """Asked by one who hung up before the answer, neither this machine nor another restarts.

        The command and the hang-up leave together: the daemon reads
        the command from a connection that is closed already.
        """
        box = await asyncio.to_thread(
            start_remote_daemon, Path(self.tmpdir) / "box-home", password="pw",
        )
        self.addCleanup(box.stop)
        await self._add("box", box, "pw")
        for name in ("", "box"):
            ask = {"type": "machineAction", "action": "reboot", "name": name}
            self.writer.write(json.dumps(ask).encode("utf-8") + b"\n")
            self.writer.close()
            await self.writer.wait_closed()
            self.reader, self.writer = await open_local_connection(self.server)
            self.addCleanup(self.writer.close)
        # Longer than a machine waits between its answer and its command.
        await asyncio.sleep(2 * machine_reboot.REBOOT_DELAY_SECONDS)
        self.assertFalse(self.marker.exists(), "this machine restarted for nobody")
        self.assertFalse((box.home / MARKER).exists(), "box restarted for nobody")
        # One who was told and hangs up then is not asked again: it restarts.
        told = await self._reboot("")
        self.assertEqual(told["error"], "")
        self.writer.close()
        await _marked(self.marker, 1)

    async def test_a_machine_is_not_asked_for_one_who_hung_up_during_the_dial(self) -> None:
        """The dial of a machine is the long part: whoever asked is looked for again after it.

        The machine is registered at a door the test holds shut for
        the dial of the reboot's own connection: the page hangs up
        while that dial waits, the dial then succeeds, and the machine
        is not sent the request.
        """
        asked: list[dict[str, Any]] = []
        home = Path(self.tmpdir) / "slow"
        home.mkdir()
        server, stand_in, _ca = link_stand_in.stand_in(home, partial(_noting_daemon, asked))
        self.addCleanup(server.shutdown)
        door = Relay(self, int(stand_in.url.rsplit(":", 1)[1]))
        at_the_door = f"https://127.0.0.1:{door.door.getsockname()[1]}"
        await asyncio.to_thread(mach.add_and_introduce, "slow", at_the_door, link_stand_in.PASSWORD)
        # The ping of the new entry has dialled and is done: the next
        # dial at the door is the reboot's.
        await self._pinged("slow")

        door.opened.clear()
        door.arrived.clear()
        await self._send({"type": "machineAction", "action": "reboot", "name": "slow"})
        self.assertTrue(
            await asyncio.to_thread(door.arrived.wait, 30.0), "the reboot never dialled",
        )
        # The reboot's reply is the background reply that is dialling.
        replies = set(self.server._server_api._background_replies)
        self.assertTrue(replies, "the reboot's reply is not running")
        try:
            self.writer.close()
            await self.writer.wait_closed()
            printer = self.server._printer
            async with asyncio.timeout(30):
                while True:  # the daemon reads the hang-up
                    with printer._ws_lock:
                        if not printer._pending_sends:
                            break
                    await asyncio.sleep(0.05)
        finally:
            door.opened.set()
        # The dial ends now and the reply decides; a request would be sent before it ends.
        await asyncio.wait_for(asyncio.gather(*replies), 30)
        self.assertEqual(asked, [], "the machine was asked for one who had hung up")
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)
        # One who stays is served through the same door.
        self.assertEqual((await self._reboot("slow"))["error"], "slow: it did not answer")
        self.assertEqual([cmd["action"] for cmd in asked], ["reboot"])

    async def test_a_registered_machine_is_asked_over_its_link(self) -> None:
        """Its daemon runs the command in its own home; a failure there comes back in words.

        Three machines: one registered under the name this machine
        has (that name restarts neither, since it does not say which
        is meant; the remote is then removed and added as box), one
        whose command fails, and one that goes down under its command
        (the command sleeps, and the test kills the daemon).  ``add``
        refuses this machine's name: the first machine has it as in
        the registry of a version that took the name.
        """
        host = mach.local_machine_name()
        daemons = {}
        for name, command in (("box", ""), ("stuck", FAILING_REBOOT), ("gone", SLEEPING_REBOOT)):
            daemons[name] = await asyncio.to_thread(
                start_remote_daemon, Path(self.tmpdir) / f"{name}-home", password="pw",
                env={"KISS_REBOOT_COMMAND": command} if command else None,
            )
            self.addCleanup(daemons[name].stop)
            await self._add(name, daemons[name], "pw")
        box, *others = mach.load_machines()
        shared = replace(box, name=host)
        box.cert_file().replace(shared.cert_file())
        await asyncio.to_thread(mach.save_machines, [shared, *others])

        unsaid = await self._reboot(host)
        self.assertEqual(
            (unsaid["name"], unsaid["error"]),
            (host, machine_reboot.TWO_MACHINES.format(name=host)),
        )
        self.assertNotIn("info", unsaid)
        self.assertEqual(await self._removed(host), [])
        await self._add("box", daemons["box"], "pw")
        answered = await self._reboot("box")
        self.assertEqual(
            (answered["name"], answered["error"], answered["info"]),
            ("box", "", "box is rebooting."),
        )
        await _marked(daemons["box"].home / MARKER, 1)

        answered = await self._reboot("stuck")
        self.assertEqual((answered["error"], answered["info"]), ("", "stuck is rebooting."))
        failed = await self._answer("reboot")
        self.assertEqual(
            (failed["name"], failed["error"]),
            ("stuck", f"stuck: The reboot command failed: {NO_PERMISSION}"),
        )
        self.assertFalse((daemons["stuck"].home / MARKER).exists())

        answered = await self._reboot("gone")
        self.assertEqual((answered["error"], answered["info"]), ("", "gone is rebooting."))
        await asyncio.to_thread(daemons["gone"].stop)
        # Neither the machine whose command worked nor the one that went
        # down is heard of again.
        self.assertEqual(await self._removed("stuck"), [])
        # The name of two machines restarted neither: seconds later, this
        # one never ran its command and the other ran its own once.
        self.assertFalse(self.marker.exists(), "this machine was not restarted")
        await _marked(daemons["box"].home / MARKER, 1)

    async def test_a_link_that_is_not_the_owners_cannot_reboot_the_machine(self) -> None:
        """A command another daemon forwards for one of its guests is refused; its owner's runs.

        The machine's settings let that guest sign in, which a daemon of one user does not
        read: the restart is what is refused, as the owner's alone.
        """
        address = "guest@example.org"
        box = await asyncio.to_thread(
            start_remote_daemon, Path(self.tmpdir) / "box-home", password="pw-box",
            config={"allowed_users": [address]},
        )
        self.addCleanup(box.stop)
        await self._add("box", box, "pw-box")
        link = mach.link_for(mach.load_machines()[0])
        ask = {"type": "machineAction", "action": "reboot", "name": ""}
        guest = {"user": address, "tabUser": address}
        refused = await asyncio.to_thread(link.request, {**ask, **guest}, "machines", errors=True)
        self.assertEqual(refused["error"], users.OWNER_ONLY)
        owner = {"user": "", "isOwner": True}  # no sign-in there: its owner has no address
        accepted = await asyncio.to_thread(link.request, {**ask, **owner}, "machines", errors=True)
        self.assertEqual(accepted["error"], "")
        await _marked(box.home / MARKER, 1)

    async def test_a_registered_machine_restarts_for_its_own_owner_alone(self) -> None:
        """A machine is told who asks: it restarts for its owner, and for no other machine's.

        Two machines as a release runs them: ``mine`` is signed in with the account this
        machine is signed in with, ``theirs`` with somebody else's.
        """
        home = require_test_home()
        sign_in(home, email="me@example.org")
        self.addCleanup((home / "relay" / "credentials.json").unlink, missing_ok=True)
        homes = {name: Path(self.tmpdir) / f"{name}-home" for name in ("mine", "theirs")}
        for name, account in (("mine", "me@example.org"), ("theirs", "keeper@example.net")):
            sign_in(homes[name], email=account)
            box = await asyncio.to_thread(
                start_remote_daemon, homes[name], password="pw", env={"KISS_SINGULARITY": "0"},
            )
            self.addCleanup(box.stop)
            await self._add(name, box, "pw")
        refused = await self._reboot("theirs")
        self.assertEqual(refused["error"], f"theirs: {users.OWNER_ONLY}")
        self.assertNotIn("info", refused)
        answered = await self._reboot("mine")
        self.assertEqual((answered["error"], answered["info"]), ("", "mine is rebooting."))
        await _marked(homes["mine"] / MARKER, 1)
        # Longer than a machine waits between its answer and its command.
        await asyncio.sleep(machine_reboot.REBOOT_DELAY_SECONDS)
        self.assertFalse((homes["theirs"] / MARKER).exists(), "it restarted for another owner")

    async def test_a_machine_that_cannot_be_asked_is_said(self) -> None:
        """Not registered, not reachable, refusing, silent, hanging up, or too old a version."""
        scripts = {
            "old": _old_daemon, "refusing": _refusing_daemon, "mute": _mute_daemon,
            "abrupt": _abrupt_daemon,
        }
        for name, script in scripts.items():
            home = Path(self.tmpdir) / name
            home.mkdir()
            server, stand_in, _ca = link_stand_in.stand_in(home, script)
            self.addCleanup(server.shutdown)
            await asyncio.to_thread(
                mach.add_and_introduce, name, stand_in.url, link_stand_in.PASSWORD,
            )
        dead = mach.Machine(
            "dead", self._unused_address(),
            key=machine_channel.encoded(b"the key of no daemon"),
        )
        mach.save_machines([*mach.load_machines(), dead])

        said = {}
        for name in ("ghost", *scripts, "dead"):
            answer = await self._reboot(name)
            self.assertEqual(answer["name"], name)
            self.assertNotIn("info", answer)
            said[name] = answer["error"]
        self.assertIn("abrupt: the connection is lost: ", said.pop("abrupt"))
        self.assertIn("dead (https://127.0.0.1:", said.pop("dead"))
        self.assertEqual(said, {
            "ghost": "no machine named 'ghost'",
            "old": "old runs a version that cannot be rebooted from another machine: "
                   "update it first",
            "refusing": "refusing: not from this machine",
            "mute": "mute: it did not answer",
        })
        self.assertFalse(self.marker.exists())

    async def test_another_machine_under_the_name_is_left_as_it_is(self) -> None:
        """A command says the fingerprint its page listed: no other machine is touched.

        ``box`` is removed and another machine registered under the
        name while a page still asks about the first one.  The reboot
        and the removal that page confirms are refused;
        those that say the fingerprint of the machine the registry has
        now are done.
        """
        prints = []
        for home in ("first-home", "second-home"):
            box = await asyncio.to_thread(
                start_remote_daemon, Path(self.tmpdir) / home, password="pw",
            )
            self.addCleanup(box.stop)
            await self._add("box", box, "pw")
            prints.append(mach.load_machines()[0].fingerprint())
            if home == "first-home":
                self.assertEqual(await self._removed("box"), [])
        listed, now = prints
        self.assertNotEqual(listed, now)
        ask = {"type": "machineAction", "name": "box"}
        for action in ("reboot", "remove"):
            await self._send({**ask, "action": action, "fingerprint": listed})
            refused = await self._answer(action)
            self.assertEqual(
                refused["error"],
                "box is another machine now than the one listed: nothing was done to it",
            )
            # The list that comes with the refusal shows the machine there is.
            self.assertEqual(
                [(row["name"], row["fingerprint"]) for row in refused["machines"][1:]],
                [("box", now)],
            )
        # Longer than a machine waits between its answer and its command.
        await asyncio.sleep(2 * machine_reboot.REBOOT_DELAY_SECONDS)
        self.assertFalse((box.home / MARKER).exists(), "another machine was restarted")
        await self._send({**ask, "action": "reboot", "fingerprint": now})
        self.assertEqual((await self._answer("reboot"))["info"], "box is rebooting.")
        await _marked(box.home / MARKER, 1)
        await self._send({**ask, "action": "remove", "fingerprint": now})
        self.assertEqual((await self._answer("remove"))["error"], "")
        self.assertEqual(mach.load_machines(), [])

    async def test_a_machine_without_a_key_is_told_by_its_address(self) -> None:
        """An entry of an older version has no fingerprint: a command says the address listed.

        ``box`` at one address is replaced by ``box`` at another while
        a page still asks about the first one, and no list reaches
        that page in between.  What it confirms is refused; what says
        the address the registry has now is done.
        """
        # Two ports held apart for the test: the two addresses differ.
        listed, now = (
            mach.Machine("box", self._unused_address(), password="pw") for _ in range(2)
        )
        mach.save_machines([now])
        ask = {"type": "machineAction", "name": "box", "fingerprint": ""}
        for action in ("reboot", "remove"):
            await self._send({**ask, "action": action, "address": listed.address()})
            self.assertEqual(
                (await self._answer(action))["error"],
                "box is another machine now than the one listed: nothing was done to it",
            )
        self.assertEqual(mach.load_machines(), [now])
        await self._send({**ask, "action": "remove", "address": now.address()})
        self.assertEqual((await self._answer("remove"))["error"], "")
        self.assertEqual(mach.load_machines(), [])

    async def test_this_machine_is_not_restarted_in_place_of_a_listed_one(self) -> None:
        """A machine registered under this machine's name is removed: its reboot restarts none.

        The command says what its page listed under the name (a key's
        fingerprint, or the address alone of an entry without a key),
        so it is the registered machine's and no other's: the name
        alone, as a caller without a list says it, means this machine.
        """
        host = mach.local_machine_name()
        gone = mach.Machine(
            host, self._unused_address(),
            key=machine_channel.encoded(b"the key of no daemon"),
        )
        ask = {"type": "machineAction", "action": "reboot", "name": host}
        for fingerprint in (gone.fingerprint(), ""):
            await self._send({**ask, "fingerprint": fingerprint, "address": gone.address()})
            answer = await self._answer("reboot")
            self.assertEqual(answer["error"], f"no machine named {host!r}")
            self.assertNotIn("info", answer)
        # Longer than a machine waits between its answer and its command.
        await asyncio.sleep(2 * machine_reboot.REBOOT_DELAY_SECONDS)
        self.assertFalse(self.marker.exists(), "this machine restarted for another one")

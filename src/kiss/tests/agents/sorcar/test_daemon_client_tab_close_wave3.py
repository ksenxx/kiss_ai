# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""When ``daemon_client.run`` closes its tab, and how it reads a lost machine.

* ``run()``'s ``finally`` used to send ``closeTab`` on every exit path,
  including a plain timeout, an unconfirmed stop and a lost connection,
  where the task keeps running: the daemon then removed a running
  task's tab from every surface.  A top-level run now closes its tab
  only once the task is known to be over (its terminal status arrived,
  which a return and a confirmed stop follow, or the run was refused);
  a sub-agent run, whose tab no surface shows, still closes it on
  every exit.  A ``result`` alone is no such proof (audit 2026-11-10,
  S3-F2): the daemon broadcasts it before the task thread persists and
  cleans up, and closing on it removed a running task's tab.
* The daemon marks the terminal status of a run whose machine stream
  was lost with ``lost`` (``RemoteTabs.dropped``) and follows it with a
  ``prompt_refused`` error.  The client read that status as the task's
  end (or, before ``running=true``, the error as a refusal); the task
  may still be running on the machine, so it is now a
  ``ConnectionLostError``.

The daemon is a real local-WSS stand-in (:func:`fake_daemon`) that
answers the ``run`` with a scripted event list, optionally answers a
``stop`` with another, and records every later client command.
"""

from __future__ import annotations

import json
import threading
from functools import partial
from typing import Any

import pytest
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed

from kiss.agents.sorcar import daemon_client
from kiss.tests.local_ws import ThreadedFakeDaemon
from kiss.tests.server.pause import Pause, logged

RUNNING = {"type": "status", "running": True}
LOST = {"type": "status", "running": False, "lost": "gpu-box"}
LOST_REFUSAL = {
    "type": "error", "code": "prompt_refused", "text": "lost the connection to gpu-box",
}
SPEND = {"type": "usage_info", "cost": "$0.0200", "total_tokens": 7, "step_count": 2}
FAILED = {"type": "result", "taskId": "t-1", "success": False, "text": "failed"}
#: ``taskId`` of a scripted event that echoes the run's own (its client-minted run token).
RUN_TOKEN = "<the run's token>"


class _ScriptedDaemon(ThreadedFakeDaemon):
    """A daemon stand-in that answers the ``run`` with *script* and records commands.

    Every scripted event gets the run's ``tabId``, and the run's
    ``taskId`` in place of :data:`RUN_TOKEN`.  A ``stop`` command
    is answered with *on_stop* (a confirmation, when the test wants
    one).  :attr:`disconnected` is set once the client closed, when
    every command it sent is recorded (the ``run`` itself in :attr:`run`).
    """

    def __init__(
        self, script: list[dict[str, Any]], on_stop: list[dict[str, Any]] | None = None,
    ) -> None:
        """Start serving; returns once the endpoint file is written."""
        self.script = script
        self.on_stop = on_stop or []
        self.run: dict[str, Any] = {}
        self.commands: list[dict[str, Any]] = []
        self.disconnected = threading.Event()
        super().__init__("kiss_tab_close_")

    async def _handle(self, ws: ServerConnection) -> None:
        """Serve one authenticated client connection."""
        try:
            run = self.run = json.loads(await ws.recv())
            tab_id = run["tabId"]
            for event in self.script:
                if event.get("taskId") == RUN_TOKEN:
                    event = {**event, "taskId": run["taskId"]}
                await ws.send(json.dumps({**event, "tabId": tab_id}))
            async for message in ws:
                cmd = json.loads(message)
                self.commands.append(cmd)
                if cmd.get("type") == "stop":
                    for event in self.on_stop:
                        await ws.send(json.dumps({**event, "tabId": tab_id}))
        except ConnectionClosed:
            pass
        finally:
            self.disconnected.set()

    def sent(self) -> list[str]:
        """The types of the commands the client sent after its ``run``, once it left."""
        assert self.disconnected.wait(10), "the client never disconnected"
        return [str(c.get("type")) for c in self.commands]


@pytest.mark.parametrize("parent_task_id", ["", "parent-task-1"])
def test_lost_machine_mid_run_is_a_lost_connection(parent_task_id: str) -> None:
    """A ``lost`` terminal status raises ``ConnectionLostError``, not a result.

    The task may still be running on the machine: the stop is cascaded,
    the spend so far rides on ``task_result``, and a top-level run keeps
    its tab (a sub-agent run's tab is on no surface and is closed).
    """
    daemon = _ScriptedDaemon([RUNNING, SPEND, LOST, LOST_REFUSAL])
    try:
        with pytest.raises(daemon_client.ConnectionLostError) as caught:
            daemon_client.run(
                "remote task", endpoint_file=daemon.endpoint_file, timeout=30.0,
                parent_task_id=parent_task_id,
            )
        assert str(caught.value) == "lost the connection to machine gpu-box"
        spent = caught.value.task_result  # type: ignore[attr-defined]
        assert (spent.cost, spent.tokens, spent.steps) == (0.02, 7, 2)
        assert daemon.sent() == (["stop", "closeTab"] if parent_task_id else ["stop"])
    finally:
        daemon.close()


def test_lost_machine_before_start_is_not_a_refusal() -> None:
    """Before ``running=true`` the ``lost`` status still wins over the refusal that follows."""
    daemon = _ScriptedDaemon([LOST, LOST_REFUSAL])
    try:
        with pytest.raises(daemon_client.ConnectionLostError, match="machine gpu-box"):
            daemon_client.run("remote task", endpoint_file=daemon.endpoint_file, timeout=30.0)
        assert daemon.sent() == ["stop"]
    finally:
        daemon.close()


def test_timeout_after_the_result_keeps_the_tab() -> None:
    """S3-F2: a ``result`` whose terminal status is late does not prove the task is over."""
    result = {"type": "result", "taskId": "t-1", "success": True, "text": "done"}
    daemon = _ScriptedDaemon([RUNNING, result])
    absorbed: list[dict[str, Any]] = []
    try:
        with (
            Pause(daemon_client._Observed.absorb.__code__, partial(logged, absorbed)),
            pytest.raises(TimeoutError),
        ):
            daemon_client.run("quick task", endpoint_file=daemon.endpoint_file, timeout=2.0)
        # The client did read the result before its deadline: the
        # timeout, not a missed result, is what the test exercises.
        assert [c["event"]["type"] for c in absorbed] == ["status", "result"]
        assert daemon.sent() == []
    finally:
        daemon.close()


def test_a_failed_task_closes_the_tab_once_its_terminal_status_arrived() -> None:
    """The terminal status ends the task whatever its ``result``: the tab closes.

    The close names the run by its token, as a stop does (audit S3-6):
    another run may be started in the tab before the daemon reads it,
    and a close that named no run closed that run's tab.
    """
    daemon = _ScriptedDaemon([RUNNING, FAILED, {"type": "status", "running": False}])
    try:
        result = daemon_client.run("failing", endpoint_file=daemon.endpoint_file, timeout=30.0)
        assert not result.success and daemon.sent() == ["closeTab"]
        token = daemon.run["taskId"]
        assert token and daemon.commands[0]["taskId"] == token, daemon.commands
    finally:
        daemon.close()


def _cancel_on_result(cancel: threading.Event, frame_locals: dict[str, Any]) -> bool:
    """Set *cancel* as the run's ``result`` is absorbed: a *matching* of :class:`Pause`."""
    if frame_locals["event"].get("type") == "result":
        cancel.set()
    return False


@pytest.mark.parametrize("confirmed", [True, False])
def test_cancel_closes_the_tab_only_once_confirmed(confirmed: bool) -> None:
    """A confirmed cancel ends the task, so its tab closes; an unconfirmed one keeps it.

    The task's ``result`` arrived before the stop: unconfirmed, it closes nothing (S3-F2).
    The cancel is requested only as the client absorbs that result, on the
    client's own thread, so the stop cannot be sent before it was read.
    """
    on_stop = [{"type": "status", "running": False}] if confirmed else []
    daemon = _ScriptedDaemon([RUNNING, FAILED], on_stop=on_stop)
    cancel = threading.Event()
    try:
        with (
            pytest.MonkeyPatch.context() as patch,
            Pause(daemon_client._Observed.absorb.__code__, partial(_cancel_on_result, cancel)),
        ):
            # Short only where the grace must expire; a confirmation gets headroom.
            patch.setattr(daemon_client, "_STOP_CONFIRM_GRACE_SECONDS", 20 if confirmed else 1)
            with pytest.raises(daemon_client.CancelledError) as caught:
                daemon_client.run(
                    "cancelled task", endpoint_file=daemon.endpoint_file, timeout=None,
                    cancel=cancel,
                )
        assert caught.value.confirmed is confirmed
        assert caught.value.result.task_id == "t-1", "the result was not read before the stop"
        assert daemon.sent() == (["stop", "closeTab"] if confirmed else ["stop"])
    finally:
        daemon.close()

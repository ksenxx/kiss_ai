# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Terminal-Bench trial whose remote sandbox dies ends with ``EnvironmentLostError``.

On 2026-10-30 Modal stopped nine running GPU sandboxes at once; every later
command of their trials failed with ``exit code 255`` and the trial agents
spent hours working around it (even dispatching host-side sub-agents).  Now
the exec bridge server records the environment as *lost* when a command
fails and a ``true`` probe fails too, and ``SeaHarborAgent.run_sea`` stops
the daemon task and raises, so Harbor records an error the job re-runs
(``harbor jobs resume -f EnvironmentLostError``).

Real pieces throughout: an ``ExecBridgeServer`` on a loopback port, the
daemon-side ``bridge_exec`` client, and a stand-in daemon over ``wss://``
(:func:`kiss.tests.local_ws.fake_daemon`) speaking the ``run`` / ``stop``
protocol ``daemon_client.run`` expects.  Only the Harbor environment is a
small in-process object whose ``exec`` can be switched off, since a real
sandbox cannot be killed from a test.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Awaitable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed

from kiss.agents.sorcar import exec_bridge
from kiss.benchmarks.terminal_bench import exec_bridge_server
from kiss.benchmarks.terminal_bench.exec_bridge_server import ExecBridgeServer
from kiss.tests.conftest import wait_for
from kiss.tests.local_ws import fake_daemon
from kiss.tests.loop_thread import LoopThread


@dataclass
class ExecResult:
    """The shape of Harbor's ``ExecResult``."""

    stdout: str | None
    stderr: str | None
    return_code: int


class SwitchableEnvironment:
    """A Harbor-like environment that answers every command until it is switched off.

    ``alive`` false makes ``exec`` raise the way Harbor's Modal environment
    does once the sandbox is gone (``NotFoundError``); ``fail_next`` makes the
    next *n* commands fail while the sandbox is otherwise fine (a transient
    provider error); ``deadline`` makes every command raise the deadline error
    of Harbor's Docker and Podman environments; ``reply`` is what every command
    other than a kill returns instead (GKE's deadline reply, say).
    ``held_probe`` holds a ``true`` probe until it is set, then fails it;
    ``held_launch`` holds any other command until a kill sets it, and that kill
    returns only once the held command has ended.  ``commands`` records what
    was asked.
    """

    def __init__(self, workdir: str) -> None:
        self.workdir = workdir
        self.alive = True
        self.fail_next = 0
        self.deadline = False
        self.reply: ExecResult | None = None
        self.held_probe: asyncio.Event | None = None
        self.held_launch: asyncio.Event | None = None
        self.holding = 0  # held launches still waiting
        self.commands: list[str] = []

    def type(self) -> str:
        """Harbor's environment type: not ``docker``, so the agent bridges it."""
        return "modal"

    async def exec(self, command: str, timeout_sec: int | None = None, **_: Any) -> ExecResult:
        self.commands.append(command)
        if not self.alive:
            raise RuntimeError("Modal Sandbox with container ID ta-01 not found")
        killing = "kill_marked" in command
        probing = "true" in command and "ls" not in command and not killing
        if self.deadline and not killing:
            raise RuntimeError(f"Command timed out after {timeout_sec} seconds")
        if self.reply is not None and not killing:
            return self.reply
        if self.held_probe is not None and probing:
            await self.held_probe.wait()
            raise ConnectionError("probe lost")
        if self.held_launch is not None and not probing:
            if killing:
                self.held_launch.set()
                while self.holding:  # the held launch ends during this sweep
                    await asyncio.sleep(0.01)
            else:
                self.holding += 1
                try:
                    await self.held_launch.wait()
                finally:
                    self.holding -= 1
        if self.fail_next:
            self.fail_next -= 1
            raise ConnectionError("provider hiccup")
        return ExecResult(self.workdir + "\n" if command.strip() == "pwd" else "", "", 0)


def _probes(env: SwitchableEnvironment) -> int:
    """How many ``true`` probes the bridge sent *env* (each tagged, so matched by content)."""
    return sum("true" in c and "ls" not in c for c in env.commands)


def _release_and_close(env: SwitchableEnvironment, bridge: ExecBridgeServer, loop: LoopThread,
                       runners: list[threading.Thread]) -> None:
    """Let *env*'s held commands go on, join the *runners* (each appended only once
    started), then close *bridge* and *loop* even if a join fails.

    A test that failed while a launch or a probe was held would otherwise
    leave its runner waiting for a reply from a loop that is gone.
    """
    try:
        for gate in (env.held_launch, env.held_probe):
            if gate is not None:
                loop.loop.call_soon_threadsafe(gate.set)
        for runner in runners:
            runner.join(timeout=60)
    finally:
        bridge.close()
        loop.close()
    assert not any(runner.is_alive() for runner in runners), "a bridged command never returned"


def test_bridge_records_a_lost_environment_but_not_a_transient_failure() -> None:
    """``lost`` is set when a command and the probe both fail, never for a one-off error."""
    loop = LoopThread()
    env = SwitchableEnvironment("/app")
    bridge = ExecBridgeServer(env, loop.loop)
    try:
        assert exec_bridge.bridge_exec(bridge.url, "ls", 5) == (0, "")
        assert bridge.lost == "" and _probes(env) == 0

        env.fail_next = 1  # the command fails, the probe (``true``) succeeds
        code, output = exec_bridge.bridge_exec(bridge.url, "ls", 5)
        assert code == 255 and "ConnectionError: provider hiccup" in output
        assert bridge.lost == ""
        assert _probes(env) == 1  # the probe ran (tagged like every bridged command)

        env.fail_next = 2  # the command and the probe fail, then the sandbox answers again
        assert exec_bridge.bridge_exec(bridge.url, "ls", 5)[0] == 255
        assert "ConnectionError" in bridge.lost and _probes(env) == 2
        assert exec_bridge.bridge_exec(bridge.url, "ls", 5) == (0, "")
        assert bridge.lost == ""  # a command that ran clears the verdict

        env.alive = False  # the sandbox is gone: the command and the probe fail
        code, output = exec_bridge.bridge_exec(bridge.url, "ls", 5)
        assert code == 255 and "RuntimeError: Modal Sandbox" in output
        assert bridge.lost == output
        # once lost, later commands fail the same way without another probe
        assert _probes(env) == 3
        assert exec_bridge.bridge_exec(bridge.url, "ls", 5)[0] == 255
        assert _probes(env) == 3 and bridge.lost == output  # a failure keeps the verdict
        assert exec_bridge_server.PROBE_TIMEOUT_S < 30  # fits the client's reply slack

        # the trial runner's confirmation: still gone -> confirmed; answering -> cleared
        t0 = time.monotonic()
        assert _confirm(bridge, loop) == output and bridge.lost == output
        assert time.monotonic() - t0 >= exec_bridge_server.LOST_CONFIRM_S
        env.alive = True
        assert _confirm(bridge, loop) == "" and bridge.lost == ""
        assert _confirm(bridge, loop) == ""  # nothing recorded: nothing to confirm
    finally:
        bridge.close()
        loop.close()


def _sweeps(env: SwitchableEnvironment, token: str) -> int:
    """How many kills of the tree tagged *token* the bridge sent *env*."""
    return sum("kill_marked ''" in c and token in c for c in env.commands)


def test_bridge_kills_on_a_provider_deadline_and_bounds_its_killed_tokens(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider's "timed out" error kills the tagged tree like ``TimeoutError``; the
    reaper sweeps once more after the exec ended; old killed tokens are forgotten."""
    loop = LoopThread()
    env = SwitchableEnvironment("/app")
    bridge = ExecBridgeServer(env, loop.loop)
    runners: list[threading.Thread] = []
    try:
        env.deadline = True
        reply = asyncio.run_coroutine_threadsafe(
            exec_bridge_server.exec_once(env, "sleep 9", 1, "tok-deadline"), loop.loop,
        ).result(timeout=60)
        assert reply == {"exit_code": None, "output": ""}
        assert _sweeps(env, "tok-deadline") == 1
        env.deadline = False
        # GKE and ACK return their deadline as exit 124; a command's own 124 is just an exit
        env.reply = ExecResult(None, "Command timed out after 1 seconds", 124)
        assert _exec(env, loop, "tok-gke") == {"exit_code": None, "output": ""}
        assert _sweeps(env, "tok-gke") == 1
        own = "Command timed out after 2 seconds; retries disabled"  # not the 1 s deadline
        env.reply = ExecResult("partial", own, 124)
        assert _exec(env, loop, "tok-own") == {"exit_code": 124, "output": "partial" + own}
        env.reply = ExecResult(None, "Command timed out after 2 seconds", 124)
        assert _exec(env, loop, "tok-own")["exit_code"] == 124
        assert _sweeps(env, "tok-own") == 0
        env.reply = None

        # a /kill whose pending launch ends during its first sweep still gets a later one
        env.held_launch = asyncio.Event()
        ran: list[dict[str, Any]] = []
        runner = threading.Thread(target=_run_into, args=(bridge, "tok-late", ran), daemon=True)
        runner.start()
        runners.append(runner)
        assert wait_for(lambda: env.holding == 1)  # tok-late's launch is in the provider
        assert any("tok-late" in c and "sleep 9" in c for c in env.commands)
        bridge.kill("tok-late")
        runner.join(timeout=30)
        assert ran == [{"exit_code": 0, "output": ""}]
        assert wait_for(lambda: _sweeps(env, "tok-late") == 2)
        env.held_launch = None

        monkeypatch.setattr(exec_bridge_server, "CANCELLED_CAP", 2)
        for token in ("k1", "k2", "k3"):  # killed after their commands ended
            bridge.kill(token)
        assert list(bridge.cancelled) == ["k2", "k3"]
    finally:
        _release_and_close(env, bridge, loop, runners)


def _run_into(bridge: ExecBridgeServer, token: str, replies: list[dict[str, Any]]) -> None:
    """Run ``sleep 9`` tagged *token* through *bridge* and append its reply to *replies*."""
    replies.append(bridge.run("sleep 9", 30, token))


def _exec(env: SwitchableEnvironment, loop: LoopThread, token: str) -> dict[str, Any]:
    """Run ``exec_once`` of a command tagged *token* on the environment's loop."""
    return asyncio.run_coroutine_threadsafe(
        exec_bridge_server.exec_once(env, "sleep 9", 1, token), loop.loop).result(timeout=60)


def test_confirmation_yields_to_a_command_that_ran_during_its_probe(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A probe that fails after a command of the agent ran meanwhile records and confirms
    no loss: neither the failed command's own probe nor the trial runner's confirmation."""
    monkeypatch.setattr(exec_bridge_server, "LOST_CONFIRM_S", 0.0)
    loop = LoopThread()
    env = SwitchableEnvironment("/app")
    bridge = ExecBridgeServer(env, loop.loop)
    runners: list[threading.Thread] = []
    try:
        env.fail_next = 1  # a command fails and its probe hangs ...
        env.held_probe = asyncio.Event()
        ran: list[dict[str, Any]] = []
        runner = threading.Thread(target=_run_into, args=(bridge, "tok-a", ran), daemon=True)
        runner.start()
        runners.append(runner)
        assert wait_for(lambda: _probes(env) == 1)
        assert exec_bridge.bridge_exec(bridge.url, "ls", 5) == (0, "")  # the sandbox answers
        loop.loop.call_soon_threadsafe(env.held_probe.set)  # ... and then the probe fails
        runner.join(timeout=30)
        assert ran[0]["exit_code"] == 255 and bridge.lost == ""

        bridge.lost = "exec failed: RuntimeError: gone"  # an earlier command and probe failed
        env.held_probe = asyncio.Event()
        confirming = asyncio.run_coroutine_threadsafe(bridge.confirm_lost(), loop.loop)
        assert wait_for(lambda: _probes(env) == 2)
        assert exec_bridge.bridge_exec(bridge.url, "ls", 5) == (0, "")
        loop.loop.call_soon_threadsafe(env.held_probe.set)
        assert confirming.result(timeout=30) == "" and bridge.lost == ""
    finally:
        _release_and_close(env, bridge, loop, runners)


def _confirm(bridge: ExecBridgeServer, loop: LoopThread) -> str:
    """Run ``bridge.confirm_lost()`` on the environment's loop, as the trial runner does."""
    return asyncio.run_coroutine_threadsafe(bridge.confirm_lost(), loop.loop).result(timeout=60)


async def _beside(run: Awaitable[Any], helper: Awaitable[Any],
                  seconds: float = 120.0) -> tuple[asyncio.Future[Any], Any]:
    """Await the agent's *run* beside the *helper* that drives its trial, under one deadline.

    A helper that fails (a trial that never started, a bridge that never
    answered) fails the test at once, instead of leaving the agent waiting
    on a daemon task nobody stops.  Whichever of the two is still running
    when the wait ends is cancelled and awaited.

    Returns:
        The agent's finished task, for the caller to check how *run* ended,
        and the helper's result.
    """
    agent, side = asyncio.ensure_future(run), asyncio.ensure_future(helper)
    try:
        async with asyncio.timeout(seconds):
            await asyncio.wait({agent, side}, return_when=asyncio.FIRST_EXCEPTION)
            # A failed helper raises here; otherwise the agent has ended or ends next.
            helped = await side
            await asyncio.wait({agent})
        return agent, helped
    finally:
        for task in (agent, side):
            task.cancel()
        await asyncio.gather(agent, side, return_exceptions=True)


class _TrialDaemon:
    """A stand-in daemon running a task until the client's ``stop`` arrives or ``finish`` is set."""

    def __init__(self) -> None:
        self.commands: list[dict[str, Any]] = []
        self.run_cmd: dict[str, Any] | None = None
        self.started = asyncio.Event()
        self.finish = asyncio.Event()  # set by a test: the task completes on its own

    async def handle(self, ws: ServerConnection) -> None:
        """Serve one trial: ``running``, deltas, then the terminal result and status."""
        try:
            run_cmd: dict[str, Any] = json.loads(await ws.recv())
        except (ConnectionClosed, json.JSONDecodeError):
            return
        self.run_cmd = run_cmd
        tab_id = run_cmd.get("tabId", "")
        await ws.send(json.dumps({"type": "status", "running": True, "tabId": tab_id}))
        self.started.set()
        try:
            while True:
                try:
                    message = await asyncio.wait_for(ws.recv(), timeout=0.05)
                except TimeoutError:
                    if self.finish.is_set():
                        await self._end(ws, tab_id, success=True)
                        return
                    await ws.send(json.dumps({"type": "text_delta", "text": "…", "tabId": tab_id}))
                    continue
                command = json.loads(message)
                self.commands.append(command)
                if command.get("type") == "stop":
                    await self._end(ws, tab_id, success=False)
                    return
        except ConnectionClosed:
            return

    async def _end(self, ws: ServerConnection, tab_id: str, success: bool) -> None:
        """Send the task's result (stopped, or finished on its own) and its terminal status."""
        await ws.send(json.dumps({
            "type": "result", "tabId": tab_id, "taskId": "task-lost-1",
            "success": success, "text": "done" if success else "stopped", "cost": "$0.0500",
            "total_tokens": 50, "step_count": 3,
        }))
        await ws.send(json.dumps({"type": "status", "running": False, "tabId": tab_id}))


def test_harbor_agent_ends_the_trial_when_the_sandbox_is_lost(tmp_path: Path) -> None:
    """The agent's command fails on a dead sandbox: the trial is stopped and ``run`` raises."""
    harbor_agent = pytest.importorskip("kiss.benchmarks.terminal_bench.harbor_agent")
    from harbor.models.agent.context import AgentContext  # type: ignore[import-untyped]

    from kiss.benchmarks.terminal_bench.daemon import ENDPOINT_FILE

    home = tmp_path / "home"
    home.mkdir()
    logs = tmp_path / "logs"
    env = SwitchableEnvironment("/app")
    daemon = _TrialDaemon()
    context = AgentContext()
    agent = harbor_agent.SeaHarborAgent(logs_dir=logs, model_name="m", home=str(home),
                                        reviewer="none")

    async def agent_command() -> tuple[int | None, str]:
        """What the trial agent's Bash tool does: one command through the bridge, after the
        sandbox died."""
        await daemon.started.wait()
        config = json.loads((logs / "config.json").read_text())
        url = config["container"][len("exec:"):]
        env.alive = False
        return await asyncio.to_thread(exec_bridge.bridge_exec, url, "ls /app", 5)

    async def main() -> tuple[asyncio.Future[Any], tuple[int | None, str], float]:
        async with fake_daemon(home, daemon.handle, endpoint_file=home / ENDPOINT_FILE):
            t0 = time.monotonic()
            run, helped = await _beside(
                agent.run("do it", env, context), agent_command())  # type: ignore[arg-type]
            return run, helped, time.monotonic() - t0

    run, (code, output), seconds = asyncio.run(main())
    with pytest.raises(harbor_agent.EnvironmentLostError, match="Modal Sandbox"):
        run.result()
    assert code == 255 and "Modal Sandbox" in output
    # the daemon task was stopped and its spend recorded before the error was raised
    assert [c["type"] for c in daemon.commands] == ["stop"]
    assert context.cost_usd == 0.05
    assert context.metadata is not None
    assert context.metadata["error"].startswith("CancelledError")
    assert context.metadata["tokens"] == 50 and context.metadata["steps"] == 3
    result = json.loads((logs / "result.json").read_text())
    assert result["agent_success"] is False and result["cost_usd"] == 0.05
    # noticed within one poll interval plus the confirmation, and the bridge is closed afterwards
    assert seconds < harbor_agent.LOST_POLL_S + exec_bridge_server.LOST_CONFIRM_S + 15
    assert seconds >= exec_bridge_server.LOST_CONFIRM_S
    config = json.loads((logs / "config.json").read_text())
    assert not exec_bridge.bridge_alive(config["container"][len("exec:"):])
    assert daemon.run_cmd is not None and daemon.run_cmd["type"] == "run"


def test_harbor_agent_confirms_a_loss_found_just_before_the_task_finished(tmp_path: Path) -> None:
    """The task ends on its own right after the sandbox died: still an error, not a result."""
    harbor_agent = pytest.importorskip("kiss.benchmarks.terminal_bench.harbor_agent")
    from harbor.models.agent.context import AgentContext  # type: ignore[import-untyped]

    from kiss.benchmarks.terminal_bench.daemon import ENDPOINT_FILE

    home = tmp_path / "home"
    home.mkdir()
    logs = tmp_path / "logs"
    env = SwitchableEnvironment("/app")
    daemon = _TrialDaemon()
    context = AgentContext()
    agent = harbor_agent.SeaHarborAgent(logs_dir=logs, model_name="m", home=str(home),
                                        reviewer="none")

    async def last_command_then_finish() -> None:
        """The agent's last command fails on the dead sandbox; the agent then finishes."""
        await daemon.started.wait()
        config = json.loads((logs / "config.json").read_text())
        env.alive = False
        code, _ = await asyncio.to_thread(
            exec_bridge.bridge_exec, config["container"][len("exec:"):], "ls /app", 5)
        assert code == 255
        daemon.finish.set()

    async def main() -> asyncio.Future[Any]:
        async with fake_daemon(home, daemon.handle, endpoint_file=home / ENDPOINT_FILE):
            run, _ = await _beside(
                agent.run("do it", env, context),  # type: ignore[arg-type]
                last_command_then_finish())
            return run

    with pytest.raises(harbor_agent.EnvironmentLostError, match="Modal Sandbox"):
        asyncio.run(main()).result()
    assert daemon.commands == []  # the task was never stopped: it had finished
    assert context.cost_usd == 0.05 and context.metadata is not None
    assert context.metadata["error"] == "" and context.metadata["agent_success"] is True
    assert json.loads((logs / "result.json").read_text())["cost_usd"] == 0.05

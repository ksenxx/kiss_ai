# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Taking a bound tab off its stream ends the sub-agent tabs the stream relayed.

A root tab bound to a machine relays the ``new_tab`` of every sub-agent
its run spawns, and the surfaces open a ``{root}__sub_{task}`` tab for
each.  Once the root tab leaves the stream (``newChat`` on it, a submit
that names another machine, a History-panel click into it, or a
resume that joins it to another stream) no frame of the machine can
reach those tabs any more, so nothing but this daemon can stop their
spinners: it ends them with ``subagentDone`` as it does for a stream
the machine dropped.

Also pinned here: a resume that joins an already bound tab to another
stream retires the first stream instead of leaving it mapped to the
tab (two streams for one tab), the bind stand-down counter is kept
only while a bind is connecting, and a sub-agent tab that another
client bound while its old stream was ending is left to its new stream.

Two real daemons (the remote one with a local fake model), one real
client connection; no mocks, patches or test doubles.

Not tested: ``MachineStream._relay`` closing its socket when a frame's
delivery raised (the stream then ends as lost).  No real remote daemon
emits a frame that makes ``_relay_frame`` raise, and a double would be
needed to inject one; every stream end that a real daemon produces
goes through the same ``finally`` and is exercised by every test here.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from kiss.server.remote_tabs import RemoteTabs
from kiss.tests.conftest import source_pinned_env
from kiss.tests.local_ws import LocalReader, open_local_connection
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.pause import Pause
from kiss.tests.server.remote_tabs_probe import machine_of
from kiss.tests.server.test_remote_tabs import RemoteTabsHarness, _FinishingModel


def _is(msg: dict[str, Any], kind: str, tab: str, fields: dict[str, Any]) -> bool:
    """Whether *msg* is a *kind* frame of *tab* (``tabId`` or ``tab_id``) with *fields*."""
    return (
        msg.get("type") == kind
        and tab in (msg.get("tabId"), msg.get("tab_id"))
        and all(msg.get(key) == value for key, value in fields.items())
    )


async def _read_to(
    reader: LocalReader, kind: str, tab: str, timeout: float = 180, **fields: Any,
) -> list[dict[str, Any]]:
    """The frames *reader* yields up to the first *kind* one of *tab* with *fields*.

    One deadline bounds the whole read: the daemon's heartbeats keep each
    read short, so a frame that never comes fails in *timeout* seconds.
    """
    seen: list[dict[str, Any]] = []
    async with asyncio.timeout(timeout):
        while not seen or not _is(seen[-1], kind, tab, fields):
            line = await reader.readline()
            assert line, "local connection closed"
            seen.append(json.loads(line.decode("utf-8")))
    return seen


class TestUnbindEndsSubAgentTabs(RemoteTabsHarness):
    """``newChat`` / a re-bind / a joining resume on a bound root tab."""

    async def asyncSetUp(self) -> None:
        # Both machines import this checkout's kiss, whatever PYTHONPATH
        # the suite inherited: their child runs from a temporary home.
        self.remote_env = {"PYTHONPATH": source_pinned_env()["PYTHONPATH"]}
        await super().asyncSetUp()

    async def _collect_until_unbound(self, tab: str) -> list[dict[str, Any]]:
        """Collect frames up to the ``tabMachine`` that ends *tab*'s binding."""
        seen = await _read_to(self.reader, "tabMachine", tab)
        self.assertEqual(seen[-1]["machine"], "")
        return seen

    async def test_new_chat_on_the_bound_tab_ends_its_sub_agent_tabs(self) -> None:
        """The sub-agent tab a surface opened and resumed ends on ``newChat``."""
        tab = "tab-newchat-parent"
        new_tab = await self._fan_out(tab)
        sub_tab = f"{tab}__sub_{new_tab['task_id']}"  # as the webapp names it
        await self._send({"type": "resumeSession", "taskId": new_tab["task_id"], "tabId": sub_tab})
        await self._until("task_events", sub_tab)
        remote_tabs = self.server._server_api.remote_tabs
        self.assertEqual(machine_of(remote_tabs, sub_tab), "box")

        await self._send({"type": "newChat", "tabId": tab})
        seen = await self._collect_until_unbound(tab)
        types = [(m["type"], m.get("tabId") or m.get("tab_id")) for m in seen]
        self.assertEqual(types.count(("subagentDone", sub_tab)), 1, types)
        self.assertFalse(_FinishingModel.sub_agent_expired, "the sub-agent ended on its own")
        self.assertEqual(machine_of(remote_tabs, tab), "")
        self.assertEqual(machine_of(remote_tabs, sub_tab), "")
        self.assertEqual(remote_tabs._unbinds, {}, "no bind in flight: nothing counted")

    async def test_rebinding_to_another_machine_ends_the_sub_agent_tabs(self) -> None:
        """A submit naming another machine displaces the stream and ends its sub-agent tabs."""
        # A second daemon like box: a machine has one entry in the registry,
        # so a second name for box's daemon would take the place of "box".
        endpoint = f"http://127.0.0.1:{self.model_port}/v1"
        box2 = await asyncio.to_thread(
            start_remote_daemon, Path(self.tmpdir) / "remote-home-2", password="pw-remote-2",
            config={"custom_endpoint": endpoint, "custom_api_key": "k", "max_budget": 100},
            env=self.remote_env,
        )
        self.addCleanup(box2.stop)
        added = await self._ask({
            "type": "machineAction", "action": "add", "name": "box2",
            "address": box2.url, "machinePassword": "pw-remote-2",
        }, "machines")
        self.assertEqual(added["error"], "")
        tab = "tab-rebind-parent"
        new_tab = await self._fan_out(tab)
        announced = f"{tab}__sub_{new_tab['task_id']}"
        self.assertTrue(await asyncio.to_thread(_FinishingModel.sub_agent_held.wait, 60))

        await self._submit(tab, "Say hello", "box2")
        seen = await _read_to(self.reader, "tabMachine", tab, machine="box2")
        types = [(m["type"], m.get("tabId") or m.get("tab_id")) for m in seen]
        self.assertEqual(types.count(("subagentDone", announced)), 1, types)
        # Not the child's own end: its model call is held until released.
        self.assertFalse(_FinishingModel.sub_agent_expired, "the sub-agent ended on its own")
        self.assertEqual(machine_of(self.server._server_api.remote_tabs, tab), "box2")
        _FinishingModel.released.set()
        await self._run_until_idle(tab)

    async def test_joining_resume_retires_the_tabs_first_stream(self) -> None:
        """A resume that joins a bound root tab to another stream retires its own stream."""
        remote_tabs = self.server._server_api.remote_tabs
        first = "tab-joined-first"
        await self._submit(first, "Say hello", "box")
        await self._run_until_idle(first)
        stream_a = remote_tabs._tabs[first]
        other = "tab-joined-other"
        new_tab = await self._fan_out(other)
        announced = f"{other}__sub_{new_tab['task_id']}"
        stream_b = remote_tabs._tabs[other]
        self.assertIsNot(stream_a, stream_b)

        await self._send({"type": "resumeSession", "taskId": new_tab["task_id"], "tabId": first})
        # The sub-agent's transcript reaches the joined tab, which stays
        # shown as the machine's: the join announces the stream's
        # machine (box again), never a ``tabMachine`` "".
        seen = await _read_to(self.reader, "task_events", first)
        self.assertIs(remote_tabs._tabs[first], stream_b, "the tab joined the other stream")
        self.assertTrue(stream_a.retired, "the first stream was retired")
        self.assertEqual(remote_tabs._views._bound.get(first), None)
        self.assertEqual(machine_of(remote_tabs, first), "box")
        types = [(m["type"], m.get("tabId") or m.get("tab_id")) for m in seen]
        self.assertNotIn(("subagentDone", announced), types, "the other stream is untouched")
        bindings = [m["machine"] for m in seen if m["type"] == "tabMachine" and m["tabId"] == first]
        self.assertEqual(bindings, ["box"], "the joined tab is told the stream's machine")
        self.assertLess(types.index(("tabMachine", first)), types.index(("task_events", first)))
        # Then the sub-agent's end.
        _FinishingModel.released.set()
        await _read_to(self.reader, "subagentDone", first)
        self.assertEqual(machine_of(remote_tabs, other), "box")

    async def test_stand_down_counter_is_kept_only_while_a_bind_connects(self) -> None:
        """Closing tabs that were never bound leaves no bookkeeping behind."""
        remote_tabs = self.server._server_api.remote_tabs
        for i in range(5):
            await self._send({"type": "closeTab", "tabId": f"never-bound-{i}"})
            await self._send({"type": "newChat", "tabId": f"never-bound-{i}"})
        tab = "tab-counted"
        await self._submit(tab, "Say hello", "box")
        await self._run_until_idle(tab)
        self.assertEqual(remote_tabs._unbinds, {})
        self.assertEqual(remote_tabs._connecting, {})
        await self._send({"type": "closeTab", "tabId": tab, "ack": "close-counted"})
        async with asyncio.timeout(180):  # the snapshot of this close, not an earlier one
            while "close-counted" not in (await self._until("tabs_state")).get("acks", []):
                pass
        self.assertEqual(machine_of(remote_tabs, tab), "")
        self.assertEqual(remote_tabs._unbinds, {})

    async def _close_as_run(self, tab: str, token: str) -> None:
        """Send the ``closeTab`` of the API client whose run *token* had *tab*, and wait for it."""
        await self._send({"type": "closeTab", "tabId": tab, "taskId": token})
        await self._send({"type": "getInputHistory"})  # answered in order, to this connection
        await self._until("inputHistory")

    async def test_an_api_clients_close_leaves_the_tab_a_later_command_took(self) -> None:
        """A run's client closes its tab by the run's token once the run is over.

        The router unbound whatever the tab was bound by when the close
        came, a page's later submit included, and sent the machine a
        close that named no run (V5-RR2).
        """
        remote_tabs = self.server._server_api.remote_tabs
        registry = self.server._agent_server.tab_registry
        run = {"type": "run", "prompt": "Say hello", "model": self.model, "workDir": self.tmpdir}
        remote, local = "api-tab-on-the-box", "api-tab-here"
        await self._send({**run, "tabId": remote, "taskId": "run-on-the-box", "machine": "box"})
        await self._run_until_idle(remote)
        await self._send({**run, "tabId": local, "taskId": "run-here"})
        await self._run_until_idle(local)
        for tab in (remote, local):  # a page's follow-up takes each tab to the machine
            await self._submit(tab, "Say hello again", "box")
            await self._run_until_idle(tab)

        await self._close_as_run(remote, "run-on-the-box")
        await self._close_as_run(local, "run-here")
        for tab in (remote, local):
            self.assertEqual(machine_of(remote_tabs, tab), "box")
            self.assertTrue(registry.has_tab(tab), f"{tab} left the surfaces")

        fresh = "api-tab-closed-by-its-run"
        await self._send({**run, "tabId": fresh, "taskId": "run-closed", "machine": "box"})
        await self._run_until_idle(fresh)
        await self._close_as_run(fresh, "run-closed")
        self.assertEqual(machine_of(remote_tabs, fresh), "")
        self.assertFalse(registry.has_tab(fresh))

    async def test_retiring_the_root_spares_a_sub_agent_tab_that_rebound_meanwhile(self) -> None:
        """A sub-agent tab bound elsewhere while its old stream ends is not ended with it.

        ``_retire`` unmaps the stream's sub-agent tabs under the lock,
        and ``_end_stream`` ends them outside it (the socket close can
        wait on the peer).  A client that binds one of those tabs in
        between (a History-panel click into the machine's chat, from a
        second connection) owns it by then: the stale stream's
        ``subagentDone`` must not reach it, or every surface closes a
        tab that is bound and live.
        """
        remote_tabs = self.server._server_api.remote_tabs
        root = "tab-retiring-root"
        new_tab = await self._fan_out(root)
        child = f"{root}__sub_{new_tab['task_id']}"
        await self._send({"type": "resumeSession", "taskId": new_tab["task_id"], "tabId": child})
        await self._until("task_events", child)
        old = remote_tabs._tabs[root]
        self.assertIs(remote_tabs._tabs[child], old)
        reader2, writer2 = await open_local_connection(self.server)
        self.addCleanup(writer2.close)
        with Pause(RemoteTabs._end_stream.__code__, lambda args: args.get("tab") is old) as hold:
            await self._send({"type": "newChat", "tabId": root})
            self.assertTrue(await asyncio.to_thread(hold.paused.wait, 30), "newChat never retired")
            self.assertNotIn(child, remote_tabs._tabs)
            cmd = {"type": "resumeSession", "tabId": child, "taskId": new_tab["task_id"],
                   "machine": "box"}
            writer2.write(json.dumps(cmd).encode("utf-8") + b"\n")
            await writer2.drain()
            # Well inside the hold's own 60 s, which would end the window unseen.
            await _read_to(reader2, "task_events", child, timeout=45)
            self.assertFalse(hold.expired, "the retirement went on before the rebind")
            rebound = remote_tabs._tabs[child]
            self.assertIsNot(rebound, old)
            self.assertFalse(rebound.retired)
            hold.release()
            seen = await self._collect_until_unbound(root)
        ended = [m["tab_id"] for m in seen if m.get("type") == "subagentDone"]
        self.assertEqual(ended, [], "the rebound child was ended by its old stream")
        self.assertIs(remote_tabs._tabs[child], rebound)
        self.assertEqual(machine_of(remote_tabs, child), "box")
        _FinishingModel.released.set()


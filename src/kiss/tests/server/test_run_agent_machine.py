# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``run_agent(..., machine=...)``: a sub-agent on a remote machine.

A real local daemon whose model (a fake OpenAI endpoint) answers its
task with one ``run_agent`` call naming the machine, a real remote
daemon (:mod:`kiss.tests.remote_daemon`) registered as ``box`` on the
same fake model, and a client on the local connection:

* the sub-task runs on the remote daemon (its history has the row, the
  local history does not) and its result comes back to the calling
  task with ``machine=box`` on the ``ran:`` line;
* the local surfaces see it as a nested sub-agent of the caller: the
  relayed ``new_tab`` names the caller's tab, a ``resumeSession`` of the
  sub-task is answered with its transcript, ``subagentDone`` ends its
  tab, no ``api-…`` tab is published in the local registry, and the
  dispatcher's tab is unbound once the call returns;
* two sub-agents sent to the machine at once each keep their own tab;
* a command runs as the machine's own copy (``seaCommand``), and one
  the machine lacks fails the sub-task with a clear message;
* this machine's own name or address (``localhost``, its IP) runs the
  agent here, an ordinary call;
* an unregistered machine is refused before anything runs.

The dispatcher's own choices (a machine named by its host/IP, no SEA
for the default agent, a command by name, the ``work_dir`` option as
a path on the machine, no chat or container inheritance) are checked
on the planned command without a daemon.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import ipaddress
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase
from urllib.parse import urlsplit

import pytest

from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar.local_endpoint import LOCAL_ENDPOINT_ENV
from kiss.core import user_config as vc
from kiss.core.config import kiss_home
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import find_free_port
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.parallel_agent_harness import restore_env
from kiss.tests.server.pause import Pause
from kiss.tests.server.remote_tabs_probe import machine_of

CHILD_SUMMARY = "<p>Hello from the box sub-agent</p>"
PARENT_SUMMARY = "<p>The box answered</p>"
CHILD_TASK = "Say hi from box"


def _finish(summary: str, pause: float = 0.0) -> dict[str, Any]:
    """A scripted answer: ``finish(summary)`` after *pause* seconds."""
    return {"pause": pause, "calls": [
        ("finish", {"success": True, "summary_in_html": summary}),
    ]}


def _call(name: str, **arguments: Any) -> dict[str, Any]:
    """A scripted answer: one ``name(**arguments)`` tool call."""
    return {"pause": 0.0, "calls": [(name, arguments)]}


_run_agent = functools.partial(_call, "run_agent")
"""A scripted answer: one ``run_agent(**arguments)`` call."""


def _default_script(machine: str) -> list[dict[str, Any]]:
    """The one round trip: delegate, the child finishes, the caller finishes."""
    return [
        _run_agent(task=CHILD_TASK, machine=machine),
        _finish(CHILD_SUMMARY, pause=2.0),  # the sub-agent: a viewer can attach meanwhile
        _finish(PARENT_SUMMARY),
    ]


class _DelegatingModel(BaseHTTPRequestHandler):
    """An OpenAI-compatible endpoint answering from a script, one entry per call.

    Both daemons share it, so the script interleaves the local task's
    answers and its remote sub-agents' (a sub-agent's call comes while
    its caller waits).  An ``agent_job`` call is completed with the job
    id of the last ``run_agent`` notice the model was shown.  The tool
    results the model was given are kept, so a test can read what the
    calling model saw, and so is every request body (``requests``: its
    messages and the tools offered).  The counter is per test.
    """

    script: list[dict[str, Any]] = []
    calls = 0
    tool_results: list[str] = []
    requests: list[dict[str, Any]] = []
    # Clear while a test's late surface attaches: an answer that pauses for a
    # viewer then waits for that viewer, however slow the daemon under test is.
    attached = threading.Event()
    attached.set()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)))
        _DelegatingModel.calls += 1
        _DelegatingModel.requests.append(body)
        for message in body.get("messages", []):
            if message.get("role") == "tool":
                _DelegatingModel.tool_results.append(str(message.get("content", "")))
        script = _DelegatingModel.script
        answer = script[min(_DelegatingModel.calls, len(script)) - 1]
        time.sleep(answer["pause"])
        if answer["pause"]:
            _DelegatingModel.attached.wait(60)
        tool_calls = []
        for index, (name, arguments) in enumerate(answer["calls"]):
            if name == "agent_job":
                jobs = re.findall(r"agent-[0-9a-f]{8}", " ".join(_DelegatingModel.tool_results))
                arguments = {**arguments, "job_id": jobs[-1] if jobs else ""}
            tool_calls.append({
                "index": index, "id": f"call-{_DelegatingModel.calls}-{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            })
        base = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "gpt-4o-mini"}
        chunks = [
            {**base, "choices": [{
                "index": 0, "delta": {"role": "assistant", "tool_calls": tool_calls},
                "finish_reason": None,
            }]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            {**base, "choices": [], "usage": {
                "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
            }},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def _restore_config(saved: str | None) -> None:
    """Put the user config.json back as it was before the test (or remove it)."""
    if saved is None:
        vc._config_path().unlink(missing_ok=True)
    else:
        vc._config_path().write_text(saved)


def _entry(name: str, url: str = "", ssh: str = "") -> mach.Machine:
    """The registry entry of a machine *name* that was added: it holds a key (no daemon's)."""
    key = machine_channel.encoded(f"the key of {name}".encode())
    return mach.Machine(name=name, url=url, ssh=ssh, key=key)


def _machine_state() -> tuple[list[mach.Machine], dict[str, tuple[str, str]], str | None]:
    """The registry, the host names learnt of its machines and the text of their file."""
    hosts_file = kiss_home() / mach.HOSTS_FILE
    return (
        mach.load_machines(), dict(mach._hosts),
        hosts_file.read_text() if hosts_file.exists() else None,
    )


def _restore_machine_state(
    registry: list[mach.Machine], hosts: dict[str, tuple[str, str]], hosts_text: str | None,
) -> None:
    """Put back what :func:`_machine_state` returned."""
    mach.save_machines(registry)
    mach._hosts.clear()
    mach._hosts.update(hosts)
    hosts_file = kiss_home() / mach.HOSTS_FILE
    if hosts_text is None:
        hosts_file.unlink(missing_ok=True)
    else:
        hosts_file.write_text(hosts_text)


def _remote_rows(home: Path) -> list[tuple[str, str]]:
    """The ``(task, parent_task_id)`` rows of the remote daemon's history."""
    with closing(sqlite3.connect(home / "history.db")) as db:
        return [
            (str(task), str(parent or ""))
            for task, parent in db.execute("SELECT task, parent_task_id FROM task_history")
        ]


def _remote_results(home: Path, task_id: str) -> list[dict[str, Any]]:
    """The ``result`` events in the transcript the remote daemon's history keeps of *task_id*."""
    with closing(sqlite3.connect(home / "history.db")) as db:
        events = [
            json.loads(event)
            for (event,) in db.execute(
                "SELECT event_json FROM events WHERE task_id = ? ORDER BY seq", (task_id,),
            )
        ]
    return [event for event in events if event.get("type") == "result"]


def _moves_a_dispatch_record(frame_locals: dict[str, Any]) -> bool:
    """Match the move of the records of one dispatch, not that of all a renamed machine has."""
    return frame_locals.get("task_ids") is not None


def _sent_to_the_box(frame_locals: dict[str, Any]) -> bool:
    """Match the send of a run to the machine ``box``."""
    return bool(frame_locals.get("machine") == "box")


class TwoDaemonsCase(IsolatedAsyncioTestCase):
    """One local daemon and one remote daemon (``box``), both on the fake model.

    The set-up of :class:`TestRunAgentOnMachine`, shared with the tests
    of SEAs that send sub-tasks to a machine (``/sync``).
    """

    async def asyncSetUp(self) -> None:
        # The real path: the daemon canonicalises the work dir, and on
        # macOS mkdtemp's /var/... is a symlink to /private/var/...
        self.tmpdir = os.path.realpath(tempfile.mkdtemp())
        # Cleanups, not asyncTearDown, stop what the set-up starts and put
        # back the machines, the config and the endpoint variable, each
        # registered as its resource starts: unittest skips the tear-down
        # when the set-up fails, and the model server such a set-up left
        # serving kept pytest from exiting.  The test starts from no
        # machine and no host name learnt.
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(_restore_machine_state, *_machine_state())
        _restore_machine_state([], {}, None)
        _DelegatingModel.script = _default_script("box")
        _DelegatingModel.calls = 0
        _DelegatingModel.tool_results = []
        _DelegatingModel.requests = []
        self.model_port = find_free_port()
        self.model_server = HTTPServer(("127.0.0.1", self.model_port), _DelegatingModel)
        self.addCleanup(self.model_server.server_close)
        threading.Thread(target=self.model_server.serve_forever, daemon=True).start()
        self.addCleanup(self.model_server.shutdown)
        endpoint = f"http://127.0.0.1:{self.model_port}/v1"
        self.model = "gpt-4o-mini"
        config = {"custom_endpoint": endpoint, "custom_api_key": "k", "max_budget": 100}
        self.addCleanup(
            _restore_config,
            vc._config_path().read_text() if vc._config_path().exists() else None,
        )
        vc.save_config(config)
        self.remote = await asyncio.to_thread(
            start_remote_daemon, Path(self.tmpdir) / "remote-home", password="pw-remote",
            config=config,
        )
        self.addCleanup(self.remote.stop)
        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        # The dispatcher inside the daemon reaches the daemon through its
        # endpoint file (``$KISS_SORCAR_LOCAL``), as a run_agent call does.
        endpoint_file = Path(self.tmpdir) / "sorcar-local.json"
        self.addCleanup(restore_env, LOCAL_ENDPOINT_ENV, os.environ.get(LOCAL_ENDPOINT_ENV))
        os.environ[LOCAL_ENDPOINT_ENV] = str(endpoint_file)
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=find_free_port(), certfile=str(certfile),
            keyfile=str(keyfile), url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=endpoint_file,
        )
        # Registered before the start: one that fails part-way is stopped too.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)
        await self._send({
            "type": "machineAction", "action": "add", "name": "box",
            "address": self.remote.url, "machinePassword": "pw-remote",
        })
        # The add's own answer, not the push of the registry watch (the same
        # type with no action), which on a loaded machine comes first.
        added = await self._next()
        while added.get("type") != "machines" or added.get("action") != "add":
            added = await self._next()
        self.assertEqual(added["error"], "")

    async def _send(self, cmd: dict[str, Any]) -> None:
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()

    async def _next(self, timeout: float = 90.0) -> dict[str, Any]:
        line = await asyncio.wait_for(self.reader.readline(), timeout=timeout)
        assert line, "local connection closed"
        msg: dict[str, Any] = json.loads(line.decode("utf-8"))
        return msg

    async def _ask(self, cmd: dict[str, Any], reply_type: str) -> dict[str, Any]:
        """Send *cmd* and return the first *reply_type* message."""
        await self._send(cmd)
        for _ in range(300):
            msg = await self._next()
            if msg.get("type") == reply_type:
                return msg
        raise AssertionError(f"no {reply_type} reply")

    async def _titles(self, machine: str) -> list[str]:
        """The chat titles of *machine*'s history page."""
        reply = await self._ask({"type": "getHistory", "machine": machine}, "history")
        return [str(s["title"]) for s in reply["sessions"]]

    async def _delegate(
        self, tab: str, late: bool = False, prompt: str = "Delegate to box", work_dir: str = "",
    ) -> tuple[list[dict[str, Any]], str]:
        """Run *prompt* on *tab* in *work_dir*; answer the relayed ``new_tab`` as a chat page does.

        With *late*, a surface connects while the sub-agent runs and
        what it was told is kept in ``self.late`` (see :meth:`_late_surface`).

        Returns the frames seen until the tab went idle and the
        sub-agent tab id this client opened ("" when no ``new_tab`` came).
        """
        if late:  # the sub-agent's answer waits for the late surface
            _DelegatingModel.attached.clear()
            self.addCleanup(_DelegatingModel.attached.set)
        await self._send({
            "type": "submit", "prompt": prompt, "tabId": tab,
            "model": self.model, "workDir": work_dir or self.tmpdir,
        })
        seen: list[dict[str, Any]] = []
        child = ""
        for _ in range(2000):
            msg = await self._next()
            seen.append(msg)
            if msg.get("type") == "new_tab" and not child:
                self.assertEqual(msg["parent_tab_id"], tab)
                child = f"{tab}__sub_{msg['task_id']}"
                await self._send({
                    "type": "resumeSession", "taskId": msg["task_id"], "tabId": child,
                })
                if late:
                    self.late = await self._late_surface(tab, msg["task_id"])
                    _DelegatingModel.attached.set()
            if msg.get("type") == "status" and msg.get("tabId") == tab and not msg["running"]:
                return seen, child
        raise AssertionError("the calling task never went idle")

    async def _until_ended(self, seen: list[dict[str, Any]], child: str) -> None:
        """Read on, into *seen*, until the sub-agent tab *child* is told its end (``subagentDone``).

        The box tells that end after the status that ends the run,
        which is what ``run_agent`` waits for, so the caller may be
        idle before it comes: the frames read until then held no end in
        a run of the whole suite (run 2026-11-22, the box short of a
        core).  The stream relays the box's end, or, retired before it
        came, ends the tab itself.
        """
        deadline = time.monotonic() + 60
        while ("subagentDone", child) not in [(m["type"], m.get("tab_id")) for m in seen]:
            try:
                seen.append(await self._next(timeout=deadline - time.monotonic()))
            except TimeoutError:
                self.fail(f"the sub-agent tab {child} was never told its end")

    async def _late_surface(self, tab: str, task_id: str) -> dict[str, dict[str, Any]]:
        """Connect a surface, send ``ready``, open the running sub-agent's tab as it would.

        Returns the ``new_tab`` it was told (the sub-agent spawned under
        *tab*) and the ``task_events`` its ``resumeSession`` got, by key.
        """
        reader, writer = await open_local_connection(self.server)
        child = f"{tab}__late_{task_id}"
        try:
            writer.write(json.dumps({"type": "ready", "restoredTabs": []}).encode() + b"\n")
            await writer.drain()
            seen: dict[str, dict[str, Any]] = {}
            for _ in range(400):
                line = await asyncio.wait_for(reader.readline(), timeout=90.0)
                msg = json.loads(line.decode("utf-8"))
                kind = str(msg.get("type"))
                if kind == "new_tab" and msg.get("parent_tab_id") == tab and "new_tab" not in seen:
                    seen["new_tab"] = msg
                    writer.write(json.dumps({
                        "type": "resumeSession", "taskId": msg["task_id"], "tabId": child,
                    }).encode() + b"\n")
                    await writer.drain()
                elif kind == "task_events" and msg.get("tabId") == child:
                    seen["task_events"] = msg
                    return seen
            raise AssertionError(f"incomplete late replay: {sorted(seen)}")
        finally:
            writer.close()


class TestRunAgentOnMachine(TwoDaemonsCase):
    """``run_agent(machine="box")`` from a task of the local daemon."""

    async def test_the_sub_agent_runs_on_the_machine_as_a_nested_tab(self) -> None:
        tab = "tab-caller"
        seen, child = await self._delegate(tab, late=True)
        types = [(m["type"], m.get("tabId") or m.get("tab_id")) for m in seen]
        self.assertTrue(
            child,
            f"no new_tab relayed; the model saw {_DelegatingModel.tool_results}; frames {types}",
        )
        result = next(m for m in seen if m["type"] == "result" and m.get("tabId") == tab)
        self.assertIn(PARENT_SUMMARY, json.dumps(result))
        # The calling model got the sub-agent's result, marked as the box's.
        tool_result = next(
            (t for t in _DelegatingModel.tool_results if CHILD_SUMMARY in t), "",
        )
        self.assertTrue(tool_result, f"no run_agent result among {_DelegatingModel.tool_results}")
        self.assertIn("machine=box", tool_result)
        self.assertIn("success: true", tool_result)
        # Every surface shows the sub-agent as a nested tab of the caller:
        # its transcript replays into the tab opened on new_tab, and its
        # end reaches that tab.
        transcript = next(
            m for m in seen if m["type"] == "task_events" and m.get("tabId") == child
        )
        self.assertEqual(transcript["task"], CHILD_TASK)
        settings = next(e for e in transcript["events"] if e["type"] == "task_settings")
        self.assertTrue(settings["settings"]["is_subagent"])
        self.assertNotEqual(settings["settings"]["work_dir"], self.tmpdir,
                            "the remote's own folder, not the caller's")
        # The caller's model and budget share crossed over; its chat and
        # container, which name nothing on the box, did not.
        self.assertIn("model", settings["settings"]["inherited"])
        self.assertIn("max_budget", settings["settings"]["inherited"])
        self.assertNotIn("chat_id", settings["settings"]["inherited"])
        self.assertNotIn("docker_image", settings["settings"]["inherited"])
        caller = next(
            m for m in seen if m["type"] == "task_settings" and m.get("tabId") == tab
        )
        self.assertNotEqual(settings["settings"]["chat_id"], caller["settings"]["chat_id"])
        self.assertEqual(settings["settings"]["parent_task_id"], caller["settings"]["task_id"])
        # The replay shows the transcript so far; the rest streams live
        # into the same tab, its result included.
        child_frames = [m for m in seen if m.get("tabId") == child]
        self.assertIn(CHILD_SUMMARY, json.dumps(child_frames))
        await self._until_ended(seen, child)
        # A surface that connected while the sub-agent ran was told of it
        # too (the same new_tab), and got its transcript on its own tab.
        self.assertEqual(self.late["new_tab"]["task_id"], settings["settings"]["task_id"])
        self.assertEqual(self.late["task_events"]["task"], CHILD_TASK)
        self.assertEqual(
            [m["tabId"] for m in seen if m["type"] == "task_events"], [child],
            "the late surface's replay went to it alone",
        )
        # No top-level tab for the sub-agent anywhere: not in the local
        # registry, not in the remote's.
        tabs = await self._ask({"type": "ready", "tabId": tab}, "tabs_state")
        self.assertEqual([t["tabId"] for t in tabs["tabs"]], [tab])
        box = next(m for m in mach.load_machines() if m.name == "box")
        # A minute to answer, not a request's usual 8 s: a daemon's first
        # ``ready`` loads the model backends and every SEA script before it
        # sends ``tabs_state`` (10.3 s measured on a busy machine).
        remote_tabs = await asyncio.to_thread(
            mach.link_for(box).request, {"type": "ready"}, "tabs_state", 60,
        )
        self.assertEqual(remote_tabs["tabs"], [])
        # The task is the remote daemon's: its history has the row (nested
        # under the local caller's task id), ours has only the caller.
        local_titles = await self._titles(mach.LOCAL_MACHINE)
        self.assertIn("Delegate to box", local_titles)
        self.assertNotIn(CHILD_TASK, local_titles)
        self.assertEqual(
            _remote_rows(self.remote.home), [(CHILD_TASK, caller["settings"]["task_id"])],
        )
        # The dispatcher's tab was unbound when the call returned.
        remote = self.server._server_api.remote_tabs
        for _ in range(40):
            if not remote._tabs:
                break
            await asyncio.sleep(0.25)
        self.assertEqual(remote._tabs, {})

    async def test_late_spend_on_the_machine_reaches_the_caller_on_the_next_refresh(self) -> None:
        """The fold is recorded; spend the box adds to the row later is charged once.

        Audit 2026-11-03 A3-1/A3-2.  The late charge runs the box's own
        ``_add_late_task_usage`` on its database, as an ``/ask`` answer
        finishing after the sub-agent does: its walk stops at the
        caller, which has no row there.
        """
        tab = "tab-late-spend"
        seen, _child = await self._delegate(tab)
        await self._late_spend_reaches_the_caller(seen, tab, "box")

    async def test_a_machine_renamed_while_its_sub_agent_runs_is_asked_its_late_spend(self) -> None:
        """The fold is recorded under the name the machine has once the sub-agent returns.

        The dispatch kept the name it was sent with.  Renamed while the
        sub-agent ran, the machine was followed (the records under its
        old name moved to the new one) before this record existed: it
        was filed under a name that is no machine's, and the spend the
        box added to the row later was never asked of it.
        """
        await self._renamed_around_the_return("tab-renamed-mid-run", ["box", "lab"])

    async def test_a_machine_renamed_again_as_its_record_is_moved_is_asked_its_late_spend(
        self,
    ) -> None:
        """The record follows a rename that lands between the name read and the record's move.

        The name was read once.  Renamed again before the record was
        moved to the name read, the machine was followed while the
        record was under its first name still, and the record ended
        under the second, which is no machine's.
        """
        await self._renamed_around_the_return("tab-renamed-twice", ["box", "lab", "desk"])

    async def test_a_name_given_to_another_machine_since_it_was_read_runs_no_sub_agent(
        self,
    ) -> None:
        """A sub-agent is not run on a machine that got the name after the dispatch read it.

        The bind looked the name up again: with the machine renamed and
        its name given to another in between, the sub-agent ran on that
        one, and its record then followed the first machine's rename.
        """
        from kiss.agents.sorcar import daemon_client
        from kiss.agents.sorcar import persistence as th

        self.addCleanup(_restore_machine_state, *_machine_state())
        count = "SELECT COUNT(*) FROM remote_subtasks"
        before = th._get_db().execute(count).fetchone()[0]
        tab = "tab-name-reused"
        with Pause(daemon_client.run.__code__, _sent_to_the_box) as sending:
            await self._send({
                "type": "submit", "prompt": "Delegate to box", "tabId": tab,
                "model": self.model, "workDir": self.tmpdir,
            })
            self.assertTrue(await asyncio.to_thread(sending.paused.wait, 60))
            box = next(m for m in mach.load_machines() if m.name == "box")
            mach.save_machines([
                mach.Machine(name="lab", url=box.url, ssh=box.ssh, key=box.key),
                mach.Machine(name="box", url=box.url, ssh=box.ssh, key=_entry("spare").key),
            ])
            sending.release()
            seen: list[dict[str, Any]] = []
            for _ in range(2000):
                seen.append(await self._next())
                msg = seen[-1]
                if msg.get("type") == "status" and msg.get("tabId") == tab and not msg["running"]:
                    break
            else:
                self.fail("the calling task never went idle")
        self.assertIn("box names another machine than when the task was sent", str(seen))
        self.assertEqual(th._get_db().execute(count).fetchone()[0], before)

    async def _renamed_around_the_return(self, tab: str, names: list[str]) -> None:
        """Rename the box along *names* around the return of the sub-agent the task of *tab* runs.

        Once while the sub-agent runs, and once more, when *names* has
        a third, while the dispatch is held where it moves its record
        to the second.  The record and the late spend are then checked
        under the last.
        """
        from kiss.agents.sorcar import persistence as th

        _DelegatingModel.attached.clear()  # the sub-agent's answer waits for the rename
        self.addCleanup(_DelegatingModel.attached.set)
        seen: list[dict[str, Any]] = []
        renames = [
            {"type": "machineAction", "action": "rename", "name": name, "newName": new_name}
            for name, new_name in zip(names, names[1:])
        ]
        with Pause(th._file_remote_subtasks.__code__, _moves_a_dispatch_record) as move:
            await self._send({
                "type": "submit", "prompt": "Delegate to box", "tabId": tab,
                "model": self.model, "workDir": self.tmpdir,
            })
            sent = 0  # the renames asked for: the answer to the last names names[sent - 1]
            for _ in range(2000):
                msg = await self._next()
                kind = msg.get("type")
                if kind == "new_tab" and not sent:
                    # The sub-agent runs on the box by now.
                    await self._send(renames[0])
                    sent = 1
                elif (
                    kind == "machines" and msg.get("action")
                    and sent and msg.get("name") == names[sent - 1]
                ):
                    self.assertEqual(msg["error"], "")
                    _DelegatingModel.attached.set()
                    if sent < len(renames):
                        self.assertTrue(await asyncio.to_thread(move.paused.wait, 60))
                        await self._send(renames[sent])
                        sent += 1
                    else:
                        move.release()
                seen.append(msg)
                if kind == "status" and msg.get("tabId") == tab and not msg["running"]:
                    break
            else:
                self.fail("the calling task never went idle")
        await self._late_spend_reaches_the_caller(seen, tab, names[-1])

    async def _late_spend_reaches_the_caller(
        self, seen: list[dict[str, Any]], tab: str, machine: str,
    ) -> None:
        """Check the record of the sub-agent the task of *tab* ran, then its late spend.

        *seen* holds the frames of the run; *machine* is the name the
        registry has for the box by now, which the record is filed
        under and the late spend is asked of.
        """
        from kiss.agents.sorcar import persistence as th
        from kiss.server import task_update

        caller = next(
            m for m in seen if m["type"] == "task_settings" and m.get("tabId") == tab
        )
        parent_id = caller["settings"]["task_id"]
        with closing(sqlite3.connect(self.remote.home / "history.db")) as db:
            child_id, child_cost = db.execute("SELECT id, cost FROM task_history").fetchone()

        def parent_row() -> tuple[float, int]:
            row = th._get_db().execute(
                "SELECT cost, end_ts FROM task_history WHERE id = ?", (parent_id,),
            ).fetchone()
            return float(row[0]), int(row[1] or 0)

        for _ in range(80):
            if parent_row()[1]:
                break
            await asyncio.sleep(0.25)
        folded = parent_row()[0]
        self.assertGreater(child_cost, 0)
        self.assertGreaterEqual(folded, child_cost)
        record = th._get_db().execute(
            "SELECT task_id, machine, model, cost FROM remote_subtasks WHERE parent_task_id = ?",
            (parent_id,),
        ).fetchone()
        self.assertEqual(tuple(record), (child_id, machine, self.model, pytest.approx(child_cost)))
        env = dict(os.environ, KISS_HOME=str(self.remote.home))
        env["PYTHONPATH"] = os.pathsep.join(
            os.path.abspath(p) for p in env.get("PYTHONPATH", "").split(os.pathsep) if p
        )
        await asyncio.to_thread(subprocess.run, [
            sys.executable, "-c",
            "import sys; from kiss.agents.sorcar.persistence import _add_late_task_usage; "
            "assert _add_late_task_usage(sys.argv[1], 25, 0.25, 1)[1] == ''",
            child_id,
        ], env=env, check=True)

        async def refresh() -> None:
            await self._ask({"type": "getHistory"}, "history")
            for _ in range(80):
                if not task_update._remote_sync_lock.locked():
                    return
                await asyncio.sleep(0.25)

        await refresh()
        self.assertAlmostEqual(parent_row()[0], folded + 0.25, places=9)
        await refresh()  # the same totals again: nothing more
        self.assertAlmostEqual(parent_row()[0], folded + 0.25, places=9)

    async def test_a_top_level_api_run_on_a_machine_is_a_published_tab(self) -> None:
        """``daemon_client.run(machine=...)`` from outside a task: a top-level remote tab."""
        from kiss.agents.sorcar import daemon_client

        _DelegatingModel.script = [_finish(CHILD_SUMMARY, pause=2.0)]
        endpoint_file = Path(self.tmpdir) / "sorcar-local.json"
        running = asyncio.get_running_loop().run_in_executor(
            None, functools.partial(
                daemon_client.run, "Top-level on box", machine="box", model=self.model,
                endpoint_file=endpoint_file,
            ),
        )
        # While it runs, every surface shows the dispatcher's tab, bound
        # to the box (the registry entry a local run publishes).
        api_tab = ""
        registry = self.server._agent_server.tab_registry
        for _ in range(100):
            api_tab = next(
                (t["tabId"] for t in registry.snapshot() if t["tabId"].startswith("api-")), "",
            )
            if api_tab:
                break
            await asyncio.sleep(0.1)
        self.assertTrue(api_tab, "the run's tab was published")
        self.assertEqual(machine_of(self.server._server_api.remote_tabs, api_tab), "box")
        result = await running
        self.assertTrue(result.success)
        self.assertIn(CHILD_SUMMARY, result.text)
        self.assertEqual(_remote_rows(self.remote.home), [("Top-level on box", "")])
        # The call's closeTab took the tab out of the registry and unbound it.
        published = [api_tab]
        for _ in range(100):
            published = [t["tabId"] for t in registry.snapshot()]
            if api_tab not in published:
                break
            await asyncio.sleep(0.1)
        self.assertNotIn(api_tab, published)
        self.assertEqual(machine_of(self.server._server_api.remote_tabs, api_tab), "")

    async def test_a_top_level_api_run_on_a_machine_survives_a_dropped_connection(self) -> None:
        """The caller's connection to this daemon drops mid-run: its reconnect gets the run back.

        The reconnect resumes the run's tab under a replay id of its own
        and waits for the transcript and the ``replayDone`` that carry
        it, as it does for a run of this daemon.
        """
        from kiss.agents.sorcar import daemon_client, local_endpoint
        from kiss.tests.agents.sorcar.test_daemon_client_reconnect_2026_10_31 import _TcpRelay

        _DelegatingModel.script = [_finish(CHILD_SUMMARY, pause=5.0)]
        endpoint = local_endpoint.read_endpoint(Path(self.tmpdir) / "sorcar-local.json")
        assert endpoint is not None
        port = urlsplit(endpoint.url).port
        assert port is not None
        relay = _TcpRelay(port)
        self.addCleanup(relay.close)
        relay_file = Path(self.tmpdir) / "relay-endpoint.json"
        local_endpoint.write_endpoint(relay_file, dataclasses.replace(
            endpoint, url=endpoint.url.replace(f":{port}", f":{relay.port}"),
        ))
        running = asyncio.get_running_loop().run_in_executor(
            None, functools.partial(
                daemon_client.run, "Top-level on box", machine="box", model=self.model,
                endpoint_file=relay_file, reconnect_seconds=15.0,
            ),
        )
        # The machine's task is in its model call, so the caller has the
        # run's first frames (its chat among them) when the link drops.
        for _ in range(300):
            if _DelegatingModel.calls:
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(1.0)
        relay.cut()
        result = await running
        self.assertTrue(result.success)
        self.assertIn(CHILD_SUMMARY, result.text)
        self.assertEqual(relay.accepted, 2)

    async def test_two_sub_agents_on_the_machine_keep_their_own_tabs(self) -> None:
        """Siblings on one machine: each stream relays its own run's new_tab, not the other's."""
        _DelegatingModel.script = [
            {"pause": 0.0, "calls": [
                ("run_agent", {"task": "First on box", "machine": "box", "wait": "false"}),
                ("run_agent", {"task": "Second on box", "machine": "box"}),
            ]},
            _finish("<p>first done</p>", pause=1.0),
            _finish("<p>second done</p>", pause=3.0),
            {"pause": 0.0, "calls": [("agent_job", {"action": "wait"})]},
            _finish(PARENT_SUMMARY),
        ]
        tab = "tab-two"
        await self._send({
            "type": "submit", "prompt": "Delegate twice", "tabId": tab,
            "model": self.model, "workDir": self.tmpdir,
        })
        seen: list[dict[str, Any]] = []
        children: dict[str, str] = {}  # task id -> the tab this client opened
        for _ in range(4000):
            msg = await self._next()
            seen.append(msg)
            if msg.get("type") == "new_tab" and msg["task_id"] not in children:
                self.assertEqual(msg["parent_tab_id"], tab)
                child = f"{tab}__sub_{msg['task_id']}"
                children[msg["task_id"]] = child
                await self._send({
                    "type": "resumeSession", "taskId": msg["task_id"], "tabId": child,
                })
            if msg.get("type") == "status" and msg.get("tabId") == tab and not msg["running"]:
                break
        self.assertEqual(len(children), 2, f"two new_tabs expected, got {children}")
        # Each child's transcript, result and end reached its own tab: the
        # second's stream outlived the first's retirement.
        for task_id, child in children.items():
            frames = [m for m in seen if m.get("tabId") == child]
            replay = next(m for m in frames if m["type"] == "task_events")
            self.assertEqual(replay["taskId"] if "taskId" in replay else task_id, task_id)
            text = json.dumps(frames)
            self.assertTrue(
                "<p>first done</p>" in text or "<p>second done</p>" in text,
                f"no result on {child}: {[m['type'] for m in frames]}",
            )
            await self._until_ended(seen, child)
        results = [t for t in _DelegatingModel.tool_results if "machine=box" in t]
        self.assertTrue(any("first done" in t for t in results), results)
        self.assertTrue(any("second done" in t for t in results), results)
        self.assertEqual(
            sorted(t for t, _ in _remote_rows(self.remote.home)), ["First on box", "Second on box"],
        )

    async def test_a_command_runs_as_the_machines_copy(self) -> None:
        """``agent="sh"``: the remote resolves the command itself (``seaCommand``)."""
        _DelegatingModel.script = [
            _run_agent(task="echo hi", agent="sh", machine="box"),
            _finish(CHILD_SUMMARY, pause=1.0),
            _finish(PARENT_SUMMARY),
        ]
        tab = "tab-sh"
        seen, child = await self._delegate(tab)
        self.assertTrue(child, f"no new_tab; the model saw {_DelegatingModel.tool_results}")
        transcript = next(
            m for m in seen if m["type"] == "task_events" and m.get("tabId") == child
        )
        settings = next(e for e in transcript["events"] if e["type"] == "task_settings")
        self.assertEqual(settings["settings"]["sea"], "sh", settings["settings"])
        self.assertEqual(settings["settings"]["tool_profile"], "bash")
        tool_result = next((t for t in _DelegatingModel.tool_results if "machine=box" in t), "")
        self.assertIn("ran: sh ", tool_result)

    async def test_a_command_the_machine_lacks_is_refused(self) -> None:
        """A SEAS.md folder of this home only: the remote has no such command."""
        from kiss.agents.sorcar.sea_commands import refresh_registry, seas_md_path

        folder = Path(self.tmpdir) / "seas" / "onlyhere"
        folder.mkdir(parents=True)
        (folder / "onlyhere_sea.py").write_text(
            "from kiss.agents.sorcar.sea_commands import BaseSea\n"
            "class OnlyHere(BaseSea):\n"
            "    def description(self):\n        return 'Only registered here.'\n"
        )
        seas_md = seas_md_path()
        saved = seas_md.read_text() if seas_md.exists() else None
        seas_md.write_text(f"{folder.parent}\n")
        refresh_registry()
        try:
            _DelegatingModel.script = [
                _run_agent(task="do it", agent="onlyhere", machine="box"),
                _finish(PARENT_SUMMARY),
            ]
            seen, child = await self._delegate("tab-onlyhere")
            self.assertEqual(child, "", "nothing ran on the box")
            tool_result = next(
                (t for t in _DelegatingModel.tool_results if "onlyhere" in t), "",
            )
            # The remote's refusal is the child's failed result (YAML-quoted).
            self.assertIn("success: false", tool_result)
            self.assertIn("''onlyhere'' is not a registered command on this", tool_result)
            self.assertEqual(_remote_rows(self.remote.home), [])
        finally:
            if saved is None:
                seas_md.unlink(missing_ok=True)
            else:
                seas_md.write_text(saved)
            refresh_registry()

    async def test_a_sub_agent_that_fails_before_its_first_step_reports_why(self) -> None:
        """A work dir the box cannot create: the caller sees the reason, not "Task failed".

        What ``/sync`` hit when it forced a Mac's ``/Users/...`` path on
        a Linux box: ``SorcarAgent.run``'s catch-all answered ``success:
        False / summary: Task failed with error: ...`` without printing
        a ``result`` event, and the sub-task's text relayed to the caller
        was empty.  Here the path sits under a plain file, which no
        machine can create a directory beneath.
        """
        blocker = Path(self.tmpdir) / "not-a-dir"
        blocker.write_text("")
        impossible = json.dumps({"work_dir": str(blocker / "work")})
        _DelegatingModel.script = [
            _run_agent(task=CHILD_TASK, machine="box", options=impossible),
            _finish(PARENT_SUMMARY),
        ]
        tab = "tab-impossible"
        seen, child = await self._delegate(tab)
        tool_result = next(
            (t for t in _DelegatingModel.tool_results if "machine=box" in t), "",
        )
        self.assertTrue(tool_result, f"no run_agent result among {_DelegatingModel.tool_results}")
        self.assertIn("success: false", tool_result)
        # An HTML summary, as every sub-agent result is.
        self.assertIn("<p>Task failed with error:", tool_result)
        self.assertIn("not-a-dir", tool_result)
        # The failure is the sub-task's terminal result event too, once,
        # in the transcript the box keeps of it: stored before the box
        # announced the end that ``run_agent`` waited for.  It is not
        # read off the sub-agent's tab, which shows it only when its
        # ``resumeSession`` reaches the box before the run ends,
        # milliseconds after the ``new_tab``; a later one is told the
        # end alone.
        self.assertTrue(child, f"no new_tab; the model saw {_DelegatingModel.tool_results}")
        kept = _remote_results(self.remote.home, child.removeprefix(f"{tab}__sub_"))
        self.assertEqual(len(kept), 1, kept)
        self.assertFalse(kept[0].get("success", True))
        # In ``summary``, which a surface renders as HTML: as ``text``
        # alone its tags would be shown escaped.
        self.assertIn("<p>Task failed with error:", str(kept[0].get("summary")))
        # The tab shows that result or none, never two, and its end
        # either way.  Rendered as a surface does: a replay replaces
        # the transcript, a live event appends to it.
        await self._until_ended(seen, child)
        transcript: list[dict[str, Any]] = []
        for m in seen:
            if m.get("tabId") != child:
                continue
            if m["type"] == "task_events":
                transcript = list(m.get("events", []))
            elif m["type"] == "result":
                transcript.append(m)
        shown = [ev.get("summary") for ev in transcript if ev.get("type") == "result"]
        self.assertIn(shown, ([], [kept[0]["summary"]]))

    async def test_a_sub_agent_that_finishes_unsuccessfully_reports_once(self) -> None:
        """``finish(success=False)`` prints its own result: the daemon adds none.

        The guard that broadcasts a result for a run that failed before
        its first step must look at the finished task's own recording
        (not the worker thread's binding, restored by then), else an
        ordinary failed finish would be shown twice.
        """
        _DelegatingModel.script = [
            _run_agent(task=CHILD_TASK, machine="box"),
            {"pause": 1.0, "calls": [
                ("finish", {"success": False, "summary_in_html": "<p>Could not say hi</p>"}),
            ]},
            _finish(PARENT_SUMMARY),
        ]
        tab = "tab-unsuccessful"
        seen, child = await self._delegate(tab)
        self.assertTrue(child, f"no new_tab; the model saw {_DelegatingModel.tool_results}")
        tool_result = next(
            (t for t in _DelegatingModel.tool_results if "machine=box" in t), "",
        )
        self.assertIn("success: false", tool_result)
        self.assertIn("Could not say hi", tool_result)
        child_results = [
            m for m in seen if m["type"] == "result" and m.get("tabId") == child
        ]
        self.assertEqual(len(child_results), 1, child_results)
        self.assertIn("Could not say hi", json.dumps(child_results[0]))
        parent_results = [m for m in seen if m["type"] == "result" and m.get("tabId") == tab]
        self.assertEqual(len(parent_results), 1, parent_results)

    async def test_this_machines_own_name_runs_the_agent_here(self) -> None:
        """``machine="localhost"`` or this host's IP is an ordinary local call.

        The box of these tests listens on the loopback address, so its
        IP names this machine too: a sub-agent sent there runs here.
        """
        for here, tab in (("localhost", "tab-here"), ("127.0.0.1", "tab-here-ip")):
            _DelegatingModel.script = _default_script(here)
            _DelegatingModel.calls = 0
            _DelegatingModel.tool_results = []
            # A local call falls under the same-family rule: the task asks
            # for the sub-agent (fanout_guard.same_model_conflict).
            seen, child = await self._delegate(
                tab, prompt="Delegate to a sub-agent on this machine",
            )
            self.assertTrue(child, "the local sub-agent's new_tab was broadcast")
            tool_result = next(
                (t for t in _DelegatingModel.tool_results if CHILD_SUMMARY in t), "",
            )
            self.assertIn("success: true", tool_result)
            self.assertNotIn("machine=", tool_result)
            # It ran here: the box has nothing, no stream was ever bound,
            # and the caller's chat and directory were inherited.
            self.assertEqual(_remote_rows(self.remote.home), [])
            transcript = next(
                m for m in seen if m["type"] == "task_events" and m.get("tabId") == child
            )
            settings = next(e for e in transcript["events"] if e["type"] == "task_settings")
            self.assertEqual(settings["settings"]["work_dir"], self.tmpdir)
            self.assertIn("chat_id", settings["settings"]["inherited"])
            self.assertEqual(self.server._server_api.remote_tabs._tabs, {})

    async def test_an_unregistered_machine_is_refused_before_running(self) -> None:
        _DelegatingModel.script = _default_script("nowhere")
        tab = "tab-nowhere"
        seen, child = await self._delegate(tab)
        self.assertEqual(child, "", "nothing ran anywhere")
        tool_result = next(
            (t for t in _DelegatingModel.tool_results if "not a registered machine" in t), "",
        )
        self.assertIn("'nowhere' is not a registered machine (registered: box)", tool_result)
        self.assertEqual(_remote_rows(self.remote.home), [])


def test_a_two_daemons_test_leaves_the_machine_state_as_found() -> None:
    """A :class:`TwoDaemonsCase` test starts from no machine and puts back what it found.

    Registering ``box`` teaches the local daemon the box's host name
    (this host's), in memory and in ``machine_hosts.json``; left behind,
    a later test's machine named ``box`` was taken for the one on this
    host.
    """

    class _Registered(TwoDaemonsCase):
        async def test_only_box_is_known(self) -> None:
            self.assertEqual([m.name for m in mach.load_machines()], ["box"])
            self.assertEqual(mach._hosts, {
                "box": (mach.local_machine_name(), mach.load_machines()[0].address()),
            })

    found = _machine_state()
    earlier = _entry("earlier", url="https://127.0.0.1:1")
    mach.save_machines([earlier])
    mach.note_host(earlier, "earlier-host")
    before = _machine_state()
    try:
        result = unittest.TestResult()
        _Registered("test_only_box_is_known").run(result)
        assert (result.errors + result.failures, _machine_state()) == ([], before)
    finally:
        _restore_machine_state(*found)


def _listening(port: int) -> bool:
    """Whether something accepts connections on loopback *port*."""
    with socket.socket() as probe:
        probe.settimeout(5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def _run_failing_set_up(case: TwoDaemonsCase) -> None:
    """Run *case*, whose set-up fails at a daemon's start; check what it leaves behind."""
    threads = set(threading.enumerate())
    result = unittest.TestResult()
    case.run(result)
    (error,) = result.errors
    assert "remote daemon exited with" in error[1] and not result.failures
    # A thread that is no daemon thread is what kept pytest from exiting.
    assert not [t for t in threading.enumerate() if t not in threads and not t.daemon]
    assert not _listening(case.model_port)
    assert not os.path.exists(case.tmpdir)


def test_a_two_daemons_set_up_that_fails_stops_what_it_started() -> None:
    """A :class:`TwoDaemonsCase` set-up that fails part-way leaves nothing running.

    unittest skips the tear-down then.  The scripted model, served on a
    thread of the event loop's executor, went on serving: the test took
    the five minutes asyncio gives that executor's threads to end, and
    pytest printed its summary and never exited.  A box that cannot
    start fails the set-up once the model is up; a second daemon told to
    bind the box's port fails it once everything is.
    """

    class _NeverRuns(TwoDaemonsCase):
        async def test_never_runs(self) -> None:
            self.fail("the set-up was to fail")

    class _BoxCannotStart(_NeverRuns):
        async def asyncSetUp(self) -> None:
            # No standard library there: the box's interpreter exits at once.
            self.addCleanup(restore_env, "PYTHONHOME", os.environ.get("PYTHONHOME"))
            os.environ["PYTHONHOME"] = os.devnull
            await super().asyncSetUp()

    class _BoxPortTaken(_NeverRuns):
        async def asyncSetUp(self) -> None:
            await super().asyncSetUp()
            await asyncio.to_thread(
                start_remote_daemon, Path(self.tmpdir) / "second-home", port=self.remote.port,
            )

    box_less = _BoxCannotStart("test_never_runs")
    _run_failing_set_up(box_less)
    assert not hasattr(box_less, "remote")
    complete = _BoxPortTaken("test_never_runs")
    _run_failing_set_up(complete)
    assert complete.remote.process.poll() is not None and not _listening(complete.server.port)


# What the dispatcher decides for a run on a machine, checked on the
# planned command without a daemon.


def _with_registry(machines: list[mach.Machine]) -> list[mach.Machine]:
    """Install *machines* as the registry; return what was there."""
    saved = mach.load_machines()
    mach.save_machines(machines)
    return saved


def test_find_machine_by_name_or_host() -> None:
    saved = _with_registry([
        _entry("box", url="https://203.0.113.7:8787"),
        _entry("six", url="https://[fe80::1]:8787"),
        _entry("lab", ssh="alice@lab.example.org:2222"),
        _entry("203.0.113.7", ssh="bob@other.example.org"),
    ])
    try:
        found = {
            text: (m.name if m is not None else None)
            for text in ("box", " lab ", "lab.example.org", "LAB.example.org", "fe80::1",
                         "[fe80::1]", "203.0.113.7", "other.example.org", "nowhere", "")
            for m in [mach.find_machine(text)]
        }
        assert found == {
            "box": "box", " lab ": "lab", "lab.example.org": "lab", "LAB.example.org": "lab",
            "fe80::1": "six", "[fe80::1]": "six",
            # A name wins over a host that another machine has.
            "203.0.113.7": "203.0.113.7", "other.example.org": "203.0.113.7",
            "nowhere": None, "": None,
        }
    finally:
        mach.save_machines(saved)
    assert mach.machine_host(mach.Machine(name="bad", url="https://[fe80::1")) == ""


def test_is_local_machine() -> None:
    hostname = socket.gethostname()
    local = ["localhost", "LOCALHOST", "127.0.0.1", "127.1.2.3", "::1", "[::1]", hostname,
             hostname.upper(), mach.local_machine_name(), mach.LOCAL_MACHINE, socket.getfqdn()]
    assert [t for t in local if not mach.is_local_machine(t)] == []
    # Every interface address (DNS or not), in any spelling.
    own = {info[4][0] for info in socket.getaddrinfo(hostname, None)}
    own.update(subprocess.run(
        ["hostname", "-I"], capture_output=True, text=True, check=False,
    ).stdout.split())
    spellings = {str(ipaddress.ip_address(a)) for a in own} | {
        a.exploded for a in map(ipaddress.ip_address, own)
    }
    assert [a for a in spellings if not mach.is_local_machine(a)] == []
    assert not mach.is_local_machine("")
    assert not mach.is_local_machine("nowhere.example.org")
    assert not mach.is_local_machine("203.0.113.9")  # TEST-NET-3, never this host
    assert not mach.is_local_machine("2001:db8::9")


def test_remote_sea_names_the_machines_copy(tmp_path: Path) -> None:
    from kiss.agents.sorcar.agent_dispatch import DEFAULT_AGENT_PATH, remote_sea
    from kiss.agents.sorcar.sea_commands import get_command

    assert remote_sea(DEFAULT_AGENT_PATH) == ("", "")
    cron = get_command("cron")
    assert cron is not None
    assert remote_sea(str(cron)) == ("", "cron")
    own = tmp_path / "own_sea.py"
    own.write_text(
        "from kiss.agents.sorcar.sea_commands import BaseSea\nclass Own(BaseSea):\n    pass\n"
    )
    assert remote_sea(str(own)) == (str(own), "")


def test_plan_run_agent_on_a_machine(tmp_path: Path) -> None:
    from kiss.agents.sorcar.agent_dispatch import plan_run_agent

    saved = _with_registry([_entry("box", url="https://203.0.113.7:8787")])
    try:
        error = plan_run_agent(str(tmp_path), "do it", machine="elsewhere")
        assert error == (
            "Error: 'elsewhere' is not a registered machine (registered: box); register it "
            "with /machine add <name> user@host or /machine add <name> https://host:port "
            "<password>, or pass a registered name or host."
        )
        # The default agent: the machine's plain run in its configured folder.
        plan = plan_run_agent(str(tmp_path), "do it", machine="203.0.113.7")
        assert isinstance(plan, dict)
        assert (plan["machine"], plan["sea_path"], plan["sea_command"], plan["work_dir"]) == (
            "box", "", "", "",
        )
        assert plan["prompt"] == "do it"
        # A command runs as the machine's copy, by name; its own work_dir
        # setting (a path here, cron's scratch directory) is not sent.
        plan = plan_run_agent(str(tmp_path), "list jobs", agent="cron", machine="box")
        assert isinstance(plan, dict)
        assert (plan["prompt"], plan["sea_path"], plan["sea_command"], plan["work_dir"]) == (
            "list jobs", "", "cron", "",
        )
        assert plan["alias"] == ""
        # A work_dir option is a path on the machine, as given...
        plan = plan_run_agent(
            str(tmp_path), "do it", machine="box", options='{"work_dir": "~/jobs"}',
        )
        assert isinstance(plan, dict)
        assert plan["work_dir"] == "~/jobs"
        # ...where the same call here anchors it under the caller's directory;
        # this machine's own name or address is "here" too.
        for here in ("", "localhost", "127.0.0.1", socket.gethostname()):
            plan = plan_run_agent(
                str(tmp_path), "do it", agent="cron", machine=here,
                options='{"work_dir": "jobs"}',
            )
            assert isinstance(plan, str) and "locks work_dir" in plan, (here, plan)
            plan = plan_run_agent(
                str(tmp_path), "do it", machine=here, options='{"work_dir": "jobs"}',
            )
            assert isinstance(plan, dict), (here, plan)
            assert (plan["machine"], plan["sea_command"]) == ("", "")
            assert plan["work_dir"] == str(tmp_path / "jobs")
    finally:
        mach.save_machines(saved)


def test_dispatch_command_on_a_machine_keeps_only_what_crosses() -> None:
    from kiss.agents.sorcar.agent_dispatch import dispatch_command, parse_run_options

    options = parse_run_options('{"chat_id": "c1", "docker_image": "img"}', "", "", "", "")
    cmd = dispatch_command(
        "do it", "", "", "", None, 60.0, options=options, machine="box", sea_command="sh",
    )
    assert (cmd["machine"], cmd["sea_command"]) == ("box", "sh")
    assert cmd["inherit_tools"] is False
    assert (cmd["chat_id"], cmd["docker_image"]) == ("c1", "img")
    assert cmd["provenance"] == {"chat_id": "explicit", "docker_image": "explicit"}


def test_format_dispatch_result_names_the_machine() -> None:
    from kiss.agents.sorcar.agent_dispatch import format_dispatch_result
    from kiss.agents.sorcar.daemon_client import TaskResult

    result = TaskResult(text="ok", success=True, cost=0.0, tokens=0, steps=0,
                        chat_id="", task_id="", settings={"model": "m"})
    assert "machine=box\n" in format_dispatch_result(result, 10.0, machine="box")
    assert "machine=" not in format_dispatch_result(result, 10.0)

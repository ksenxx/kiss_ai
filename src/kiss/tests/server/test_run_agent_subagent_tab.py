# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a ``run_agent`` dispatch behaves like a ``run_parallel`` sub-task.

A task dispatched through ``daemon_client.run(parent_task_id=…,
parent_tab_id=…)`` — the wire shape the ``run_agent`` tool uses on
behalf of a calling task — must inherit the ``run_parallel`` sub-agent
tab contract instead of opening a top-level tab of its own:

1. no shared-registry tab is created for the dispatch's ``api-…`` id;
2. the run self-broadcasts ``new_tab`` carrying the child's persisted
   task id and the calling task's ``parent_tab_id``, so every client
   viewing the parent opens a nested client-local sub-agent tab;
3. the child's history row nests under the parent task (persisted
   ``subagent`` extra), so a parent replay announces the sub-agent's
   tab while it runs and ends it once it is over;
4. a ``subagentDone`` is broadcast when the run ends, to the fan-out
   viewers subscribed via ``resumeSession`` and to the dispatch tab id.

Like the sibling suites, a real :class:`RemoteAccessServer` is served
on a loopback WSS endpoint under a temp dir and only the LLM boundary
(``RelentlessAgent.run``) is replaced by a stub, so the daemon's full
pipeline — command dispatch, worker thread, agent wiring, broadcasts,
persistence — executes for real.
"""

from __future__ import annotations

import asyncio
import collections
import json
import threading
import time
import unittest
from typing import Any, cast

from kiss.agents.sorcar import daemon_client
from kiss.agents.sorcar import persistence as _persistence
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import make_test_tls, open_local_connection
from kiss.tests.server.conftest import join_run_workers
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    IsolatedKissHome,
    join_task_threads,
    run_on_loop,
    shutdown_server,
    stop_loop,
)

PARENT_TAB_ID = "webtab-parent-1"

# The ``daemon_client.run`` arguments that get a scripted run admitted with no
# provider credentials: a known model with an endpoint of its own is an endpoint
# run (``task_runner``), and the stubbed ``run`` never calls that endpoint.
OFFLINE_RUN: dict[str, Any] = {
    "model": STANDIN_MODEL,
    "model_config": {"base_url": "http://127.0.0.1:9/v1", "api_key": "kiss-test-key"},
    "auto_classify": False,
}


def _viewer_sub_tab_id(child_task_id: str) -> str:
    """The tab id every chat client gives the child (``subagentTabIdFor``)."""
    return f"{PARENT_TAB_ID}__sub_{child_task_id}"


class DaemonLocalHarness(unittest.TestCase):
    """A real daemon on a loopback WSS endpoint plus a chat-page-like viewer.

    Shared by the sub-agent tab suites: ``setUp`` isolates persistence
    and config under a temp ``.kiss`` dir, serves a
    :class:`RemoteAccessServer` to local clients only
    (:meth:`start_private_async`), and exposes helpers to open a viewer
    connection, send it commands and stub the LLM boundary.

    Attributes:
        SERVER: The class of the daemon; a suite of a daemon with more
            features names its subclass.
    """

    SERVER: type[RemoteAccessServer] = RemoteAccessServer

    def setUp(self) -> None:
        # Every resource is undone by a cleanup registered as soon as it
        # exists, so a failing (or skipping) setup step still releases what
        # came before it.  Cleanups run in reverse: the daemon stops first
        # (its sweep stops and joins the workers while their home and the
        # stubbed ``run`` are still in place), a worker that outlives it
        # fails the test, then ``run`` is restored, the loop is closed, and
        # the home goes last (kept while a straggler may still write it).
        self.home = IsolatedKissHome(prefix="run_agent_subtab_")
        self._earlier_threads = set(threading.enumerate())
        self.addCleanup(self.home.cleanup)
        self.tmpdir = str(self.home.tmpdir)
        self.repo = str(self.home.repo)
        self.endpoint_file = self.home.tmpdir / "sorcar-local.json"

        self.loop = asyncio.new_event_loop()
        self.loop_thread = threading.Thread(
            target=self.loop.run_forever, daemon=True,
        )
        self.loop_thread.start()
        self.addCleanup(stop_loop, self.loop, self.loop_thread)
        self._viewer_writer: Any | None = None
        self._viewer_drain: Any | None = None
        self._parent_class = cast(Any, SorcarAgent.__mro__[1])
        self._original_run = self._parent_class.run
        self.addCleanup(setattr, self._parent_class, "run", self._original_run)
        self.addCleanup(self._join_tasks)
        certfile, keyfile, _ca = make_test_tls(self.home.tmpdir)
        self.server = self.SERVER(
            local_endpoint_file=self.endpoint_file,
            certfile=str(certfile), keyfile=str(keyfile),
            work_dir=self.repo,
        )
        # Registered before the start is awaited, so a start that fails or
        # times out is still shut down.
        self.addCleanup(self._shutdown_server)
        run_on_loop(self.loop, self.server.start_private_async(), timeout=30)

    def _shutdown_server(self) -> None:
        # ``self.server`` is read now: a suite may have replaced it.
        shutdown_server(self.server, self.loop)

    def _join_tasks(self) -> None:
        """Join every task worker this test started; a straggler fails the test.

        The registered slots are joined first (a run admitted but not yet
        started included), then every ``_run_task`` thread started since
        ``setUp``: a worker releases its slot before its last broadcasts
        (a dispatch's final ``subagentDone``, its run's end), so the slots
        alone miss that tail.  Either join keeps a straggler as a leftover
        worker, so its home is not deleted under it.
        """
        stragglers = join_task_threads(30.0)
        join_run_workers(self._earlier_threads, 30.0)
        if stragglers:
            raise AssertionError(
                f"task threads still alive after 30s: {stragglers}; "
                f"the home {self.tmpdir} is left in place"
            )

    def _open_viewer(self) -> list[dict[str, Any]]:
        """Open a chat-page-like local connection and drain its events."""

        async def _open() -> tuple[Any, Any]:
            return await open_local_connection(
                self.server, limit=16 * 1024 * 1024,
            )

        reader, writer = asyncio.run_coroutine_threadsafe(
            _open(), self.loop,
        ).result(timeout=5)
        self._viewer_writer = writer
        received: list[dict[str, Any]] = []

        async def _drain() -> None:
            while True:
                line = await reader.readline()
                if not line:
                    return
                try:
                    received.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        self._viewer_drain = asyncio.run_coroutine_threadsafe(_drain(), self.loop)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with self.server._printer._ws_lock:
                if self.server._printer._local_clients:
                    return received
            time.sleep(0.02)
        raise AssertionError("viewer local connection never registered")

    def _send_from_viewer(self, cmd: dict[str, Any]) -> None:
        writer = self._viewer_writer
        assert writer is not None

        async def _send() -> None:
            writer.write((json.dumps(cmd) + "\n").encode("utf-8"))
            await writer.drain()

        asyncio.run_coroutine_threadsafe(_send(), self.loop).result(
            timeout=5,
        )

    def _fence_viewer(self, received: list[dict[str, Any]]) -> None:
        """Return once *received* holds every frame the daemon sent the viewer so far.

        The task threads are joined first, so their last broadcasts are
        made; the reply to a request sent after that is written behind
        all of them (a connection's frames go out in order).
        """
        self._join_tasks()
        drain = self._viewer_drain
        assert drain is not None, "no viewer is open"

        def _replies() -> int:
            return sum(1 for e in list(received) if e.get("type") == "inputHistory")

        seen = _replies()
        self._send_from_viewer({"type": "getInputHistory"})
        self._wait_for(
            lambda: _replies() > seen or drain.done(), what="the viewer's fence reply",
        )
        if drain.done():
            drain.result()
            raise AssertionError("the viewer connection closed before the fence")

    @staticmethod
    def _wait_for(
        predicate: Any, timeout: float = 15.0, what: str = "condition",
    ) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            found = predicate()
            if found:
                return found
            time.sleep(0.02)
        raise AssertionError(f"timed out waiting for {what}")

    def _install_stub(
        self,
        registry_during_child: dict[str, Any],
        child_release: threading.Event,
        child_marker: str,
        hold: float = 30.0,
    ) -> None:
        """Stub the LLM boundary; the child run blocks on *child_release*.

        ``registry_during_child["tabs"]`` is written last before the
        child blocks: once it is there, the "before" measurement is done.
        A child not released within *hold* seconds fails its run.  A test
        that fails still releases the child (a cleanup).
        """
        self.addCleanup(child_release.set)

        def stub_run(self_agent: Any, **kwargs: Any) -> str:
            prompt = str(kwargs.get("prompt_template", ""))
            if child_marker in prompt:
                # What a NESTED spawn (the child calling run_parallel
                # or run_agent itself) would use as its parent tab —
                # before any client watches the child, and after the
                # viewer's resumeSession subscription.
                registry_during_child["nested_parent_before"] = (
                    self_agent._subagent_parent_tab_id()
                )
                registry_during_child["tabs"] = [
                    dict(entry)
                    for entry in
                    self.server._agent_server.tab_registry.snapshot()
                ]
                if not child_release.wait(timeout=hold):
                    raise AssertionError("the test never released the child run")
                registry_during_child["nested_parent_after"] = (
                    self_agent._subagent_parent_tab_id()
                )
            self_agent.total_tokens_used = 5
            self_agent.budget_used = 0.001
            self_agent.total_steps = 1
            raw = "success: true\nis_continue: false\nsummary: done\n"
            printer = kwargs.get("printer") or getattr(
                self_agent, "printer", None,
            )
            if printer is not None:  # pragma: no branch
                printer.print(
                    raw, type="result", step_count=1,
                    total_tokens=5, cost="$0.0010",
                )
            return raw

        self._parent_class.run = stub_run


class RunAgentSubagentTabTest(DaemonLocalHarness):
    """Sub-agent dispatches get run_parallel tab semantics end to end."""

    def test_parented_dispatch_gets_run_parallel_tab_semantics(self) -> None:
        """The full sub-agent tab contract, driven over the real daemon."""
        child_marker = "child subagent task xk7"
        child_release = threading.Event()
        registry_during_child: dict[str, Any] = {}
        self._install_stub(
            registry_during_child, child_release, child_marker,
        )
        received = self._open_viewer()

        parent = daemon_client.run(
            "parent seed task",
            work_dir=self.repo,
            endpoint_file=self.endpoint_file,
            timeout=60,
            **OFFLINE_RUN,
        )
        assert parent.success is True
        assert parent.task_id
        # The parent's own ``api-…`` tab goes when the daemon gets to
        # the ``closeTab`` its client sent on the way out, which
        # ``daemon_client.run`` does not wait for: in a loaded run the
        # child's run took its snapshot first, and step 2 below took
        # that tab for the child's.
        self._wait_for(
            lambda: not any(
                str(entry.get("tabId", "")).startswith("api-")
                for entry in self.server._agent_server.tab_registry.snapshot()
            ),
            what="the parent run's tab to close",
        )

        child_out: dict[str, Any] = {}

        def dispatch_child() -> None:
            try:
                child_out["result"] = daemon_client.run(
                    child_marker,
                    work_dir=self.repo,
                    parent_task_id=parent.task_id,
                    parent_tab_id=PARENT_TAB_ID,
                    endpoint_file=self.endpoint_file,
                    timeout=60,
                    **OFFLINE_RUN,
                )
            except BaseException as exc:  # handed to the test thread below
                child_out["error"] = exc

        dispatcher = threading.Thread(target=dispatch_child, daemon=True)
        dispatcher.start()
        try:
            # 1. The run announces itself exactly like a run_parallel
            #    child: a ``new_tab`` broadcast naming the child's
            #    persisted task id and the CALLING task's tab id.
            new_tab = self._wait_for(
                lambda: next(
                    (
                        e for e in list(received)
                        if e.get("type") == "new_tab"
                        and e.get("parent_tab_id") == PARENT_TAB_ID
                    ),
                    None,
                ),
                what="new_tab broadcast with the parent tab id",
            )
            child_task_id = str(new_tab.get("task_id") or "")
            assert child_task_id, f"new_tab carries no task id: {new_tab!r}"
            assert child_task_id != parent.task_id

            # 2. No top-level registry tab for the dispatch: the
            #    snapshot taken inside the (still blocked) child run
            #    must not list its ``api-…`` tab.
            self._wait_for(
                lambda: "tabs" in registry_during_child,
                what="child run to reach the stub",
            )
            api_tabs = [
                entry for entry in registry_during_child["tabs"]
                if str(entry.get("tabId", "")).startswith("api-")
            ]
            assert api_tabs == [], (
                f"sub-agent dispatch must not register a top-level "
                f"tab, got {api_tabs!r}"
            )

            # 3. A client opening the sub-agent tab subscribes it to
            #    the child's stream (what media/main.js does on
            #    ``new_tab``): the fan-out then targets that tab.  The
            #    child is held until the viewer has the running-tab
            #    announcement (the subscription alone is provisional).
            viewer_sub_tab_id = _viewer_sub_tab_id(child_task_id)
            self._send_from_viewer({
                "type": "resumeSession",
                "taskId": child_task_id,
                "tabId": viewer_sub_tab_id,
            })
            self._wait_for(
                lambda: any(
                    e.get("type") == "openSubagentTab"
                    and e.get("tab_id") == viewer_sub_tab_id
                    for e in list(received)
                ),
                what="the viewer's running sub-agent tab announcement",
            )
            assert viewer_sub_tab_id in self.server._printer._fanout_targets(child_task_id)
        finally:
            # Joined here, before any cleanup stops the daemon, even when
            # a check above failed: the client must not outlive it.  A
            # failed dispatch is the cause of any check that failed above.
            child_release.set()
            dispatcher.join(timeout=60)
            assert not dispatcher.is_alive(), "child dispatch never returned"
            if "error" in child_out:
                raise AssertionError("the child dispatch failed") from child_out["error"]
        child = child_out["result"]
        assert child.success is True
        assert child.task_id == child_task_id

        # 4. The completion signal of a run_parallel worker: one
        #    ``subagentDone`` per watching tab (the subscribed viewer
        #    tab and the dispatch's own api- id).  The two arrive as
        #    separate broadcasts, so wait until BOTH are in.
        def _done_tabs() -> set[str]:
            return {
                str(e.get("tab_id"))
                for e in list(received)
                if e.get("type") == "subagentDone"
            }

        self._wait_for(
            lambda: viewer_sub_tab_id in _done_tabs()
            and any(t.startswith("api-") for t in _done_tabs()),
            what="subagentDone broadcasts for the viewer and api- tabs",
        )
        # Exactly one completion per watching tab: the normal-path
        # signal and its exception-path backstop must never both fire.
        self._fence_viewer(received)
        done = collections.Counter(
            (str(e.get("tab_id")), str(e.get("task_id")))
            for e in list(received) if e.get("type") == "subagentDone"
        )
        api_tab = next(tab for tab, _ in done if tab.startswith("api-"))
        assert done == {
            (viewer_sub_tab_id, child_task_id): 1, (api_tab, child_task_id): 1,
        }, f"subagentDone is not one per watching tab: {done!r}"

        # 4b. A nested spawn made by the child must be parented under
        #     the tab every chat client gave the child — never the hidden
        #     api-… dispatch id — and that holds BEFORE any viewer has
        #     subscribed (a child fanning out right away) exactly as
        #     after: the id is derived, not looked up.
        assert (
            registry_during_child["nested_parent_before"]
            == registry_during_child["nested_parent_after"]
            == viewer_sub_tab_id
        ), (
            "nested spawns must be parented under the child's chat-page "
            f"tab {viewer_sub_tab_id!r}, got "
            f"{registry_during_child['nested_parent_before']!r} before / "
            f"{registry_during_child['nested_parent_after']!r} after the "
            "viewer subscribed"
        )

        # 5. The child's history row nests under the calling task,
        #    exactly like a run_parallel child's — this is where a
        #    parent replay finds the sub-agent.
        nested = _persistence._load_subagent_rows_by_parent_task_id(
            parent.task_id,
        )
        nested_ids = {str(row.get("task_id")) for row in nested}
        assert child_task_id in nested_ids, (
            f"child row not nested under the parent task: {nested!r}"
        )
        top_level_ids = {
            str(row.get("id")) for row in _persistence._load_history()
        }
        assert child_task_id not in top_level_ids, (
            "child row must be hidden from top-level history"
        )
        assert parent.task_id in top_level_ids

        # 6. The child's row has its start stamp (a viewer's timer
        #    counts from it), and the announcement the viewer's resume
        #    in step 3 got (the child ran then) anchors the tab to the
        #    parent's.  A parent replay (every client ``ready``
        #    triggers one per bound tab) announces nothing for the
        #    finished child: it ends the tab a page that missed the
        #    finish still holds.
        child_row = next(
            row for row in nested if str(row.get("task_id")) == child_task_id
        )
        row_start_ts = int(
            json.loads(str(child_row.get("extra") or "{}")).get("startTs", 0),
        )
        assert row_start_ts > 0, f"child row has no startTs: {child_row!r}"
        announced = next(
            e for e in list(received)
            if e.get("type") == "openSubagentTab" and e.get("tab_id") == viewer_sub_tab_id
        )
        assert announced.get("parent_tab_id") == PARENT_TAB_ID
        seen_before_replay = len(received)
        self._send_from_viewer({
            "type": "resumeSession",
            "chatId": parent.chat_id,
            "taskId": parent.task_id,
            "tabId": PARENT_TAB_ID,
        })
        ended = self._wait_for(
            lambda: next(
                (
                    e for e in list(received)[seen_before_replay:]
                    if e.get("type") == "subagentDone"
                    and e.get("tab_id") == viewer_sub_tab_id
                ),
                None,
            ),
            what="subagentDone for the finished child on the parent's replay",
        )
        assert ended.get("task_id") == child_task_id
        assert not [
            e for e in list(received)[seen_before_replay:]
            if e.get("type") == "openSubagentTab"
        ], "a finished child was announced"

    def test_multi_task_dispatch_completes_every_child_row(self) -> None:
        """A multi-``<task>`` dispatch completes each child row's tab.

        Every ``<task>`` subtask allocates its own child row and
        broadcasts its own ``new_tab``, so each row must also get a
        ``subagentDone`` — the intermediate one as its subtask ends,
        not only the last one at end of run.  (The exception-path
        backstop in the mandatory-cleanup ``finally`` stays untested
        by design: reaching it requires interrupting the persistence
        step mid-cleanup, which needs a fault injected into the
        database layer — a test double.)
        """
        child_marker = "multi task child mk3"
        child_release = threading.Event()
        registry_during_child: dict[str, Any] = {}
        self._install_stub(
            registry_during_child, child_release, child_marker,
        )
        child_release.set()
        received = self._open_viewer()

        parent = daemon_client.run(
            "parent seed task",
            work_dir=self.repo,
            endpoint_file=self.endpoint_file,
            timeout=60,
            **OFFLINE_RUN,
        )
        assert parent.success is True

        child = daemon_client.run(
            f"<task>{child_marker} one</task>"
            f"<task>{child_marker} two</task>",
            work_dir=self.repo,
            parent_task_id=parent.task_id,
            parent_tab_id=PARENT_TAB_ID,
            endpoint_file=self.endpoint_file,
            timeout=60,
            **OFFLINE_RUN,
        )
        assert child.success is True

        # One new_tab per subtask row, and exactly one completion per
        # row for the row's own sub-agent tab id (the one a page opened
        # from ``new_tab`` holds).  The dispatch's api- id, a tab no
        # page shows, is told once, as the run ends with its last row.
        self._fence_viewer(received)
        new_tab_ids = collections.Counter(
            str(e.get("task_id"))
            for e in list(received)
            if e.get("type") == "new_tab" and e.get("parent_tab_id") == PARENT_TAB_ID
        )
        assert len(new_tab_ids) == 2 and set(new_tab_ids.values()) == {1}, new_tab_ids
        done = collections.Counter(
            (str(e.get("tab_id")), str(e.get("task_id")))
            for e in list(received) if e.get("type") == "subagentDone"
        )
        api_tab = next(tab for tab, _ in done if tab.startswith("api-"))
        _, last_row = new_tab_ids
        assert done == {
            **{(_viewer_sub_tab_id(task_id), task_id): 1 for task_id in new_tab_ids},
            (api_tab, last_row): 1,
        }, f"subagentDone is not one per row's tab and one for the dispatch: {done!r}"
        # Both rows nest under the calling task.
        nested_ids = {
            str(row.get("task_id"))
            for row in _persistence._load_subagent_rows_by_parent_task_id(
                parent.task_id,
            )
        }
        assert set(new_tab_ids) <= nested_ids

    def test_parentless_dispatch_keeps_top_level_tab(self) -> None:
        """Without a parent, the dispatch keeps its registry tab and
        broadcasts neither ``new_tab`` nor ``subagentDone``."""
        child_marker = "plain top-level task qz9"
        child_release = threading.Event()
        registry_during_child: dict[str, Any] = {}
        self._install_stub(
            registry_during_child, child_release, child_marker,
        )
        received = self._open_viewer()
        child_release.set()

        result = daemon_client.run(
            child_marker,
            work_dir=self.repo,
            endpoint_file=self.endpoint_file,
            timeout=60,
            **OFFLINE_RUN,
        )
        assert result.success is True
        api_tabs = [
            entry for entry in registry_during_child["tabs"]
            if str(entry.get("tabId", "")).startswith("api-")
        ]
        assert len(api_tabs) == 1, (
            f"an ordinary run must keep its registry tab, got {api_tabs!r}"
        )
        self._fence_viewer(received)
        leaked = [
            e for e in list(received)
            if e.get("type") in ("new_tab", "subagentDone")
        ]
        assert leaked == [], (
            f"parentless dispatch leaked sub-agent broadcasts: {leaked!r}"
        )

    def test_parent_reviewer_wire_field_marks_child_reviewer(self) -> None:
        """``parent_reviewer=True`` survives the daemon round trip.

        The dispatched child's reconstructed ``_subagent_info`` must
        carry the reviewer marker (see
        :mod:`kiss.agents.sorcar.fanout_guard`), which puts the child on
        the ``review`` tool profile: ``run_parallel`` is not built at
        all, so it cannot spawn further reviewers.  A control dispatch
        without the flag stays unmarked and keeps the full tool set.
        """
        reviewer_marker = "reviewer wire child zq9"
        control_marker = "control wire child zq9"
        # No parentReviewer flag, but the prompt itself is a review
        # task: the daemon must mark it from the EFFECTIVE prompt (the
        # path a SEA's prompt() override would take).
        worded_marker = "wire child zq9, inspect it for defects"
        recorded: dict[str, Any] = {}

        def stub_run(self_agent: Any, **kwargs: Any) -> str:
            prompt = str(kwargs.get("prompt_template", ""))
            for marker in (reviewer_marker, control_marker, worded_marker):
                if marker in prompt:
                    recorded[marker] = {
                        "info": dict(self_agent._subagent_info or {}),
                        "is_reviewer": self_agent._is_reviewer_subagent(),
                        "profile": self_agent._run_profile,
                        "tool_names": {
                            getattr(t, "__name__", "")
                            for t in self_agent._get_tools()
                        },
                    }
            self_agent.total_tokens_used = 1
            self_agent.budget_used = 0.0001
            self_agent.total_steps = 1
            raw = "success: true\nis_continue: false\nsummary: done\n"
            printer = kwargs.get("printer") or getattr(
                self_agent, "printer", None,
            )
            if printer is not None:  # pragma: no branch
                printer.print(
                    raw, type="result", step_count=1,
                    total_tokens=1, cost="$0.0001",
                )
            return raw

        self._parent_class.run = stub_run
        self._open_viewer()

        parent = daemon_client.run(
            "parent seed task",
            work_dir=self.repo,
            endpoint_file=self.endpoint_file,
            timeout=60,
            **OFFLINE_RUN,
        )
        assert parent.success is True

        for marker, parent_reviewer in (
            (reviewer_marker, True),
            (control_marker, False),
            (worded_marker, False),
        ):
            child = daemon_client.run(
                marker,
                work_dir=self.repo,
                use_web_tools=False,
                parent_task_id=parent.task_id,
                parent_tab_id=PARENT_TAB_ID,
                parent_reviewer=parent_reviewer,
                endpoint_file=self.endpoint_file,
                timeout=60,
                **OFFLINE_RUN,
            )
            assert child.success is True

        reviewer = recorded[reviewer_marker]
        assert reviewer["info"]["reviewer"] is True
        assert reviewer["is_reviewer"] is True
        assert reviewer["profile"] == "review"
        assert "run_parallel" not in reviewer["tool_names"]
        control = recorded[control_marker]
        assert control["info"]["reviewer"] is False
        assert control["is_reviewer"] is False
        assert control["profile"] == "full"
        assert "run_parallel" in control["tool_names"]
        worded = recorded[worded_marker]
        assert worded["info"]["reviewer"] is True
        assert worded["is_reviewer"] is True
        assert worded["profile"] == "review"
        assert "run_parallel" not in worded["tool_names"]

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
# test_explorer_scm_commands and re-exported for pytest's collector)
"""A remote webapp opened mid-task shows the running chat's spinner at once.

Scenario: a task is started by a same-machine local-endpoint client (the
transport ``run_agent`` and cron jobs use) and is still running when a
user opens the remote webapp in a browser.  The new client knows nothing about the task
yet; its ``ready`` must make the daemon replay the running state so the
chat's tab appears WITH the header spinner immediately, with no click,
and the spinner must go away on that same client when the task ends.

Everything runs for real: the production ``RemoteAccessServer`` over
https/wss (:class:`ExplorerHarness`), the daemon's ``run`` pipeline,
tab registry and replay, and the real ``chat.html`` / ``main.js`` in a
headless Chromium.  The task's model is a local OpenAI-compatible
stand-in (:class:`HeldModel`) whose first agentic reply waits until the
test releases it, so the real run stays running exactly as long as the
test needs.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, expect, sync_playwright
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from kiss.agents.sorcar import local_endpoint
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.conftest import no_verify_ssl
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
    tool_call_response,
)
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture)
)

PROMPT = "long running task for the remote-connect spinner check"
# How long the held model reply waits for the test's release; the
# test's own waits all end well before it.
HOLD_TIMEOUT = 120
# Under ExplorerHarness.run's 60 s limit: a missing frame fails with
# the frames seen instead of a bare harness timeout.
READY_REPLAY_TIMEOUT = 45
# The row of the task that runs on screen, in its chat's panel: the
# Chats list marks both (the highlight and the running bar).
ON_SCREEN_RUNNING_ROW = (
    "#history-list .history-chat-group.history-active-chat.history-active-running"
    " .sidebar-item.running-item.history-active-task.history-active-running"
)


@pytest.fixture(scope="module")
def browser():
    """One shared headless Chromium for every test in this module."""
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--ignore-certificate-errors"])
        yield b
        b.close()


class HeldModel:
    """The task's model: its first agentic reply waits for :attr:`release`.

    Called by :class:`StandInModelServer` for every chat completion of
    the run.  The first request that offers tools (the agent's first
    step) sets :attr:`entered` and is answered with ``finish`` once the
    test sets :attr:`release`; if no release comes within
    :data:`HOLD_TIMEOUT` the run finishes unsuccessfully, so the test's
    completed-row checks fail instead of seeing a success it never
    produced.  Every other call is answered with ``finish`` at once.
    """

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return the completion body answering *request*."""
        if self.entered.is_set() or not request.get("tools"):
            return finish_response("agent ok")
        self.entered.set()
        if self.release.wait(timeout=HOLD_TIMEOUT):
            return finish_response("agent ok")
        return tool_call_response(
            "finish",
            {"success": "false", "summary_in_html": "never released"},
        )


class LocalClient:
    """The same-machine side: a local-endpoint connection that starts the task."""

    def __init__(self, harness: ExplorerHarness) -> None:
        self.tab_id = f"local-{uuid.uuid4().hex[:8]}"
        self.ws = local_endpoint.connect(
            Path(harness.tmpdir) / "sorcar-local.json",
            open_timeout=60,
        )
        self.work_dir = str(harness.work_dir)
        # Whether this client has seen its task's ``status running:false``.
        self.ended = False

    def start_task(self, model_config: dict[str, Any]) -> dict[str, Any]:
        """Send ``ready`` + ``run`` on *model_config*; return the ``status running:true``."""
        self.ws.send(json.dumps({"type": "ready", "tabId": self.tab_id}))
        self.ws.send(
            json.dumps(
                {
                    "type": "run",
                    # A local user's prompt, not an automatic background job.
                    "userInitiated": True,
                    "prompt": PROMPT,
                    "tabId": self.tab_id,
                    "taskId": uuid.uuid4().hex,
                    "workDir": self.work_dir,
                    "model": STANDIN_MODEL,
                    "modelConfig": model_config,
                    "classifyTasks": False,
                    "useWorktree": False,
                    "useWebTools": False,
                    "autoCommit": False,
                }
            )
        )
        return self.wait_for_status(running=True)

    def wait_for_status(self, *, running: bool, timeout: float = 60) -> dict[str, Any]:
        """Read events until this tab's ``status`` with the given flag.

        Raises:
            TimeoutError: No such status came within *timeout* seconds,
                however busy the connection is.
        """
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"no status running={running} for {self.tab_id} in {timeout}s")
            event: dict[str, Any] = json.loads(self.ws.recv(timeout=remaining))
            if (
                event.get("type") == "status"
                and event.get("tabId") == self.tab_id
                and bool(event.get("running")) is running
            ):
                self.ended = self.ended or not running
                return event

    def close(self) -> None:
        """Close the local connection."""
        self.ws.close()


def _end_run(held: HeldModel, local: LocalClient) -> None:
    """Release the held model reply and await the run's end if the test did not.

    Teardown only: the run must end before the harness is torn down.
    The wait happens only after the test body failed before it saw the
    end, so a lost connection or a missing status here is suppressed
    rather than reported over the body's own failure.
    """
    held.release.set()
    if held.entered.is_set() and not local.ended:
        with contextlib.suppress(TimeoutError, ConnectionClosed):
            local.wait_for_status(running=False, timeout=30)


def _replay_complete(events: list[dict[str, Any]], tab: str, *, deferred: bool) -> bool:
    """Whether *events* hold *tab*'s snapshot, its status and its replay (or offer)."""
    replay_type = "replay_deferred" if deferred else "task_events"
    return (
        any(
            e.get("type") == "tabs_state" and any(t.get("tabId") == tab for t in e.get("tabs", []))
            for e in events
        )
        and any(e.get("type") == "status" and e.get("tabId") == tab for e in events)
        and any(e.get("type") == replay_type and e.get("tabId") == tab for e in events)
    )


async def _remote_ready_replies(
    harness: ExplorerHarness,
    ready_tab: str,
    tab: str,
    *,
    deferred: bool,
) -> list[dict[str, Any]]:
    """Connect a fresh remote client, send ``ready`` for *ready_tab*, collect the replies.

    Reads until running tab *tab*'s snapshot, status and replay (the
    ``replay_deferred`` offer when *deferred*) have all arrived, then
    the frames that follow within a second of quiet (at most three
    seconds), so a stray ``running:false`` behind the replay is caught.

    Raises:
        AssertionError: The replay was incomplete after
            :data:`READY_REPLAY_TIMEOUT` seconds; names the frame types seen
            (not their content: ``configData`` carries the user's keys).
    """
    events: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    try:
        async with asyncio.timeout(READY_REPLAY_TIMEOUT):
            async with connect(harness.ws_url, ssl=no_verify_ssl()) as ws:
                await ws.send(json.dumps({"type": "auth", "password": ""}))
                while json.loads(await ws.recv()).get("type") != "auth_ok":
                    pass
                await ws.send(json.dumps({"type": "ready", "tabId": ready_tab}))
                while not _replay_complete(events, tab, deferred=deferred):
                    events.append(json.loads(await ws.recv()))
                drain_end = loop.time() + 3
                while (left := drain_end - loop.time()) > 0:
                    try:
                        frame = await asyncio.wait_for(ws.recv(), min(left, 1))
                    except TimeoutError:
                        break
                    events.append(json.loads(frame))
    except TimeoutError:
        types = [e.get("type") for e in events]
        raise AssertionError(f"incomplete ready replay for {tab}; got {types}") from None
    return events


def _assert_ready_replay(
    events: list[dict[str, Any]],
    tab: str,
    start_ts: int,
    *,
    deferred: bool,
) -> None:
    """Check the ``ready`` replies a mid-run remote client receives.

    The tab snapshot must precede the tab's ``status running:true``;
    every start stamp the client is given (status, replayed row
    ``extra``, ``task_settings`` event) must be the one the originating
    client's status carried, and no ``running:false`` may follow.  A
    ``ready`` that names another tab gets the running status and a
    ``replay_deferred`` offer instead of the transcript (*deferred*).
    """
    # Failure messages list only event types: the drained replies
    # include ``configData``, which carries the user's API keys.
    types = [e.get("type") for e in events]
    snapshot_index = next(
        (
            i
            for i, e in enumerate(events)
            if e.get("type") == "tabs_state"
            and any(t.get("tabId") == tab for t in e.get("tabs", []))
        ),
        None,
    )
    assert snapshot_index is not None, f"no tabs_state with {tab}; got {types}"
    statuses = [
        (i, e) for i, e in enumerate(events) if e.get("type") == "status" and e.get("tabId") == tab
    ]
    assert statuses, f"no status event for {tab}; got {types}"
    first_index, first_status = statuses[0]
    assert first_status["running"] is True
    assert first_status["startTs"] == start_ts > 0
    assert snapshot_index < first_index, (
        "the tab must exist (tabs_state) before its running status arrives"
    )
    assert all(e["running"] is True for _, e in statuses), (
        f"a still-running task must never be reported stopped: {statuses}"
    )
    replays = [e for e in events if e.get("type") == "task_events" and e.get("tabId") == tab]
    if deferred:
        assert replays == [], f"a tab not on screen was replayed: {types}"
        offer = next(e for e in events if e.get("type") == "replay_deferred")
        assert offer["tabId"] == tab
        return
    replay = replays[0]
    assert replay["task"] == PROMPT
    # ``main.js`` rebases its timer on these two after the status: a
    # provisional row stamp here would leave the remote timer behind.
    assert json.loads(replay["extra"])["startTs"] == start_ts
    settings = next(e for e in replay["events"] if e.get("type") == "task_settings")
    assert settings["settings"]["start_ts"] == start_ts


def test_remote_client_opened_mid_run_gets_status_replay_and_spinner(
    browser: Browser,
    harness: ExplorerHarness,
) -> None:
    """Wire replay and rendered spinner for a client that connects mid-task."""
    held = HeldModel()
    # Each release is registered as soon as its resource exists and runs
    # (last in, first out) even when the test or another release fails.
    with contextlib.ExitStack() as cleanup:
        model = StandInModelServer(held)
        cleanup.callback(model.stop)
        local = LocalClient(harness)
        cleanup.callback(local.close)
        cleanup.callback(_end_run, held, local)
        started = local.start_task(model.model_config)
        assert held.entered.wait(timeout=60), "the task never called its model"
        tab = local.tab_id
        start_ts = int(started["startTs"])

        # 1. Wire level: what a fresh remote client's ``ready`` gets,
        #    looking at the running tab and looking at another one.
        _assert_ready_replay(
            harness.run(_remote_ready_replies(harness, tab, tab, deferred=False)),
            tab,
            start_ts,
            deferred=False,
        )
        _assert_ready_replay(
            harness.run(
                _remote_ready_replies(harness, "remote-fresh-tab", tab, deferred=True),
            ),
            tab,
            start_ts,
            deferred=True,
        )

        # 2. Rendered: the real remote page (fresh context, no saved
        #    tabs) shows the running chat right after boot, without any
        #    interaction, and its timer counts from the task's real
        #    start.  There is no row of chat tabs: the chat is the one
        #    on screen (``_testApi``: running, titled by the prompt) and
        #    its spinner is the one on its chat's header in the Chats
        #    panel, open by default on the desktop remote page.
        context = browser.new_context(
            ignore_https_errors=True,
            viewport={"width": 1280, "height": 900},
            service_workers="block",
        )
        cleanup.callback(context.close)
        page = context.new_page()
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        page.wait_for_function(
            "(id) => window._testApi && window._testApi.getActiveTabId() === id"
            " && window._testApi.openTabs().some(t => t.id === id && t.isRunning)",
            arg=tab,
            timeout=15000,
        )
        records = [t for t in page.evaluate("window._testApi.openTabs()") if t["id"] == tab]
        assert len(records) == 1, records
        assert records[0]["isRunning"] is True
        # Tab titles are shortened with an ellipsis; the visible part is
        # the prompt's beginning.
        label = records[0]["title"]
        assert PROMPT.startswith(label.rstrip("\u2026")), label
        row = page.locator("#history-list .sidebar-item.running-item", has_text=PROMPT)
        group = row.locator("xpath=ancestor::*[contains(@class, 'history-chat-group')]")
        # The chat's task runs on screen, so the list unfolds the chat's
        # panel for it, still without a click: the header carries the
        # running spinner and the task's row underneath its own, and
        # both are marked as the running task on screen.
        group.locator(".history-chat-header .history-chat-status.status-spinner").wait_for(
            timeout=15000,
        )
        row.locator("> .sidebar-item-running.status-spinner").wait_for(timeout=15000)
        fold = group.locator(".history-chat-header > .history-chat-collapse")
        assert fold.get_attribute("aria-expanded") == "true"
        expect(page.locator(ON_SCREEN_RUNNING_ROW)).to_have_count(1)
        assert row.count() == 1
        assert row.get_attribute("data-category") == "running"
        assert row.locator("> .sidebar-item-running.status-spinner").is_visible()
        assert row.locator(".status-tick").count() == 0
        # The label ("Running 5s", "Running 1m 5s" past a minute)
        # floors the elapsed seconds and refreshes once a second, so it
        # is read together with the browser clock and retried: within
        # one tick it must equal floor(now - startTs) or the previous
        # second (a label about to refresh).  A timer rebased on a stamp
        # a second or more late never satisfies this; the exact wire
        # assertions above cover smaller drifts.
        page.wait_for_function(
            "(startTs) => {"
            "  const m = /^Running (?:(\\d+)m )?(\\d+)s$/.exec("
            "    document.getElementById('status-text').textContent);"
            "  if (!m) return false;"
            "  const shown = 60 * Number(m[1] || 0) + Number(m[2]);"
            "  const want = Math.floor((Date.now() - startTs) / 1000);"
            "  return want - shown <= 1 && shown <= want;"
            "}",
            arg=start_ts,
            timeout=15000,
        )

        # 3. The task ends: the already-connected remote client drops the
        #    spinner and shows the tick; the local client sees the task stop too.
        held.release.set()
        local.wait_for_status(running=False)
        page.wait_for_function(
            "(id) => window._testApi.openTabs().some(t => t.id === id && !t.isRunning)",
            arg=tab,
            timeout=15000,
        )
        done_row = page.locator("#history-list .sidebar-item", has_text=PROMPT)
        done_row.locator("> .sidebar-item-completed.status-tick").wait_for(timeout=15000)
        assert done_row.count() == 1
        assert done_row.get_attribute("data-category") == "completed"
        assert done_row.locator(".status-spinner").count() == 0
        assert page.locator("#history-list .status-spinner").count() == 0
        # The finished task is still the one on screen: its row keeps
        # the highlight, and nothing says "running" any more.
        expect(done_row).to_have_class(re.compile(r"\bhistory-active-task\b"))
        expect(page.locator("#history-list .history-active-running")).to_have_count(0)

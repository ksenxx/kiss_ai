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
headless Chromium.  Only the executor LLM loop (``KISSAgent.run``) is
replaced, by a function that blocks until the test releases it, so the
task stays running exactly as long as the test needs.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, cast

import pytest
from playwright.sync_api import Browser, BrowserContext, expect, sync_playwright
from websockets.asyncio.client import connect

from kiss.agents.sorcar import local_endpoint
from kiss.core.kiss_agent import KISSAgent
from kiss.tests.server.conftest import no_verify_ssl
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture)
)

PROMPT = "long running task for the remote-connect spinner check"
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


class BlockingExecutor:
    """Replaces the executor LLM loop with one that waits to be released."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self._original = KISSAgent.run

    def install(self) -> None:
        """Swap ``KISSAgent.run`` for the blocking stub."""
        executor = self

        def stub_run(self_agent: Any, **kwargs: Any) -> str:
            if kwargs.get("is_agentic") is False:
                return ""  # follow-up proposer and other one-shot sessions
            arguments = dict(kwargs.get("arguments") or {})
            self_agent.total_tokens_used = 1
            self_agent.budget_used = 0.0001
            self_agent.step_count = 1
            if "task_description" not in arguments:
                return "result: prior progress\n"
            executor.entered.set()
            executor.release.wait(timeout=120)
            raw = "success: true\nis_continue: false\nsummary: agent ok\n"
            kwargs["printer"].print(
                raw, type="result", step_count=1, total_tokens=1, cost="$0.0001",
            )
            return raw

        cast(Any, KISSAgent).run = stub_run

    def restore(self) -> None:
        """Release the task if still blocked and put the real loop back."""
        self.release.set()
        cast(Any, KISSAgent).run = self._original


class LocalClient:
    """The same-machine side: a local-endpoint connection that starts the task."""

    def __init__(self, harness: ExplorerHarness) -> None:
        self.tab_id = f"local-{uuid.uuid4().hex[:8]}"
        self.ws = local_endpoint.connect(
            Path(harness.tmpdir) / "sorcar-local.json", open_timeout=60,
        )
        self.work_dir = str(harness.work_dir)

    def start_task(self) -> dict[str, Any]:
        """Send ``ready`` + ``run`` and return the ``status running:true`` event."""
        self.ws.send(json.dumps({"type": "ready", "tabId": self.tab_id}))
        self.ws.send(json.dumps({
            "type": "run",
            "prompt": PROMPT,
            "tabId": self.tab_id,
            "taskId": uuid.uuid4().hex,
            "workDir": self.work_dir,
            "model": "",
            "useWorktree": False,
            "useWebTools": False,
            "autoCommit": False,
        }))
        return self.wait_for_status(running=True)

    def wait_for_status(self, *, running: bool, timeout: float = 60) -> dict[str, Any]:
        """Read events until this tab's ``status`` with the given flag."""
        deadline = time.monotonic() + timeout
        while True:
            remaining = max(0.1, deadline - time.monotonic())
            event: dict[str, Any] = json.loads(self.ws.recv(timeout=remaining))
            if (
                event.get("type") == "status"
                and event.get("tabId") == self.tab_id
                and bool(event.get("running")) is running
            ):
                return event

    def close(self) -> None:
        """Close the local connection."""
        self.ws.close()


async def _remote_ready_replies(
    harness: ExplorerHarness, tab_id: str,
) -> list[dict[str, Any]]:
    """Connect a fresh remote client, send ``ready`` for *tab_id*, drain the replies."""
    async with connect(harness.ws_url, ssl=no_verify_ssl()) as ws:
        await ws.send(json.dumps({"type": "auth", "password": ""}))
        while json.loads(await asyncio.wait_for(ws.recv(), 30)).get("type") != "auth_ok":
            pass
        await ws.send(json.dumps({"type": "ready", "tabId": tab_id}))
        events: list[dict[str, Any]] = []
        while True:
            try:
                events.append(json.loads(await asyncio.wait_for(ws.recv(), 2)))
            except TimeoutError:
                return events


def _assert_ready_replay(
    events: list[dict[str, Any]], tab: str, start_ts: int, *, deferred: bool,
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
            i for i, e in enumerate(events)
            if e.get("type") == "tabs_state"
            and any(t.get("tabId") == tab for t in e.get("tabs", []))
        ),
        None,
    )
    assert snapshot_index is not None, f"no tabs_state with {tab}; got {types}"
    statuses = [
        (i, e) for i, e in enumerate(events)
        if e.get("type") == "status" and e.get("tabId") == tab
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
    replays = [
        e for e in events
        if e.get("type") == "task_events" and e.get("tabId") == tab
    ]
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
    settings = next(
        e for e in replay["events"] if e.get("type") == "task_settings"
    )
    assert settings["settings"]["start_ts"] == start_ts


def test_remote_client_opened_mid_run_gets_status_replay_and_spinner(
    browser: Browser, harness: ExplorerHarness,
) -> None:
    """Wire replay and rendered spinner for a client that connects mid-task."""
    executor = BlockingExecutor()
    local: LocalClient | None = None
    context: BrowserContext | None = None
    try:
        executor.install()
        local = LocalClient(harness)
        started = local.start_task()
        assert executor.entered.wait(timeout=60), "the task's executor never ran"
        tab = local.tab_id
        start_ts = int(started["startTs"])

        # 1. Wire level: what a fresh remote client's ``ready`` gets,
        #    looking at the running tab and looking at another one.
        _assert_ready_replay(
            harness.run(_remote_ready_replies(harness, tab)), tab, start_ts,
            deferred=False,
        )
        _assert_ready_replay(
            harness.run(_remote_ready_replies(harness, "remote-fresh-tab")),
            tab, start_ts, deferred=True,
        )

        # 2. Rendered: the real remote page (fresh context, no saved
        #    tabs) shows the running chat right after boot, without any
        #    interaction, and its timer counts from the task's real
        #    start.  There is no row of chat tabs: the chat is the one
        #    on screen (``_testApi``: running, titled by the prompt) and
        #    its spinner is the one on its chat's header in the Chats
        #    panel, open by default on the desktop remote page.
        context = browser.new_context(
            ignore_https_errors=True, viewport={"width": 1280, "height": 900},
            service_workers="block",
        )
        page = context.new_page()
        page.goto(harness.base_url + "/")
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
        # The label floors the elapsed seconds and refreshes once a
        # second, so it is read together with the browser clock and
        # retried: within one tick it must equal floor(now - startTs)
        # or the previous second (a label about to refresh).  A timer
        # rebased on a stamp a second or more late never satisfies
        # this; the exact wire assertions above cover smaller drifts.
        page.wait_for_function(
            "(startTs) => {"
            "  const m = /^Running (\\d+)s$/.exec("
            "    document.getElementById('status-text').textContent);"
            "  if (!m) return false;"
            "  const want = Math.floor((Date.now() - startTs) / 1000);"
            "  return want - Number(m[1]) <= 1 && Number(m[1]) <= want;"
            "}",
            arg=start_ts,
            timeout=15000,
        )

        # 3. The task ends: the already-connected remote client drops the
        #    spinner and shows the tick; the local client sees the task stop too.
        executor.release.set()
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
    finally:
        executor.restore()
        if local is not None:
            local.close()
        if context is not None:
            context.close()

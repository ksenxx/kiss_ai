# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What the side panel asks its daemon and what the daemon answers, in a real browser.

``test_meta_panel_sections.py`` lays the side panel out on a page that a
static file server delivers and paints with data of its own: nothing
answers that page.  The round trips are checked here: a daemon in a
process of its own (``start_remote_daemon``) on a disposable KISS home
serves its page to Chromium, the page's transport is the one it ships
with, and the tests read the WebSocket frames as Playwright reports
them, what the page shows once the daemon answered, and what the daemon
stored.  No test delivers a message to the page or keeps one from it.

A task the page launches runs on a scripted model server of this
process: the daemon's default model is one its home's
``MY_MODELS.json`` registers at that server, and the daemon gets no
API key, so no test reaches a vendor.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psutil
import pytest
from playwright.sync_api import Browser, BrowserType, Locator, Page, WebSocket, sync_playwright

from kiss.agents.sorcar.local_endpoint import bundle_frames
from kiss.agents.sorcar.task_metadata import ALL_TAGS
from kiss.tests.agents.sorcar.local_model_server import StreamingHandler, finish_body, serve
from kiss.tests.conftest import goto_retrying_network_change, mark_version_seen
from kiss.tests.remote_daemon import MARKING_REBOOT, RemoteDaemon, start_remote_daemon
from kiss.tests.webapp.test_meta_panel_sections import (
    _APP_WINDOW_JS,
    _FOCUSED_LABEL_JS,
    _open_app,
)
from kiss.tests.webapp.test_mobile_swipe_screens import (
    _swipe_left,
    _swipe_right,
    _touch_session,
    _wait_screen,
)
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA

_CHAT = "chat-tags"
_TASK = "Compare the two parsers"
_TAGS = ["work", "coding", "testing"]
# The daemon's default model, which no catalog lists, and all its answer to a task.
_MODEL = "side-panel-standin"
_ANSWER = "Nothing was connected."
# Registers the model named by the first argument at the endpoint in the second.
_REGISTER_MODEL = (
    "import sys; from kiss.core.models import model_info; "
    "sys.exit(model_info.save_custom_model(sys.argv[1], endpoint=sys.argv[2], api_key='k'))"
)

# Replaces the cron jobs of the process's KISS home with the JSON list in the first argument.
_SAVE_JOBS = (
    "import json, sys; from kiss.agents.sorcar import cron_agent; "
    "cron_agent.save_jobs(json.loads(sys.argv[1]))"
)
# The job that makes Telegram's default account take tasks from the chat -1.
_GATEWAY = {
    "id": "gw", "name": "Telegram tasks", "schedule": "every 1m",
    "command": "kiss-telegram --channel=-1 --quiet",
}

_DESKTOP: dict[str, Any] = {"viewport": {"width": 1400, "height": 900}}
_PHONE: dict[str, Any] = {
    "viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True,
    "user_agent": _IPHONE_UA,
}

# The Tags row: its chips, the names its menu offers, whether its
# controls are locked, and where the keyboard is.
_TAGS_ROW_JS = """
() => {
  const row = document.getElementById('meta-tags');
  const add = row.querySelector('.meta-tag-add');
  return {
    chips: [...row.querySelectorAll('.meta-tag')].map(c => c.firstChild.data),
    options: add ? [...add.options].map(o => o.textContent) : null,
    locked: add ? add.disabled : null,
    active: document.activeElement.tagName,
  };
}
"""

# Keeps the chips and the lock of every repaint of the Tags row from
# here on in window.__tagRows.  It only reads the row.
_KEEP_TAG_ROWS_JS = """
() => {
  const row = document.getElementById('meta-tags');
  window.__tagRows = [];
  new MutationObserver(() => {
    const add = row.querySelector('.meta-tag-add');
    window.__tagRows.push([
      [...row.querySelectorAll('.meta-tag')].map(c => c.firstChild.data),
      add ? add.disabled : null,
    ]);
  }).observe(row, {childList: true});
}
"""


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    """One headless Chromium for the module, which accepts the daemon's certificate.

    ``--ignore-certificate-errors`` accepts the self-signed certificate
    in the network stack.  With a context's ``ignore_https_errors``
    alone every request fails on it once and is restarted, and a page
    load ran out of restarts (``net::ERR_TOO_MANY_RETRIES``) in two of
    the first three loads of this module.
    """
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(args=["--ignore-certificate-errors"])
        try:
            yield chromium
        finally:
            chromium.close()


class Frames:
    """The JSON frames one page sent and received on its unmodified WebSocket.

    Frames the daemon sent in one bundle (``bundle_frames``) count one by one.
    """

    def __init__(self, page: Page) -> None:
        self.page = page
        self.sent: list[dict[str, Any]] = []
        self.received: list[dict[str, Any]] = []
        # Both, in the order they crossed the socket.
        self.crossed: list[dict[str, Any]] = []
        page.on("websocket", self._observe)

    def _observe(self, socket: WebSocket) -> None:
        socket.on("framesent", functools.partial(self._record, self.sent))
        socket.on("framereceived", functools.partial(self._record, self.received))

    def _record(self, frames: list[dict[str, Any]], payload: str | bytes) -> None:
        for text in bundle_frames(payload):
            try:
                frame = json.loads(text)
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(frame, dict):
                frames.append(frame)
                self.crossed.append(frame)

    def wait(
        self, frames: list[dict[str, Any]], since: int, *, nth: int = 1, **fields: Any,
    ) -> dict[str, Any]:
        """Wait at most 30 seconds for the *nth* frame with *fields* among ``frames[since:]``.

        Args:
            frames: ``self.sent`` or ``self.received``.
            since: How many frames of that list are older than the awaited one.
            nth: Which of the frames with *fields* is awaited, 1 for the first.
            fields: What the frame holds, e.g. ``type="taskTags"``.

        Returns:
            That frame.
        """
        deadline = time.monotonic() + 30
        while True:
            found = [
                frame for frame in frames[since:]
                if all(frame.get(key) == value for key, value in fields.items())
            ]
            if len(found) >= nth:
                return found[nth - 1]
            assert time.monotonic() < deadline, (fields, [f.get("type") for f in frames[since:]])
            self.page.wait_for_timeout(25)


class Link:
    """A loopback TCP relay to a daemon's port, whose connections a test can cut.

    The network between a page and its daemon: a page of
    :attr:`browser` reaches the daemon through it, byte for byte, and a
    cut is an outage that the daemon's process survives.  The page is
    opened at the daemon's own address and its Chromium is sent to the
    relay for that port: to a daemon without a password a page at the
    relay's port is one of another site, whose WebSocket it refuses.
    """

    def __init__(self, port: int, chromium: BrowserType) -> None:
        self._daemon = ("127.0.0.1", port)
        self._ends: list[socket.socket] = []  # every relayed connection's two sockets
        self._ends_lock = threading.Lock()
        self._server = socket.create_server(("127.0.0.1", 0))
        self._acceptor = threading.Thread(target=self._accept, daemon=True)
        self._acceptor.start()
        route = f"MAP 127.0.0.1:{port} 127.0.0.1:{self._server.getsockname()[1]}"
        try:
            self.browser = chromium.launch(
                args=["--ignore-certificate-errors", f"--host-resolver-rules={route}"],
            )
        except BaseException:
            self._stop_relaying()
            raise

    def _accept(self) -> None:
        while True:
            try:
                page, _peer = self._server.accept()
            except OSError:  # closed
                return
            daemon = socket.create_connection(self._daemon, timeout=30)
            daemon.settimeout(None)
            with self._ends_lock:
                self._ends += (page, daemon)
            for source, sink in ((page, daemon), (daemon, page)):
                threading.Thread(target=self._pump, args=(source, sink), daemon=True).start()

    @staticmethod
    def _pump(source: socket.socket, sink: socket.socket) -> None:
        """Copy *source* to *sink* until one of them ends, then end both."""
        try:
            while data := source.recv(65536):
                sink.sendall(data)
        except OSError:
            pass
        finally:
            Link._hang_up(source)
            Link._hang_up(sink)

    @staticmethod
    def _hang_up(end: socket.socket) -> None:
        """Shut *end* down, which wakes the pump that reads it, and close it."""
        with contextlib.suppress(OSError):
            end.shutdown(socket.SHUT_RDWR)
        end.close()

    def cut(self) -> None:
        """End every connection relayed so far; a later one is relayed like the first."""
        with self._ends_lock:
            ends, self._ends = self._ends, []
        for end in ends:
            self._hang_up(end)

    def close(self) -> None:
        """Close the browser and stop relaying: no connection is accepted and none is left."""
        try:
            self.browser.close()
        finally:
            self._stop_relaying()

    def _stop_relaying(self) -> None:
        # Linux wakes a thread blocked in accept() when the listening socket
        # is shut down, not when it is closed; BSD refuses the shutdown and
        # wakes it on the close.
        with contextlib.suppress(OSError):
            self._server.shutdown(socket.SHUT_RDWR)
        self._server.close()
        self._acceptor.join(10)
        self.cut()
        assert not self._acceptor.is_alive(), "the relay still accepts connections"


def stored_tags(home: Path, task_id: str) -> str:
    """Read the tags the daemon stored for a task, with a connection of this process."""
    with contextlib.closing(sqlite3.connect(home / "history.db")) as db:
        row = db.execute("SELECT tags FROM task_history WHERE id = ?", (task_id,)).fetchone()
    assert row is not None, task_id
    return str(row[0])


def run_in_home(home: Path, code: str, *arguments: str) -> None:
    """Run the Python *code* with *arguments* in a process whose ``KISS_HOME`` is *home*.

    A writer of the product keeps its files under the KISS home it was
    imported for, and this process imported it for the suite's home.
    """
    done = subprocess.run(
        [sys.executable, "-c", code, *arguments],
        env={**os.environ, "KISS_HOME": str(home)}, capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 0, done.stderr


def register_model(home: Path, endpoint: str) -> None:
    """Register :data:`_MODEL` at *endpoint* in the ``MY_MODELS.json`` of the KISS home *home*,
    with the product's own writer."""
    run_in_home(home, _REGISTER_MODEL, _MODEL, endpoint)


def connect_telegram_for_tasks(home: Path) -> None:
    """Sign Telegram's account ``default`` in on the KISS home *home* and schedule its gateway.

    Both are files of that home alone: a bot token that nothing sends
    anywhere (the daemon's probe reads that the file holds one), and a
    job of the cron store that the daemon lists and never runs (its
    scheduler is off).
    """
    folder = home / "third_party_agents" / "telegram"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"bot_token": "7000:AAdefault"}))
    run_in_home(home, _SAVE_JOBS, json.dumps([_GATEWAY]))


def _is_probe(process: psutil.Process) -> bool:
    """Whether *process* is a daemon's probe of the apps' sign-ins (``auth_status``)."""
    try:
        return any("auth_status" in word for word in process.cmdline())
    except psutil.Error:  # it ended meanwhile
        return False


def _stopped(process: psutil.Process, deadline: float) -> bool:
    """Stop *process*, and tell whether it is stopped now: one that ended first is not.

    The signal is taken a moment after it is sent, by a process that
    is not ending; the one or the other is waited for until *deadline*.
    """
    try:
        process.suspend()
        while (status := process.status()) not in (psutil.STATUS_STOPPED, psutil.STATUS_ZOMBIE):
            assert time.monotonic() < deadline, f"the probe neither stops nor ends: {status}"
            time.sleep(0.001)
    except psutil.NoSuchProcess:
        return False
    return status == psutil.STATUS_STOPPED


def hold_the_probe(
    started: RemoteDaemon, frames: Frames, received: int,
) -> psutil.Process | None:
    """Stop the probe of its apps' sign-ins that the daemon *started* runs, and return it.

    The daemon answers the check the probe is for once the probe goes
    on (``resume()``), not before: what a test does meanwhile comes
    before that answer, however long it takes.

    The probe runs for about a second and is looked for every 10 ms.
    A test that got to look only after it ended cannot hold that check
    any more: ``None`` is returned once the page was sent, among
    ``frames.received[received:]``, the answer to a check asked for
    with ``refresh`` (the answer repeats it, a poll's says ``false``)
    with no probe stopped, and the test asks for another check.  The
    one or the other is waited for at most 30 seconds.
    """
    deadline = time.monotonic() + 30
    while True:
        for process in psutil.Process(started.pid).children(recursive=True):
            if _is_probe(process) and _stopped(process, deadline):
                return process
        if any(
            frame.get("type") == "appsStatus" and frame.get("refresh")
            for frame in frames.received[received:]
        ):
            return None
        assert time.monotonic() < deadline, "the daemon never probed its apps"
        frames.page.wait_for_timeout(10)


@pytest.fixture
def private_features() -> str:
    """The daemon's ``KISS_SINGULARITY``: "0", the released product alone.

    The suite of the private features runs this module's cases against
    a daemon that has them, with a fixture of this name that says "1".
    """
    return "0"


@pytest.fixture
def daemon(
    tmp_path: Path, private_features: str,
) -> Iterator[tuple[RemoteDaemon, list[dict[str, Any]]]]:
    """A daemon on a disposable home, and the requests its model received.

    Its history holds one finished task with three tags.  Its default
    model is a server of this process that ends every task at once,
    with no classifier and no commit around the task; the vendor keys
    of this environment are blank for it.
    """
    home = tmp_path / "kiss-home"
    home.mkdir()
    keys = {name: "" for name in os.environ if name.endswith("_API_KEY")}
    with serve([finish_body(_ANSWER)], StreamingHandler) as (endpoint, asked):
        register_model(home, endpoint)
        started = start_remote_daemon(
            home, scheduler=False,
            config={"last_model": _MODEL, "classify_tasks": False, "auto_commit_mode": False,
                    "max_budget": 100},
            env={**keys, "HOME": str(home), "KISS_SINGULARITY": private_features,
                 "KISS_REBOOT_COMMAND": MARKING_REBOOT},
            seed=[{"chat_id": _CHAT, "task": _TASK, "result": "Both parsers agree",
                   "end_ts": int(time.time() * 1000)}],
        )
        try:
            with contextlib.closing(sqlite3.connect(home / "history.db")) as db, db:
                db.execute(
                    "UPDATE task_history SET tags = ?, tags_edited = 1 WHERE id = ?",
                    (",".join(_TAGS), started.task_ids[f"{_CHAT}/{_TASK}"]),
                )
            yield started, asked
        finally:
            started.stop()


def open_side_panel(browser: Browser, url: str, *, phone: bool = False) -> tuple[Page, Frames]:
    """Open the daemon's own page and wait until the daemon answered it with its settings.

    Args:
        browser: The Chromium the page opens in.
        url: The daemon's address.
        phone: True for a 390 x 844 touch screen that says it is an iPhone,
            False for a 1400 x 900 window with a mouse.

    Returns:
        The page and its frames.  Closing the page ends its context.
    """
    page = browser.new_page(ignore_https_errors=True, **(_PHONE if phone else _DESKTOP))
    try:
        frames = Frames(page)
        page.add_init_script("localStorage.setItem('kiss-swipe-hint-dismissed', '1');")
        mark_version_seen(page)
        goto_retrying_network_change(page, url + "/")
        frames.wait(frames.received, 0, type="configData")
    except BaseException:
        page.close()
        raise
    return page, frames


def _open_seeded_chat(page: Page, task_id: str, *, phone: bool) -> None:
    """Open the seeded chat from the Chats list and unfold its Task Info line.

    The line is unfolded once it names the task: the transcript the
    daemon replays is on screen then, and its line stays as unfolded.

    On the desktop the composer takes the keyboard when a chat comes on
    screen and again 100 and 300 ms later (``focusInputWithRetry`` in
    main.js), from any button that holds it then: the keys a test
    presses do not race with that once the composer has the focus and
    a later 400 ms timer of the page has fired.  A phone's composer is
    never focused by code, and its chats are a right swipe away.
    """
    chat = page.locator("#history-list .history-chat-title").first
    header = page.locator("#output > .task-panel + #task-info > .tc-h")
    names_task = (
        "id => document.getElementById('meta-task-id').textContent.includes(id.slice(0, 6))"
    )
    if phone:
        _swipe_right(_touch_session(page), rest=True)
        _wait_screen(page, "chats")
        chat.tap()
        page.wait_for_function(names_task, arg=task_id, timeout=30000)
        header.tap()
    else:
        chat.click()
        page.wait_for_function(names_task, arg=task_id, timeout=30000)
        page.wait_for_function(
            "document.activeElement === document.getElementById('task-input')", timeout=30000,
        )
        page.evaluate("() => new Promise(resolve => setTimeout(resolve, 400))")
        header.click()
    page.wait_for_function(
        "n => document.querySelectorAll('#meta-tags .meta-tag').length === n",
        arg=len(_TAGS), timeout=30000,
    )


def _wait_for_row(page: Page, chips: list[str]) -> dict[str, Any]:
    """Wait until the Tags row shows *chips* with its controls unlocked, and return it."""
    page.wait_for_function(
        f"chips => {{ const row = ({_TAGS_ROW_JS})(); return !row.locked && "
        "JSON.stringify(row.chips) === JSON.stringify(chips); }",
        arg=chips, timeout=30000,
    )
    row: dict[str, Any] = page.evaluate(_TAGS_ROW_JS)
    return row


@pytest.mark.parametrize("phone", [False, True], ids=["desktop", "phone"])
def test_the_tags_row_reads_and_saves_the_tags_through_the_daemon(
    browser: Browser, daemon: tuple[RemoteDaemon, list[dict[str, Any]]], phone: bool,
) -> None:
    """The Tags row of a finished task shows the tags the daemon stores,
    and an edit by keyboard (a finger on a phone) and one from the menu
    each reach the daemon as the tags to store and the tags they replace,
    lock the row until the daemon answers, and end with the answered
    tags in the row and in the daemon's store."""
    started, _ = daemon
    task_id = started.task_ids[f"{_CHAT}/{_TASK}"]
    page, frames = open_side_panel(browser, started.url, phone=phone)
    try:
        _open_seeded_chat(page, task_id, phone=phone)
        assert frames.wait(frames.sent, 0, type="getTaskTags") == {
            "type": "getTaskTags", "taskId": task_id,
        }
        answer = frames.wait(frames.received, 0, type="taskTags")
        assert [answer[key] for key in ("taskId", "tags", "allTags", "editable")] == [
            task_id, _TAGS, list(ALL_TAGS), True,
        ], answer
        row = _wait_for_row(page, _TAGS)
        rest = [name for name in ALL_TAGS if name not in _TAGS]
        assert row["options"] == ["+ Add tag", *rest], row

        page.evaluate(_KEEP_TAG_ROWS_JS)
        sent, received = len(frames.sent), len(frames.received)
        if phone:
            page.locator(".meta-tag-remove[data-tag='coding']").tap()
        else:
            # Tab from the Task id reaches the first chip's button.
            page.locator("#meta-task-id").focus()
            page.keyboard.press("Tab")
            page.keyboard.press("Tab")
            page.keyboard.press("Enter")
        assert frames.wait(frames.sent, sent, type="setTaskTags") == {
            "type": "setTaskTags", "taskId": task_id,
            "tags": ["work", "testing"], "expectedTags": _TAGS,
        }
        # The page reads the tags again after every change of the history
        # (the daemon's tasks_updated), so an answer is told by its tags.
        answer = frames.wait(
            frames.received, received, type="taskTags", taskId=task_id, tags=["work", "testing"],
        )
        assert answer["editable"] is True, answer
        row = _wait_for_row(page, ["work", "testing"])
        saves = [f for f in frames.sent[sent:] if f.get("type") == "setTaskTags"]
        assert [(f["taskId"], f["tags"]) for f in saves] == [(task_id, ["work", "testing"])]
        # The row kept its chips, locked, until the daemon answered.
        painted = page.evaluate("window.__tagRows")
        assert painted[0] == [_TAGS, True] and len(painted) > 1, painted
        assert all(later == [["work", "testing"], False] for later in painted[1:]), painted
        assert stored_tags(started.home, task_id) == "work,testing"
        # The keyboard edit gets the focus back, on the select; a tap leaves none there.
        assert row["active"] == ("BODY" if phone else "SELECT"), row

        sent, received = len(frames.sent), len(frames.received)
        page.select_option("#meta-tags .meta-tag-add", "review")
        assert frames.wait(frames.sent, sent, type="setTaskTags") == {
            "type": "setTaskTags", "taskId": task_id,
            "tags": ["work", "testing", "review"], "expectedTags": ["work", "testing"],
        }
        frames.wait(
            frames.received, received, type="taskTags", taskId=task_id,
            tags=["work", "testing", "review"],
        )
        _wait_for_row(page, ["work", "testing", "review"])
        saves = [f for f in frames.sent[sent:] if f.get("type") == "setTaskTags"]
        assert [(f["taskId"], f["tags"]) for f in saves] == [
            (task_id, ["work", "testing", "review"]),
        ]
        assert stored_tags(started.home, task_id) == "work,testing,review"
    finally:
        page.close()


# What the side panel's Connectors, Schedule, Spend and Machines ask a
# daemon they just reached, each once, and the answer each gets.
_ASKED_ONCE = {
    "getCronJobs": "cronJobs", "getAppsStatus": "appsStatus",
    "getSpendReport": "spendReport", "getMachines": "machines",
}

_CONNECT_WORK = (
    'Connect the account "work" of my Slack app: authenticate the "slack" third-party agent '
    '(run_agent with agent "slack" and options {"workspace": "work"}).'
)
# The task of the account `default` names no account.
_CONNECT_DEFAULT = (
    'Connect my Slack app: authenticate the "slack" third-party agent '
    '(run_agent with agent "slack").'
)

# The open chats once the chat with the given id is the only one and idle (else null).
# The Connectors app is a tab of its own beside them.
_ONLY_IDLE_CHAT_JS = """
chat => {
  const chats = window._testApi.openTabs().filter(tab => !tab.isContentTab);
  return chats.length === 1 && chats[0].id === chat && !chats[0].isRunning ? chats : null;
}
"""

# Keeps, in window.__accountRows, the accounts that the open window of
# an app lists: the ones it lists now, then the ones it lists after
# each change of them.
_KEEP_ACCOUNT_ROWS_JS = """
() => {
  const listed = () => Array.from(
    document.querySelectorAll('.app-accounts-window .app-account'), row => row.dataset.rowKey);
  window.__accountRows = [listed()];
  new MutationObserver(() => {
    const now = listed();
    if (String(now) !== String(window.__accountRows.at(-1))) window.__accountRows.push(now);
  }).observe(document.getElementById('meta-apps-list'), {childList: true, subtree: true});
}
"""


def test_the_side_panel_asks_a_daemon_it_reached_once_and_launches_a_connect_task(
    browser: Browser, daemon: tuple[RemoteDaemon, list[dict[str, Any]]],
) -> None:
    """A page that reached its daemon asks for the schedule, the
    connectors, the spend and the machines once each, and shows Slack
    as the daemon reports it: not connected, no account.  "Add account"
    there, with the name "work", opens a new chat in place of the idle
    one, the only chat open, and submits the connect task of that
    account in it; the daemon runs the task for that chat on its model,
    whose answer ends the run and is what the chat shows.  The window
    lists the account while its task is at work, and no more once the
    daemon, asked what came of the task, has answered: nothing was
    connected.  "Add account" again offers the name `default`, which
    no account has: Enter submits the task of that account, which
    names none, in a chat of its own, and the daemon runs it too.
    """
    started, asked_model = daemon
    page, frames = open_side_panel(browser, started.url)
    try:
        answers = {
            request: frames.wait(frames.received, 0, type=answer)
            for request, answer in _ASKED_ONCE.items()
        }
        asked = [frame.get("type") for frame in frames.sent]
        assert [asked.count(request) for request in _ASKED_ONCE] == [1, 1, 1, 1], asked
        slack = next(app for app in answers["getAppsStatus"]["apps"] if app["name"] == "slack")
        assert (slack["authenticated"], slack["accounts"]) == (False, []), slack
        idle = page.evaluate("() => window._testApi.getActiveTabId()")
        tabs = page.evaluate("() => window._testApi.openTabs()")
        assert [tab["id"] for tab in tabs] == [idle], tabs

        # The tiles are in the Connectors app, which a tile of the side
        # panel's launcher opens in a tab of its own.
        _open_app(page, "connectors")
        sent, received = len(frames.sent), len(frames.received)
        page.locator('.app-tile.disconnected[data-app="slack"] button').click()
        page.evaluate(_KEEP_ACCOUNT_ROWS_JS)
        page.locator(".app-accounts-add").click()
        page.locator(".app-accounts-window input[name='account']").fill("work")
        page.keyboard.press("Enter")
        submit = frames.wait(frames.sent, sent, type="submit")
        chat = submit["tabId"]
        assert chat != idle and submit["prompt"].startswith(_CONNECT_WORK), submit
        launch = [
            (frame["type"], frame["tabId"]) for frame in frames.sent[sent:]
            if frame.get("type") in ("openTab", "newChat", "submit")
        ]
        assert launch == [("openTab", chat), ("newChat", chat), ("submit", chat)], launch

        result = frames.wait(frames.received, received, type="result", tabId=chat)
        assert result["success"] is True and _ANSWER in result["text"], result
        frames.wait(frames.received, received, type="status", tabId=chat, running=False)
        runs = [
            frame["running"] for frame in frames.received[received:]
            if frame.get("type") == "status" and frame.get("tabId") == chat
        ]
        assert runs[0] is True and runs[-1] is False, runs
        assert asked_model, "the task never reached the daemon's model"
        # The new chat took the idle one's place and shows the daemon's answer.
        tabs = page.wait_for_function(_ONLY_IDLE_CHAT_JS, arg=chat, timeout=30000).json_value()
        assert not tabs[0]["isSubagentTab"] and not tabs[0]["isContentTab"], tabs
        page.wait_for_function(
            "text => document.getElementById('output').innerText.includes(text)",
            arg=_ANSWER, timeout=30000,
        )
        # The row of the account came with the task and went once the daemon had
        # answered what the page asked as the task ended: a look for the row here
        # finds it or not, by which of the two, the look or the answer, is first.
        page.wait_for_function("() => window.__accountRows.length === 3")
        assert page.evaluate("window.__accountRows") == [[], ["work"], []]

        sent, received = len(frames.sent), len(frames.received)
        page.locator(".app-accounts-add").click()
        assert page.evaluate(_APP_WINDOW_JS)["form"] == [
            "default", 'It will be called "default".', False,
        ]
        page.keyboard.press("Enter")
        submit = frames.wait(frames.sent, sent, type="submit")
        assert submit["tabId"] not in (idle, chat), submit
        assert submit["prompt"].startswith(_CONNECT_DEFAULT), submit
        result = frames.wait(frames.received, received, type="result", tabId=submit["tabId"])
        assert result["success"] is True and _ANSWER in result["text"], result
        # This chat is on screen, and once its task ended it is the only one open.
        assert page.evaluate("() => window._testApi.getActiveTabId()") == submit["tabId"]
        tabs = page.wait_for_function(
            _ONLY_IDLE_CHAT_JS, arg=submit["tabId"], timeout=30000,
        ).json_value()
        assert not tabs[0]["isSubagentTab"] and not tabs[0]["isContentTab"], tabs
        page.wait_for_function("() => window.__accountRows.length === 5")
        assert page.evaluate("window.__accountRows") == [[], ["work"], [], ["default"], []]
    finally:
        page.close()


# Keeps what the Connectors subpanel shows from here on, and only reads
# it: in window.__appsLines every text its status line gets, and in
# window.__appsReplies, for every `appsStatus` the page is sent, the
# action that reply answers with the status line, whether that line
# tells of a failure, whether the refresh button turns, and the rows of
# the open window, all as main.js painted them for the reply (its
# listener is the older one, so it runs first).
_KEEP_APPS_JS = """
() => {
  const status = document.getElementById('meta-apps-status');
  window.__appsLines = [];
  new MutationObserver(() => window.__appsLines.push(status.textContent)).observe(
    status, {childList: true, characterData: true, subtree: true});
  window.__appsReplies = [];
  window.addEventListener('message', ev => {
    if (!ev.data || ev.data.type !== 'appsStatus') return;
    window.__appsReplies.push({
      action: ev.data.action || '',
      status: status.textContent,
      failed: status.classList.contains('is-error'),
      turning: getComputedStyle(
        document.querySelector('#meta-apps-refresh svg')).animationName !== 'none',
      rows: (APP_WINDOW)().rows,
    });
  });
}
""".replace("APP_WINDOW", _APP_WINDOW_JS.strip())

# Whether the page was sent the reply to an app action of the given name.
_ANSWERED_JS = "action => window.__appsReplies.some(reply => reply.action === action)"


@pytest.mark.parametrize("phone", [False, True], ids=["desktop", "phone"])
def test_the_daemon_answers_the_buttons_of_an_accounts_row(
    browser: Browser, daemon: tuple[RemoteDaemon, list[dict[str, Any]]], phone: bool,
) -> None:
    """Telegram's default account is signed in on the daemon's home and
    takes tasks from a chat: its tile carries the badge and its row
    says so.  "Stop channel" there (under a finger on a phone, whose
    side panel is a card a swipe away) says so to the daemon, the line
    telling what is under way; the daemon removes the gateway from its
    schedule and answers: the badge is gone, the line counts the apps
    again and the account can be set up for tasks again.

    With a keyboard, on the desktop, the test goes on: the trash asks
    Delete or Cancel, the safe answer focused, and Enter
    on Delete disconnects the account.  While the daemon cannot read
    its schedule it refuses, and keeps the sign-in: the line tells of
    the action and then, in the error colour, of what the daemon
    answered, the refresh button turning and the account's buttons
    disabled until that answer, whatever a regular check answers
    meanwhile (the one the refresh button asked for, which the daemon
    was at when Delete was pressed: it answers the two in the order it
    took them).  Delete can be pressed again, and once the daemon reads
    its schedule it forgets the sign-in: the app has no account.
    """
    started, _ = daemon
    connect_telegram_for_tasks(started.home)
    page, frames = open_side_panel(browser, started.url, phone=phone)
    press = Locator.tap if phone else Locator.click
    try:
        if phone:
            _swipe_left(_touch_session(page), rest=True)
            _wait_screen(page, "info")
        apps = frames.wait(frames.received, 0, type="appsStatus")["apps"]
        telegram = next(app for app in apps if app["name"] == "telegram")
        taking = [{"name": "default", "channel": {"chats": ["-1"], "error": ""}}]
        assert (telegram["authenticated"], telegram["accounts"]) == (True, taking), telegram
        connected = sum(app["authenticated"] is True for app in apps)
        count = f"{connected} of {len(apps)} connected"
        status = page.locator("#meta-apps-status")
        tile = page.locator('.app-tile[data-app="telegram"]')
        row = page.locator(".app-accounts-window .app-account[data-row-key='default']")
        trash = "Delete the account default of Telegram"
        _open_app(page, "connectors")  # the tiles are in that app
        press(tile.locator("button"))
        assert tile.locator(".app-channel-badge").count() == 1
        assert page.evaluate(_APP_WINDOW_JS)["rows"] == [
            ["default", "takes tasks from -1", ["Stop channel", trash]],
        ]
        page.evaluate(_KEEP_APPS_JS)

        sent, received = len(frames.sent), len(frames.received)
        press(row.locator(".app-account-channel"))
        answer = frames.wait(frames.received, received, type="appsStatus", action="stopChannel")
        assert [answer[key] for key in ("app", "account", "error")] == [
            "telegram", "default", "",
        ], answer
        page.wait_for_function(_ANSWERED_JS, arg="stopChannel", timeout=30000)
        assert tile.locator(".app-channel-badge").count() == 0
        assert status.text_content() == count
        assert page.evaluate(_APP_WINDOW_JS)["rows"] == [["default", "", ["Use for tasks", trash]]]
        lines = page.evaluate("window.__appsLines")
        assert "Stopping the task channel of Telegram\u2026" in lines and lines[-1] == count, lines
        actions = [frame for frame in frames.sent[sent:] if frame["type"] == "appAction"]
        assert actions == [
            {"type": "appAction", "action": "stopChannel", "app": "telegram", "account": "default"},
        ]
        # The page asks for the schedule again, which lists the gateway no more.
        jobs = frames.wait(frames.received, frames.received.index(answer), type="cronJobs")
        assert jobs["jobs"] == [], jobs
        if phone:  # the keys that follow are a desktop's
            return

        # The job file of an earlier release, damaged: the daemon cannot
        # tell which gateways it has, and disconnects no account.
        damaged = started.home / "cron" / "jobs.json"
        damaged.parent.mkdir(exist_ok=True)
        damaged.write_text("{}")
        row.locator(".sidebar-item-delete").click()
        assert page.evaluate(_FOCUSED_LABEL_JS) == "Keep the account default of Telegram"
        asking = ["default", "", ["Use for tasks", "Delete", "Cancel"]]
        busy = ["default", "", ["Use for tasks (disabled)", "Delete (disabled)", "Cancel"]]
        delete = row.locator("button:visible", has_text="Delete")
        delete.focus()
        assert page.evaluate(_FOCUSED_LABEL_JS) == trash
        # The daemon is kept at the check, its probe stopped, until the
        # page has sent the action: the check's answer then finds the
        # action under way, however long the key takes.  A check that
        # was answered before its probe could be stopped is asked for again.
        for _ in range(5):
            sent, received = len(frames.sent), len(frames.received)
            page.locator("#meta-apps-refresh").click()
            frames.wait(frames.sent, sent, type="getAppsStatus", refresh=True)
            probe = hold_the_probe(started, frames, received)
            if probe:
                break
        else:
            raise AssertionError("the daemon answered five checks before a probe could be stopped")
        try:
            delete.press("Enter")
            frames.wait(frames.sent, sent, type="appAction")
            # Nothing is answered yet: the line tells of the action,
            # and the account's buttons are disabled.
            assert status.text_content() == "Disconnecting Telegram\u2026"
            assert page.evaluate(_APP_WINDOW_JS)["rows"] == [busy]
        finally:
            probe.resume()
        answer = frames.wait(frames.received, received, type="appsStatus", action="disconnect")
        assert "the cron job store cannot be read" in answer["error"], answer
        page.wait_for_function(_ANSWERED_JS, arg="disconnect", timeout=30000)
        replies = page.evaluate("window.__appsReplies")
        told = next(reply for reply in replies if reply["action"] == "disconnect")
        meanwhile = replies[replies.index(told) - 1]
        assert meanwhile == {
            "action": "", "status": "Disconnecting Telegram\u2026", "failed": False,
            "turning": True, "rows": [busy],
        }, meanwhile
        assert told == {
            "action": "disconnect", "status": answer["error"], "failed": True,
            "turning": False, "rows": [asking],
        }, told
        actions = [frame for frame in frames.sent[sent:] if frame["type"] == "appAction"]
        assert actions == [
            {"type": "appAction", "action": "disconnect", "app": "telegram", "account": "default"},
        ]

        damaged.unlink()
        received = len(frames.received)
        delete.click()
        answer = frames.wait(frames.received, received, type="appsStatus", action="disconnect")
        assert answer["error"] == "", answer
        page.wait_for_selector('.app-tile.disconnected[data-app="telegram"]')
        assert page.evaluate(_APP_WINDOW_JS) == {
            "title": "Telegram accounts", "rows": [], "empty": "No account is connected yet.",
            "add": True, "reason": None, "form": None,
        }
        # The grid was built anew under the pointer, whose tile the line would name.
        page.locator("#task-input").hover()
        assert status.text_content() == f"{connected - 1} of {len(apps)} connected"
        assert not (started.home / "third_party_agents" / "telegram" / "config.json").exists()
    finally:
        page.close()


# What a desktop page asks twice of a daemon it just reached.
_ASKED_TWICE = ("getHistory", "getRecommendations", "getSkills", "getPackages")


def wait_until_answered(frames: Frames, sent: int, received: int, folder: str) -> None:
    """Wait until the daemon answered all a desktop page asks it once their connection is up.

    The page's last requests of a connect are the ones that answer the
    ``tasks_updated`` at the end of the daemon's answer to ``ready``;
    the page then gets 300 ms to send more.

    Args:
        frames: The page's frames.
        sent: How many frames the page sent before that connect.
        received: How many frames it received before it.
        folder: The daemon's working directory, whose skills the page lists.
    """
    for answer in _ASKED_ONCE.values():
        frames.wait(frames.received, received, type=answer)
    again = frames.wait(frames.sent, sent, nth=2, type="getHistory")
    frames.wait(frames.received, received, type="history", generation=again["generation"])
    frames.wait(frames.received, received, type="skills", workDir=folder)
    # The request for the folder is the last one for skills; one sent before
    # the page knew the folder is answered from a queue of its own.
    asked = sum(frame.get("type") == "getSkills" for frame in frames.sent[sent:])
    frames.wait(frames.received, received, nth=asked, type="skills")
    frames.wait(frames.received, received, type="packages", kind="plugin")
    frames.wait(frames.received, received, nth=2, type="recommendations")
    frames.page.evaluate("() => new Promise(resolve => setTimeout(resolve, 300))")


def test_a_page_that_reached_its_daemon_asks_again_only_for_what_changed(
    browser: Browser, daemon: tuple[RemoteDaemon, list[dict[str, Any]]],
) -> None:
    """A desktop page sends four requests twice while it connects, each
    second one for a reason.  The Chats list is asked for as the page
    starts and again when the daemon ends its answer to ``ready`` with
    ``tasks_updated``, as the recommendations are: the announcement of
    the connection adds no request to the one the list has on its way.
    The skills are asked for before the page knows a folder and again
    for the folder the daemon's settings name, and the packages once
    per kind.
    """
    started, _ = daemon
    page, frames = open_side_panel(browser, started.url)
    try:
        folder = frames.wait(frames.received, 0, type="configData")["config"]["work_dir"]
        wait_until_answered(frames, 0, 0, folder)
        crossed = [frame.get("type") for frame in frames.crossed]
        counts = {request: crossed.count(request) for request in _ASKED_TWICE}
        assert counts == dict.fromkeys(_ASKED_TWICE, 2), (counts, crossed)
        nudge = crossed.index("tasks_updated")
        history = [at for at, kind in enumerate(crossed) if kind == "getHistory"]
        assert history[0] < nudge < history[1], (history, nudge, crossed)
        assert nudge < len(crossed) - 1 - crossed[::-1].index("getRecommendations"), crossed
        skills = [frame.get("workDir") for frame in frames.sent if frame["type"] == "getSkills"]
        assert skills == [None, folder], skills
        kinds = [frame.get("kind") for frame in frames.sent if frame["type"] == "getPackages"]
        assert kinds == ["extension", "plugin"], kinds
    finally:
        page.close()


# Adds as many finished tasks of the cron scheduler as the first
# argument says to the history of the KISS home of the process: its
# newest tasks.
_ADD_CRON_TASKS = (
    "import sys; from kiss.agents.sorcar import persistence\n"
    "for n in range(int(sys.argv[1])):\n"
    "    task_id, _chat = persistence._add_task(f'job {n}')\n"
    "    persistence._save_task_result('done', task_id=task_id)\n"
    "    persistence._save_task_extra({'is_cron': True}, task_id=task_id)\n"
)


def test_task_news_that_overtakes_the_first_chats_page_adds_no_request(
    browser: Browser, tmp_path: Path, private_features: str,
) -> None:
    """A page whose first Chats page is on its way when the daemon ends
    its answer to ``ready`` with ``tasks_updated`` asks for the list
    twice.  The page here reaches its daemon again after an outage: it
    says ``ready`` and asks for its list behind it, and the daemon,
    which handles a connection's commands in turn, ends its answer to
    the one before it reads the other, so the news reaches the page
    first and waits for the page that is on its way.  (A page that
    starts asks for its list before it says ``ready``: which of the
    two answers reaches it first is then the daemon's timing.)  That
    page leaves the panel short, 46 of its 50 tasks being the cron
    scheduler's, run since the list was last asked for, which the list
    hides.  The refresh asks for the rows that fill the panel as well:
    no request for those rows alone goes out before it, whose answer
    the refresh would make stale and which the daemon, answering in
    the order it was asked, would produce first.
    """
    home = tmp_path / "kiss-home"
    keys = {name: "" for name in os.environ if name.endswith("_API_KEY")}
    now = time.time()
    started = start_remote_daemon(
        home, scheduler=False,
        env={**keys, "HOME": str(home), "KISS_SINGULARITY": private_features},
        seed=[
            {"chat_id": f"chat-{n}", "task": f"task {n}", "result": "done",
             "timestamp": now - 1000 - n}
            for n in reversed(range(120))
        ],
    )
    try:
        link = Link(started.port, browser.browser_type)
        try:
            page, frames = open_side_panel(link.browser, started.url)
            try:
                # The list at rest holds one page, which fills its panel.
                folder = frames.wait(frames.received, 0, type="configData")["config"]["work_dir"]
                wait_until_answered(frames, 0, 0, folder)
                sent, crossed = len(frames.sent), len(frames.crossed)
                run_in_home(home, _ADD_CRON_TASKS, "46")
                link.cut()
                page.wait_for_function(
                    "() => document.querySelectorAll('#history-list .sidebar-item').length === 100",
                    timeout=30000,
                )
                kinds = [frame.get("type") for frame in frames.crossed[crossed:]]
                asked = [at for at, kind in enumerate(kinds) if kind == "getHistory"]
                assert asked[0] < kinds.index("tasks_updated") < asked[1], kinds
                rows = [
                    [frame["offset"], frame["limit"]]
                    for frame in frames.sent[sent:] if frame["type"] == "getHistory"
                ]
                assert rows == [[0, 50], [0, 100]], rows
            finally:
                page.close()
        finally:
            link.close()
    finally:
        started.stop()


# What a desktop page sends a daemon that it reaches again after an
# outage, and how often: the Chats list and the recommendations again
# for the ``tasks_updated`` of the daemon's answer to ``ready``, the
# packages once per kind, and the skills once, for the folder it knows.
_ASKED_AGAIN = {
    **dict.fromkeys(_ASKED_ONCE, 1), "ready": 1, "getSkills": 1, "getPackages": 2,
    "getHistory": 2, "getRecommendations": 2,
}


def asked_after_an_outage(browser: Browser, started: RemoteDaemon) -> list[str]:
    """Cut the connections of a page to the daemon *started* once the
    page is at rest, and return the types of the frames it sends from
    then on until the daemon it reached again has answered them."""
    link = Link(started.port, browser.browser_type)
    try:
        page, frames = open_side_panel(link.browser, started.url)
        try:
            folder = frames.wait(frames.received, 0, type="configData")["config"]["work_dir"]
            wait_until_answered(frames, 0, 0, folder)
            sent, received = len(frames.sent), len(frames.received)
            link.cut()
            wait_until_answered(frames, sent, received, folder)
            return [str(frame.get("type")) for frame in frames.sent[sent:]]
        finally:
            page.close()
    finally:
        link.close()


def test_a_page_asks_for_the_subpanels_once_more_after_an_outage(
    browser: Browser, daemon: tuple[RemoteDaemon, list[dict[str, Any]]],
) -> None:
    """A page whose connection to its daemon was cut says ``ready`` to
    the daemon once it reaches it again, in place, and asks once more
    for the schedule, the connectors, the spend, the machines and the
    skills, and as often as a first connect does for the rest."""
    asked = asked_after_an_outage(browser, daemon[0])
    assert {request: asked.count(request) for request in _ASKED_AGAIN} == _ASKED_AGAIN, asked

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""A sent message shows the files it was sent with, in every transcript of it.

The daemon echoed a sent message as text alone, so neither the task
panel of a new task nor the Message panel of a message typed into a
running task showed the screenshot or the file attached to it.  Now
the steering echo (``prompt`` with ``steer``) carries ``images`` (a
tool result's entry shape) and ``files`` (name and type), and a run
records one ``attachments`` task event, sent early to the launching
tab (``JsonPrinter.sent_file_previews``).

The in-process cases drive a real ``AgentServer`` with a real
``WebPrinter`` and database; the others a real daemon over its local
WebSocket, with a scripted model endpoint as the only stand-in, and
play the frames each page received into the real chat page (jsdom).
"""

from __future__ import annotations

import base64
import json
import queue
import shutil
import subprocess
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.core.models import model_info
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.server import agent_state
from kiss.server.json_printer import _MAX_RESULT_IMAGE_BYTES, JsonPrinter, owed_files
from kiss.server.server import AgentServer, _coalesced_replay_events
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    LocalDaemonTestCase,
    StandInModelServer,
    finish_response,
    override_attribute,
    tool_call_response,
)
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_subagent_prompt_inject_stop import (
    _Harness,
    isolated_db,  # noqa: F401 - pytest fixture
)
from kiss.tests.server.two_client_harness import Client

PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(64))
PNG_B64 = base64.b64encode(PNG).decode("ascii")
PDF = b"%PDF-1.4 sent"
_WEBAPP_TEST_DIR = Path(__file__).resolve().parents[2] / "webapp" / "test"


def _wire(data: bytes, mime: str, name: str) -> dict[str, Any]:
    """The wire entry of a file the composer attached."""
    return {"name": name, "mimeType": mime, "data": base64.b64encode(data).decode("ascii")}


SHOT = _wire(PNG, "image/png", "shot.png")
SPEC = _wire(PDF, "application/pdf", "spec.pdf")
# What a transcript shows of a message sent with SHOT and SPEC.
SHOWN = {
    "images": [{"path": "shot.png", "mime": "image/png", "b64": PNG_B64}],
    "files": [{"name": "spec.pdf", "mime": "application/pdf"}],
}


def _shown(event: dict[str, Any]) -> dict[str, Any]:
    """What *event* shows of the files its message was sent with."""
    return {k: event[k] for k in ("images", "files") if k in event}


def _echoes(events: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """The steering echoes of the message *text* among *events*."""
    return [
        e for e in events
        if e.get("type") == "prompt" and e.get("steer") is True and e.get("text") == text
    ]


def _steer(h: _Harness, text: str, files: object, prompt_id: str = "") -> None:
    """Type *text* with *files* into the running parent task of *h*."""
    h.server._handle_command({
        "type": "appendUserMessage", "prompt": text, "promptId": prompt_id,
        "tabId": "tab-parent", "attachments": files,
    })


@pytest.mark.usefixtures("isolated_db")
class TestSteerEcho:
    """The echo of a message typed into a running task (in-process)."""

    def test_echo_is_recorded_with_its_files_and_replayed_lazily(self) -> None:
        h = _Harness()
        _steer(h, "use these", [SHOT, SPEC], "p-files")
        _steer(h, "no files", [])
        _steer(h, "bad field", "nope")
        for events in (h.recording(h.parent_task_id), h.persisted_events(h.parent_task_id)):
            (echo,) = _echoes(events, "use these")
            assert _shown(echo) == SHOWN
            assert (echo["queued"], echo["promptIds"]) == (True, ["p-files"])
            # A message without files gains no field.
            assert [_shown(e) for t in ("no files", "bad field") for e in _echoes(events, t)] == [
                {}, {},
            ]
        # The agent is given what it was given before.
        assert [
            [(a.mime_type, a.data) for a in files]
            for files in h.parent_state.pending_user_attachments
        ] == [[("image/png", PNG), ("application/pdf", PDF)], [], []]
        # A replay hands the picture out as a handle; the fetch returns it.
        replayed = _coalesced_replay_events(h.recording(h.parent_task_id), h.parent_task_id)
        (echo,) = _echoes(replayed, "use these")
        handle = {"taskId": h.parent_task_id, "index": 0}
        assert echo["images"] == [{"mime": "image/png", "path": "shot.png", "lazy": handle}]
        assert echo["files"] == SHOWN["files"]
        image = h.server.replay_image(h.parent_task_id, 0)
        assert image is not None and image["b64"] == PNG_B64

    def test_a_picture_past_a_limit_is_named_not_embedded(self) -> None:
        h = _Harness()
        # A picture of exactly the limit is embedded: its bytes are
        # counted, not the padding of their base64.
        big = _wire(bytes(_MAX_RESULT_IMAGE_BYTES), "image/png", "big.png")
        over = _wire(bytes(_MAX_RESULT_IMAGE_BYTES + 1), "image/png", "over.png")
        # One event embeds at most 3 MiB of base64, so that its row is
        # one a replay loads: the second 2 MiB picture is named, like
        # the one over a picture's own limit.
        texts = ["big 1", "big 2", "big 3", "big 4"]
        for text in texts:
            _steer(h, text, [big, big, over])
        for events in (h.recording(h.parent_task_id), h.persisted_events(h.parent_task_id)):
            for text in texts:
                (echo,) = _echoes(events, text)
                assert [im["path"] for im in echo["images"]] == ["big.png"]
                assert echo["files"] == [
                    {"name": "big.png", "mime": "image/png"},
                    {"name": "over.png", "mime": "image/png"},
                ]
        # The task's budget (12 MiB of base64) is nearly spent: a small
        # picture still fits.
        _steer(h, "mixed", [
            big,
            {"name": "UP.PNG", "mimeType": "IMAGE/PNG", "data": PNG_B64},
            {"mimeType": "image/gif", "data": PNG_B64},
            _wire(PNG, "image/heic", "photo.heic"),
            {"name": "empty.png", "mimeType": "image/png", "data": ""},
            {"name": "raw.png", "mimeType": "image/png", "data": PNG},
            {"name": 7, "data": PNG_B64},
            "not an entry",
            {"name": "typed.png", "mimeType": 5, "data": PNG_B64},
        ])
        (echo,) = _echoes(h.recording(h.parent_task_id), "mixed")
        assert echo["images"] == [
            {"path": "UP.PNG", "mime": "image/png", "b64": PNG_B64},
            {"path": "", "mime": "image/gif", "b64": PNG_B64},
        ]
        assert echo["files"] == [
            {"name": "big.png", "mime": "image/png"},
            {"name": "photo.heic", "mime": "image/heic"},
            {"name": "empty.png", "mime": "image/png"},
            {"name": "raw.png", "mime": "image/png"},
            {"name": "", "mime": ""},
        ]

    def test_a_picture_the_row_of_a_long_message_has_no_room_for_is_named(self) -> None:
        h = _Harness()
        big = _wire(bytes(_MAX_RESULT_IMAGE_BYTES), "image/gif", "big.gif")
        # 160,000 emoji are 1.9 MB of the stored row.  With the 2.8 MB
        # of the picture the row would pass the 4 MiB a replay loads of
        # one, and the message would come back cut, without its ids.
        text = "\U0001f600" * 160_000
        _steer(h, text, [big, SHOT], "p-long")
        (echo,) = _echoes(h.persisted_events(h.parent_task_id), text)
        assert [im["path"] for im in echo["images"]] == ["shot.png"]
        assert echo["files"] == [{"name": "big.gif", "mime": "image/gif"}]
        assert echo["promptIds"] == ["p-long"]
        # A text that leaves the row three thousand characters: the
        # message shows the files the row has room for, in the order
        # sent, and the others are left out rather than its text cut.
        pdfs = [_wire(PDF, "application/pdf", f"{'spec' * 25}-{i}.pdf") for i in range(40)]
        text = "\U0001f601" * ((th.MAX_EVENT_ROW_CHARS - 3_000) // 12)
        _steer(h, text, [SHOT, *pdfs], "p-longer")
        (echo,) = _echoes(h.persisted_events(h.parent_task_id), text)
        assert [im["path"] for im in echo["images"]] == ["shot.png"]
        names = [f["name"] for f in echo["files"]]
        assert 0 < len(names) < 40 and names == [p["name"] for p in pdfs[: len(names)]]
        assert echo["promptIds"] == ["p-longer"]
        # A text that fills the row shows none.
        text = "\U0001f602" * ((th.MAX_EVENT_ROW_CHARS - 600) // 12)
        _steer(h, text, [SHOT, *pdfs], "p-longest")
        (echo,) = _echoes(h.persisted_events(h.parent_task_id), text)
        assert _shown(echo) == {}
        assert echo["promptIds"] == ["p-longest"]

    def test_echo_owed_to_a_task_without_a_row_keeps_its_files(self) -> None:
        h = _Harness()
        h.parent._last_task_id = None
        _steer(h, "kept", [SHOT, SPEC], "p-kept")
        _steer(h, "dropped", [SHOT], "p-dropped")
        owed = h.parent_state.unattributed_prompt_echoes
        assert owed == ["kept", "dropped"]
        assert [owed_files(e) for e in owed] == [[SHOT, SPEC], [SHOT]]
        assert owed_files("kept") == []
        # Deleted before the agent read it: the owed echo goes with the message.
        h.server._handle_command({
            "type": "deleteSteerMessage", "tabId": "tab-parent", "promptIds": ["p-dropped"],
        })
        assert owed == ["kept"]
        # The answer to the task's open question is given without its
        # files, so its echo shows none.
        h.parent_state.user_answer_queue = queue.Queue(maxsize=1)
        h.parent_state.pending_ask_id = "ask-1"
        _steer(h, "the answer", [SHOT])
        assert [owed_files(e) for e in owed] == [[SHOT, SPEC], []]
        h.parent_state.pending_ask_id = ""
        # The row exists: the agent's next step records the owed echoes.
        h.parent._last_task_id = h.parent_task_id
        h.parent.printer = h.printer
        h.parent._tab_id = "tab-parent"  # type: ignore[attr-defined]
        h.printer._thread_local.task_id = h.parent_task_id
        try:
            h.parent._drain_pending_user_messages(AnthropicModel("claude-haiku-4-5", "test-key"))
        finally:
            h.printer._thread_local.task_id = ""
        events = h.persisted_events(h.parent_task_id)
        (kept,) = _echoes(events, "kept")
        assert _shown(kept) == SHOWN and "recordOnly" not in kept
        assert [_shown(e) for e in _echoes(events, "the answer")] == [{}]
        assert _echoes(events, "dropped") == []

    def test_answer_to_a_recorded_task_shows_no_files(self) -> None:
        h = _Harness()
        h.parent_state.user_answer_queue = queue.Queue(maxsize=1)
        h.parent_state.pending_ask_id = "ask-1"
        _steer(h, "yes", [SHOT])
        assert h.parent_state.user_answer_queue.get_nowait() == "yes"
        assert [_shown(e) for e in _echoes(h.recording(h.parent_task_id), "yes")] == [{}]


class _GatedModel(StandInModelServer):
    """The scripted model endpoint; a call waits while :meth:`hold` is in force.

    ``script`` holds the answers given in order, after which every call
    is answered ``finish``; ``requests`` records each call's body.
    """

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.script: list[dict[str, Any]] = []
        self._held = False
        self._steps = threading.Semaphore(0)
        super().__init__(self._answer)

    def hold(self) -> None:
        """Make every following call wait for a :meth:`step` or the :meth:`release`."""
        self._held = True

    def step(self) -> None:
        """Let one waiting call proceed."""
        self._steps.release()

    def release(self) -> None:
        """Let every call proceed from here on."""
        self._held = False

    def _answer(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(request)
        deadline = time.monotonic() + 60
        while self._held and not self._steps.acquire(timeout=0.05):
            assert time.monotonic() < deadline, "held model call never released"
        return self.script.pop(0) if self.script else finish_response("done")


# Plays the frames on stdin into a fresh chat page showing the tab
# argv[1] and prints, for each task and Message panel of the transcript
# in order: its text, its pictures (the data URI, or "lazy:<index>" for
# one left to be fetched) and the names on its file chips.
_PAGE_SCRIPT = r"""
const {makePreloadedPage, send} = require(process.argv[2] + '/simplify2_harness');
const page = makePreloadedPage(process.argv[1]);
const thrown = [];
page.win.addEventListener('error', ev => thrown.push(ev.error));
for (const ev of JSON.parse(require('fs').readFileSync(0, 'utf8'))) send(page.win, ev);
if (thrown.length) throw thrown[0];
function picture(img) {
  return img.getAttribute('src') || 'lazy:' + img.dataset.replayIndex;
}
function chipName(chip) {
  return chip.lastChild.textContent;
}
function shown(panel) {
  return [
    panel.querySelector('.task-panel-text').textContent,
    Array.from(panel.querySelectorAll('.sent-files .tr-img'), picture),
    Array.from(panel.querySelectorAll('.sent-files .file-chip'), chipName),
  ];
}
const panels = page.win.document.querySelectorAll('#output .task-panel, #output .user-msg');
process.stdout.write(JSON.stringify(Array.from(panels, shown)));
page.close();
"""
PICTURE = "data:image/png;base64," + PNG_B64


def _by_run(frame_locals: dict[str, Any]) -> bool:
    """Whether a registry update is a run publishing its tab (``_cmd_run``, thread unstarted)."""
    return frame_locals.get("by_run") is True


def _page_shows(tab_id: str, frames: list[dict[str, Any]]) -> list[list[Any]]:
    """The user panels of the real chat page (``main.js`` under jsdom) after *frames*.

    Args:
        tab_id: The chat tab the page shows before the first frame.
        frames: The daemon frames one page received, in order.

    Returns:
        ``[text, pictures, file names]`` for each task and Message
        panel of the transcript, in order.

    Raises:
        unittest.SkipTest: ``node`` is not on ``PATH``.
    """
    if shutil.which("node") is None:
        raise unittest.SkipTest("node is not available on PATH")
    page = subprocess.run(
        ["node", "--no-maglev", "--no-concurrent-sparkplug", "-e", _PAGE_SCRIPT, tab_id,
         str(_WEBAPP_TEST_DIR)],
        input=json.dumps(frames), capture_output=True, text=True, timeout=120,
        cwd=str(_WEBAPP_TEST_DIR.parent),
    )
    assert page.returncode == 0, page.stderr
    shown: list[list[Any]] = json.loads(page.stdout)
    return shown


class _Daemon(LocalDaemonTestCase):
    """A real daemon whose tasks talk to the scripted endpoint, and pages connected to it."""

    home_prefix = "kiss-sent-files-"

    def setUp(self) -> None:
        # Before the daemon, so that it stops after the task threads are joined.
        self.model = _GatedModel()
        self.addCleanup(self.model.stop)
        super().setUp()
        override_attribute(
            self, model_info, "USER_MY_MODELS_PATH", self.home.kiss_home / "MY_MODELS.json",
        )
        error = model_info.save_custom_model(
            STANDIN_MODEL, endpoint=self.model.url, api_key="kiss-test-key",
        )
        assert error is None, error
        self.home.write_config(
            last_model=STANDIN_MODEL, classify_tasks=False, auto_commit_mode=False,
        )
        self.start_daemon()
        # Registered last, so it runs first: no held call outlives the test.
        self.addCleanup(self.model.release)

    def page(self, name: str) -> Client:
        """Connect a page and announce it, as ``main.js`` does at boot.

        Returns once the daemon has told it the tabs: a command sent
        before that races the answer, which names the tabs as they
        were (a tab opened meanwhile would be closed by it).
        """
        client = Client(self, name)  # type: ignore[arg-type]  # reads .server and .loop
        self.addCleanup(client.close)
        client.ready()
        self.wait(client, "tabs_state")
        return client

    def second_device(self, name: str, first: Client) -> Client:
        """Connect a second device and open the tab of *first* on it, as its user would.

        The tab is the same on every device: a connecting page is
        offered its transcript (``replay_deferred``) and asks for it
        when the tab is opened (``requestDeferredReplay`` in main.js).
        """
        client = self.page(name)
        client.tab_id = first.tab_id
        offer = self.wait(client, "replay_deferred", tabId=first.tab_id)
        client.send({
            "type": "resumeSession", "id": offer["chatId"], "tabId": first.tab_id, "scoped": True,
        })
        self.wait(client, "task_events", tabId=first.tab_id)
        return client

    def until(self, found: Any, what: str) -> Any:
        """Return the first truthy value of *found*, polled for a minute."""
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            value = found()
            if value:
                return value
            time.sleep(0.02)
        raise AssertionError(f"timed out waiting for {what}")

    def wait(self, page: Client, event_type: str, **fields: Any) -> dict[str, Any]:
        """The first *event_type* event *page* received whose *fields* match."""
        found: list[dict[str, Any]] = self.until(
            lambda: page.of_type(event_type, **fields), f"{event_type} {fields} on {page.name}",
        )
        return found[0]

    def idle(self, page: Client, runs: int) -> None:
        """Wait until *page*'s tab has been told its *runs*-th run is over.

        A ``result`` or ``task_done`` precedes the run's persistence and
        the release of its tab; a command that needs the tab idle (a new
        run, a message that must not steer the old one) waits for this.
        """
        self.until(
            lambda: len(page.of_type("status", running=False, tabId=page.tab_id)) == runs,
            f"the end of run {runs} on {page.name}",
        )

    def send(self, page: Client, kind: str, text: str, files: list[Any], **fields: Any) -> None:
        """Send *text* with *files* from *page*: a ``submit`` or an ``appendUserMessage``."""
        page.send({
            "type": kind, "prompt": text, "model": "", "attachments": files,
            "workDir": self.repo, "tabId": page.tab_id, **fields,
        })

    def row(self, task: str) -> str:
        """The id of the task whose text is *task*, once it has a row."""
        rows = self.until(
            lambda: [r for r in th._load_history() if r["task"] == task], f"the row of {task!r}",
        )
        return str(rows[0]["id"])

    def persisted(self, task_id: str, kind: str) -> list[dict[str, Any]]:
        """The *kind* events of the persisted transcript of *task_id*."""
        th._flush_chat_events()
        events = (th._load_chat_events_by_task_id(task_id) or {}).get("events")
        assert isinstance(events, list), task_id
        return [e for e in events if isinstance(e, dict) and e.get("type") == kind]

    def assert_replayed(self, page: Client, replay: dict[str, Any], task_id: str) -> None:
        """*replay* brings the files of *task_id*, the picture as a handle the daemon serves."""
        (event,) = [e for e in replay["events"] if e.get("type") == "attachments"]
        handle = {"taskId": task_id, "index": 0}
        self.assertEqual(_shown(event), {
            "images": [{"mime": "image/png", "path": "shot.png", "lazy": handle}],
            "files": SHOWN["files"],
        })
        page.send({"type": "getReplayImage", **handle, "token": task_id})
        picture = self.wait(page, "replayImage", token=task_id)
        self.assertEqual((picture["mime"], picture["b64"]), ("image/png", PNG_B64))


class TestSentFilesOverTheDaemon(_Daemon):
    """What the pages of a real daemon are sent, and what its transcripts keep."""

    def test_task_files_show_on_every_page_and_after_a_reload(self) -> None:
        a = self.page("a")
        self.send(a, "submit", "plain first task", [])
        self.wait(a, "status", running=False)
        chat_id = self.wait(a, "clear")["chat_id"]
        b = self.second_device("b", a)
        self.model.hold()
        blocks = "<task>look at the picture</task><task>then at the spec</task>"
        self.send(a, "submit", blocks, [SHOT, SPEC])
        first = self.row("look at the picture")
        for page in (a, b):
            # The tab is shown the files before the task has a row, then
            # the recorded event.
            self.assertEqual(_shown(self.wait(page, "attachments", taskId=None)), SHOWN)
            self.assertEqual(_shown(self.wait(page, "attachments", taskId=first)), SHOWN)
        self.until(lambda: len(self.model.requests) == 2, "the held model call")
        # The agent is given the picture as before.
        self.assertIn(PNG_B64, json.dumps(self.model.requests[1]))
        # A page that connects while the task runs gets them with its transcript.
        c = self.second_device("c", a)
        self.assert_replayed(c, self.wait(c, "task_events", task_id=first), first)
        # A ``<task>`` message typed into the run is echoed with its file,
        # and its block runs after the run's own, with that file.
        more, notes = "<task>and the notes</task>", {"files": SHOWN["files"]}
        self.send(b, "appendUserMessage", more, [SPEC], promptId="p-more")
        for page in (a, b, c):
            self.assertEqual(_shown(self.wait(page, "prompt", text=more)), notes)
        self.model.release()
        self.until(lambda: len(a.of_type("status", running=False)) == 2, "the end of the run")
        # Read now: a reload below takes the chat to another tab.
        frames = {page.name: list(page.events) for page in (a, b, c)}
        second, third = self.row("then at the spec"), self.row("and the notes")
        # The files of a later block are recorded, not sent: a page that
        # follows the run shows one panel for it.
        for page in (a, b):
            self.assertEqual([e.get("taskId") for e in page.of_type("attachments")], [None, first])
        for task_id, files in ((first, SHOWN), (second, SHOWN), (third, notes)):
            self.assertEqual([_shown(e) for e in self.persisted(task_id, "attachments")], [files])
        # A task sent without files records no such event.
        self.assertEqual(self.persisted(self.row("plain first task"), "attachments"), [])
        # "Save chat" is sent the pictures themselves, for the page to embed.
        a.send({"type": "shareChatTasks", "chatId": chat_id, "tabId": a.tab_id, "token": "save"})
        saved = self.wait(a, "share_tasks", token="save")["tasks"]
        self.assertEqual(
            [[_shown(e) for e in t["events"] if e.get("type") == "attachments"] for t in saved],
            [[], [SHOWN], [SHOWN], [notes]],
        )
        # A reload at the second block, and the neighbour its page then
        # splices in.
        d = self.page("d")
        resume = {"type": "resumeSession", "chatId": chat_id, "taskId": second, "tabId": d.tab_id}
        d.send(resume)
        self.assert_replayed(d, self.wait(d, "task_events", task_id=second), second)
        d.send({"type": "getAdjacentTask", "tabId": d.tab_id, "taskId": second,
                "direction": "prev"})
        self.assert_replayed(d, self.wait(d, "adjacent_task_events", task_id=first), first)
        frames["d"] = list(d.events)
        # What each page shows: the sender and the second device the
        # picture itself, a replay the picture's handle; the message
        # typed into the first block, under it.
        typed = [more, [], ["spec.pdf"]]
        for name in ("a", "b"):
            self.assertEqual(
                _page_shows(a.tab_id, frames[name]),
                [[blocks, [PICTURE], ["spec.pdf"]], typed],
                name,
            )
        lazy = [["lazy:0"], ["spec.pdf"]]
        self.assertEqual(
            _page_shows(a.tab_id, frames["c"]), [["look at the picture", *lazy], typed],
        )
        self.assertEqual(
            _page_shows(d.tab_id, frames["d"]),
            [["look at the picture", *lazy], typed, ["then at the spec", *lazy]],
        )

    def test_task_files_show_however_the_run_is_announced(self) -> None:
        a = self.page("a")
        sent = [[PICTURE], ["spec.pdf"]]
        # A run that ends before its task has a row (no model under that
        # name) is announced like any other: its panel shows its files.
        self.send(a, "submit", "no such model", [SHOT, SPEC], model="no-such-model")
        self.wait(a, "result")
        self.idle(a, 1)
        self.assertEqual([e.get("taskId") for e in a.of_type("attachments")], [None])
        self.assertEqual(_page_shows(a.tab_id, list(a.events)), [["no such model", *sent]])
        # A SEA that pins the run's chat has the tab cleared a second
        # time: the files follow that ``clear`` too, before the task
        # has its row.
        script = self.home.kiss_home / "pin_chat.py"
        script.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
            "class Sea(BaseSea):\n"
            "    def settings(self, settings):\n"
            "        return settings | {'chat_id': 'sea-pinned-chat'}\n",
            encoding="utf-8",
        )
        self.send(a, "run", "pinned chat", [SHOT, SPEC], seaPath=str(script))
        recorded = self.wait(a, "attachments", taskId=self.row("pinned chat"))
        self.until(lambda: len(a.of_type("result")) == 2, "the end of the pinned run")
        self.idle(a, 2)
        frames = list(a.events)
        clears = [e.get("chat_id") for e in frames if e.get("type") == "clear"]
        self.assertEqual(clears[-1], "sea-pinned-chat")
        self.assertEqual(
            _page_shows(a.tab_id, frames[: frames.index(recorded)]), [["pinned chat", *sent]],
        )
        self.assertEqual(_page_shows(a.tab_id, frames), [["pinned chat", *sent]])
        # A ``/xxx help`` prompt is answered without an agent: its row
        # records the files all the same, for a reload to show them.
        self.send(a, "submit", "/ask help", [SHOT, SPEC])
        self.until(lambda: len(a.of_type("result")) == 3, "the help text")
        (kept,) = self.persisted(self.row("/ask help"), "attachments")
        self.assertEqual(_shown(kept), SHOWN)

    def owed(self, tab_id: str) -> list[str]:
        """The messages whose recorded echo the run of *tab_id* owes."""
        with agent_state.STATE_LOCK:
            state = agent_state.find_by_tab(tab_id)
            return list(state.unattributed_prompt_echoes) if state is not None else []

    def test_message_files_show_on_every_page_until_the_message_is_deleted(self) -> None:
        a, b = self.page("a"), self.page("b")
        b.tab_id = a.tab_id
        self.model.hold()
        self.model.script = [tool_call_response("Bash", {"command": "true", "description": "Wait"})]
        # A message typed while the run's tab is being published is
        # echoed by the run's announcement, with its files.
        with Pause(AgentServer._registry_update_tab.__code__, _by_run) as gate:
            self.send(a, "submit", "long task", [])
            self.assertTrue(gate.paused.wait(timeout=30), "the run never published its tab")
            self.send(b, "appendUserMessage", "typed early", [SHOT, SPEC], promptId="p-early")
            self.until(lambda: self.owed(a.tab_id), "the early message")
        for page in (a, b):
            self.assertEqual(_shown(self.wait(page, "prompt", text="typed early")), SHOWN)
        self.until(lambda: len(self.model.requests) == 1, "the held model call")
        task = self.row("long task")
        # Messages typed into the running task show their files on both
        # devices; one is deleted before the agent reads it.  The second
        # is sent once the first is echoed: the transcript numbers the
        # pictures in the order the daemon took the messages.
        self.send(a, "appendUserMessage", "use these", [SHOT, SPEC], promptId="p-kept")
        for page in (a, b):
            kept = self.wait(page, "prompt", text="use these")
            self.assertEqual((_shown(kept), kept["queued"], kept["taskId"]), (SHOWN, True, task))
        self.send(b, "appendUserMessage", "not this", [SHOT], promptId="p-gone")
        for page in (a, b):
            self.wait(page, "prompt", text="not this")
        a.send({"type": "deleteSteerMessage", "tabId": a.tab_id, "promptIds": ["p-gone"]})
        for page in (a, b):
            self.wait(page, "steer_settled", deleted=True)
        # While they wait the page shows the messages with their files,
        # and nothing of the deleted one.
        sent = [[PICTURE], ["spec.pdf"]]
        self.assertEqual(
            _page_shows(a.tab_id, list(a.events)),
            [["long task", [], []], ["typed early", *sent], ["use these", *sent]],
        )
        self.model.step()
        self.until(lambda: len(self.model.requests) == 2, "the agent's next step")
        # The agent is given the two messages with their pictures, as before.
        read = json.dumps(self.model.requests[1])
        self.assertEqual(
            (read.count(PNG_B64), "use these" in read, "not this" in read), (2, True, False),
        )
        # A message the task ends without reading runs as the tab's next
        # task, with its files under their names.
        late = [{**SHOT, "name": "late.png"}, {"mimeType": "image/png", "data": PNG_B64}]
        with Pause(JsonPrinter.agent_task_finished.__code__, bool) as finished:
            self.model.release()
            self.assertTrue(finished.paused.wait(timeout=30), "the task never finished")
            self.send(a, "appendUserMessage", "one more thing", late, promptId="p-late")
            self.wait(a, "prompt", text="one more thing")
        rerun = self.row("one more thing")
        self.until(lambda: len(a.of_type("task_done")) == 2, "the end of the re-run")
        self.idle(a, 2)
        named = [{**SHOWN["images"][0], "path": path} for path in ("late.png", "")]
        (recorded,) = self.persisted(rerun, "attachments")
        self.assertEqual(_shown(recorded), {"images": named})
        self.assertEqual([e.get("taskId") for e in a.of_type("attachments")], [None, rerun])
        self.assertEqual(
            _page_shows(a.tab_id, list(a.events)), [["one more thing", [PICTURE, PICTURE], []]],
        )
        # ``/ask`` typed once the task is over is echoed under it like a
        # message, files included (the answering session is not this test's).
        self.send(a, "appendUserMessage", "/ask what is this?", [SHOT, SPEC], promptId="p-ask")
        asked = self.wait(a, "prompt", text="/ask what is this?")
        self.assertEqual((_shown(asked), asked["taskId"]), (SHOWN, rerun))
        self.assertEqual(
            [_shown(e) for e in self.persisted(rerun, "prompt") if e.get("steer")], [SHOWN],
        )
        # A reload of the first task: its messages with their files (the
        # pictures as handles), and no panel for the deleted one, whose
        # picture is the transcript's third.
        d = self.page("d")
        chat_id = self.wait(a, "clear")["chat_id"]
        d.send({"type": "resumeSession", "chatId": chat_id, "taskId": task, "tabId": d.tab_id})
        self.wait(d, "task_events", task_id=task)
        self.assertEqual(_page_shows(d.tab_id, list(d.events)), [
            ["long task", [], []],
            ["typed early", ["lazy:0"], ["spec.pdf"]],
            ["use these", ["lazy:1"], ["spec.pdf"]],
            ["one more thing", ["lazy:3", "lazy:4"], []],
        ])

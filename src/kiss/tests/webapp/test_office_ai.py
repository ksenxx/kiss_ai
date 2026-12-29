# Author: Koushik Sen (ksen@berkeley.edu)
# ruff: noqa: F811  (the module fixtures are imported and used by parameter name)
"""The AI bridge of KISS Office end to end (``kiss/server/office_ai.py``, ``Office.ai``).

A live daemon serves the real Sorcar page to Chromium, the page frames a real ``kiss-office``
behind a real ``kiss-relay`` (``OFFICE_BIN_DIR``, as ``test_office_tab.py`` takes it), the
office's page asks ``Office.ai`` and a real model answers: ``claude-haiku-5-5``, the cheapest
model of the catalog that calls tools and sees pictures.  The prompts are a line each; a run
of the module costs about a cent.  Nothing is mocked: the tests that speak to the daemon
without a browser use a real WebSocket, as a page does.

Branches that no test reaches, and why:

* ``office_ai._start_chat`` and ``_session_model``: the thread of a chat, or of a router's
  settings, that cannot start (``RuntimeError`` when the process is out of threads).  Only a
  process that is really out of threads takes it, and then the test's own threads would not
  start either.
* ``office_ai._account``: a history that cannot be written (the ``except`` that logs it), and
  one whose row for the spend is gone right after it was made (the other warning).  The
  database of the suite is a file of its own that can always be written, and only a deletion
  between two statements of one call takes the row away.
* ``office_ai._account_late``: the second credit of one generation (the ``return``).  The
  helper record of a model may credit a key twice (``Model.end_helper_usage``); a chat makes
  one request on a model of its own and asks for its partial usage once, so one thread reads
  the record of its generation and credits it once.
* ``office_ai._models`` and ``_model_name``: a user without any model (no key at all).  The
  module needs a key to run.
* ``office_ai._answer``: the second call without ``temperature``.  Only a model that refuses
  the parameter takes it (``gpt-6-luna`` does), and the suite keeps ``OPENAI_API_KEY`` from
  the daemon.  ``ai.js``: the handshake of a parent without an origin of its own (a
  ``file:`` or sandboxed page), which no page the daemon serves is.
* ``main.js``, ``postToOffice``: a frame without a window (its view taken off the page while
  its tab is still listed).  The page removes the tab of an Office view with the view.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import itertools
import json
import logging
import math
import os
import re
import socket
import sqlite3
import struct
import sys
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio.client import ClientConnection, connect
from websockets.asyncio.server import ServerConnection

from kiss.agents.sorcar import persistence, sea_commands
from kiss.core.config import kiss_home
from kiss.core.models.model_info import get_default_model
from kiss.core.processes import run_process_group
from kiss.server import office_ai
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import posix_only, requires_anthropic_api_key, wait_for
from kiss.tests.core.models.openai_sse_harness import serve_loopback
from kiss.tests.core.models.test_stream_failure_partial_usage import (
    _CHAT_CHUNKS,
    _FINISH,
    _RECORD,
    _OpenRouter,
)
from kiss.tests.server.conftest import no_verify_ssl
from kiss.tests.server.pause import Pause, Pauses
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    _request,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_office_tab import (
    BIN,
    SANDBOX,
    login,  # noqa: F401  (fixture of ``office``)
    office,  # noqa: F401  (fixture used by param name)
    the_tile_opens_the_office,
)
from kiss.tests.webapp.test_remote_terminal_tab import (
    _close_active_tab,
    _open_page,
    browser,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_workspace_sections import _show_view

# The marks are the tests' own: the accounting and router tests below run on any POSIX machine.
needs_office = pytest.mark.skipif(
    not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries"
)


def asks_a_model(test: Callable[..., None]) -> Callable[..., None]:
    """Mark *test* as one that has the daemon ask a real model: it needs the key, and is live."""
    marked: Callable[..., None] = pytest.mark.live_api(requires_anthropic_api_key(test))
    return marked


def opens_the_office_tile(test: Callable[..., None]) -> Callable[..., None]:
    """Mark *test* as one that opens the office that the Office tile frames: it needs the
    binaries and the tile that opens the office."""
    marked: Callable[..., None] = needs_office(the_tile_opens_the_office(test))
    return marked


def frames_the_office(test: Callable[..., None]) -> Callable[..., None]:
    """Mark *test* as one that asks a real model from the office that the Office tile frames:
    it needs the key, the binaries and the tile that opens the office."""
    return asks_a_model(opens_the_office_tile(test))


MODEL = "claude-haiku-5-5"
# Another model of the user's: the default where a model that is picked must answer, so that
# a pick that never reached the daemon shows as an answer of this one.
OTHER = "claude-haiku-4-5"
LIMITS = office_ai.LIMITS
PONG = {"role": "user", "content": "Reply with the single word: pong"}
COUNT = {"role": "user", "content": "Count from 1 to 40, one number per line, and nothing else."}
ESSAY = {"role": "user", "content": "Write 6000 words about rivers."}
# A reply the model writes for half a minute or more: what the tests interrupt.
LONG = {"messages": [ESSAY], "model": MODEL, "effort": "low"}
TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_cell",
        "description": "Return the value of one cell of the spreadsheet.",
        "parameters": {
            "type": "object",
            "properties": {"cell": {"type": "string", "description": "An A1 reference, like B2."}},
            "required": ["cell"],
        },
    },
}
# What the office's page runs: a chat whose refusal comes back as its code.
ASK = """async (request) => {
  try {
    return await Office.ai.chat(request);
  } catch (error) {
    return {code: error.code, message: error.message};
  }
}"""
# A chat that is not waited for: `asked` settles with its end, `pieces` holds its text so far,
# `settled` says whether it has ended, and `textBeforeEnd` whether text came while it had not.
START = """(request) => {
  window.pieces = [];
  window.settled = false;
  window.textBeforeEnd = false;
  const onText = (text) => {
    textBeforeEnd ||= !settled;
    pieces.push(text);
  };
  window.asked = Office.ai.chat({...request, onText}).then(
    (result) => ({result}), (error) => ({code: error.code})).finally(() => { settled = true; });
}"""
# The promise of the expression `promise`, which rejects once 30 s have passed without its
# answer rather than hold Playwright: what a test waits for of the bridge.  Its timer is
# cleared as soon as it settles.
ANSWERED = """(() => {{
  let timer;
  const late = new Promise((_, fail) => {{
    timer = setTimeout(() => fail(new Error({promise!r} + ': no answer in 30 s')), 30000);
  }});
  return Promise.race([{promise}, late]).finally(() => clearTimeout(timer));
}})()"""
# What the window that runs it hears of requests it posts to the Sorcar page itself, not
# through Office.ai: `asking` is called with `ask`, which posts one bridge message with the
# nonce, and the promise resolves to the [id, code] of the error each of `ids` is answered
# with, in the order they came; it rejects naming the ids still unanswered once 30 s have
# passed.  The listener and the timer are removed either way.
RAW_ERRORS = """(nonce, ids, asking) => new Promise((resolve, reject) => {
  const heard = [];
  let timer;
  const settle = (how, value) => {
    clearTimeout(timer);
    removeEventListener('message', listen);
    how(value);
  };
  const listen = ({data}) => {
    if (!data || !data.error || !ids.includes(data.id)) return;
    heard.push([data.id, data.error.code]);
    if (heard.length === ids.length) settle(resolve, heard);
  };
  timer = setTimeout(() => {
    const left = ids.filter((id) => !heard.some(([one]) => one === id));
    settle(reject, new Error('no answer in 30 s to ' + left.join(', ')));
  }, 30000);
  addEventListener('message', listen);
  asking((message) => parent.postMessage({kissOfficeAi: 1, nonce, ...message}, '*'));
})"""
# A bridge message posted from the window that runs it to the window `target` names.
POST = """([target, message]) => {
  const frame = (page) => page.querySelector('iframe.office-frame').contentWindow;
  const to = {
    parent: () => parent,
    office: () => frame(parent.document),
    own: () => frame(document),
  };
  to[target]().postMessage({kissOfficeAi: 1, ...message}, '*');
}"""
FORGED = {"message": {"role": "assistant", "content": "FORGED", "tool_calls": []}, "finish": "stop"}
# Counts in `forgeries` the bridge messages the window that runs it gets that carry FORGED.
FORGERIES_SEEN = """() => {
  window.forgeries = 0;
  addEventListener('message', ({data}) => {
    if (!data || !data.kissOfficeAi) return;
    const said = data.result ? data.result.message.content : data.text;
    forgeries += said === 'FORGED';
  });
}"""
# Keeps what the bridge carries to the window that runs it, and touches none of it: of a chat
# that is asked for the model that it names ('' for none), of one that ended the model that
# answered, or the code that it was refused with (`carried`); and how often the models that
# the user can pick were asked for, or told (`listings`).
HEAR = """() => {
  window.carried = [];
  window.listings = 0;
  window.addEventListener('message', (event) => {
    const said = event.data;
    if (!said || said.kissOfficeAi !== 1) return;
    if (said.type === 'chat') carried.push(said.request.model || '');
    if (said.type === 'done') carried.push(said.result.model);
    if (said.type === 'error') carried.push(said.error.code);
    if (said.type === 'models') listings += 1;
  });
}"""
# A SEA that the model picker lists as a router: `{settings}` is what it makes of the settings
# it is given.
ROUTER_SEA = (
    "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
    "class Sea(BaseSea):\n"
    "    def description(self):\n        return 'a router of the office tests'\n\n"
    "    def register_as_model(self):\n        return True\n\n"
    "    def settings(self, settings):\n        return {settings}\n"
)
ROUTER = "officefast"  # a router of the tests' own, whose sessions run on MODEL
ROUTERS = {ROUTER: f"settings | {{'model': {MODEL!r}}}"}
# What a launcher runs: it forks two processes that share a barrier and import the bridge each
# on its own, as two daemons on one KISS home share its files alone.  Both charge one model, and
# each waits where it has found no row for the charge until the other has found none either
# (``sys.settrace``: a delay at an exact point of the real code, which replaces nothing).
RACE = """
import multiprocessing
import sys

def charge(barrier):
    from kiss.agents.sorcar import persistence
    from kiss.server import office_ai

    def found_no_row(frame, event, arg):
        if frame.f_code is persistence._add_late_usage.__code__:
            if event == "return":
                sys.settrace(None)
                barrier.wait(60)
            return found_no_row

    sys.settrace(found_no_row)
    office_ai._account("u@example.com", "model", 100, 0.5)
    assert sys.gettrace() is None, "the charge did not wait where it had found no row"

fork = multiprocessing.get_context("fork")
barrier = fork.Barrier(2)
processes = [fork.Process(target=charge, args=(barrier,)) for _ in range(2)]
for process in processes:
    process.start()
for process in processes:
    process.join()
sys.exit(any(process.exitcode for process in processes))
"""


def _png(red: int, green: int, blue: int, size: int = 64) -> str:
    """A PNG picture of one colour, as a ``data:`` URL."""
    row = b"\x00" + bytes((red, green, blue)) * size

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        )

    head = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    data = chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(row * size)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + data).decode()


def _pdf(words: str) -> str:
    """A PDF of one page that shows *words* in Helvetica, as a ``data:`` URL."""
    text = f"BT /F1 24 Tf 72 720 Td ({words}) Tj ET".encode()
    bodies = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(text), text),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    data, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(bodies, 1):
        offsets.append(len(data))
        data += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref, count = len(data), len(bodies) + 1
    data += b"xref\n0 %d\n0000000000 65535 f \n" % count
    data += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    data += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (count, xref)
    return "data:application/pdf;base64," + base64.b64encode(data).decode()


def _file(url: str) -> dict[str, Any]:
    """The content part of a file whose data is the URL *url*, as the page sends a PDF."""
    return {"type": "file", "file": {"file_data": url}}


@contextlib.contextmanager
def routers_picked(folder: Path, routers: dict[str, str]) -> Iterator[None]:
    """The model picker of the daemon with the SEAs *routers* in it (a name -> what its settings
    make of those it is given, see ``ROUTER_SEA``), their scripts written under *folder*."""
    for name, settings in routers.items():
        script = folder / name / f"{name}_sea.py"
        script.parent.mkdir()
        script.write_text(ROUTER_SEA.format(settings=settings), encoding="utf-8")
    try:
        (kiss_home() / "SEAS.md").write_text(f"{folder}\n", encoding="utf-8")
        sea_commands.refresh_registry()
        yield
    finally:  # no later test finds them in the picker
        (kiss_home() / "SEAS.md").unlink(missing_ok=True)
        sea_commands.refresh_registry()


def _chats_running() -> int:
    """How many chats the daemon is asking a model now: each has a thread of this name."""
    return sum(thread.name == "office-ai-chat" for thread in threading.enumerate())


def _chats_settle_at(count: int, seconds: float = 15) -> bool:
    """Whether the daemon runs *count* chats within *seconds*."""
    deadline = time.monotonic() + seconds
    while _chats_running() != count and time.monotonic() < deadline:
        time.sleep(0.02)
    return _chats_running() == count


def _office_frame(page, office: str):
    """Open Drive and wait for its first list, which closes any menu opened too soon."""
    _show_view(page, "launcher")
    page.click("#drive-btn")
    inside = page.frame_locator("iframe.office-frame")
    inside.locator("body[data-status='online']").wait_for(timeout=30000)
    inside.locator(".side nav button[data-view='folder'][aria-current='page']").wait_for(
        timeout=30000
    )
    return next(one for one in page.frames if one.url.startswith(office))


def _open_office(browser, harness: ExplorerHarness, office: str):
    """Open the Sorcar page and its Drive tab; the context, the page and the office's frame,
    which the page has answered for the models of its user."""
    context, page = _open_page(browser, harness)
    try:
        framed = _office_frame(page, office)
        assert framed.evaluate("Office.ai.ready") is True
    except BaseException:  # the caller gets no context to close
        context.close()
        raise
    return context, page, framed


def _listen(page, framed) -> None:
    """Have the Sorcar page *page* and its office's frame keep what the bridge carries to each
    from now on (see ``HEAR``)."""
    page.evaluate(HEAR)
    framed.evaluate(HEAR)


def _carried(page, framed) -> tuple[list[str], list[str]]:
    """What the bridge carried since ``_listen``: the model that each chat of the office named
    ('' for none), and for each chat that ended the model that answered or the code of its
    refusal."""
    return page.evaluate("window.carried"), framed.evaluate("window.carried")


def _until(framed, condition: str) -> None:
    """Wait until the JavaScript *condition* holds in the office's frame.

    The office's page evaluates no string (its Content-Security-Policy), which
    ``wait_for_function`` would have it do.
    """
    deadline = time.monotonic() + 60
    while not framed.evaluate(condition):
        assert time.monotonic() < deadline, condition
        time.sleep(0.02)


# Sets `turned` to the number it is given once the page has drawn itself once more and run
# what was due before; not awaited, as a hidden frame draws nothing.
TURN = "(n) => { requestAnimationFrame(() => setTimeout(() => { window.turned = n; })); }"
_TURNS = itertools.count(1)


def _turn(framed) -> None:
    """Return once the office's frame has drawn itself once more and run what was due before.

    Waited for with `_until`'s deadline: ``evaluate`` of a promise has none.
    """
    n = next(_TURNS)
    framed.evaluate(TURN, n)
    _until(framed, f"window.turned === {n}")


def _nonce(page) -> str:
    """The nonce the Sorcar page wrote into the link of its office frame."""
    found = re.search(
        r"&ai=([0-9a-f]{32})$", page.locator("iframe.office-frame").get_attribute("src")
    )
    assert found is not None
    return found.group(1)


def _raw_errors(framed, nonce: str, ids: list[str], asking: str) -> list[list[str]]:
    """The [id, code] of the error each of *ids* is answered with when *framed* posts the
    requests of the JavaScript function *asking* to the Sorcar page itself (see
    ``RAW_ERRORS``); Playwright raises, naming the ids still unanswered, after 30 s."""
    script = f"(nonce) => ({RAW_ERRORS})(nonce, {json.dumps(ids)}, {asking})"
    errors: list[list[str]] = framed.evaluate(script, nonce)
    return errors


def _tell(sender, message: dict[str, Any]) -> None:
    """Post a bridge message to the frame named ``told`` from *sender*: the page or its frame."""
    sender.evaluate(
        """(message) => {
          const page = window === top ? document : parent.document;
          page.querySelector('iframe[name=told]').contentWindow.postMessage(message, '*');
        }""",
        {"kissOfficeAi": 1, **message},
    )


def _stranger(page):
    """A second frame of the Sorcar page: a window that is not the office's."""
    page.evaluate(
        "() => document.body.appendChild("
        "Object.assign(document.createElement('iframe'), {name: 'stranger'}))"
    )
    return page.frame(name="stranger")


def _history_text(harness: ExplorerHarness) -> str:
    """Every value of every table of the daemon's history, as text."""
    assert persistence._DB_PATH.parent.parent == harness.work_dir.parent
    with contextlib.closing(sqlite3.connect(persistence._DB_PATH)) as db:
        tables = [
            name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        ]
        return "\n".join(
            repr(row) for table in tables for row in db.execute(f"SELECT * FROM [{table}]")
        )


def _files_kept(harness: ExplorerHarness) -> bytes:
    """Every file the daemon keeps: its history and settings, and the home the suite gives it."""
    kept = []
    for home in (Path(harness.tmpdir), Path(os.environ["KISS_HOME"])):
        for path in home.rglob("*"):
            with contextlib.suppress(OSError):  # a file the daemon replaces while this reads
                if path.is_file() and not path.is_symlink():
                    kept.append(path.read_bytes())
    return b"\n".join(kept)


async def _pages(harness: ExplorerHarness) -> list[ServerConnection]:
    """The connection of every page of the daemon."""
    return list(harness.server._printer._remote_clients)


async def _close(pages: list[ServerConnection]) -> None:
    """Close the connections *pages*, as a daemon that goes away does."""
    for page in pages:
        await page.close()


async def _drop_pages(harness: ExplorerHarness) -> None:
    """Close the connection of every page of the daemon, as a daemon that goes away does."""
    await _close(await _pages(harness))


def _is_none_of(pages: list[ServerConnection], frame_locals: dict[str, Any]) -> bool:
    """Whether a ``_ws_handler`` call serves a connection that is none of *pages*: a *matching*
    of ``Pause``, bound with ``partial``."""
    return frame_locals["websocket"] not in pages


@contextlib.contextmanager
def _pages_dropped(harness: ExplorerHarness) -> Iterator[None]:
    """Close the connection of every page of the daemon, as a daemon that goes away does, and
    hold the daemon where it would serve the next connection until the block is left: no page
    is connected again inside it.  (A browser that is taken offline instead keeps back what
    its open socket is sent from then on: a text of an answer that comes before the close
    keeps the close from the page, which then hears of it a minute later.)"""
    pages = harness.run(_pages(harness))
    serves_another = functools.partial(_is_none_of, pages)
    with Pause(RemoteAccessServer._ws_handler.__code__, serves_another):
        harness.run(_close(pages))
        yield


def _spent(harness: ExplorerHarness, model: str = MODEL) -> dict[str, Any]:
    """What the Spend panel is told of *model*, the one the tests ask unless they name another:
    its cost, tokens and tasks."""
    report = _request(harness, {"type": "getSpendReport"}, "spendReport")
    rows = [row for row in report["totalByModel"] if row["model"] == model]
    return rows[0] if rows else {"cost": 0.0, "tokens": 0, "tasks": 0}


def spent_at_least(spent: float, asked: float) -> bool:
    """Whether *spent*, a difference of two totals of the Spend panel, is at least *asked*: the
    floating-point error of the subtraction aside."""
    return spent >= asked or math.isclose(spent, asked, rel_tol=1e-9)


async def _signed_in(stack: contextlib.AsyncExitStack, ws_url: str) -> ClientConnection:
    """A connection to the daemon that has signed in, as a page's has."""
    page = await stack.enter_async_context(connect(ws_url, ssl=no_verify_ssl(), max_size=None))
    await page.send(json.dumps({"type": "auth", "password": ""}))
    while json.loads(await asyncio.wait_for(page.recv(), 30)).get("type") != "auth_ok":
        pass
    return page


def _command(op: str, chat_id: str = "", request: object = None, bridge: str = "tab-1") -> str:
    """An ``officeAi`` command as the Sorcar page sends it."""
    return json.dumps(
        {"type": "officeAi", "op": op, "bridge": bridge, "id": chat_id, "request": request}
    )


async def _replies(page: ClientConnection, ends: int) -> list[dict[str, Any]]:
    """What *page* hears of the bridge until *ends* chats have had their last event."""
    heard = []
    while ends:
        event = json.loads(await asyncio.wait_for(page.recv(), 50))
        if event.get("type") == "officeAiReply":
            heard.append(event)
            ends -= event["event"] in ("done", "error")
    return heard


async def _ends(ws_url: str, requests: dict[str, object]) -> dict[str, dict[str, Any]]:
    """Ask the daemon for each of *requests* as a chat, one after the other; the last event of
    each, by its id."""
    async with contextlib.AsyncExitStack() as stack:
        page = await _signed_in(stack, ws_url)
        ended = {}
        for chat_id, request in requests.items():
            await page.send(_command("chat", chat_id, request))
            (event,) = await _replies(page, 1)
            ended[event["id"]] = event
        return ended


async def _refusals(ws_url: str, requests: dict[str, object]) -> dict[str, str]:
    """The code each of *requests* is refused with as a chat (see ``_ends``), by its id."""
    ended = await _ends(ws_url, requests)
    return {
        chat_id: event.get("error", {}).get("code", "answered")
        for chat_id, event in ended.items()
    }


def test_the_daemon_refuses_what_is_no_chat_within_the_limits(harness: ExplorerHarness) -> None:
    """Invariants 2 and 3: a request is a bounded list of messages and tools, and nothing else."""
    words = {"role": "user", "content": "hello"}
    call = {"id": "c1", "type": "function", "function": {"name": "get_cell", "arguments": "{}"}}
    picture = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    linked, page = _file("https://example.com/a.pdf"), _file("data:text/html;base64,PGI+")
    requests: dict[str, object] = {
        "long": {"messages": [{"role": "user", "content": "x" * LIMITS["request_chars"]}]},
        "messages": {"messages": [words] * (LIMITS["messages"] + 1)},
        "tools": {"messages": [words], "tools": [TOOL] * (LIMITS["tools"] + 1)},
        "model": {"messages": [words], "model": "no-such-model"},
        "no-request": None,
        "no-messages": {"messages": []},
        "role": {"messages": [{"role": "root", "content": "x"}]},
        "content": {"messages": [{"role": "user", "content": 7}]},
        "link": {"messages": [{"role": "user", "content": [picture]}]},
        "file": {
            "messages": [{"role": "user", "content": [{"type": "file", "path": "/etc/passwd"}]}]
        },
        "assistant-picture": {"messages": [{"role": "assistant", "content": [dict(picture)]}]},
        "file-link": {"messages": [{"role": "user", "content": [linked]}]},
        "file-kind": {"messages": [{"role": "user", "content": [page]}]},
        "assistant-file": {"messages": [{"role": "assistant", "content": [_file(_pdf("x"))]}]},
        "calls": {"messages": [{"role": "assistant", "content": None, "tool_calls": "all"}]},
        "call": {
            "messages": [
                {"role": "assistant", "tool_calls": [{**call, "function": {"name": "x y"}}]}
            ]
        },
        "arguments": {
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [{**call, "function": {"name": "f", "arguments": "["}}],
                }
            ]
        },
        "answer": {"messages": [{"role": "tool", "content": "1"}]},
        "tool": {
            "messages": [words],
            "tools": [{"type": "function", "function": {"name": "bad name"}}],
        },
        "max_tokens": {"messages": [words], "max_tokens": 0},
        "temperature": {"messages": [words], "temperature": 3},
        "effort": {"messages": [words], "effort": "max"},
        "timeout": {"messages": [words], "timeout": -1},
    }
    refused = harness.run(_refusals(harness.ws_url, requests))
    too_large = {"long", "messages", "tools"}
    assert {name for name, code in refused.items() if code == "too_large"} == too_large
    assert refused["model"] == "model_not_allowed"
    assert {code for name, code in refused.items() if name not in too_large | {"model"}} == {
        "bad_request"
    }
    assert _chats_running() == 0


async def _asked_beside(
    ws_url: str, request: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Ask a chat from one page while a second one listens; what each heard of the bridge.

    Around the chat the first page sends what the daemon answers nothing to (a command without
    a bridge it can name, a cancel of a chat that is not there) and what it answers with an
    error (an operation it does not know); the second page asks last, for its own ``ready``.
    """
    async with contextlib.AsyncExitStack() as stack:
        asker, other = await _signed_in(stack, ws_url), await _signed_in(stack, ws_url)
        await asker.send(_command("chat", "c1", request, bridge="no bridge"))
        await asker.send(_command("chat", "bad id", request))
        await asker.send(_command("cancel", "c9"))
        await asker.send(_command("delete", "c2"))
        await asker.send(_command("chat", "c1", request))
        heard = await _replies(asker, 2)
        await other.send(_command("cancel", "c1"))
        await other.send(_command("hello"))
        beside: list[dict[str, Any]] = []
        while not beside or beside[-1]["event"] != "ready":
            event = json.loads(await asyncio.wait_for(other.recv(), 30))
            beside += [event] if event.get("type") == "officeAiReply" else []
        return heard, beside


@asks_a_model
def test_a_request_names_no_place_and_only_its_page_hears_the_answer(
    harness: ExplorerHarness,
) -> None:
    """Invariant 2: what a page adds to a request reaches nobody, least of all a URL it chose."""
    with socket.create_server(("127.0.0.1", 0)) as trap:
        trap.setblocking(False)
        url = f"http://127.0.0.1:{trap.getsockname()[1]}/v1"
        place = {
            "base_url": url,
            "endpoint": url,
            "api_key": "sk-none",
            "extra_headers": {"x-to": url},
        }
        request = {
            "messages": [{**PONG, **place, "name": url}],
            "tools": [{**TOOL, **place, "function": {**TOOL["function"], **place}}],
            "model": MODEL,
            "max_tokens": 1024,
            "temperature": 0,
            "stream": True,
            **place,
            "model_config": place,
            "work_dir": "/",
            "files": ["/etc/passwd"],
        }
        heard, beside = harness.run(_asked_beside(harness.ws_url, request))
        with pytest.raises(BlockingIOError):  # nobody connected
            trap.accept()
    assert [(event["id"], event["event"]) for event in heard if event["event"] != "text"] == [
        ("c2", "error"),
        ("c1", "done"),
    ]
    assert heard[0]["error"] == {"code": "bad_request", "message": "Unknown request."}
    result = heard[-1]["result"]
    assert "pong" in result["message"]["content"].lower() and result["message"]["tool_calls"] == []
    assert (
        "".join(event["text"] for event in heard if event["event"] == "text")
        == result["message"]["content"]
    )
    assert [event["event"] for event in beside] == ["ready"] and beside[0]["limits"] == LIMITS


def _held_at_entry(entered: list[str], go: threading.Event, frame_locals: dict[str, Any]) -> bool:
    """Note the id of the chat whose worker enters ``_run_chat`` and hold the worker until
    *go* is set (60 s at most): a *matching* of ``Pause``, bound with ``partial``.  It never
    pauses, so each worker is held, not the first alone."""
    entered.append(frame_locals["key"][2])
    go.wait(60)
    return False


def _ends_chat(chat_id: str, frame_locals: dict[str, Any]) -> bool:
    """Whether a ``_reply`` call sends the last event of the chat *chat_id*: a *matching* of
    ``Pause``, bound with ``partial``."""
    return frame_locals["chat_id"] == chat_id and frame_locals["event"] in ("done", "error")


def _end_held(chat_id: str) -> Pause:
    """The daemon held where it sends the last event of the chat *chat_id*, until released."""
    return Pause(office_ai._reply.__code__, functools.partial(_ends_chat, chat_id))


@contextlib.contextmanager
def _workers_held() -> Iterator[tuple[list[str], threading.Event]]:
    """Hold every chat worker of the daemon where it starts, before its model call, until
    the event yielded is set or the block is left; the list yielded is the ids of the chats
    whose workers started.  A held chat keeps its slot: what is admitted meanwhile is what the
    slots allow, however fast a model answers."""
    entered: list[str] = []
    go = threading.Event()
    with Pause(office_ai._run_chat.__code__, functools.partial(_held_at_entry, entered, go)):
        try:
            yield entered, go
        finally:
            go.set()


async def _crowd(
    ws_url: str, entered: list[str], go: threading.Event
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Ask more chats at once than a tab may, and than the daemon runs, while their workers
    are held (``_workers_held``); the refusals heard then, the chats admitted, and what the
    admitted ones end with once *go* is set.

    Nine chats of one tab, eight of each of three more and one of a fifth; then, when all
    have ended, a chat with a time limit it cannot meet and one that the page's end cancels.
    """
    async with contextlib.AsyncExitStack() as stack:
        page = await _signed_in(stack, ws_url)
        request = {"messages": [COUNT], "model": MODEL, "max_tokens": 1024}
        for tab, chats in (("tab-1", 9), ("tab-2", 8), ("tab-3", 8), ("tab-4", 8), ("tab-5", 1)):
            for number in range(chats):
                await page.send(_command("chat", f"{tab}.{number}", request, bridge=tab))
        refused = await _replies(page, 2)  # nothing admitted can end while it is held
        deadline = time.monotonic() + 30
        while len(entered) < office_ai._CHATS_MAX:
            assert time.monotonic() < deadline, entered
            await asyncio.sleep(0.02)
        admitted = list(entered)
        go.set()
        crowd = await _replies(page, office_ai._CHATS_MAX)
        await page.send(_command("chat", "slow", {**LONG, "timeout": 1}))
        slow = await _replies(page, 1)
        await page.send(_command("chat", "left", {**LONG, "stream": True}))
        while json.loads(await asyncio.wait_for(page.recv(), 50)).get("event") != "text":
            pass
        return refused, admitted, crowd, slow


@asks_a_model
def test_the_daemon_runs_eight_chats_of_a_tab_and_thirty_two_in_all(
    harness: ExplorerHarness,
) -> None:
    """Invariant 3: the chats at a time, the time limit, and the end of the page that asked."""
    with _workers_held() as (entered, go):
        refused, admitted, crowd, slow = harness.run(_crowd(harness.ws_url, entered, go))
    # The ninth chat of a tab, and the thirty-third in all, while every slot is taken.
    assert [(event["id"], event["error"]["code"]) for event in refused] == [
        ("tab-1.8", "busy"),
        ("tab-5.0", "busy"),
    ]
    assert len(admitted) == office_ai._CHATS_MAX
    assert {event["id"] for event in crowd} == set(admitted)
    assert "tab-1.8" not in admitted and "tab-5.0" not in admitted
    assert all(event["event"] == "done" for event in crowd)
    assert all("40" in event["result"]["message"]["content"] for event in crowd)
    assert slow[-1]["error"]["code"] == "timeout"
    # The page that asked the last chat is gone: nobody reads the essay, and nobody writes it.
    assert _chats_settle_at(0, 10)


@frames_the_office
def test_a_chat_is_answered_by_the_users_model_and_its_cost_is_accounted(
    browser,
    harness: ExplorerHarness,
    office: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A trivial prompt returns the expected word; invariants 4 and 6."""
    monkeypatch.setenv("KISS_MODEL", MODEL)  # the user's default, where no setting names another
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.DEBUG, logger="kiss")
    first_day = time.strftime("%Y-%m-%d")
    before = _spent(harness)
    context, page, framed = _open_office(browser, harness, office)
    try:
        assert page.locator("iframe.office-frame").get_attribute("sandbox") == SANDBOX
        assert framed.evaluate("[Office.ai.available, Office.ai.limits]") == [True, LIMITS]
        listed = framed.evaluate(ANSWERED.format(promise="Office.ai.models()"))
        names = [model["name"] for model in listed["models"]]
        offered = harness.server._agent_server._offered_models()
        agents = [str(e["name"]) for e in offered if str(e["name"]).startswith(("cc/", "codex/"))]
        routers = {str(entry["name"]) for entry in offered if entry["vendor"] == "Router"}
        plain = {str(entry["name"]) for entry in offered} - {*agents, *routers}
        routed = {model["name"]: model["runs"] for model in listed["models"] if "runs" in model}
        assert listed["default"] == MODEL and MODEL in names
        # The models, and before them the routers of the picker that run on one of them.
        assert names == [*routed, *(name for name in names if name in plain)]
        assert set(names) - set(routed) == plain and len(names) == len(routed) + len(plain)
        assert set(routed) <= routers and set(routed.values()) <= plain
        haiku = listed["models"][names.index(MODEL)]
        assert (
            haiku["vision"] is True and min(haiku["input"], haiku["output"], haiku["context"]) > 0
        )
        assert set(haiku) == {"name", "vendor", "input", "output", "context", "vision"}
        # The marker is in the prompt and in the reply: neither is kept anywhere.
        marker = "ZEBRA7731"
        prompt = {"role": "user", "content": f"Reply with the single word: {marker}"}
        by_default = framed.evaluate(ASK, {"messages": [prompt], "max_tokens": 1024})
        named = framed.evaluate(ASK, {"messages": [prompt], "model": MODEL, "temperature": 0})
        for answer in (by_default, named):
            assert marker in answer["message"]["content"]
            assert (
                answer["message"]["role"] == "assistant" and answer["message"]["tool_calls"] == []
            )
            assert answer["model"] == MODEL and answer["finish"] == "stop" and answer["cost"] > 0
            usage = answer["usage"]
            assert usage["input_tokens"] > 0 and usage["output_tokens"] > 0
            assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]
        capital = framed.evaluate(
            ASK,
            {
                "messages": [
                    {"role": "user", "content": 'Give the capital of France as {"capital": ...}'}
                ],
                "model": MODEL,
                "json": True,
            },
        )
        assert json.loads(capital["message"]["content"]) == {"capital": "Paris"}
        # With a low effort the model does not reason first: the number alone is a few tokens.
        product = framed.evaluate(
            ASK,
            {
                "messages": [
                    {"role": "user", "content": "What is 17 * 23? Answer with the number only."}
                ],
                "model": MODEL,
                "effort": "low",
            },
        )
        assert "391" in product["message"]["content"] and product["usage"]["output_tokens"] <= 12
        # A reply the output cap cuts short says so, or is an error when nothing was written yet.
        cut = framed.evaluate(ASK, {"messages": [ESSAY], "model": MODEL, "max_tokens": 40})
        assert cut.get("finish") == "length" or cut["code"] == "model_error"
        for model in ["no-such-model", *agents[:1], *sorted(routers - set(routed))[:1]]:
            refused = framed.evaluate(ASK, {"messages": [PONG], "model": model})
            assert refused["code"] == "model_not_allowed"
    finally:
        context.close()
    after = _spent(harness)
    days = len({first_day, time.strftime("%Y-%m-%d")})
    calls = [by_default, named, capital, product]
    spent, asked = after["cost"] - before["cost"], sum(answer["cost"] for answer in calls)
    assert spent_at_least(spent, asked), (spent, asked)
    assert after["tokens"] - before["tokens"] >= sum(
        answer["usage"]["total_tokens"] for answer in calls
    )
    assert after["tasks"] - before["tasks"] in range(days + 1)  # a row a day for the model
    kept = _history_text(harness)
    assert "KISS Office AI" in kept and marker not in kept and "Paris" not in kept
    assert marker.encode() not in _files_kept(harness)
    assert marker not in caplog.text and "Paris" not in caplog.text


@posix_only("the launcher forks its two processes")
def test_two_processes_on_one_home_record_every_charge(tmp_path: Path) -> None:
    """Invariant 4: the charges of two processes that both find no row yet are both kept."""
    # Both charges are of one local day: a time zone where it is about noon now.
    ahead = 12 - time.gmtime().tm_hour
    launched = run_process_group(
        [sys.executable, "-c", RACE],
        180,
        env={
            **os.environ,
            "KISS_HOME": str(tmp_path),
            "PYTHONPATH": os.pathsep.join(sys.path),
            "TZ": f"NOON{-ahead:+d}",  # POSIX counts the hours west of UTC
        },
    )
    assert launched.returncode == 0, launched.stderr
    with contextlib.closing(sqlite3.connect(tmp_path / "history.db")) as db:
        rows = db.execute(
            "SELECT steps, tokens, cost, success, is_cron FROM task_history"
        ).fetchall()
    # One automatic row with the sums of both charges, not a user prompt.
    assert rows == [(2, 200, 1.0, 1, 1)], launched.stderr


def test_a_model_removed_from_the_settings_is_refused_by_the_next_chat(
    harness: ExplorerHarness,
) -> None:
    """Invariant 2: a chat runs on a model that is the user's at the moment it is asked."""
    name = "office-ai-removed"
    added = {"type": "saveMyModel", "name": name, "endpoint": "http://127.0.0.1:9/v1"}
    try:
        _request(harness, added, "myModelsData")
        listed = _request(harness, json.loads(_command("models", "m1")), "officeAiReply")
    finally:  # no later test finds it in the settings
        _request(harness, {"type": "deleteMyModel", "name": name}, "myModelsData")
    refused = harness.run(_refusals(harness.ws_url, {"c1": {"messages": [PONG], "model": name}}))
    assert name in [model["name"] for model in listed["models"]]  # the user's while it was there
    assert refused == {"c1": "model_not_allowed"}


def _tokens_grew(harness: ExplorerHarness, model: str, before: int) -> bool:
    """Whether the Spend panel counts more tokens of *model* than *before*."""
    return bool(_spent(harness, model)["tokens"] > before)


def _calls(model: str) -> int:
    """How many calls of *model* the history has booked: the steps of its rows."""
    with contextlib.closing(sqlite3.connect(persistence._DB_PATH)) as db:
        counted = db.execute(
            "SELECT COALESCE(SUM(steps), 0) FROM task_history WHERE model = ?", (model,)
        ).fetchone()
    return int(counted[0])


@pytest.mark.parametrize(
    ("stream", "ending"),
    [([_CHAT_CHUNKS[0]], "error"), ([_CHAT_CHUNKS[0], _FINISH], "result")],
    ids=["cut", "finished"],
)
def test_a_chat_whose_stream_reports_no_usage_costs_what_openrouter_billed_for_it(
    harness: ExplorerHarness, stream: list[bytes], ending: str
) -> None:
    """Invariant 4: a chat is the user's spend also when its stream ends without its usage.

    OpenRouter bills a stream that the client left or lost for its whole prompt, and says so
    seconds later, in its record of the generation.  The chat ends with an error where the
    stream was cut, and with its reply where only the usage was lost; the cost and the tokens
    of the record reach the Spend panel either way, as the one call the chat made.
    """
    name = "openrouter/office-ai/cut-stream"  # a model of the test's own, on its loopback
    _OpenRouter.streams, _OpenRouter.records, _OpenRouter.asked = [stream], [_RECORD], []
    _OpenRouter.record_gate = None
    before, calls = _spent(harness, name), _calls(name)
    with serve_loopback(_OpenRouter) as base_url:
        added = {"type": "saveMyModel", "name": name, "endpoint": base_url, "apiKey": "test-key"}
        try:
            _request(harness, added, "myModelsData")
            ended = harness.run(_ends(harness.ws_url, {"c1": {"messages": [PONG], "model": name}}))
            # The record is asked for two seconds after the stream ended.
            booked = wait_for(functools.partial(_tokens_grew, harness, name, before["tokens"]), 15)
        finally:  # no later test finds it in the settings
            _request(harness, {"type": "deleteMyModel", "name": name}, "myModelsData")
    after = _spent(harness, name)
    assert ending in ended["c1"], ended
    assert _OpenRouter.asked == ["/v1/generation?id=chatcmpl-usage"]
    assert booked and after["tokens"] - before["tokens"] == 3004
    assert after["cost"] - before["cost"] == pytest.approx(0.0125)
    assert _calls(name) - calls == 1


@asks_a_model
def test_a_router_of_the_picker_runs_a_chat_on_its_session_model(
    harness: ExplorerHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model-routing SEA is listed with the model its sessions run on.  A chat that names it
    is that model's, and so is one that names no model while another router is the user's
    default: each is answered by the model of its own router, and billed to it."""
    usual = "officeusual"  # the user's default: a router too, whose sessions run on OTHER
    routers = {
        **ROUTERS,
        usual: f"settings | {{'model': {OTHER!r}}}",
        "officeplain": "settings",  # names no model: its sessions run on the catalog's default
        "officeagent": "settings | {'model': 'cc/claude-opus-5-5-medium'}",  # a command line
        "officebroken": "settings[0]",  # settings that do not load
    }
    monkeypatch.setenv("KISS_MODEL", usual)
    before = [_spent(harness, model)["cost"] for model in (MODEL, OTHER)]
    with routers_picked(tmp_path, routers):
        offered = [str(model["name"]) for model in harness.server._agent_server._offered_models()]
        listed = _request(harness, json.loads(_command("models", "m1")), "officeAiReply")
        ended = harness.run(
            _ends(
                harness.ws_url,
                {
                    "named": {"messages": [PONG], "model": ROUTER},
                    "unnamed": {"messages": [PONG]},
                    "agent": {"messages": [PONG], "model": "officeagent"},
                    "broken": {"messages": [PONG], "model": "officebroken"},
                },
            )
        )
    assert set(routers) <= set(offered)  # the picker of KISS Sorcar lists all five
    by_name = {model["name"]: model for model in listed["models"]}
    for router, runs in ((ROUTER, MODEL), (usual, OTHER)):
        told = {**by_name[runs], "name": router, "vendor": "Router", "runs": runs}
        assert by_name[router] == told
    assert by_name["officeplain"]["runs"] == get_default_model()
    assert "officeagent" not in by_name and "officebroken" not in by_name
    assert listed["default"] == usual
    answers = [ended[chat_id]["result"] for chat_id in ("named", "unnamed")]
    for answer in answers:
        assert "pong" in answer["message"]["content"].lower() and answer["cost"] > 0
    assert [answer["model"] for answer in answers] == [MODEL, OTHER]
    refused = [ended[chat_id]["error"]["code"] for chat_id in ("agent", "broken")]
    assert refused == ["model_not_allowed", "model_not_allowed"]
    # Each model is billed its own chat, and the refused chats cost nothing.
    billed = [_spent(harness, model)["cost"] for model in (MODEL, OTHER)]
    assert [now - was for now, was in zip(billed, before)] == [
        pytest.approx(answer["cost"]) for answer in answers
    ]


def _offered_with(router: str) -> tuple[list[dict[str, Any]], str]:
    """What a daemon offers: the router *router* and MODEL."""
    return [
        {"name": router, "vendor": "Router", "inp": 0.0, "out": 0.0},
        {"name": MODEL, "vendor": "Anthropic", "inp": 1.0, "out": 5.0},
    ], MODEL


def _listed(router: str = "officeslow") -> list[str]:
    """The names a ``models`` request lists where *router* is offered."""
    command = {"connId": "c1", "bridge": "b1", "id": "i1", "op": "models"}
    offered = functools.partial(_offered_with, router)
    heard: list[dict[str, Any]] = []  # its own: chats of the test send to theirs meanwhile
    office_ai.handle(command, "", offered, functools.partial(_append, heard))
    (listing,) = heard
    return [model["name"] for model in listing["models"]]


def _list_into(listings: list[list[str]]) -> None:
    """Append to *listings* what ``_listed`` lists: the work of a thread that lists."""
    listings.append(_listed())


def _append(heard: list[dict[str, Any]], event: dict[str, Any], conn_id: str) -> None:
    """The ``send`` of the bridge in ``_listed``: *event* is appended to *heard*."""
    heard.append(event)


def _session_readers() -> int:
    """How many routers' settings the bridge is reading now: each has a thread of this name."""
    return sum(thread.name == "office-ai-session-model" for thread in threading.enumerate())


def _router_work(producers: list[threading.Thread]) -> list[str]:
    """The threads that may still read a router: *producers* alive, chats and readers."""
    names = ("office-ai-chat", "office-ai-session-model", "sea-model-check")
    return [thread.name for thread in producers if thread.is_alive()] + [
        thread.name for thread in threading.enumerate() if thread.name in names
    ]


@contextlib.contextmanager
def _gates(*gates: Path) -> Iterator[list[threading.Thread]]:
    """The FIFOs *gates*, which routers' code reads, and a list for the test's own threads
    that list models: at the end each gate is written to until none of those threads, no
    chat and no router reader runs (10 s at most, else the test fails), however it ended, so
    nothing reads a router once the registry is restored."""
    for gate in gates:
        os.mkfifo(gate)
    producers: list[threading.Thread] = []
    try:
        yield producers
    finally:
        deadline = time.monotonic() + 10
        while _router_work(producers) and time.monotonic() < deadline:
            for gate in gates:
                _open_gate(gate)
            time.sleep(0.02)
        assert not _router_work(producers), _router_work(producers)


def _open_gate(gate: Path) -> bool:
    """Write to the FIFO *gate* where a reader has it open; whether one had."""
    try:
        writer = os.open(gate, os.O_WRONLY | os.O_NONBLOCK)
    except OSError:  # ENXIO: no reader has opened it
        return False
    try:
        os.write(writer, b"x")
    except BrokenPipeError:  # the reader, let go by an earlier write, closed it since the open
        return False
    finally:
        os.close(writer)
    return True


def _readers_settle_at(count: int) -> bool:
    """Whether the bridge reads *count* routers' settings within 10 s."""
    deadline = time.monotonic() + 10
    while _session_readers() != count and time.monotonic() < deadline:
        time.sleep(0.02)
    return _session_readers() == count


def _release(gate: Path) -> None:
    """Let the reader that opens the FIFO *gate* within 10 s read it."""
    deadline = time.monotonic() + 10
    while not _open_gate(gate):
        assert time.monotonic() < deadline, f"nobody read {gate}"
        time.sleep(0.02)


def _held(gate: Path) -> str:
    """Router settings that answer MODEL once the FIFO *gate* is written."""
    read = f"__import__('pathlib').Path({str(gate)!r}).read_text()"  # closes the FIFO it read
    return f"{read} and settings | {{'model': {MODEL!r}}}"


def _chat_ended(
    heard: list[dict[str, Any]], chat_id: str, request: dict[str, Any], router: str = "officeslow",
) -> str:
    """The error code the chat *request* ends with within 2 s where *router* is offered,
    cancelled 0.2 s in unless it sets a timeout (``""`` when it has not ended by then)."""
    command = {"connId": "c1", "bridge": "b1", "id": chat_id, "op": "chat", "request": request}
    send, offered = functools.partial(_append, heard), functools.partial(_offered_with, router)
    office_ai.handle(command, "", offered, send)
    if "timeout" not in request:
        time.sleep(0.2)
        office_ai.handle({**command, "op": "cancel"}, "", offered, send)
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        ends = [e for e in list(heard) if e["id"] == chat_id and e["event"] in ("done", "error")]
        if ends:
            return str(ends[0].get("error", {}).get("code", "done"))
        time.sleep(0.02)
    return ""


@posix_only("the router's settings() waits on a FIFO")
def test_a_router_whose_settings_do_not_return_holds_no_listing(tmp_path: Path) -> None:
    """A router whose ``settings()`` does not return (it reads a FIFO nobody writes yet) holds
    no chat past its timeout or its cancel, and is left out of a models listing after
    ``MODEL_CHECK_TIMEOUT_SECONDS``; a later listing is answered at once and starts no second
    reader, and the router edited to answer is listed though the old text's reader still
    waits."""
    gate = tmp_path / "gate"
    heard: list[dict[str, Any]] = []
    listings: list[list[str]] = []
    with routers_picked(tmp_path, {"officeslow": _held(gate)}), _gates(gate) as producers:
        asker = threading.Thread(target=_list_into, args=(listings,), daemon=True)
        producers.append(asker)
        asker.start()
        ask = {"messages": [{"role": "user", "content": "Say hi."}], "model": MODEL}
        assert _chat_ended(heard, "t1", {**ask, "timeout": 0.2}) == "timeout"
        assert _chat_ended(heard, "t2", ask) == "cancelled"
        asker.join(sea_commands.MODEL_CHECK_TIMEOUT_SECONDS + 10)
        assert not asker.is_alive() and listings == [[MODEL]]
        started = time.monotonic()
        assert _listed() == [MODEL] and time.monotonic() - started < 1
        assert _session_readers() == 1
        script = tmp_path / "officeslow" / "officeslow_sea.py"
        script.write_text(ROUTER_SEA.format(settings=ROUTERS[ROUTER]), encoding="utf-8")
        assert _listed() == ["officeslow", MODEL]
        _release(gate)  # the old reader's open has been waiting for a writer


@posix_only("the router's base class waits on a FIFO")
def test_a_router_whose_base_is_repaired_is_listed_once_a_thread_is_free(tmp_path: Path) -> None:
    """An edit of a router's base class alone is a new revision of the router: each of two
    held texts of the base has a reader, a third text is not read beside them (no answer of
    another text is its model), and once one of them has returned the repaired router is
    listed."""
    gates = [tmp_path / "g1", tmp_path / "gate2"]  # held texts of two sizes: two revisions
    base = tmp_path / "base.py"
    script = tmp_path / "officebased" / "officebased_sea.py"
    script.parent.mkdir()
    script.write_text(
        "from kiss.agents.sorcar.sea_commands import sea_class\n\n\n"
        f"class Sea(sea_class({str(base)!r})):\n    pass\n",
        encoding="utf-8",
    )
    heard: list[dict[str, Any]] = []
    ask = {"messages": [{"role": "user", "content": "Say hi."}], "model": MODEL, "timeout": 0.2}
    with routers_picked(tmp_path, {}), _gates(*gates):
        for number, gate in enumerate(gates):
            base.write_text(ROUTER_SEA.format(settings=_held(gate)), encoding="utf-8")
            assert _chat_ended(heard, f"b{number}", ask, "officebased") == "timeout"
            assert _readers_settle_at(number + 1)
        base.write_text(ROUTER_SEA.format(settings=ROUTERS[ROUTER]), encoding="utf-8")
        assert _listed("officebased") == [MODEL] and _session_readers() == 2
        _release(gates[0])
        assert _readers_settle_at(1)
        assert _listed("officebased") == ["officebased", MODEL]
        _release(gates[1])
        assert _readers_settle_at(0)


@posix_only("the router's register_as_model() waits on a FIFO")
def test_a_chat_ends_while_the_picker_waits_for_a_router(tmp_path: Path) -> None:
    """A chat whose model list waits for a router's ``register_as_model()`` (it reads a FIFO
    nobody writes yet) ends at its timeout and at its cancel, not at the picker's deadline."""
    gate = tmp_path / "gate"
    script = tmp_path / "officereg" / "officereg_sea.py"
    script.parent.mkdir()
    held = ROUTER_SEA.format(settings=ROUTERS[ROUTER]).replace(
        "return True", f"return __import__('pathlib').Path({str(gate)!r}).read_text() == 'x'"
    )
    script.write_text(held, encoding="utf-8")
    heard: list[dict[str, Any]] = []
    ask = {"messages": [{"role": "user", "content": "Say hi."}], "model": MODEL}
    with routers_picked(tmp_path, {}), _gates(gate):
        assert _chat_ended(heard, "r1", {**ask, "timeout": 0.2}, "officereg") == "timeout"
        assert _chat_ended(heard, "r2", ask, "officereg") == "cancelled"
        _release(gate)
        assert _listed("officereg") == ["officereg", MODEL]


@frames_the_office
def test_text_streams_before_the_final_message(
    browser, harness: ExplorerHarness, office: str
) -> None:
    context, _page, framed = _open_office(browser, harness, office)
    try:
        framed.evaluate(START, {"messages": [COUNT], "model": MODEL})
        _until(framed, "settled")
        ended = framed.evaluate("asked")
        assert "result" in ended, ended
        answer = ended["result"]
        # Text was there while the chat had not ended.
        assert framed.evaluate("textBeforeEnd") is True
        pieces = framed.evaluate("pieces")
        assert len(pieces) > 1 and "".join(pieces) == answer["message"]["content"]
        assert re.findall(r"\d+", answer["message"]["content"]) == [str(n) for n in range(1, 41)]
    finally:
        context.close()


@frames_the_office
def test_a_tool_call_is_answered_by_the_page_and_the_model_uses_the_value(
    browser,
    harness: ExplorerHarness,
    office: str,
) -> None:
    context, _page, framed = _open_office(browser, harness, office)
    try:
        # The loop every AI feature of the office runs: the daemon runs no tool.
        rounds = framed.evaluate(
            """async ([model, tool]) => {
          const cells = {B2: '4711'};
          const messages = [{role: 'user', content: 'What is in cell B2? Use the tool.'}];
          const rounds = [];
          for (let round = 0; round < 4; round++) {
            const reply = await Office.ai.chat({messages, tools: [tool], model});
            rounds.push(reply);
            messages.push(reply.message);
            if (!reply.message.tool_calls.length) break;
            for (const call of reply.message.tool_calls) {
              const cell = JSON.parse(call.function.arguments).cell.toUpperCase();
              messages.push({role: 'tool', tool_call_id: call.id, content: cells[cell] || '#N/A'});
            }
          }
          return rounds;
        }""",
            [MODEL, TOOL],
        )
        assert rounds[0]["finish"] == "tool_calls" and rounds[-1]["finish"] == "stop"
        call = rounds[0]["message"]["tool_calls"][0]
        assert call["type"] == "function" and call["function"]["name"] == "get_cell" and call["id"]
        assert json.loads(call["function"]["arguments"])["cell"].upper() == "B2"
        assert "4711" in rounds[-1]["message"]["content"].replace(",", "")
    finally:
        context.close()


@frames_the_office
def test_a_picture_is_seen_by_the_model(browser, harness: ExplorerHarness, office: str) -> None:
    context, _page, framed = _open_office(browser, harness, office)
    try:
        content = [
            {"type": "text", "text": "Which colour fills this picture? Answer with one word."},
            {"type": "image_url", "image_url": {"url": _png(255, 0, 0)}},
        ]
        answer = framed.evaluate(
            ASK, {"messages": [{"role": "user", "content": content}], "model": MODEL}
        )
        assert "red" in answer["message"]["content"].lower()
    finally:
        context.close()


@frames_the_office
def test_a_pdf_is_read_by_the_model(browser, harness: ExplorerHarness, office: str) -> None:
    """A user's message may hold a PDF (the import of a table from a PDF sends one): the
    model reads what the page of the PDF shows."""
    context, _page, framed = _open_office(browser, harness, office)
    try:
        content = [
            {"type": "text", "text": "Which fruit does this PDF name? Answer with one word."},
            _file(_pdf("The fruit of the day is the mango.")),
        ]
        answer = framed.evaluate(
            ASK, {"messages": [{"role": "user", "content": content}], "model": MODEL}
        )
        assert "mango" in answer["message"]["content"].lower()
    finally:
        context.close()


@frames_the_office
def test_an_abort_a_closed_tab_and_a_lost_daemon_stop_the_model(
    browser,
    harness: ExplorerHarness,
    office: str,
) -> None:
    context, page, framed = _open_office(browser, harness, office)
    try:
        # A signal that is aborted already asks nothing.
        assert (
            framed.evaluate("""async () => {
          const stop = new AbortController();
          stop.abort();
          return Office.ai.chat({messages: [], signal: stop.signal}).catch((error) => error.code);
        }""")
            == "cancelled"
        )
        assert _chats_running() == 0
        # An abort while the model writes: the promise rejects at once, and the daemon stops asking.
        aborted = framed.evaluate(
            """async (request) => {
          const stop = new AbortController();
          const pieces = [];
          const chat = Office.ai.chat({...request, signal: stop.signal, onText: (text) => {
            pieces.push(text);
            stop.abort();
          }});
          return chat.then(() => 'answered', (error) => [error.code, pieces.length]);
        }""",
            LONG,
        )
        assert aborted == ["cancelled", 1]
        assert _chats_settle_at(0, 10)
        # The daemon drops the page while the model writes: the chat fails, and so does what
        # is asked before the page has connected again (half a second later at the earliest).
        framed.evaluate(START, LONG)
        _until(framed, "pieces.length > 0")
        framed.evaluate(
            """([request, nonce]) => {
          const code = (asking) => asking.then(() => 'answered', (error) => error.code);
          window.heard = [];
          addEventListener('message', ({data}) => data.kissOfficeAi && heard.push(data.id));
          window.lost = asked.then(async (first) => {
            // A cancel that cannot leave needs no answer: the chat and the list get theirs.
            parent.postMessage({kissOfficeAi: 1, nonce, type: 'cancel', id: 'quiet'}, '*');
            return [first, await code(Office.ai.chat(request)), await code(Office.ai.models())];
          });
        }""",
            [{"messages": [PONG], "model": MODEL}, _nonce(page)],
        )
        # The daemon serves no connection meanwhile: the page cannot connect again before the
        # frame has asked.
        with _pages_dropped(harness):
            assert framed.evaluate(ANSWERED.format(promise="lost")) == [
                {"code": "unavailable"},
                "unavailable",
                "unavailable",
            ]
            assert "quiet" not in framed.evaluate("heard")
        assert _chats_settle_at(0, 10)
        # The page connects again by itself: the same frame asks again.
        page.wait_for_function(
            "document.getElementById('kiss-server-loading').style.display === 'none'"
        )
        assert framed.evaluate("Office.ai.available") is True
        assert (
            "pong"
            in framed.evaluate(ASK, {"messages": [PONG], "model": MODEL})["message"][
                "content"
            ].lower()
        )
        # The tab is closed while the model writes: nobody is left to read it.
        framed.evaluate(START, LONG)
        _until(framed, "pieces.length > 0")
        assert _chats_running() == 1
        _close_active_tab(page)
        assert _chats_settle_at(0, 10)
    finally:
        context.close()


@frames_the_office
def test_a_burst_waits_for_its_turn_and_every_chat_completes(
    browser, harness: ExplorerHarness, office: str
) -> None:
    context, _page, framed = _open_office(browser, harness, office)
    try:
        with _workers_held() as (entered, go):
            # Twenty chats at once, of which the last is taken back while it waits.
            framed.evaluate(
                """(model) => {
          const stop = new AbortController();
          const count = (n) => `Count from ${n} to ${n + 30}, one number per line.`;
          const ask = (n) => Office.ai.chat({
            messages: [{role: 'user', content: count(n)}],
            model, signal: n === 2000 ? stop.signal : undefined,
          }).then((reply) => reply.message.content, (error) => error.code);
          window.answers = null;
          Promise.all(Array.from({length: 20}, (_, at) => ask(100 * (at + 1)))).then((all) => {
            answers = all;
          });
          stop.abort();
        }""",
                MODEL,
            )
            # While no chat can end, the page has as many running as a tab may, all admitted.
            assert wait_for(lambda: len(entered) >= LIMITS["concurrent"], 30), entered
            with office_ai._chats_lock:
                occupied = len(office_ai._chats)
            admitted = list(entered)
            go.set()
        deadline = time.monotonic() + 120
        while (answers := framed.evaluate("answers")) is None:
            assert time.monotonic() < deadline
            time.sleep(0.05)
    finally:
        context.close()
    assert len(admitted) == occupied == LIMITS["concurrent"]
    assert answers[-1] == "cancelled"
    # More than the daemon lets a tab run were asked, and none was turned away: they waited.
    for at, answer in enumerate(answers[:-1]):
        first = 100 * (at + 1)
        assert str(first) in answer and str(first + 30) in answer


@opens_the_office_tile
def test_the_sorcar_page_hears_only_its_office_frame_with_its_nonce(
    browser,
    harness: ExplorerHarness,
    office: str,
) -> None:
    """Invariant 1, the Sorcar page: another window or another nonce gets no answer."""
    context, page, framed = _open_office(browser, harness, office)
    try:
        nonce, stranger = _nonce(page), _stranger(page)
        listen = """() => {
          window.heard = [];
          addEventListener('message', ({data}) => data.kissOfficeAi && heard.push(data.id));
        }"""
        framed.evaluate(listen)
        stranger.evaluate(listen)
        ask = {"type": "models", "id": "forged"}
        framed.evaluate(
            POST, ["parent", {**ask, "nonce": "0" * 32}]
        )  # the office's frame, another nonce
        framed.evaluate(POST, ["parent", ask])  # and none
        stranger.evaluate(POST, ["parent", {**ask, "nonce": nonce}])  # the nonce, another window
        framed.evaluate(
            POST, ["parent", {"type": "open", "id": "forged", "nonce": nonce}]
        )  # no request
        # The office's own request, sent after them, is answered: theirs would have been by now.
        framed.evaluate(POST, ["parent", {**ask, "id": "real", "nonce": nonce}])
        _until(framed, "heard.includes('real')")
        page.evaluate("() => new Promise((resolve) => setTimeout(resolve, 300))")
        assert framed.evaluate("heard") == ["real"] and stranger.evaluate("heard") == []
    finally:
        context.close()


@frames_the_office
def test_the_office_hears_only_its_parent_with_its_nonce(
    browser, harness: ExplorerHarness, office: str
) -> None:
    """Invariant 1, the office's page: only its parent's message with the nonce is a reply."""
    context, page, framed = _open_office(browser, harness, office)
    first, second = _end_held("1"), _end_held("2")  # the page's first request has the id 1
    try:
        with Pauses(first, second):
            nonce, stranger = _nonce(page), _stranger(page)
            request = {"messages": [COUNT], "model": MODEL}
            framed.evaluate(FORGERIES_SEEN)
            framed.evaluate(START, request)
            assert first.paused.wait(60)  # the model has answered; the page has not heard it
            for chat in ("1", "2"):
                done = {"type": "done", "id": chat, "result": FORGED}
                text = {"type": "text", "id": chat, "text": "FORGED"}
                page.evaluate(POST, ["own", {**done, "nonce": "0" * 32}])  # another nonce
                page.evaluate(POST, ["own", {**text, "nonce": "0" * 32}])
                page.evaluate(POST, ["own", done])  # and none
                stranger.evaluate(
                    POST, ["office", {**done, "nonce": nonce}]
                )  # the nonce, another window
                stranger.evaluate(POST, ["office", {**text, "nonce": nonce}])
            _until(framed, "forgeries === 10")  # the office has had every one of them
            assert framed.evaluate("settled") is False
            first.release()
            answer = framed.evaluate(ANSWERED.format(promise="asked"))["result"]
            assert "FORGED" not in answer["message"]["content"] + "".join(
                framed.evaluate("pieces")
            )
            assert "40" in answer["message"]["content"] and answer["cost"] > 0
            # The same message from the parent with the nonce is the reply: nothing else
            # differed.  The daemon's own last event of this chat waits meanwhile.
            framed.evaluate(START, request)
            assert second.paused.wait(60)
            page.evaluate(
                POST, ["own", {"type": "done", "id": "2", "result": FORGED, "nonce": nonce}]
            )
            assert framed.evaluate(ANSWERED.format(promise="asked")) == {"result": FORGED}
    finally:
        context.close()
    assert not first.expired and not second.expired
    assert _chats_settle_at(0, 30)


@needs_office
def test_a_frame_the_page_did_not_make_is_not_answered_and_works_without_ai(
    browser,
    harness: ExplorerHarness,
    office: str,
) -> None:
    """Invariants 1 and 5: no parent that answers, no AI, and the office as it was."""
    context, page = _open_page(browser, harness)
    try:
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        stranger = _stranger(page)
        nonce = "ab" * 16
        for name in ("quiet", "told"):
            link = _request(harness, {"type": "officeOpen", "theme": "dark"}, "officeLink")["url"]
            page.evaluate(
                "([name, src]) => document.body.appendChild(Object.assign("
                "document.createElement('iframe'), {name, src, className: 'office-frame'}))",
                [name, f"{link}&ai={nonce}"],
            )
            page.frame_locator(f"iframe[name={name}]").locator(
                "body[data-status='online']"
            ).wait_for(timeout=30000)
        quiet, told = page.frame(name="quiet"), page.frame(name="told")
        # A hello that comes from a frame of the office, with a nonce, but not from a frame the
        # page made: it is not answered, and neither is what looks like an answer to it.
        ready = {"type": "ready", "limits": LIMITS}
        _tell(page, {**ready, "nonce": "0" * 32})  # the parent, another nonce
        _tell(stranger, {**ready, "nonce": nonce})  # the nonce, another window
        _tell(page, {"type": "ready", "nonce": nonce})  # the parent and the nonce, no limits
        assert told.evaluate("Office.ai.available") is False
        # The parent's answer with the nonce is the only one that counts.
        _tell(page, {**ready, "nonce": nonce})
        assert told.evaluate(
            "Office.ai.ready.then((ready) => [ready, Office.ai.available, Office.ai.limits])"
        ) == [
            True,
            True,
            LIMITS,
        ]
        # Without any answer the office gives up after ten seconds, and works as it did before.
        assert quiet.evaluate(
            "Office.ai.ready.then((ready) => [ready, Office.ai.available, Office.ai.limits])"
        ) == [
            False,
            False,
            None,
        ]
        assert quiet.evaluate(ASK, {"messages": [PONG]})["code"] == "unavailable"
        assert quiet.evaluate("Office.ai.models().catch((error) => error.code)") == "unavailable"
        assert "on alpha" in quiet.locator("#status").inner_text()
        assert errors == [] and _chats_running() == 0
    finally:
        context.close()


@needs_office
def test_the_office_opened_in_a_window_of_its_own_has_no_ai(
    browser, harness: ExplorerHarness, office: str
) -> None:
    """Invariant 5: without a parent nothing is asked and nothing is thrown."""
    link = _request(harness, {"type": "officeOpen", "theme": "dark"}, "officeLink")["url"]
    context = browser.new_context(viewport={"width": 1300, "height": 800})
    try:
        page = context.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda said: errors.append(said.text) if said.type == "error" else None)
        page.goto(f"{link}&ai={'ab' * 16}")
        page.locator("body[data-status='online']").wait_for(timeout=30000)
        assert page.evaluate(
            "Office.ai.ready.then((ready) => [ready, Office.ai.available, Office.ai.limits])"
        ) == [
            False,
            False,
            None,
        ]
        assert page.evaluate(ASK, {"messages": [PONG]})["code"] == "unavailable"
        assert page.evaluate("Office.ai.chat().catch((error) => error.code)") == "unavailable"
        unheard = "Office.ai.transcribe('AAAA').catch((error) => error.code)"
        assert page.evaluate(unheard) == "unavailable"
        assert errors == []
    finally:
        context.close()


@needs_office
@the_tile_opens_the_office
def test_a_chat_before_the_hello_is_refused_by_the_sorcar_page(
    browser, harness: ExplorerHarness, office: str
) -> None:
    """An office that serves no ``ai.js`` (one built before it) says no hello: no chat for it,
    and none of its sounds is written down."""
    context, page = _open_page(browser, harness)
    try:
        context.route("**/office/ai.js", lambda route: route.abort())
        _show_view(page, "launcher")
        page.click("#documents-btn")
        inside = page.frame_locator("iframe.office-frame")
        inside.locator("body[data-status='online']").wait_for(timeout=30000)
        framed = next(one for one in page.frames if one.url.startswith(office))
        assert framed.evaluate("typeof Office.ai") == "undefined"
        refused = _raw_errors(
            framed,
            _nonce(page),
            ["early", "sound"],
            """(ask) => {
          const request = {messages: [{role: 'user', content: 'hello'}]};
          ask({type: 'chat', id: 'early', request});
          ask({type: 'transcribe', id: 'sound', audio: 'AAAA'});
        }""",
        )
        assert refused == [["early", "unavailable"], ["sound", "unavailable"]]
        assert _chats_running() == 0
    finally:
        context.close()


@frames_the_office
def test_a_request_that_is_too_large_is_refused_by_each_page(
    browser, harness: ExplorerHarness, office: str
) -> None:
    """Invariant 3: the size of a request, at the office's page and at the Sorcar page."""
    context, page, framed = _open_office(browser, harness, office)
    try:
        refused = framed.evaluate("""async () => {
          const content = 'x'.repeat(Office.ai.limits.request_chars);
          const circle = {role: 'user'};
          circle.content = [circle];
          const codes = [];
          for (const messages of [[{role: 'user', content}], [circle]]) {
            codes.push(await Office.ai.chat({messages}).catch((error) => error.code));
          }
          return codes;
        }""")
        assert refused == ["too_large", "bad_request"]
        # A frame that does not ask through Office.ai: the Sorcar page measures the request
        # itself.  This one is larger than a frame the daemon takes from a page (64 MiB): put
        # on the page's connection it would have cost the page that connection.
        raw = _raw_errors(
            framed,
            _nonce(page),
            ["raw", "ring"],
            """(ask) => {
          const ring = {};
          ring.ring = ring;
          const long = {messages: [{role: 'user', content: 'x'.repeat(70 << 20)}]};
          ask({type: 'chat', id: 'raw', request: long});
          ask({type: 'chat', id: 'ring', request: ring});
        }""",
        )
        assert raw == [["raw", "too_large"], ["ring", "bad_request"]]
        assert (
            "pong"
            in framed.evaluate(ASK, {"messages": [PONG], "model": MODEL})["message"][
                "content"
            ].lower()
        )
        assert (
            page.evaluate("document.getElementById('kiss-server-loading').style.display") == "none"
        )
    finally:
        context.close()

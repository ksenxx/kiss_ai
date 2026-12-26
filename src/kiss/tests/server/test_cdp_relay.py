# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `daemon` / `page_server` / `unattended` fixtures are
# imported from the service test module and re-exported for pytest)
"""E2E: the DevTools endpoint an agent drives a page of the Browser tab through.

A page streamed to a viewer on a HiDPI screen is drawn enlarged by a
browser nobody can look at (headed on Xvfb, headless), and
:mod:`kiss.server.cdp_relay` keeps the agent's pointer positions and
screenshots in CSS pixels.  The tests drive a real browser through
:class:`AgentServer`: the real :class:`WebUseTool`, bare DevTools
clients, agents and a viewer at work while the page's size and scale
change, a page and a frame whose script hangs, a tab that closes under
a screenshot, a page held for longer than a hold may last, an agent
that leaves and a relay that closes while a press is held back, and a
browser that is gone.

One branch of the relay is reached only by chance: an agent that leaves
while its screenshot is being taken is either cancelled with it or
finds its connection closed when the answer is sent, whichever comes
first.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import functools
import gc
import json
import os
import re
import shutil
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from playwright._impl._connection import Connection
from websockets.asyncio import client as ws_async
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync import client as ws_sync

from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.server.browser_tab import _ANSWER_TIMEOUT, BrowserTabService
from kiss.server.cdp_relay import _HOLD_TIMEOUT, CdpRelay
from kiss.server.server import AgentServer
from kiss.tests.conftest import (
    no_descriptor_left,
    nproc_limit_lowered_to_one,
    thread_start_can_be_starved,
)
from kiss.tests.server.frame_picture import picture
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_browser_tab_service import (
    _PLAYWRIGHT_CACHE,
    _browser_pid,
    _click,
    _coroutine_name,
    _evaluate,
    _events,
    _page_metrics,
    _shown_enlarged,
    _Viewer,
    _wait,
    daemon,  # noqa: F401 - pytest fixture
    page_server,  # noqa: F401 - pytest fixture
    unattended,  # noqa: F401 - pytest fixture
)


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_an_agent_drives_a_page_drawn_enlarged_in_css_pixels(
    daemon: Any, page_server: str, unattended: None, tmp_path: Path
) -> None:
    """An agent's own browser client clicks where it aims on a page a HiDPI viewer watches.

    The page is drawn twice its CSS size for the viewer.  The agent's
    client (the web tool's Playwright, attached to the daemon's browser)
    knows nothing of that: its click lands on the button it found, its
    screenshot has the page's CSS size and leaves the viewer's picture
    as it is, and its wheel scrolls the page.
    """
    server, printer = daemon
    service = server.browser_tabs
    tool = WebUseTool(user_data_dir=str(tmp_path / "agent-profile"), live_browser=service)
    try:
        tool.show_browser()
        tab_id = _events(printer, "openBrowserTab")[0]["tab_id"]
        tool.go_to_url(page_server + "sharp")
        viewer = _Viewer(server, printer, tab_id, "c1")
        viewer.show(500, 400, scale=2)
        viewer.frame((1000, 800), (500, 400))

        button = re.search(r'\[(\d+)\] button "Press"', tool.get_page_content())
        assert button is not None
        tool.click(int(button.group(1)))
        ((x, y),) = _evaluate(service, tab_id, "hits")
        assert 300 <= x <= 500 and 200 <= y <= 260

        shot = tmp_path / "shot.png"
        assert tool.screenshot(file_path=str(shot)).startswith("Screenshot saved")
        with Image.open(shot) as image:
            assert image.size == (500, 400)
        assert _page_metrics(service, tab_id) == [500, 400, 2]

        seen = len(viewer.frames())
        tool.scroll("down", 2)
        assert _evaluate(service, tab_id, "scrollY") > 0
        _wait(lambda: len(viewer.frames()) > seen, "a frame of the scrolled page")
        assert picture(viewer.frames()[-1]).size == (1000, 800)
    finally:
        tool.close()


class _DevTools:
    """A bare DevTools client on an open socket: one command at a time, the events kept."""

    def __init__(self, link: Any) -> None:
        self._link = link
        self._sent = 0
        self.events: list[dict[str, Any]] = []
        # When the answer to each command got here (``time.monotonic``), by the command's id.
        self.arrived: dict[int, float] = {}

    def post(self, method: str, params: dict[str, Any] | None = None, session: str = "") -> int:
        """Send *method* without waiting for the answer to it; the command's id."""
        self._sent += 1
        command: dict[str, Any] = {"id": self._sent, "method": method, "params": params or {}}
        if session:
            command["sessionId"] = session
        self._link.send(json.dumps(command))
        return self._sent

    def call(
        self, method: str, params: dict[str, Any] | None = None, session: str = ""
    ) -> dict[str, Any]:
        """Send *method* and return the answer to it (its ``result`` or its ``error``)."""
        sent = self.post(method, params, session)
        while True:
            message: dict[str, Any] = json.loads(self._link.recv(timeout=30))
            if "id" in message:
                self.arrived[message["id"]] = time.monotonic()
            if message.get("id") == sent:
                return message
            self.events.append(message)

    def answer(self, sent: int) -> dict[str, Any] | None:
        """The answer to the posted command *sent*, if a later call has met it."""
        return next((message for message in self.events if message.get("id") == sent), None)

    def attached(self, kind: str) -> list[str]:
        """The sessions the browser has announced so far for targets of type *kind*."""
        return [
            event["params"]["sessionId"]
            for event in self.events
            if event.get("method") == "Target.attachedToTarget"
            and event["params"]["targetInfo"]["type"] == kind
        ]

    def click(self, session: str, x: float, y: float) -> None:
        """Press and release the left button at (*x*, *y*) of the page of *session*."""
        for kind in ("mousePressed", "mouseReleased"):
            params = {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1}
            assert "result" in self.call("Input.dispatchMouseEvent", params, session)

    def shot(self, session: str, **params: Any) -> tuple[int, int]:
        """The size in pixels of a screenshot of the page of *session*."""
        answer = self.call("Page.captureScreenshot", {"format": "png", **params}, session)
        size: tuple[int, int] = picture(answer["result"]).size
        return size


def _is_refused(url: str) -> bool:
    """Whether nothing accepts a connection at *url*.

    A server that is closing still answers the ones it had accepted, with a 503.
    """
    try:
        ws_sync.connect(url).close()
    except InvalidStatus:
        return False
    except OSError:
        return True
    return False


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_the_agents_endpoint_speaks_css_pixels_for_a_page_drawn_enlarged(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a DevTools client sends and gets through the endpoint ``open_for_agent`` names.

    For a page drawn enlarged the pointer positions of its ``Input``
    commands are taken in CSS pixels and its screenshots have the size
    it asks for in CSS pixels; everything else, and every command for a
    page at its plain size, is the browser's own answer.  So is the
    refusal of a handshake that names an origin, a web page's.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    service = server.browser_tabs
    tab = service.open_for_agent()
    server._handle_command({
        "type": "browserNavigate", "tab_id": tab.tab_id, "action": "go",
        "url": page_server + "sharp",
    })
    _wait(lambda: _events(printer, "browserState", tab_id=tab.tab_id, title="Sharp"), "the page")
    viewer = _Viewer(server, printer, tab.tab_id, "c1")
    viewer.show(500, 400, scale=2)
    viewer.frame((1000, 800), (500, 400))

    # The endpoint names this browser instance: no other path is served.
    with pytest.raises(InvalidStatus) as refused:
        ws_sync.connect(tab.cdp_url.rsplit("/", 1)[0] + "/another-browser")
    assert refused.value.response.status_code == 404
    # Nor is a page of some site served, by the browser's own endpoint or by this one.
    for endpoint in (service._cdp_url(), tab.cdp_url):
        with pytest.raises(InvalidStatus) as refused:
            ws_sync.connect(endpoint, additional_headers={"Origin": "https://untrusted.example"})
        assert refused.value.response.status_code == 403

    with ws_sync.connect(tab.cdp_url, max_size=None) as link:
        agent = _DevTools(link)
        attach = {"targetId": tab.target_id, "flatten": True}
        session = agent.call("Target.attachToTarget", attach)["result"]["sessionId"]
        assert agent.attached("page") == [session]

        # A click and a finger aimed in CSS pixels land there; a key has no position.
        agent.click(session, 400, 230)
        assert _evaluate(service, tab.tab_id, "hits") == [[400, 230]]
        finger = {"type": "touchStart", "touchPoints": [{"x": 100, "y": 150}]}
        assert "result" in agent.call("Input.dispatchTouchEvent", finger, session)
        lifted = {"type": "touchEnd", "touchPoints": []}
        assert "result" in agent.call("Input.dispatchTouchEvent", lifted, session)
        assert _evaluate(service, tab.tab_id, "touches") == [[100, 150]]
        shift = {"type": "keyDown", "key": "Shift"}
        assert "result" in agent.call("Input.dispatchKeyEvent", shift, session)

        # A screenshot has the size asked for in CSS pixels, or without a
        # clip that of the picture as it is drawn, and leaves it drawn so.
        button = {"x": 300, "y": 200, "width": 200, "height": 60, "scale": 1}
        assert agent.shot(session, clip=button) == (200, 60)
        assert agent.shot(session) == (1000, 800)
        assert _page_metrics(service, tab.tab_id) == [500, 400, 2]
        # What the browser refuses, the agent is told: a format it does
        # not have, and a session the agent has detached from the page.
        assert "error" in agent.call("Page.captureScreenshot", {"format": "bmp"}, session)
        left = agent.call("Target.attachToTarget", attach)["result"]["sessionId"]
        assert "result" in agent.call("Target.detachFromTarget", {"sessionId": left})
        assert agent.call("Page.captureScreenshot", {}, left)["error"]["code"] == -32001

        # An answer that only mentions the attach event is none, and a
        # worker the page starts is no page: its commands pass as they are.
        mention = {"expression": "'Target.attachedToTarget'"}
        answer = agent.call("Runtime.evaluate", mention, session)
        assert answer["result"]["result"]["value"] == "Target.attachedToTarget"
        watch = {"autoAttach": True, "waitForDebuggerOnStart": False, "flatten": True}
        agent.call("Target.setAutoAttach", watch, session)
        start = {"expression": "void new Worker(URL.createObjectURL(new Blob([''])))"}
        agent.call("Runtime.evaluate", start, session)
        while not agent.attached("worker"):
            agent.call("Runtime.evaluate", {"expression": "1"}, session)
        press = {"type": "mousePressed", "x": 1, "y": 1}
        worker = agent.attached("worker")[0]
        assert "error" in agent.call("Input.dispatchMouseEvent", press, worker)
        assert "error" in agent.call("Page.captureScreenshot", {}, worker)
        # So is a command without an id: the browser refuses it.
        nameless = {"method": "Input.dispatchMouseEvent", "sessionId": session, "params": press}
        link.send(json.dumps(nameless))
        while not any("error" in message for message in agent.events):
            agent.call("Runtime.evaluate", {"expression": "1"}, session)

        # At its plain size the page is the browser's alone to answer for.
        viewer.show(500, 400)
        viewer.frame((500, 400), (500, 400))
        agent.click(session, 400, 230)
        assert _evaluate(service, tab.tab_id, "hits") == [[400, 230], [400, 230]]
        assert agent.shot(session) == (500, 400)

        # A position Chrome takes in whole pixels only is sent so: at a
        # zoom of 1.5, x = 401 is 601.5 of the picture, a pixel next to it.
        viewer.show(500, 400, scale=1.5)
        viewer.frame((750, 600), (500, 400))
        for kind in ("mousePressed", "mouseReleased"):
            tap = {"type": kind, "x": 401, "y": 230, "button": "left", "clickCount": 1}
            assert "result" in agent.call("Input.emulateTouchFromMouseEvent", tap, session)
        _wait(lambda: len(_evaluate(service, tab.tab_id, "hits")) == 3, "the tap")
        tapped = _evaluate(service, tab.tab_id, "hits")[2]
        assert abs(tapped[0] - 401) < 1 and tapped[1] == 230

        # The endpoint goes with the browser.
        server._handle_command({"type": "browserClose", "tab_id": tab.tab_id})
        with pytest.raises(ConnectionClosed):
            while True:
                link.recv(timeout=30)
    _wait(lambda: _is_refused(tab.cdp_url), "the agents' endpoint to close")


def _presses(agent: _DevTools, session: str, shots: list[tuple[int, int]]) -> None:
    """An agent's press at (250, 150) of the page of *session*."""
    agent.click(session, 250, 150)


def _shoots(agent: _DevTools, session: str, shots: list[tuple[int, int]]) -> None:
    """An agent's screenshot of 200x60 CSS px of the page of *session*; its size joins *shots*."""
    clip = {"x": 300, "y": 200, "width": 200, "height": 60, "scale": 1}
    shots.append(agent.shot(session, clip=clip))


def _agent_repeats(
    url: str,
    target_id: str,
    stop: threading.Event,
    act: Callable[[_DevTools, str, list[tuple[int, int]]], None],
    shots: list[tuple[int, int]],
) -> None:
    """Until *stop*, an agent attached to the page *target_id* through *url* repeats *act*."""
    with ws_sync.connect(url, max_size=None) as link:
        agent = _DevTools(link)
        attached = agent.call("Target.attachToTarget", {"targetId": target_id, "flatten": True})
        while not stop.is_set():
            act(agent, attached["result"]["sessionId"], shots)


def _viewer_presses(server: AgentServer, tab_id: str, stop: threading.Event) -> int:
    """Until *stop*, a viewer presses at (100, 300) of the tab's page and then types a letter.

    Some 200 times a second; how many times in all.
    """
    rounds = 0
    while not stop.wait(0.005):
        _click(server, tab_id, 100, 300)
        for action in ("down", "up"):
            key = {"kind": "key", "action": action, "key": "a", "code": "KeyA", "keyCode": 65}
            server._handle_command({"type": "browserInput", "tab_id": tab_id, "event": key})
        rounds += 1
    return rounds


def _refit(
    viewer: _Viewer,
    service: BrowserTabService,
    tab_id: str,
    shots: list[tuple[int, int]],
    width: int,
    scale: int,
) -> None:
    """Have *viewer* report *width* x 400 CSS px at *scale*, and check the page that results.

    Once it is fitted and the screenshots under way (*shots* grows by
    them) have ended.
    """
    rec = service._pages[tab_id]
    viewer.show(width, 400, scale=scale)
    _wait(lambda: rec.metrics == (width, 400, scale), "the page to be fitted")
    taken = len(shots)
    _wait(lambda: len(shots) >= taken + 2, "the screenshots under way to end")
    assert _page_metrics(service, tab_id) == [width, 400, scale]


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_a_change_of_the_pages_size_or_scale_spares_what_agents_do_meanwhile(
    daemon: Any, page_server: str, unattended: None
) -> None:
    """While a viewer's reports change a page's size and scale, it is pressed on and shot.

    By an agent that presses, an agent that takes screenshots and a
    viewer that presses and types.  Every press lands on its mark, every
    screenshot has the size asked for, and after each change the page
    is as it was fitted, also once the screenshots taken meanwhile have
    ended.  A pointer event waits while the page is drawn at another
    zoom than the one it is multiplied by: while the zoom changes (a
    new size takes an enlarged page through zoom 1 too) and for the time
    of a screenshot (Chrome draws the page at scale 1 for it); presses
    used to land at half, twice or three times their position.  And a
    screenshot takes turns with a change: Chrome ends one by putting
    back the metrics the page had when it began, which used to undo a
    change made meanwhile.  A key the viewer types after a press waits
    behind it and reaches the page after it.  The frames are not looked
    at: a screenshot of a part of the page shows in them.
    """
    server, printer = daemon
    service = server.browser_tabs
    tab = service.open_for_agent()
    server._handle_command({
        "type": "browserNavigate", "tab_id": tab.tab_id, "action": "go",
        "url": page_server + "sharp",
    })
    _wait(lambda: _events(printer, "browserState", tab_id=tab.tab_id, title="Sharp"), "the page")
    viewer = _Viewer(server, printer, tab.tab_id, "c1")
    viewer.show(500, 400, scale=2)
    viewer.frame((1000, 800), (500, 400))
    _evaluate(
        service, tab.tab_id,
        "void (window.downs = [], window.order = '', addEventListener('mousedown', e => {"
        "downs.push([e.clientX, e.clientY]); if (e.clientX === 100) order += 'd'; }, true),"
        "addEventListener('keydown', () => { order += 'k'; }, true))",
    )

    stop = threading.Event()
    shots: list[tuple[int, int]] = []
    with concurrent.futures.ThreadPoolExecutor(3) as agents:
        doing = [
            agents.submit(_agent_repeats, tab.cdp_url, tab.target_id, stop, act, shots)
            for act in (_presses, _shoots)
        ]
        viewing = agents.submit(_viewer_presses, server, tab.tab_id, stop)
        try:
            for turn in range(24):
                _refit(viewer, service, tab.tab_id, shots, 500 + turn % 2, 1 + turn % 3)
        finally:
            stop.set()
        for done in doing:
            done.result(timeout=60)
        rounds = viewing.result(timeout=60)

    try:
        _wait(
            lambda: len(_evaluate(service, tab.tab_id, "order")) == 2 * rounds, "the viewer's keys"
        )
    except AssertionError as timed_out:
        # What did come tells a press that missed its mark (it is not counted, so the
        # wait can not end) from a browser that is still behind.
        order = _evaluate(service, tab.tab_id, "order")
        strays = [
            down
            for down in _evaluate(service, tab.tab_id, "downs")
            if down not in ([250, 150], [100, 300])
        ]
        timed_out.add_note(
            f"{rounds} rounds of the viewer, {len(order)} of their presses and keys came;"
            f" presses off their mark: {strays}"
        )
        raise
    assert _evaluate(service, tab.tab_id, "order") == "dk" * rounds
    downs = _evaluate(service, tab.tab_id, "downs")
    assert len(downs) > 50
    assert {tuple(down) for down in downs} == {(250, 150), (100, 300)}
    assert set(shots) == {(200, 60)}


async def _no_screenshot(target_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """The screenshot of a relay that is asked for none."""
    raise AssertionError(target_id)


async def _agent_is_dropped(browser_url: str) -> None:
    """An agent that connects to a relay whose browser is at *browser_url* loses its connection."""
    relay = CdpRelay(
        lambda: browser_url, lambda target_id: None, _no_screenshot, asyncio.get_running_loop()
    )
    try:
        async with ws_async.connect(relay.url) as agent:
            with pytest.raises(ConnectionClosed):
                await asyncio.wait_for(agent.recv(), 30)
    finally:
        await relay.close()
    # Closed, it holds no pointer event back, and has none to let go.
    await relay.hold("a page")
    relay.release("a page")


_HANG_ON_A_PRESS = "void addEventListener('mousedown', () => { for (;;); }, {once: true})"


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
@pytest.mark.skipif(shutil.which("Xvfb") is None, reason="Xvfb not installed")
def test_a_pointer_event_that_gets_no_answer_delays_a_change_of_the_zoom_only_a_moment(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change of a page's zoom waits for the pointer events under way, but not for ever.

    The frame of another site in this page has a process of its own (in
    a headed browser), whose script hangs on the first press: the
    browser answers neither the agent's press there nor the viewer's,
    while the page around the frame goes on.  It is drawn at the scale
    its viewer reports next all the same, a moment later, and streamed
    so, as it was before pointer events were waited for.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    service = server.browser_tabs
    tab, viewer = _shown_enlarged(server, printer, page_server, "scrollers", "Scrollers")
    page = service._pages[tab.tab_id].page
    other = _wait(
        lambda: [frame for frame in page.frames if "localhost" in frame.url],
        "the frame of another site",
    )[0]
    _evaluate(service, tab.tab_id, _HANG_ON_A_PRESS, other)

    with ws_sync.connect(tab.cdp_url, max_size=None) as link:
        agent = _DevTools(link)
        attach = {"targetId": tab.target_id, "flatten": True}
        session = agent.call("Target.attachToTarget", attach)["result"]["sessionId"]
        # The frame is 300x40 CSS px at (0, 450).
        press = {"type": "mousePressed", "x": 150, "y": 470, "button": "left", "clickCount": 1}
        pressed = agent.post("Input.dispatchMouseEvent", press, session)
        _click(server, tab.tab_id, 150, 470)

        viewer.show(500, 600, scale=3)
        viewer.frame((1500, 1800), (500, 600))
        assert _page_metrics(service, tab.tab_id) == [500, 600, 3]
        assert agent.call("Runtime.evaluate", {"expression": "1"}, session)["result"]
        assert agent.answer(pressed) is None


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_a_page_that_hangs_in_an_agents_screenshot_holds_up_no_other_page(
    daemon: Any, page_server: str, unattended: None
) -> None:
    """The pointer events of a page wait for its own zoom, not for another page's.

    The script of the first page hangs on a press, the agent's and the
    viewer's, and the agent's screenshot of it gets no answer: it waits
    a second for each press, then for the page.  The second page is
    pressed on all the while, by the agent and by its viewer, and every
    press lands on its mark: also behind another press on the first
    page, which the screenshot holds back, but not for as long as the
    page hangs.  Once the script is stopped the screenshot comes, as
    large as asked.
    """
    server, printer = daemon
    service = server.browser_tabs
    hung, _ = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")
    relay = service._relay
    assert relay is not None
    live, _ = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")
    _evaluate(service, hung.tab_id, _HANG_ON_A_PRESS)

    with ws_sync.connect(hung.cdp_url, max_size=None) as link:
        agent = _DevTools(link)
        on_hung, on_live = (
            agent.call("Target.attachToTarget", {"targetId": tab.target_id, "flatten": True})[
                "result"
            ]["sessionId"]
            for tab in (hung, live)
        )
        press = {"type": "mousePressed", "x": 250, "y": 150, "button": "left", "clickCount": 1}
        pressed = agent.post("Input.dispatchMouseEvent", press, on_hung)
        _click(server, hung.tab_id, 100, 300)
        clip = {"x": 300, "y": 200, "width": 200, "height": 60, "scale": 1}
        shot = agent.post("Page.captureScreenshot", {"format": "png", "clip": clip}, on_hung)
        _wait(lambda: hung.target_id in relay._held, "the screenshot to hold the page")
        held_back = agent.post("Input.dispatchMouseEvent", press, on_hung)

        for _ in range(6):
            agent.click(on_live, 400, 230)
            _click(server, live.tab_id, 400, 230)
            time.sleep(0.4)
        _wait(lambda: len(_evaluate(service, live.tab_id, "hits")) == 12, "the other page's hits")
        assert {tuple(hit) for hit in _evaluate(service, live.tab_id, "hits")} == {(400, 230)}
        assert agent.answer(pressed) is None
        assert agent.answer(shot) is None
        assert agent.answer(held_back) is None

        service.interrupt(hung.tab_id)
        taken = _wait(
            lambda: agent.call("Runtime.evaluate", {"expression": "1"}, on_live)
            and agent.answer(shot),
            "the screenshot",
        )
        assert picture(taken["result"]).size == (200, 60)
    assert _page_metrics(service, hung.tab_id) == [500, 600, 2]


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_a_screenshot_its_agent_left_behind_ends_with_the_tab_of_its_page(
    daemon: Any,
    page_server: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The screenshot of a hung page whose agent has gone ends when the page's tab is closed.

    The page's script hangs on the agent's press and the screenshot the
    agent asked for next gets no answer; the agent leaves.  The
    screenshot is taken to its end all the same, and the viewer's click
    and new size wait for it as they would for the page, which answers
    neither while its script hangs.  The viewer closes the tab: they
    end with it, and so does the screenshot, which used to be reported
    then as a task whose exception was never retrieved.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    service = server.browser_tabs
    hung, viewer = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")
    relay = service._relay
    assert relay is not None and service._loop is not None
    _evaluate(service, hung.tab_id, _HANG_ON_A_PRESS)
    with ws_sync.connect(hung.cdp_url, max_size=None) as link:
        agent = _DevTools(link)
        session = _attached(agent, hung.target_id)
        press = {"type": "mousePressed", "x": 250, "y": 150, "button": "left", "clickCount": 1}
        agent.post("Input.dispatchMouseEvent", press, session)
        agent.post("Page.captureScreenshot", {"format": "png"}, session)
        _wait(lambda: hung.target_id in relay._held, "the screenshot to hold the page")
        # The hold waits _ANSWER_TIMEOUT for the press, then lets the
        # screenshot go on to ask the page.
        _wait(
            lambda: (held := relay._settling.get(hung.target_id)) is not None and held.done(),
            "the hold to stop waiting for the press",
        )
    _click(server, hung.tab_id, 400, 230)
    viewer.show(520, 600, scale=2)
    server._handle_command({"type": "browserClose", "tab_id": hung.tab_id})
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=hung.tab_id), "the tab to close")
    _wait(
        lambda: not any(
            _at_work(service, name) for name in ("_take_screenshot", "_input", "_viewport")
        ),
        "what waited for the page to end",
    )
    gc.collect()  # a task that failed unheard is reported when it is collected
    assert not [record for record in caplog.records if "never retrieved" in record.getMessage()]


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_the_screenshots_an_agent_that_left_had_not_begun_are_not_taken(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The screenshots still waiting for their page's turn when their agent leaves are dropped.

    The page's turn is held, as a screenshot or a change of size under
    way holds it, while an agent asks for five screenshots of the page
    and leaves.  Its screenshots leave the queue with it: none is taken
    once the turn is free, where all five used to be taken for nobody
    ahead of the viewer's new size, which now goes through at once.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    service = server.browser_tabs
    tab, viewer = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")
    assert service._loop is not None
    drawing = service._pages[tab.tab_id].drawing
    asyncio.run_coroutine_threadsafe(drawing.acquire(), service._loop).result(10)
    try:
        with ws_sync.connect(tab.cdp_url, max_size=None) as link:
            agent = _DevTools(link)
            session = _attached(agent, tab.target_id)
            for _ in range(5):
                agent.post("Page.captureScreenshot", {"format": "png"}, session)
            _wait(lambda: _at_work(service, "_screenshot") == 5, "the screenshots to queue")
        _wait(lambda: _at_work(service, "_screenshot") == 0, "the screenshots to leave the queue")
        assert _at_work(service, "_take_screenshot") == 0
    finally:
        service._loop.call_soon_threadsafe(drawing.release)
    viewer.show(520, 600, scale=2)
    viewer.frame((1040, 1200), (520, 600))
    assert _page_metrics(service, tab.tab_id) == [520, 600, 2]


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_an_agent_whose_pages_tab_closes_as_it_asks_for_a_screenshot_is_told_so(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A screenshot the relay passes on for a tab that closes meanwhile is refused, not lost."""
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    _shown_enlarged(server, printer, page_server, "sharp", "Sharp")  # keeps the browser open
    tab, _ = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")

    with ws_sync.connect(tab.cdp_url, max_size=None) as link:
        agent = _DevTools(link)
        attach = {"targetId": tab.target_id, "flatten": True}
        session = agent.call("Target.attachToTarget", attach)["result"]["sessionId"]
        with Pause(CdpRelay._capture.__code__, lambda local: True) as passing_on:
            shot = agent.post("Page.captureScreenshot", {}, session)
            assert passing_on.paused.wait(30), "the relay never got the screenshot"
            server._handle_command({"type": "browserClose", "tab_id": tab.tab_id})
            _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab.tab_id), "the tab's close")
        refused = _wait(
            lambda: agent.call("Target.getTargets") and agent.answer(shot), "the answer"
        )
        assert refused["error"]["message"] == "No tab has this page"


def _attached(agent: _DevTools, target_id: str) -> str:
    """A session of *agent*'s own on the page *target_id*."""
    attach = {"targetId": target_id, "flatten": True}
    session: str = agent.call("Target.attachToTarget", attach)["result"]["sessionId"]
    return session


# A page whose script is at work most of the time, for 80 ms after every
# frame it draws; it notes where it is pressed.
_AT_WORK = (
    "void (window.downs = [], addEventListener('mousedown', e => {"
    " downs.push([e.clientX, e.clientY]); }, true),"
    " (function work() { requestAnimationFrame(() => { setTimeout(() => {"
    " for (const end = performance.now() + 80; performance.now() < end;); }, 0); work(); }); })())"
)


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_a_click_that_follows_a_screenshot_of_a_page_at_work_lands_on_its_mark(
    daemon: Any, page_server: str, unattended: None
) -> None:
    """An agent that has its screenshot of an enlarged page clicks where it aims.

    Chrome draws the page at scale 1 for the time of a screenshot and
    answers as it tells the page to go back to its zoom, not once the
    page has.  A page whose script is at work takes the click that
    follows first, at the scale of the screenshot: it used to land at
    twice its position.
    """
    server, printer = daemon
    service = server.browser_tabs
    tab, _ = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")
    _evaluate(service, tab.tab_id, _AT_WORK)
    with ws_sync.connect(tab.cdp_url, max_size=None) as link:
        agent = _DevTools(link)
        session = _attached(agent, tab.target_id)
        clip = {"x": 300, "y": 200, "width": 200, "height": 60, "scale": 1}
        for _ in range(5):
            assert agent.shot(session, clip=clip) == (200, 60)
            agent.click(session, 400, 230)
    assert _evaluate(service, tab.tab_id, "downs") == [[400, 230]] * 5


def _brings_a_picture(local: dict[str, Any]) -> bool:
    """Whether a message the service gets from its browser, by its locals, answers a screenshot."""
    answer = (local["msg"].get("result") or {}).get("result")
    return isinstance(answer, dict) and "data" in answer


def _awaits(agent: _DevTools, sent: int) -> dict[str, Any]:
    """The answer to the command *sent* that *agent* posted, once it is there."""
    answer: dict[str, Any] = _wait(
        lambda: agent.call("Target.getTargets") and agent.answer(sent), "the answer"
    )
    return answer


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_a_page_that_answers_no_more_once_its_screenshot_is_taken_costs_no_screenshot(
    daemon: Any, page_server: str, unattended: None
) -> None:
    """An agent gets the screenshot Chrome took, whatever becomes of the page right after.

    Once Chrome has the picture the service asks the page to answer, for
    the page to be back at its zoom before it is pressed on.  The
    service is held as the picture reaches it, until the script of the
    first page hangs, which costs the agent a second, and until the
    second page is closed, which used to cost it the screenshot.
    """
    server, printer = daemon
    service = server.browser_tabs
    hung, _ = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")
    gone, _ = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")
    shoot = {"format": "png", "clip": {"x": 300, "y": 200, "width": 200, "height": 60, "scale": 1}}
    with (
        ws_sync.connect(service._cdp_url(), max_size=None) as direct,
        ws_sync.connect(hung.cdp_url, max_size=None) as link,
    ):
        browser, agent = _DevTools(direct), _DevTools(link)
        on_hung, on_gone = _attached(agent, hung.target_id), _attached(agent, gone.target_id)

        with Pause(Connection.dispatch.__code__, _brings_a_picture) as taking:
            shot = agent.post("Page.captureScreenshot", shoot, on_hung)
            assert taking.paused.wait(30), "the service got no picture"
            hang = {"expression": "for (;;);"}
            browser.post("Runtime.evaluate", hang, _attached(browser, hung.target_id))
            browser.call("Target.getTargets")  # the browser has passed the script on by now
            let_go = time.monotonic()
        taken = _awaits(agent, shot)
        assert picture(taken["result"]).size == (200, 60)
        assert agent.arrived[shot] - let_go >= _ANSWER_TIMEOUT
        service.interrupt(hung.tab_id)

        with Pause(Connection.dispatch.__code__, _brings_a_picture) as taking:
            shot = agent.post("Page.captureScreenshot", shoot, on_gone)
            assert taking.paused.wait(30), "the service got no picture"
            browser.call("Target.closeTarget", {"targetId": gone.target_id})
            _wait(
                lambda: gone.target_id not in json.dumps(browser.call("Target.getTargets")),
                "the page to close",
            )
        taken = _awaits(agent, shot)
        assert picture(taken["result"]).size == (200, 60)
    assert _page_metrics(service, hung.tab_id) == [500, 600, 2]


def _posts_a_click(agent: _DevTools, session: str, x: int) -> list[int]:
    """Send a press and a release at (*x*, 230) of the page of *session*; the two commands' ids."""
    return [
        agent.post(
            "Input.dispatchMouseEvent",
            {"type": kind, "x": x, "y": 230, "button": "left", "clickCount": 1},
            session,
        )
        for kind in ("mousePressed", "mouseReleased")
    ]


async def _clicks_on_a_page_held_too_long(browser_url: str, held: str, other: str) -> None:
    """An agent's clicks on the page *held*, which a relay to the browser at *browser_url* holds.

    Nobody ends the first hold.  The clicks wait for ``_HOLD_TIMEOUT``
    seconds and no longer, and with them what the agent asks of the page
    *other* next.  The release that comes too late is none; the next
    hold keeps a click back until its own release.
    """
    relay = CdpRelay(
        lambda: browser_url, lambda target: 2.0, _no_screenshot, asyncio.get_running_loop()
    )
    try:
        with ws_sync.connect(relay.url, max_size=None) as link:
            agent = _DevTools(link)
            on_held, on_other = _attached(agent, held), _attached(agent, other)
            began = time.monotonic()
            await relay.hold(held)
            clicks = _posts_a_click(agent, on_held, 350) + _posts_a_click(agent, on_held, 450)
            asked = agent.call("Runtime.evaluate", {"expression": "6 * 7"}, on_other)
            assert asked["result"]["result"]["value"] == 42
            assert agent.arrived[asked["id"]] - began < _HOLD_TIMEOUT + 10
            for click in clicks:
                _awaits(agent, click)
            assert min(agent.arrived[click] for click in clicks) - began >= _HOLD_TIMEOUT

            relay.release(held)
            await relay.hold(held)
            kept = _posts_a_click(agent, on_held, 400)
            with pytest.raises(TimeoutError):
                link.recv(timeout=0.5)  # the relay has the click by now, and keeps it
            relay.release(held)
            for click in kept:
                _awaits(agent, click)
    finally:
        await relay.close()


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_a_page_held_for_too_long_holds_up_an_agent_no_longer_than_the_bound(
    daemon: Any,
    page_server: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A hold nobody ends, that of a page which hangs in a change of its zoom, runs out.

    An agent's connection is one stream: behind a click that waits for
    its page's hold, what the agent asks of its other pages waits too,
    and used to wait for as long as the page hung.  The clicks reach the
    page in the order they were sent, where they were aimed, and the
    relay's thread has nothing to complain of.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    service = server.browser_tabs
    held, _ = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")
    other, _ = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")
    browser_url = service._cdp_url()
    asyncio.run(_clicks_on_a_page_held_too_long(browser_url, held.target_id, other.target_id))
    assert _evaluate(service, held.tab_id, "hits") == [[350, 230], [450, 230], [400, 230]]
    assert [record.getMessage() for record in caplog.records if record.name == "asyncio"] == []


def _contexts(browser: _DevTools) -> list[str]:
    """The browser contexts that DevTools clients made and the browser still has."""
    contexts: list[str] = browser.call("Target.getBrowserContexts")["result"]["browserContextIds"]
    return contexts


async def _tasks() -> list[str]:
    """What the other tasks of the running loop run."""
    return sorted(_coroutine_name(task) for task in asyncio.all_tasks() - {asyncio.current_task()})


def _at_work(service: BrowserTabService, method: str) -> int:
    """How many tasks of the loop of *service* run its method *method*."""
    assert service._loop is not None
    running = asyncio.run_coroutine_threadsafe(_tasks(), service._loop).result(10)
    return running.count(f"BrowserTabService.{method}")


async def _leaves_with_a_click_held_back(browser_url: str, target_id: str) -> None:
    """An agent leaves a relay to the browser at *browser_url* that holds its click back.

    The click on the page *target_id* waits for a hold nobody ends.  The
    relay's connection to the browser goes all the same, within the time
    a hold may last: the browser disposes of the context the agent made
    over it (``disposeOnDetach``), which a client of the browser's own
    endpoint watches.  Of the relay's tasks the one that serves is left.
    """
    relay = CdpRelay(
        lambda: browser_url, lambda target: 2.0, _no_screenshot, asyncio.get_running_loop()
    )
    try:
        with ws_sync.connect(browser_url, max_size=None) as direct:
            browser = _DevTools(direct)
            with ws_sync.connect(relay.url, max_size=None) as link:
                agent = _DevTools(link)
                made = agent.call("Target.createBrowserContext", {"disposeOnDetach": True})
                context = made["result"]["browserContextId"]
                session = _attached(agent, target_id)
                await relay.hold(target_id)
                _posts_a_click(agent, session, 400)
                assert context in _contexts(browser)
            _wait(
                lambda: context not in _contexts(browser),
                "the relay's connection to the browser to close",
                timeout=_HOLD_TIMEOUT + 10,
            )
            _wait(
                lambda: asyncio.run_coroutine_threadsafe(_tasks(), relay._loop).result(10)
                == ["CdpRelay._serve"],
                "the tasks of the agent's connection to end",
            )
    finally:
        await relay.close()


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_an_agent_that_leaves_while_its_click_is_held_back_leaves_no_connection_behind(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The relay's end of a connection does not outlive its agent by more than a hold may last.

    The browser is silent and the page held, as one that hangs in a
    change of its zoom: the connection's tasks and its connection to the
    browser used to stay for as long as the page hung.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    tab, _ = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")
    asyncio.run(_leaves_with_a_click_held_back(server.browser_tabs._cdp_url(), tab.target_id))


async def _closes_holding_a_press_back(browser_url: str, target_id: str) -> None:
    """A relay to the browser at *browser_url* closes while it holds a press on a page back."""
    relay = CdpRelay(
        lambda: browser_url, lambda target: 1.0, _no_screenshot, asyncio.get_running_loop()
    )
    async with ws_async.connect(relay.url, max_size=None) as agent:
        attach = {"targetId": target_id, "flatten": True}
        await agent.send(json.dumps({"id": 1, "method": "Target.attachToTarget", "params": attach}))
        while "result" not in (attached := json.loads(await agent.recv())):
            pass
        await relay.hold(target_id)
        press = {
            "id": 2, "method": "Input.dispatchMouseEvent",
            "sessionId": attached["result"]["sessionId"],
            "params": {"type": "mousePressed", "x": 1, "y": 1, "button": "left", "clickCount": 1},
        }
        await agent.send(json.dumps(press))
        await asyncio.sleep(0.5)  # the relay has the press by now, and keeps it
        await asyncio.wait_for(relay.close(), 30)
        with pytest.raises(ConnectionClosed):
            while True:
                await asyncio.wait_for(agent.recv(), 30)


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_a_relay_that_closes_lets_go_of_the_presses_it_holds_back(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A page held for a change of its zoom keeps no relay from closing.

    The browser is up and silent, as one that did not exit at the
    daemon's shutdown.  The agent's connection, whose press waits for
    the hold to end, would wait for good if the close did not end the
    hold, and the close for the connection.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    tab, _ = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")
    asyncio.run(_closes_holding_a_press_back(server.browser_tabs._cdp_url(), tab.target_id))


async def _closes_on_a_browser_that_reads_no_more(browser_url: str, browser: int) -> None:
    """A relay to the browser at *browser_url*, the process *browser*, closes once that is stopped.

    An agent has sent more than the connection to the stopped browser
    holds, so the relay waits for the browser to take the rest.
    """
    relay = CdpRelay(
        lambda: browser_url, lambda target: None, _no_screenshot, asyncio.get_running_loop()
    )
    version = {"id": 1, "method": "Browser.getVersion"}
    async with ws_async.connect(relay.url, max_size=None) as agent:
        await agent.send(json.dumps(version))
        await asyncio.wait_for(agent.recv(), 30)
        os.kill(browser, signal.SIGSTOP)
        try:
            megabyte = json.dumps({**version, "params": {"filler": "x" * 2**20}})
            with pytest.raises(TimeoutError):  # the relay takes no more either
                for _ in range(256):
                    await asyncio.wait_for(agent.send(megabyte), 2)
            await asyncio.wait_for(relay.close(), 30)
        finally:
            os.kill(browser, signal.SIGCONT)


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP and /proc")
def test_a_browser_that_reads_no_more_keeps_no_relay_from_closing(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A relay closes though its browser has stopped taking what an agent sent.

    The agent's connection waited for the browser to take the rest and
    heard neither the agent leave nor the relay close; the close waited
    for the connection, and the daemon's shutdown of the browser for
    the close.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, _ = daemon
    assert server.browser_tabs.open_for_user(page_server) is True
    browser = _browser_pid(tmp_path / "profile")
    asyncio.run(_closes_on_a_browser_that_reads_no_more(server.browser_tabs._cdp_url(), browser))


async def _closes_on_an_agent_that_reads_no_more(browser_url: str, target_id: str) -> None:
    """A relay to the browser at *browser_url* closes though an agent of it reads no more.

    The agent has asked the page *target_id* for more than its
    connection holds, so the relay waits for the agent to take the rest.
    """
    served: list[Any] = []  # the relay's end of the agent's connection

    def serving(local: dict[str, Any]) -> bool:
        served.append(local["agent"])
        return False

    relay = CdpRelay(
        lambda: browser_url, lambda target: None, _no_screenshot, asyncio.get_running_loop()
    )
    with Pause(CdpRelay._relay.__code__, serving):
        # Reads no more than two answers ahead of the test, which takes none.
        async with ws_async.connect(relay.url, max_size=None, max_queue=1) as agent:
            attach = {"targetId": target_id, "flatten": True}
            await agent.send(
                json.dumps({"id": 1, "method": "Target.attachToTarget", "params": attach})
            )
            while "result" not in (attached := json.loads(await agent.recv())):
                pass
            eight_megabytes = {
                "method": "Runtime.evaluate",
                "sessionId": attached["result"]["sessionId"],
                "params": {"expression": "'x'.repeat(2 ** 23)"},
            }
            for sent in range(2, 10):
                await agent.send(json.dumps({"id": sent, **eight_megabytes}))
            async with asyncio.timeout(60):
                while served[0].transport.get_write_buffer_size() < 2**20:
                    await asyncio.sleep(0.05)
            await asyncio.wait_for(relay.close(), 30)


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_an_agent_that_reads_no_more_keeps_no_relay_from_closing(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relay closes though an agent has stopped taking what the browser answered it.

    The close of the agent's connection waited for the agent to take
    what it was sent before, the relay's close for that, and the
    daemon's shutdown of the browser for the relay.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    service = server.browser_tabs
    assert service.open_for_user(page_server) is True
    target_id = service._pages[_events(printer, "openBrowserTab")[0]["tab_id"]].target_id
    asyncio.run(_closes_on_an_agent_that_reads_no_more(service._cdp_url(), target_id))


def _leaves_no_descriptor(local: dict[str, Any], limits: contextlib.ExitStack) -> bool:
    limits.enter_context(no_descriptor_left())
    return False


def _leaves_no_thread(local: dict[str, Any], limits: contextlib.ExitStack) -> bool:
    if local["self"].name == "kiss-cdp-relay":
        limits.enter_context(nproc_limit_lowered_to_one())
    return False


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
@pytest.mark.parametrize(
    ("entered", "starve"),
    [
        (CdpRelay.__init__, _leaves_no_descriptor),
        pytest.param(
            threading.Thread.start,
            _leaves_no_thread,
            marks=pytest.mark.skipif(
                not thread_start_can_be_starved(), reason="requires enforced RLIMIT_NPROC"
            ),
        ),
    ],
    ids=["no descriptor", "no thread"],
)
def test_a_browser_whose_relay_cannot_listen_is_not_kept(
    daemon: Any,
    page_server: str,
    monkeypatch: pytest.MonkeyPatch,
    entered: Callable[..., Any],
    starve: Callable[..., bool],
) -> None:
    """The next open launches a browser with a relay: its page is drawn at its viewer's scale.

    The daemon had no file descriptor left for the relay's port when
    the browser was launched, or no thread left to serve it.  That
    browser used to stay, with no tab to close it, and showed the next
    tab at one pixel per CSS pixel.
    """
    pytest.importorskip("resource")  # no limit to lower on Windows
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    service = server.browser_tabs
    with (
        contextlib.ExitStack() as limits,
        Pause(entered.__code__, functools.partial(starve, limits=limits)),
    ):
        assert service.open_for_user(page_server) is False
    assert service.open_for_user(page_server) is True
    viewer = _Viewer(server, printer, _events(printer, "openBrowserTab")[0]["tab_id"], "c1")
    viewer.show(500, 400, scale=2)
    viewer.frame((1000, 800), (500, 400))


def _closes_new_pages(browser_url: str) -> None:
    """Have every page the browser at *browser_url* creates from now on closed at once."""
    link = ws_sync.connect(browser_url, max_size=None)
    browser = _DevTools(link)
    targets = browser.call("Target.getTargets")["result"]["targetInfos"]
    known = {target["targetId"] for target in targets}
    browser.call("Target.setDiscoverTargets", {"discover": True})

    def close() -> None:
        try:
            while True:
                event = json.loads(link.recv())
                info = event.get("params", {}).get("targetInfo", {})
                if (
                    event.get("method") == "Target.targetCreated"
                    and info["type"] == "page"
                    and info["targetId"] not in known
                ):
                    browser.post("Target.closeTarget", {"targetId": info["targetId"]})
        except ConnectionClosed:
            pass  # the browser has exited

    threading.Thread(target=close, daemon=True).start()


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_a_browser_that_could_not_create_its_first_page_is_not_kept(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A browser whose first page closed while it was created is closed with it.

    No tab was announced, whose close would have closed the browser:
    it used to stay with its relay, shown by no surface.  The next
    open launches one that has a tab.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    service = server.browser_tabs
    watched: list[str] = []

    def creating(local: dict[str, Any]) -> bool:
        if not watched:
            watched.append(service._cdp_url())
            _closes_new_pages(watched[0])
        return False

    with Pause(BrowserTabService._create_page.__code__, creating):
        service.open_for_user(page_server)
    _wait(lambda: service._context is None and service._relay is None, "the browser to be closed")
    # A page closed a moment later was a tab for that moment.
    shown = {event["tab_id"] for event in _events(printer, "openBrowserTab")}
    assert shown == {event["tab_id"] for event in _events(printer, "closeBrowserTab")}
    assert service.open_for_user(page_server) is True
    assert len({event["tab_id"] for event in _events(printer, "openBrowserTab")} - shown) == 1


def test_an_agent_that_connects_once_the_browser_is_gone_is_dropped(
    page_server: str, refusing_port: int
) -> None:
    """The agents' endpoint closes a connection it cannot carry to the browser.

    As the browser's own endpoint would refuse it: nothing listens
    where the browser was, or what listens there is no DevTools.
    """
    asyncio.run(_agent_is_dropped(f"ws://127.0.0.1:{refusing_port}/devtools/browser/gone"))
    asyncio.run(_agent_is_dropped(page_server.replace("http", "ws", 1) + "sharp"))

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from other test modules)
"""The welcome screen's starters, and how the screen leaves, in a REAL
headless Chromium against a REAL :class:`RemoteAccessServer`.

Six starters stand under the greeting.  A press on one types its prompt
into the message box where the caret is, leaves the caret at the end of
the box, and sends nothing.

The welcome screen gives way to the first task of its chat.  It is seen
to go, for the time the stylesheet gives the leave, from exactly where it
stood: nothing in it hops when the leave begins.  Where motion is not
wanted it is gone at once.

A page reloaded on a chat that shows a task draws its first frames
before the daemon has told it which chats are open: no frame of them
shows the welcome screen.

A chat that has no task shows the welcome screen, with its starters,
once the daemon has said so: as its tab is opened by another surface,
and after a reload.
(The page's own logic for all four: webapp/test/welcomeStarters.test.js.)
"""

from __future__ import annotations

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from kiss.server import agent_state
from kiss.tests.conftest import (
    goto_retrying_network_change,
    mark_version_seen,
    reload_retrying_network_change,
)
from kiss.tests.server.test_explorer_scm_commands import (
    _request,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_mobile_swipe_screens import _seed_chat
from kiss.tests.webapp.test_workspace_sections import (
    _open_page,
    _open_page_mobile,
    browser,  # noqa: F401  (module fixture used by param name)
)

_TASK = "Fix the login bug"


def _ask_question(agent, task_id: str, stop: threading.Event, question: str) -> str:
    """Run an agent question on a worker thread until answered or stopped."""
    agent.printer._thread_local.task_id = task_id
    agent.printer._thread_local.stop_event = stop
    return str(agent._ask_user_question(question))

# The daemon echoes the text of the task that is on its way to the chat
# on screen.
_ECHO_TASK_JS = """text => window.dispatchEvent(new MessageEvent('message', {
  data: {type: 'setTaskText', text, tabId: window._testApi.getActiveTabId()},
}))"""

# Where the parts of the welcome screen stand in the window: the top of
# each child that has a box.
_PARTS_JS = """() => Array.from(document.getElementById('welcome').children)
  .map(el => el.getBoundingClientRect())
  .filter(box => box.height > 0)
  .map(box => Math.round(box.top * 10) / 10)"""

# The task is echoed (``text``) and the leave of the welcome screen is
# held at its first moment: the screen's parts before, and at that
# moment, with how the screen stands then and how long its leave takes.
_BEGIN_LEAVE_JS = """text => {
  const welcome = document.getElementById('welcome');
  const parts = """ + _PARTS_JS + """;
  const before = parts();
  (""" + _ECHO_TASK_JS + """)(text);
  const leave = welcome.getAnimations();
  for (const animation of leave) {
    animation.pause();
    animation.currentTime = 0;
  }
  return {
    before,
    // A picture of the Task Info line heads the screen in the line's place.
    after: parts(),
    line: welcome.contains(document.getElementById('task-info')),
    leaving: welcome.classList.contains('leaving'),
    over: welcome.parentNode === document.body,
    ms: leave.map(animation => animation.effect.getTiming().duration),
  };
}"""

# The message box: its text, whether it has the keyboard, and its caret.
_BOX_JS = """() => {
  const box = document.getElementById('task-input');
  return [box.value, document.activeElement === box, box.selectionStart, box.selectionEnd];
}"""

# Counts, from before the page's first script, the frames that show the
# welcome screen.
_COUNT_WELCOME_FRAMES_JS = """
window.__welcomeFrames = 0;
(function frame() {
  const welcome = document.getElementById('welcome');
  if (welcome && welcome.isConnected) {
    const style = getComputedStyle(welcome);
    const box = welcome.getBoundingClientRect();
    if (style.display !== 'none' && style.visibility !== 'hidden' && box.height > 0) {
      window.__welcomeFrames += 1;
    }
  }
  requestAnimationFrame(frame);
})();
"""


# The chat of the tab ``id`` is on screen with six starters to be seen.
_SIX_STARTERS_JS = """id => window._testApi.getActiveTabId() === id &&
  Array.from(document.querySelectorAll('#welcome-chips .welcome-chip')).filter(chip => {
    const box = chip.getBoundingClientRect();
    return box.width > 0 && box.height > 0 && getComputedStyle(chip).visibility !== 'hidden';
  }).length === 6"""


def _starters_on_both_chats(page, tabs: tuple[str, str]) -> None:
    """The reader goes from one chat of *tabs* to the other and back: six starters on each."""
    page.wait_for_function(
        "ids => ids.every(id => window._testApi.openTabs().some(tab => tab.id === id))",
        arg=list(tabs), timeout=30000,
    )
    for tab_id in (tabs[0], tabs[1], tabs[0]):
        page.evaluate("id => window._testApi.switchToTab(id)", tab_id)
        page.wait_for_function(_SIX_STARTERS_JS, arg=tab_id, timeout=15000)


@pytest.mark.parametrize("open_page", [_open_page, _open_page_mobile])
def test_a_starter_types_its_prompt_into_the_message_box(browser, harness, open_page):
    context, page, sent = open_page(browser, harness)
    try:
        assert page.locator("#welcome h2").inner_text() == "What would you like to accomplish?"
        assert page.locator(".welcome-lede").inner_text() == (
            "From complex objectives to completed outcomes."
        )
        box = page.locator("#task-input")
        assert box.get_attribute("placeholder") == (
            "Describe the outcome you want to achieve... (@ for files)"
            if open_page is _open_page else "Describe the outcome..."
        )
        examples = (
            ("Build a product", "booking app", "double bookings"),
            ("Automate a workflow", "weekly sales report", "sample data"),
            ("Research and solve a complex problem", "Research the known causes", "verify the fix"),
            ("Deliver a project", "tool library", "six-week plan"),
            ("Optimize a software", "slowest command", "timings before and after"),
            ("Train an AI model", "customer churn", "evaluation report"),
        )
        starters = page.locator("#welcome-chips .welcome-chip")
        assert starters.count() == len(examples)
        for i, (title, task, outcome) in enumerate(examples):
            card = starters.nth(i)
            assert card.is_visible() and title in card.inner_text()
            box.fill("")
            card.click()
            draft = box.input_value()
            assert task in draft and outcome in draft
            assert page.evaluate(_BOX_JS) == [draft, True, len(draft), len(draft)]
        # Over a draft, with the caret at its start: the prompt goes in
        # there, and the caret ends the box.
        prompt = starters.nth(0).get_attribute("data-prompt")
        assert prompt
        box.fill("abcde")
        box.press("Home")
        starters.nth(0).click()
        end = len(prompt) + 5
        assert page.evaluate(_BOX_JS) == [prompt + "abcde", True, end, end]
        # The welcome screen stays, and nothing went to the daemon.
        assert page.locator("#welcome").is_visible()
        assert [frame for frame in sent if frame.get("type") == "submit"] == []
    finally:
        context.close()


@pytest.mark.parametrize(
    "width,height,phone",
    [
        (320, 568, True), (390, 844, False), (504, 520, False), (640, 410, False),
        # Either side of the height at which the cards take their icons.
        (600, 560, False), (600, 700, False),
    ],
)
def test_welcome_text_fits_with_the_composer_open(browser, harness, width, height, phone):
    """The real fonts and full hint must fit, even with the phone's composer open."""
    context, page, _ = _open_page_mobile(browser, harness, width, height, phone)
    try:
        if phone:
            page.emulate_media(reduced_motion="reduce")
            page.locator("#input-drawer-btn").click()
            page.locator("#task-input").wait_for(state="visible")
        selectors = ["#task-input", "#output", "#welcome h2", ".welcome-chip"]
        if height > width:
            selectors.append(".welcome-lede")
        clipped = page.locator(", ".join(selectors)).evaluate_all("""nodes => nodes.filter(el =>
          !el.clientHeight || el.scrollHeight > el.clientHeight + 1 ||
          el.scrollWidth > el.clientWidth + 1
        ).map(el => el.id || el.className || el.tagName)""")
        assert clipped == []
        box = page.locator("#task-input")
        empty = box.evaluate("el => el.clientHeight")
        box.fill("Draft")
        assert box.evaluate("el => el.clientHeight") == empty
        box.fill("")
        if width == 640:
            # A cleared draft must not pin the hint to its old width.
            page.set_viewport_size({"width": 390, "height": 844})
            page.get_by_placeholder("Describe the outcome...", exact=True).wait_for()
            assert box.evaluate("el => el.scrollHeight <= el.clientHeight + 1")
            page.set_viewport_size({"width": width, "height": height})
            page.get_by_placeholder("Describe the outcome you want to achieve").wait_for()
            # Resizing while an agent question is open must keep the answer hint
            # and restore the current width's task hint once answered.
            task_id = uuid4().hex
            tab_id = page.evaluate("window._testApi.getActiveTabId()")
            state = agent_state.AgentState(
                task_id, chat_id=uuid4().hex, tab_id=tab_id,
                server_owned=True, is_task_active=True,
            )
            state.user_answer_queue = queue.Queue(maxsize=1)
            agent_state.register(state)
            harness.server._printer.subscribe_tab(task_id, tab_id)
            stop = threading.Event()

            with ThreadPoolExecutor(max_workers=1) as pool:
                try:
                    asked = pool.submit(
                        _ask_question,
                        harness.server._agent_server,
                        task_id,
                        stop,
                        "Which weekday?",
                    )
                    reply = page.get_by_placeholder("Type your answer and press Enter")
                    reply.wait_for(timeout=8000)
                    page.set_viewport_size({"width": 390, "height": 844})
                    page.wait_for_function(
                        "document.querySelector('#output').clientWidth < 520",
                        timeout=8000,
                    )
                    page.evaluate(
                        "() => new Promise(r => requestAnimationFrame("
                        "() => requestAnimationFrame(() => r(true))))",
                    )
                    assert box.get_attribute("placeholder") == "Type your answer and press Enter"
                    reply.fill("Monday")
                    reply.press("Enter")
                    assert asked.result(10) == "Monday"
                    page.get_by_placeholder("Describe the outcome...", exact=True).wait_for(
                        timeout=8000,
                    )
                finally:
                    stop.set()
                    agent_state.unregister(task_id)
    finally:
        context.close()


@pytest.mark.parametrize("open_page", [_open_page, _open_page_mobile])
def test_the_welcome_screen_is_seen_to_go_from_where_it_stood(browser, harness, open_page):
    context, page, _ = open_page(browser, harness)
    try:
        assert page.locator("#welcome").is_visible()
        begun = page.evaluate(_BEGIN_LEAVE_JS, _TASK)
        assert begun["leaving"] and begun["over"], begun
        # It takes a moment that can be seen, and no longer than a blink.
        assert len(begun["ms"]) == 1 and 100 <= begun["ms"][0] <= 400, begun
        # The Task Info line headed the screen and has left it; its
        # picture and every other part are where the parts were.
        assert not begun["line"] and len(begun["before"]) == len(begun["after"]), begun
        for was, now in zip(begun["before"], begun["after"]):
            assert abs(was - now) <= 0.5, begun
        # Its time over, the screen is out of the page.
        page.wait_for_selector("#welcome", state="detached", timeout=5000)
    finally:
        context.close()


# The task is echoed (``text``) with the keyboard in the message box,
# and the leave of the welcome screen is slowed, so that it lasts for
# as long as the test looks: how the screen stands then.
_SLOW_LEAVE_JS = """text => {
  const welcome = window.__welcome = document.getElementById('welcome');
  document.getElementById('task-input').focus();
  (""" + _ECHO_TASK_JS + """)(text);
  for (const animation of welcome.getAnimations()) animation.playbackRate = 0.001;
  return {leaving: welcome.classList.contains('leaving'), inert: welcome.inert};
}"""


def _starters_read(session) -> int:
    """How many nodes of the accessibility tree a screen reader reads as the first starter."""
    tree = session.send("Accessibility.getFullAXTree")["nodes"]
    return sum(
        not node["ignored"] and node.get("name", {}).get("value", "").startswith("Build a product")
        for node in tree
    )


def test_the_welcome_screen_that_leaves_is_out_of_reach(browser, harness):
    """No key and no screen reader reaches a starter of the screen that is seen to go."""
    context, page, _ = _open_page(browser, harness)
    try:
        session = context.new_cdp_session(page)
        assert _starters_read(session) > 0
        assert page.evaluate(_SLOW_LEAVE_JS, _TASK) == {"leaving": True, "inert": True}
        reached = []
        for key in ["Shift+Tab"] * 6 + ["Tab"] * 12:
            page.keyboard.press(key)
            reached.append(page.evaluate("() => !!document.activeElement.closest('#welcome')"))
        assert not any(reached), reached
        assert _starters_read(session) == 0
        # Its animation cancelled, the leave is over all the same, and
        # the screen can be reached where it is shown next.
        page.evaluate("() => window.__welcome.getAnimations().forEach(fade => fade.cancel())")
        page.wait_for_selector("#welcome", state="detached", timeout=5000)
        assert page.evaluate("() => window.__welcome.inert") is False
    finally:
        context.close()


# The task is echoed (``text``) and, two frames on, the animation that
# sends the welcome screen off ends in the way ``how`` (`cancel` or
# `finish`), long before the time the leave was given: whether the
# screen was marked as one that leaves (`marked`), and how it stands
# two frames after its animation ended.
_END_LEAVE_EARLY_JS = """([text, how]) => new Promise(done => {
  const welcome = document.getElementById('welcome');
  const frames = (count, then) =>
    count ? requestAnimationFrame(() => frames(count - 1, then)) : then();
  (""" + _ECHO_TASK_JS + """)(text);
  const marked = 'leaving' in welcome.dataset;
  frames(2, () => {
    for (const fade of welcome.getAnimations()) fade[how]();
    frames(2, () => done({
      marked: marked,
      attached: welcome.isConnected,
      leaving: welcome.classList.contains('leaving'),
      inert: welcome.inert,
      stillMarked: 'leaving' in welcome.dataset,
    }));
  });
})"""


@pytest.mark.parametrize("how", ["cancel", "finish"])
def test_the_welcome_screen_has_left_when_its_animation_is_over(browser, harness, how):
    """The leave ends with its animation, however that ends, and not with the time it was given."""
    context, page, _ = _open_page(browser, harness)
    try:
        assert page.evaluate(_END_LEAVE_EARLY_JS, [_TASK, how]) == {
            "marked": True,
            "attached": False,
            "leaving": False,
            "inert": False,
            "stillMarked": False,
        }
    finally:
        context.close()


# Whether the welcome screen of _SLOW_LEAVE_JS is in the page in the
# next frame that the page draws.
_IN_NEXT_FRAME_JS = """() => new Promise(done =>
  requestAnimationFrame(() => done(window.__welcome.isConnected)))"""


def test_the_welcome_screen_that_leaves_is_gone_when_motion_stops(browser, harness):
    """A reader who asks for less motion while the screen leaves sees it gone in the next frame."""
    context, page, _ = _open_page(browser, harness)
    try:
        assert page.evaluate(_SLOW_LEAVE_JS, _TASK) == {"leaving": True, "inert": True}
        assert page.evaluate(_IN_NEXT_FRAME_JS) is True
        page.emulate_media(reduced_motion="reduce")
        assert page.evaluate(_IN_NEXT_FRAME_JS) is False
    finally:
        context.close()


def test_where_motion_is_not_wanted_the_welcome_screen_is_gone_at_once(browser, harness):
    context, page, _ = _open_page(browser, harness)
    try:
        page.emulate_media(reduced_motion="reduce")
        assert page.locator("#welcome").is_visible()
        begun = page.evaluate(_BEGIN_LEAVE_JS, _TASK)
        assert not begun["leaving"] and not begun["over"] and begun["ms"] == [], begun
        assert not page.locator("#welcome").is_visible()
    finally:
        context.close()


def test_a_reload_on_a_chat_with_a_task_never_shows_the_welcome_screen(browser, harness):
    _seed_chat(harness, "chat-welcome-reload", _TASK)
    context, page, _ = _open_page(browser, harness)
    try:
        context.add_init_script(_COUNT_WELCOME_FRAMES_JS)
        # A page on a new chat: the frames show the welcome screen, on
        # this load and on the next.
        reload_retrying_network_change(page)
        page.wait_for_selector("#welcome", state="visible", timeout=30000)
        page.wait_for_function("window.__welcomeFrames > 0", timeout=10000)
        # The user picks a chat that shows a task...
        page.locator(
            "#history-list .history-chat-group[data-chat-id='chat-welcome-reload']"
            " .history-chat-header"
        ).click(timeout=30000)
        task = page.locator("#output .task-panel, #output .user-task, #output .ev").first
        task.wait_for(state="visible", timeout=30000)
        page.wait_for_selector("#remote-chat-loader", state="detached", timeout=30000)
        assert _TASK in page.locator("#output").inner_text()
        # ...and reloads the page: the chat is back, and no frame on the
        # way showed the welcome screen.
        reload_retrying_network_change(page)
        page.wait_for_function(
            "text => document.getElementById('output').innerText.includes(text)",
            arg=_TASK, timeout=30000,
        )
        page.wait_for_selector("#remote-chat-loader", state="detached", timeout=30000)
        assert page.evaluate("window.__welcomeFrames") == 0
        assert not page.locator("#welcome").is_visible()
    finally:
        context.close()


# Counts, from before the page's first script, the frames in which the
# welcome screen is seen to go.
_COUNT_WELCOME_LEAVES_JS = """
window.__welcomeLeaves = 0;
(function frame() {
  const welcome = document.getElementById('welcome');
  if (welcome && welcome.classList.contains('leaving')) window.__welcomeLeaves += 1;
  requestAnimationFrame(frame);
})();
"""


def test_a_browser_new_to_a_chat_with_a_task_does_not_see_the_welcome_screen_go(browser, harness):
    """The first frames of a browser that knows nothing yet are those of
    a chat that is nobody's: its welcome screen gives way at once to the
    chat the daemon lists, not in the time a screen that was read takes."""
    tab = "welcome-first-visit"
    _seed_chat(harness, "chat-" + tab, _TASK)
    resume = {"type": "resumeSession", "chatId": "chat-" + tab, "tabId": tab}
    _request(harness, resume, "task_events")
    context = browser.new_context(ignore_https_errors=True)
    try:
        mark_version_seen(context)
        context.add_init_script(_COUNT_WELCOME_LEAVES_JS)
        page = context.new_page()
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_function(
            "text => document.getElementById('output').innerText.includes(text)",
            arg=_TASK, timeout=30000,
        )
        assert page.evaluate("window.__welcomeLeaves") == 0
        assert not page.locator("#welcome").is_visible()
    finally:
        context.close()
        _request(harness, {"type": "closeTab", "tabId": tab}, "tabs_state")


def test_a_chat_with_no_task_shows_its_starters(browser, harness):
    tabs = ("welcome-no-task-a", "welcome-no-task-b")
    context, page, _ = _open_page(browser, harness)
    try:
        # Another surface opens two chats that have no task: the daemon
        # binds a tab to each and answers with the tab's state alone.
        for tab_id in tabs:
            resume = {"type": "resumeSession", "chatId": "chat-of-" + tab_id, "tabId": tab_id}
            _request(harness, resume, "status")
        _starters_on_both_chats(page, tabs)
        # The page is reloaded on the first chat: the daemon offers the
        # two transcripts, and answers the page's request for the one on
        # screen with the tab's state alone.
        reload_retrying_network_change(page)
        _starters_on_both_chats(page, tabs)
    finally:
        context.close()
        # The daemon is shared by the tests of this module.
        for tab_id in tabs:
            _request(harness, {"type": "closeTab", "tabId": tab_id}, "tabs_state")

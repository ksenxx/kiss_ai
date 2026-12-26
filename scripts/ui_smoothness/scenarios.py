# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The scenarios of the UI smoothness harness: what the user does.

Every scenario is a fixed script over a ``Session``: real presses,
drags, wheel turns and keys, with fixed waits between them, against the
fake daemon of ``daemon.js`` (fixed seeds and delays).  A scenario
prepares the page, calls ``session.begin()`` and then names every phase
of its measured part with ``session.phase``: the name is reported with
each shift and jump of the phase, and ``moves`` lists the anchors the
user's own gesture moves in it (the rows under a scrolling finger, the
composer under typed lines).  A phase in which the pointer is held down
and drags (a pane's handle, a card under a finger) says
``moves="pointer"``: an anchor may then move with the pointer, along
each axis no further in total than the pointer has travelled since it
went down.  What the page moves by itself in answer to a press is not
listed: without a transition or animation on it, that is a jump.  A
window that is being resized needs no list: the probes allow what the
window's edge moves.
A phase that drags the edge over the width at which the page changes
its layout names that width (``NARROW_PX``): what the other layout
moves across the page, in the frame in which the width goes over it,
is the window's move too, and nothing else is.

A running task is shown in the page's default view by S2 (in the tree
this harness was written for, a compact view: one live card instead of
a scrolling transcript) and as the full, scrolling transcript by S2F
(the reader stays at its end) and S3 (the reader scrolls 600px up).
S12 is another task: one answer with a code block of 40 lines, whose
reader looks at the block when it gets its colours.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ui_smoothness.session import Session

# Anchors that move when the transcript scrolls or changes.
ROWS = ("first_row", "last_row", "output_scroll")
# Anchors that move when lines are typed into the composer: it grows,
# and the transcript above it gives way.
COMPOSER = ("composer", "task_input", "target", "chat_column") + ROWS
# What a browser holds whose user switched the compact view off.
FULL_TRANSCRIPT = {"kissCompactMode": "off"}

CHAT_A = "chat0000"
CHAT_B = "chat0001"
# The task that is submitted: one line of the phone's composer, so that
# the composer keeps its height when Send takes the text out of it (a
# line less would be the user's doing, in the frame of what the page
# does on Send).
PROMPT = "Tidy the settings module"
TRAJECTORY = "#output .ev.trajectory > .trajectory-h"
STEP_HEADERS = "#output .trajectory-sub .collapsible > .collapse-header"
# Events of the running task (daemon.js: STREAM_EVENTS).
STREAM_EVENTS = 600
# The event the stream of a task read in the compact view waits at for
# ``end_task``: the last one before its result.  That view ends at the
# result (main.js: compactViewEnding), which changes the transcript as
# the end of the task does and is judged as strictly, in the phase
# "task ends" and not in that of the stream, where the rows may move.
BEFORE_RESULT = STREAM_EVENTS - 1
# Events of the task with the long code block (daemon.js:
# codeTranscript): as far as the last line of the block, and all.
CODE_WRITTEN = 42
CODE_EVENTS = 50
# The daemon is to run that task.
WANT_CODE_JS = "() => { window.__daemon.code = true; }"
# Chromium leaves a layout shift out of its sum for 500 ms after an
# input.  The stream is let go this long after the user's last press or
# stroke, so that every shift the stream causes is counted in every run
# (and a model takes longer than that to answer).
AFTER_INPUT_MS = 600
# Under this width of the window the page's side panels are drawers
# over the chat; from it on they are docked beside it (remote-codex.css).
NARROW_PX = 900
# No view transition is under way: the circle of a theme switch has
# opened (main.js revealRemoteTheme).  A browser without
# document.activeViewTransition has no such circle to wait for.
REVEALED_JS = "() => !document.activeViewTransition"
# The composer is folded away: its handle says so (main.js applyDrawerState).
FOLDED_JS = (
    "() => document.querySelector('#input-drawer-btn').getAttribute('aria-expanded') === 'false'"
)
# What the daemon sends to offer a sign-in, and to show the tips.
SIGNIN_EVENT = {
    "type": "signin",
    "title": "Sign in",
    "providers": [{"id": "demo", "label": "Continue with Demo"}],
}
TIPS_EVENT = {
    "type": "tipsData",
    "show": True,
    "tips": ["**Tip one.** Type a task and press Send.", "**Tip two.** Swipe to turn the card."],
}
# The tips are shown to a user who did not switch them off; a session's
# browser holds that its user did (session.py STORAGE_JS), so that no
# tips open over the other scenarios.
WANT_TIPS_JS = "() => localStorage.removeItem('kissTipsOptOut')"
# The daemon lists four folders for the folder dialog, which asked for
# them as it opened (daemon.js keeps what the page posts and lists no
# folders by itself).
ANSWER_FOLDERS_JS = """() => {
  const asked = window.__daemon.posted.filter(command => command.type === 'listDir').pop();
  window.postMessage({
    type: 'dirListing', token: asked.token, path: asked.path,
    entries: ['docs', 'scripts', 'src', 'tests'].map(name => ({name, isDir: true})),
  }, '*');
}"""
# What the events before a hold of the stream started has come to rest
# after this long (a panel folds its thinking a moment after it ended).
SETTLE_MS = 1000
# The finger's line for card turns, and the two gestures.
SWIPE_Y = 400
SLOW_DRAG = (60, 330, 400)
# A slow drag rests so long before the finger lifts: headless Chromium on Windows takes a
# drag released while it moves for a fling, and spends the next tap on stopping it.
SLOW_DRAG_REST_MS = 120
FLICK = (135, 255, 60)


@dataclass(frozen=True)
class Scenario:
    """One scripted use of the page.

    Attributes:
        name: ``"S1"`` ... ``"S12"``.
        title: What happens, in a few words.
        run: The script; it calls ``session.begin()`` when the measured
            part starts (not when ``from_load``).
        profiles: The profiles the scenario applies to.
        from_load: Measure from the first byte of the page.
        round_trip: The script undoes all it does: every anchor must end
            where it began.
        idle: Measure three idle seconds after the script.
        storage: ``localStorage`` items set before the page loads.
    """

    name: str
    title: str
    run: Callable[[Session], None]
    profiles: tuple[str, ...] = ("desktop", "phone")
    from_load: bool = False
    round_trip: bool = False
    idle: bool = False
    storage: dict[str, str] = field(default_factory=dict)


def turn_card(session: Session, to: str, gesture: tuple[int, int, int], right: bool) -> None:
    """Turn the phone to the card *to* with a finger drag, and check it came.

    Args:
        session: The page.
        to: The card expected on screen afterwards: ``chats``, ``chat``,
            ``file`` or ``info``.
        gesture: Start x, end x (for a drag to the right) and duration in
            milliseconds: ``SLOW_DRAG`` or ``FLICK``.
        right: The finger moves to the right (the card on the left comes in).
    """
    low, high, ms = gesture
    start, end = (low, high) if right else (high, low)
    session.phase(f"finger turns to {to}", moves="pointer")
    rest = SLOW_DRAG_REST_MS if gesture == SLOW_DRAG else 0
    session.drag(start, SWIPE_Y, end, SWIPE_Y, ms, then=f"{to} card lands", hold_ms=rest)
    session.wait(700)
    shown = session.page.evaluate(
        """() => {
          const el = document.elementFromPoint(innerWidth / 2, innerHeight / 2);
          if (!el) return 'nothing';
          if (el.closest('#sidebar')) return 'chats';
          if (el.closest('#meta-panel')) return 'info';
          return el.closest('#output, #input-area') ? 'chat' : 'file';
        }"""
    )
    if shown != to:
        raise RuntimeError(f"the {to} card was expected on screen, the {shown} card is")


def open_chat(session: Session, chat: str) -> None:
    """Open the chat *chat* from the Chats list with real presses; wait for its transcript."""
    title = f'.history-chat-group[data-chat-id="{chat}"] > .history-chat-header .history-chat-title'
    if session.touch:
        session.phase("finger turns to chats", moves="pointer")
        session.drag(
            SLOW_DRAG[0], SWIPE_Y, SLOW_DRAG[1], SWIPE_Y, SLOW_DRAG[2], then="chats card lands",
            hold_ms=SLOW_DRAG_REST_MS,
        )
    session.page.wait_for_selector(title, state="visible")
    session.wait(400)
    session.phase(f"open {chat}", moves=ROWS)
    session.press(title)
    session.page.wait_for_function(
        "chat => window.__daemon.replayed === chat && !!document.querySelector('#output .ev.rc')",
        arg=chat,
    )
    session.wait(600)


def open_file(session: Session) -> None:
    """Open a file named in the transcript: the File pane (desktop) or card (phone)."""
    session.page.wait_for_selector("#output .kiss-filelink[data-path]", state="attached")
    session.page.evaluate(
        """() => {
          const link = document.querySelector('#output .kiss-filelink[data-path]');
          const step = link.closest('.collapsible.collapsed');
          if (step) step.querySelector('.collapse-header').click();
          link.click();
        }"""
    )
    session.page.wait_for_function(
        "() => document.body.classList.contains('content-pane-open')"
        " || document.body.classList.contains('content-tab-open')"
    )
    session.wait(600)


def header_point(session: Session, selector: str, index: int, center: bool) -> tuple[float, float]:
    """Return a point on the name of the *index*-th header matching *selector*.

    Args:
        session: The page.
        selector: Matches the headers.
        index: Which of them.
        center: Scroll the header to the middle of the transcript first.
    """
    point = session.page.evaluate(
        """([selector, index, center]) => {
          const header = document.querySelectorAll(selector)[index];
          if (!header) return null;
          if (center) header.scrollIntoView({block: 'center'});
          const rect = header.getBoundingClientRect();
          return [rect.left + Math.min(48, rect.width / 2), rect.top + rect.height / 2];
        }""",
        [selector, index, center],
    )
    if point is None:
        raise LookupError(f"no header {index} for {selector}")
    return point[0], point[1]


def toggle_twice(session: Session, what: str, selector: str, index: int = 0) -> None:
    """Bring a foldable line into view, then press its header twice (unfold and fold)."""
    session.phase(f"scroll to {what}", moves=ROWS + ("target",))
    header_point(session, selector, index, True)
    session.wait(250)
    for press in ("first press", "second press"):
        session.phase(f"{what}: {press}", moves=("last_row",))
        session.press_at(*header_point(session, selector, index, False))
        session.wait(350)


def bring_composer(session: Session) -> bool:
    """Press the chat bubble that brings the composer back, where the page has folded it away.

    A phone starts without its composer and folds it away again when a
    chat comes on screen (main.js collapseMobileInputDrawer); a desktop
    window keeps it, and nothing is pressed there.

    Returns:
        Whether the bubble was pressed: a scenario that ends where it
        began folds the composer again (``fold_composer``).
    """
    if not session.page.evaluate(FOLDED_JS):
        return False
    session.phase("bring the composer", moves=COMPOSER)
    session.press("#input-drawer-btn")
    session.wait(500)
    return True


def fold_composer(session: Session) -> None:
    """Press the handle that folds away the composer ``bring_composer`` brought."""
    session.phase("fold the composer", moves=COMPOSER)
    session.press("#input-drawer-btn")
    session.wait(500)


def load_to_idle(session: Session) -> None:
    """S1: the app is revealed; models, history and projects arrive; the Chats list grows."""
    session.page.wait_for_function("() => window.__daemon && window.__daemon.booted")
    session.wait(200)
    if session.touch:
        turn_card(session, "chats", SLOW_DRAG, True)
    session.phase("scroll the Chats list", moves=("chats_first_row", "target"))
    to_end = "el => el.scrollHeight - el.clientHeight - el.scrollTop"
    session.scroll("#history-list", session.page.eval_on_selector("#history-list", to_end))
    session.page.wait_for_function("() => !!window.__daemon.heldPage")
    session.phase("second page arrives")
    session.daemon("deliverPage")
    session.page.wait_for_function(
        "() => document.querySelectorAll('#history-list .history-chat-group').length > 50"
    )
    session.wait(800)
    if session.touch:
        turn_card(session, "chat", SLOW_DRAG, False)


def start_task(session: Session, full: bool, hold_at: int = STREAM_EVENTS) -> None:
    """Type the task into the composer and press Send; the stream follows a moment later.

    The stream waits after its first event until the user's hands have
    been still for ``AFTER_INPUT_MS``, and at its last event for
    ``end_task`` (a task read in the compact view: at ``BEFORE_RESULT``).

    Args:
        session: The page.
        full: The task is to be read as the full transcript: where the
            page starts it in the compact view all the same (a phone
            does), switch that view off with the More menu first.
        hold_at: The event at which the stream waits next (for
            ``__daemon.release``).
    """
    bring_composer(session)
    session.phase("type the task", moves=COMPOSER)
    session.press("#task-input")
    session.type(PROMPT, delay_ms=8)
    session.page.evaluate("() => { window.__daemon.holdAt = 1; }")
    session.phase("send", moves=ROWS)
    session.press("#send-btn")
    session.page.wait_for_function("() => window.__daemon.sent > 0")
    compact = "() => document.body.classList.contains('compact-mode-on')"
    if full and session.page.evaluate(compact):
        # What the page does on Send (a composer that folds away) is
        # over, and judged in the phase "send", before the next press:
        # a press on the handle of a composer that a slow page has not
        # folded yet would fold it instead of bringing it back.
        session.page.wait_for_function(FOLDED_JS)
        session.wait(AFTER_INPUT_MS)
        session.phase("switch the compact view off", moves=ROWS)
        for button in ("#input-drawer-btn", "#more-btn", "#compact-btn"):
            session.press(button)
            session.wait(500)
        if session.page.evaluate(compact):
            raise RuntimeError("the compact view could not be switched off")
    session.wait(AFTER_INPUT_MS)
    session.daemon("release", hold_at)


def end_task(session: Session, reader: bool, events: int = STREAM_EVENTS) -> None:
    """Wait for the last of the stream's *events*, then for the end of the task and what follows.

    The task is let end once its phase has begun, so that a slow page
    cannot have it end in the phase before, where the rows may move.
    """
    session.page.wait_for_function(f"() => window.__daemon.sent >= {events}", timeout=60000)
    session.phase("task ends", reader=reader)
    session.daemon("release")
    session.page.wait_for_function("() => window.__daemon.done")
    session.wait(1500)


def stream(session: Session) -> None:
    """S2: a task is submitted and streams 600 events in the page's default view."""
    session.begin()
    start_task(session, full=False, hold_at=BEFORE_RESULT)
    session.phase("stream", moves=ROWS, follow=True)
    end_task(session, reader=False, events=BEFORE_RESULT)


def stream_full(session: Session) -> None:
    """S2F: the same stream as the full transcript; the reader stays at the newest line."""
    session.begin()
    start_task(session, full=True)
    session.phase("follow the stream", moves=ROWS, follow=True)
    end_task(session, reader=False)


def stream_scrolled_up(session: Session) -> None:
    """S3: the same stream as the full transcript; the reader follows, then reads 600px up.

    The stream waits at its 150th event while the reader scrolls up, so
    that the reader is at the same line of the transcript in every run.
    """
    session.begin()
    start_task(session, full=True, hold_at=150)
    session.phase("follow the stream", moves=ROWS, follow=True)
    session.page.wait_for_function("() => window.__daemon.sent >= 150", timeout=60000)
    session.wait(SETTLE_MS)
    session.phase("scroll up 600px", moves=ROWS + ("target",))
    session.scroll("#output", -600)
    session.wait(AFTER_INPUT_MS)
    session.phase("read 600px up", reader=True)
    session.daemon("release", STREAM_EVENTS)
    end_task(session, reader=True)


def fold_steps(session: Session) -> None:
    """S4: unfold the steps of a finished task, fold and unfold ten of them and Task Info."""
    open_chat(session, CHAT_A)
    session.begin()
    session.phase("unfold the steps", moves=("last_row",))
    session.press_at(*header_point(session, TRAJECTORY, 0, False))
    session.wait(600)
    for index in range(10):
        toggle_twice(session, f"step {index + 1}", STEP_HEADERS, index)
    toggle_twice(session, "Task Info", "#task-info > .collapse-header")
    session.phase("scroll to the steps", moves=ROWS + ("target",))
    header_point(session, TRAJECTORY, 0, True)
    session.wait(250)
    session.phase("fold the steps", moves=("last_row",))
    session.press_at(*header_point(session, TRAJECTORY, 0, False))
    session.wait(600)


def menus(session: Session) -> None:
    """S5: open and close the model menu, the More menu and Settings."""
    open_chat(session, CHAT_A)
    session.begin()
    brought = bring_composer(session)
    for name, opener in (("model menu", "#model-btn"), ("More menu", "#more-btn")):
        session.phase(f"open the {name}")
        session.press(opener)
        session.wait(500)
        session.phase(f"close the {name}")
        session.press(opener)
        session.wait(400)
    if brought:
        fold_composer(session)
    if session.touch:
        turn_card(session, "chats", SLOW_DRAG, True)
    session.phase("open Settings")
    session.press("#settings-row")
    session.wait(700)
    session.phase("close Settings")
    session.press("#settings-panel-close")
    session.wait(500)


def switch_chats(session: Session) -> None:
    """S6: switch between two chats with long transcripts, back and forth five times."""
    session.begin()
    for _ in range(5):
        for chat in (CHAT_A, CHAT_B):
            open_chat(session, chat)


def resize_window(session: Session, target: int) -> None:
    """Drag the window's edge to the width *target*, 40px per frame, and let the page rest.

    The page has another layout on each side of ``NARROW_PX`` (its side
    panels are docked from it on and drawers below it).  The phase names
    that width: the frame in which the window's width goes over it puts
    every panel where the other layout has it, and that move across the
    page is the window's.
    """
    session.phase(f"resize the window to {target}", layout_width=NARROW_PX)
    width = session.page.viewport_size["width"] if session.page.viewport_size else 1440
    step = 40 if target > width else -40
    while width != target:
        width += step
        session.resize(width, 900)
    session.phase(f"window at {target}")
    session.wait(700)


def panes(session: Session) -> None:
    """S7: drag each pane handle 200px and back, then narrow the window to 880px and back."""
    open_chat(session, CHAT_A)
    open_file(session)
    session.begin()
    for handle, dx in (("#sidebar-resizer", -200), ("#pane-resizer", 200), ("#meta-resizer", 200)):
        home, y = session.center(handle)
        session.phase(f"drag {handle}", moves="pointer")
        session.drag(home, y, home + dx, y, 600, then=f"{handle} released")
        session.wait(300)
        away, y = session.center(handle)
        session.phase(f"drag {handle} back", moves="pointer")
        session.drag(away, y, home, y, 600, then=f"{handle} released")
        session.wait(300)
    for target in (880, 1440):
        resize_window(session, target)


def cards(session: Session) -> None:
    """S8: turn through the four phone cards with slow drags and quick flicks, and back."""
    open_chat(session, CHAT_A)
    open_file(session)
    session.begin()
    turn_card(session, "chat", SLOW_DRAG, True)
    turn_card(session, "chats", SLOW_DRAG, True)
    turn_card(session, "chat", FLICK, False)
    turn_card(session, "file", FLICK, False)
    turn_card(session, "info", FLICK, False)
    turn_card(session, "file", SLOW_DRAG, True)


def composer(session: Session) -> None:
    """S9: type 400 characters in 40 lines (the composer grows to its limit), then clear it."""
    session.begin()
    brought = bring_composer(session)
    session.phase("type 400 characters", moves=COMPOSER)
    session.press("#task-input")
    for _ in range(40):
        session.type("abcdefghi", delay_ms=4)
        session.key("Enter" if session.touch else "Shift+Enter")
    session.wait(500)
    session.phase("clear the composer", moves=COMPOSER)
    session.key("Control+a")
    session.key("Backspace")
    session.wait(600)
    if brought:
        fold_composer(session)


def themes(session: Session) -> None:
    """S10: switch to dark, light, high contrast, dark high contrast, and back to light."""
    open_chat(session, CHAT_A)
    session.begin()
    if session.touch:
        turn_card(session, "info", FLICK, False)
    for theme, button in (
        ("dark", "#theme-btn"), ("light", "#theme-btn"), ("light high contrast", "#contrast-btn"),
        ("dark high contrast", "#theme-btn"), ("dark", "#contrast-btn"), ("light", "#theme-btn"),
    ):
        session.phase(f"switch to {theme}")
        session.press(button)
        session.wait(500)
        # No press lands inside the circle of the switch before it, on
        # a machine that takes longer than the pause to open it.
        session.page.wait_for_function(REVEALED_JS)
    if session.touch:
        turn_card(session, "chat", SLOW_DRAG, True)


def flow_panels(session: Session) -> None:
    """S11: open and close the promptlets, the folder dialog, a sign-in offer and the tips."""
    open_chat(session, CHAT_A)
    session.begin()
    brought = bring_composer(session)
    session.phase("open the promptlets")
    session.press("#more-btn")
    session.wait(300)
    session.press("#tricks-btn")
    session.wait(700)
    session.phase("close the promptlets")
    session.press("#tricks-panel-close")
    session.wait(500)
    session.phase("open the folder dialog")
    session.press("#chat-workdir-wrap > .strip-select-btn")
    session.wait(300)
    session.press("#chat-workdir-list > .search-select-item:last-child")
    session.wait(60)
    session.page.evaluate(ANSWER_FOLDERS_JS)
    session.wait(700)
    session.phase("close the folder dialog")
    session.press("#folder-picker .folder-picker-close")
    session.wait(500)
    session.phase("the daemon offers a sign-in")
    session.page.evaluate("event => window.postMessage(event, '*')", SIGNIN_EVENT)
    session.wait(700)
    session.phase("close the sign-in")
    session.press("#signin-modal-later")
    session.wait(500)
    session.phase("the daemon shows the tips")
    session.page.evaluate(WANT_TIPS_JS)
    session.page.evaluate("event => window.postMessage(event, '*')", TIPS_EVENT)
    session.wait(700)
    session.phase("close the tips")
    # The button of the tips is in their shadow tree.
    session.page.locator("kiss-tips-panel .tips-close").click()
    session.wait(500)
    if brought:
        fold_composer(session)


def stream_code(session: Session) -> None:
    """S12: an answer with a code block of 40 lines streams; the reader looks at the block.

    The stream waits at the last line of the block while the reader
    scrolls 60px up, so that the block gets its colours (when the
    paragraph after it begins) under a reader who stays where they
    are: its lines must then stay under them.
    """
    session.page.evaluate(WANT_CODE_JS)
    session.begin()
    start_task(session, full=True, hold_at=CODE_WRITTEN)
    session.phase("follow the stream", moves=ROWS, follow=True)
    session.page.wait_for_function(f"() => window.__daemon.sent >= {CODE_WRITTEN}", timeout=60000)
    session.wait(SETTLE_MS)
    session.phase("scroll up 60px", moves=ROWS + ("target",))
    session.scroll("#output", -60)
    session.wait(AFTER_INPUT_MS)
    session.phase("read the code", reader=True)
    session.daemon("release", CODE_EVENTS)
    end_task(session, reader=True, events=CODE_EVENTS)


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("S1", "load to idle", load_to_idle, from_load=True, idle=True),
    Scenario("S2", "stream 600 events, default view", stream, idle=True),
    Scenario("S2F", "same stream, full transcript", stream_full, storage=FULL_TRANSCRIPT),
    Scenario("S3", "same stream, reader 600px up", stream_scrolled_up, storage=FULL_TRANSCRIPT),
    Scenario("S4", "fold and unfold 10 steps and Task Info", fold_steps),
    Scenario("S5", "model menu, More menu, Settings", menus, round_trip=True),
    Scenario("S6", "switch between two chats 5 times", switch_chats),
    Scenario("S7", "drag pane handles, resize the window", panes, profiles=("desktop",),
             round_trip=True),
    Scenario("S8", "turn the four cards by touch", cards, profiles=("phone",), round_trip=True),
    Scenario("S9", "type 400 characters, clear", composer, round_trip=True),
    Scenario("S10", "toggle the theme", themes, round_trip=True),
    Scenario("S11", "promptlets, folder dialog, sign-in, tips", flow_panels, round_trip=True),
    Scenario("S12", "long code block, reader 60px up", stream_code, storage=FULL_TRANSCRIPT),
)

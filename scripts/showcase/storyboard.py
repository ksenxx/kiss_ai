# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What the showcase shows: the still picture and the scenes of the tour.

Every scene is a function that drives a ``stage.Film`` the way a user
drives the product: it points, clicks and types, and it plays the fake
daemon's side of a running task.  ``TOUR`` lists the scenes in order
with their captions.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta

from playwright.sync_api import Locator
from showcase import data_build, data_content, stage, world
from showcase.remote_browser import VIEWPORT, RemotePage
from showcase.stage import Film

# The tour: 1280x800, the size a README shows without scaling it up.
FILM = stage.Layout(1280, 800, caption_h=80, side=40, bottom=36, sidebar_w=300, meta_w=300)
# The still picture: the window alone, with an even margin.
STILL = stage.Layout(1440, 900, caption_h=48, side=48, bottom=48, sidebar_w=340, meta_w=316)


@dataclass(frozen=True)
class Scene:
    """One chapter of the tour.

    Attributes:
        title: The caption's headline while the scene plays.
        sub: The line under it.
        play: Plays the scene on a film.
    """

    title: str
    sub: str
    play: Callable[[Film], None]


def pose(film: Film) -> None:
    """Show the welcome page with the Connectors app beside it for the still picture."""
    film.app.locator("#connectors-app-btn").click()
    film.app.locator("#meta-app-host #meta-apps-pane").wait_for(state="visible")
    film.hold(500)


def welcome(film: Film) -> None:
    """The welcome page, at rest: the tour's first frame is a whole picture."""
    film.hold(2000)


# What Maya types of ``world.OFFSITE_TASK`` before the completion offers the rest:
# two lines of the composer.  The page lays a suggestion of up to three lines
# over the composer, and the composer is only as tall as the typed text: after
# one typed line the suggestion's third line would run into the buttons below.
TYPED = world.OFFSITE_TASK[: world.OFFSITE_TASK.index("list three hotels")]


def ask(film: Film) -> None:
    """A new chat in the offsite project: the task typed, completed, the model picker."""
    app = film.app
    film.click(app.locator('.history-project[data-project-id="p-offsite"] .history-project-title'))
    film.hold(200)
    film.click(app.locator("#task-input"))
    film.type(TYPED)
    film.hold(800)
    film.press("Tab")
    film.hold(700)
    film.click(app.locator("#model-btn"))
    film.hold(1300)
    film.press("Escape")
    film.hold(300)


# The fake daemon's player of the running task's script (daemon_run.js).
RUN = "window.__daemon.run"


def last_step(film: Film, phase: str) -> int:
    """Return the index of the last step of the running task's ``phase``."""
    index: int = film.app.evaluate(f"phase => {RUN}.last(phase)", phase)
    return index


def step_at(film: Film, seconds: float) -> int:
    """Return the index of the last step within the first ``seconds`` of the task's story."""
    index: int = film.app.evaluate(
        f"s => {RUN}.script().filter(step => step.at <= s).length - 1",
        seconds,
    )
    return index


def story(film: Film, last: int, pause_cap: int = 300) -> None:
    """Let the running task go on up to step ``last`` of its script, as a time lapse.

    The time a step takes in the story passes off the film, so the
    page's clocks stay believable; the step is then on show for its
    pause, cut to ``pause_cap`` ms.  With a ``pause_cap`` of 0 the film
    cuts to step ``last``: nothing of the steps before it is on film.
    """
    app = film.app
    steps = app.evaluate(
        f"() => {RUN}.script().map(step => [step.storyMs, step.pauseMs])"
    )
    position: int = app.evaluate(f"() => {RUN}.position()")
    for index in range(position + 1, last + 1):
        story_ms, pause_ms = steps[index]
        film.skip(story_ms)
        app.evaluate(f"index => {{ {RUN}.play(index); return window.__daemon.settled(); }}", index)
        if pause_ms and pause_cap:
            film.hold(min(pause_ms, pause_cap))


def delegate(film: Film) -> None:
    """The task is sent: it thinks, plans and hands the research to three sub-agents."""
    app = film.app
    film.click(app.locator("#send-btn"))
    # Away from the button, whose tooltip would stay on show.
    film.point(app.locator("#output"), 300)
    story(film, last_step(film, "fanout"))
    # Fifteen seconds in, each sub-agent has opened its first page.
    story(film, step_at(film, 15), 150)
    film.click(app.locator("#tab-bar .chat-tab.subagent-tab", has_text="Hotels"))
    film.hold(300)
    story(film, step_at(film, 42), 200)
    film.hold(500)
    film.click(app.locator("#tab-bar .chat-tab:not(.subagent-tab)").first)
    film.hold(300)


# The budget the offsite task is given while it runs, in place of ``data_run.BUDGET``.
RAISED_BUDGET = "40"


def check_in(film: Film) -> None:
    """A progress report asked for, then the running task's budget raised in Task Info.

    Task Info is a folded line of the chat, over the Live card: it is opened for
    its Max budget row and folded again, so the next scene finds the chat as it was.
    """
    app = film.app
    # The card of the chat on screen (``#output``): the chat that left the screen just
    # before fades out beside it for a moment, in a picture that holds its card too.
    report = "document.querySelector('#output .compact-live-report').textContent"
    # Until a report is written the card says when the first one is due.
    placeholder = app.evaluate(f"() => {report}")
    film.click(app.locator("#output .compact-live-refresh"))
    film.settle(f"{report} !== {json.dumps(placeholder)}")
    film.hold(2200)
    film.zoom(RIGHT_SIDE, 300)
    task_info = app.locator("#task-info > .tc-h")
    film.click(task_info)
    film.hold(300)
    film.click(app.locator("#meta-max-budget .meta-budget-value"))
    film.hold(300)
    film.type(RAISED_BUDGET)
    film.hold(300)
    film.press("Enter")
    film.settle(
        f"document.querySelector('#meta-max-budget').textContent.includes('{RAISED_BUDGET}')"
    )
    film.hold(1200)
    film.click(task_info)
    film.hold(300)
    film.zoom(stage.home(FILM), 300)


def unfold(film: Film, fold: Locator) -> None:
    """Press the fold button of a folded section of the right sidebar, which unfolds the section.

    If the close-up leaves the button below the picture, move the camera
    down to the foot (``RIGHT_FOOT``) for the press, and back.

    Args:
        film: The film.
        fold: The section's ``.meta-section-toggle``.
    """
    fold.scroll_into_view_if_needed()
    box = fold.bounding_box()
    assert box is not None, "the section's fold button is not on the page"
    if box["y"] + box["height"] <= film.layout.height:
        film.click(fold)
        return
    close = film.camera
    film.zoom(RIGHT_FOOT, 200)
    film.click(fold)
    film.zoom(close, 200)


def show_view(film: Film, name: str) -> Locator:
    """Show the Apps grid, Recommendations or an app's pane in the right sidebar.

    An app opens in the place of the Apps grid (its section has no fold
    button), one at a time: the back button of the app that is open
    brings the grid back, for the grid itself and for the tile of
    another app.  The card of Recommendations is unfolded when it is
    folded to one line.

    Args:
        film: The film.
        name: ``launcher``, ``recommendations`` or the pane name (``apps`` for
            Connectors, ``scm`` for Source Control).
    """
    app = film.app
    if name == "recommendations":
        fold = app.locator("#meta-recommendations .meta-section-toggle")
        if fold.get_attribute("aria-expanded") == "false":
            unfold(film, fold)
        return app.locator("#meta-recommendations")
    back = app.locator("#meta-app-back")
    if back.is_visible():
        film.click(back)
    if name == "launcher":
        return app.locator("#meta-launcher")
    app_id = {"apps": "connectors", "scm": "source-control"}.get(name, name)
    film.click(app.locator(f"#meta-launcher #{app_id}-app-btn"))
    pane = app.locator(f"#meta-app-host #meta-{name}-pane")
    pane.wait_for(state="visible")
    return pane


def close_tabs(film: Film) -> None:
    """Close the tabs beside the chat, the last one first: their pane goes with the last of them."""
    closes = film.app.locator("#content-tab-list .content-tab .chat-tab-close")
    for _ in range(closes.count()):
        film.click(closes.last)
        film.hold(100)


# True once the Browser tab's picture is as wide as the tab's screen (in device pixels).
BROWSER_FITS = (
    "(i => !!i && i.naturalWidth === Math.round("
    f"{VIEWPORT}.width * {VIEWPORT}.scale))(document.querySelector('img.browser-frame'))"
)


def browser_frames(film: Film, was: int = 0) -> dict[str, str]:
    """Show the Browser tab's pages as they look at its screen's size, once that is not ``was``.

    Like the real daemon, which resizes its page when the tab's screen changes,
    the pages are photographed anew at the size the tab reports (off the film).

    Args:
        film: The film.
        was: The screen's width before (0: the tab has not reported one yet).

    Returns:
        The frames shown, by page name (``data_content.render_browser_frames``).
    """
    app = film.app
    film.settle(f"!!{VIEWPORT} && {VIEWPORT}.width !== {was}")
    view = app.evaluate(f"() => {VIEWPORT}")
    browser = film.page.context.browser
    assert browser is not None, "the film's page has no browser"
    frames = data_content.render_browser_frames(
        browser, view["scale"], view["width"], view["height"]
    )
    show_frames(film, frames)
    return frames


def show_frames(film: Film, frames: dict[str, str]) -> None:
    """Hand the Browser tab ``frames``, made at its screen's size, and wait until it shows one."""
    film.app.evaluate("frames => window.__daemon.content.setBrowserFrames(frames)", frames)
    film.settle(BROWSER_FITS)


def browse(film: Film) -> None:
    """The Browser tab beside the chat, then filling the window: the hotel search."""
    app = film.app
    film.click(show_view(film, "launcher").locator("#browser-btn"))
    beside = browser_frames(film)
    film.hold(1600)
    # The content pane fills the window, then Escape puts it back beside the chat.
    width = app.evaluate(f"() => {VIEWPORT}.width")
    film.click(app.locator("#content-tab-bar .kiss-expand-btn"))
    browser_frames(film, width)
    film.hold(2000)
    film.press("Escape")
    film.settle(f"{VIEWPORT}.width === {width}")
    show_frames(film, beside)
    film.hold(500)
    film.click(app.locator("#content-tab-list .content-tab .chat-tab-close"))
    film.hold(400)


def decide(film: Film) -> None:
    """The sub-agents report, the task asks one question, gets its answer and finishes."""
    app = film.app
    story(film, last_step(film, "fanout-result"), 100)
    story(film, last_step(film, "question"))
    film.hold(1200)
    film.click(app.locator("#task-input"))
    film.type(app.evaluate("() => window.__daemon.data.run.live.answer"))
    film.hold(300)
    film.press("Enter")
    # The daemon plays the answer's step itself when the answer arrives.
    film.settle(f"{RUN}.position() >= {last_step(film, 'answer')}")
    story(film, last_step(film, "done"), 200)
    film.hold(1800)


# The Storefront project in the Chats sidebar.
STOREFRONT = '.history-project[data-project-id="p-storefront"]'


def fix(film: Film) -> None:
    """An earlier chat, reopened: the bug it found, the edit, the tests, the pull request."""
    app = film.app
    film.click(app.locator(f"{STOREFRONT} .history-project-collapse"))
    film.settle(f"!!document.querySelector('{STOREFRONT} .history-chat-header')")
    # The list is drawn once more when the fold is saved: a click before that is lost.
    film.hold(500)
    chat = app.locator(f"{STOREFRONT} .history-chat-header", has_text=world.CHECKOUT_TASK[:24])
    film.click(chat.first)
    film.settle("!!document.querySelector('#output .trajectory')")
    film.hold(1400)
    film.click(app.locator("#output .trajectory > .collapse-header"))
    film.settle("!!document.querySelector('#output .trajectory .tc')")
    film.hold(500)
    film.click(app.locator("#output .tc > .collapse-header", has_text="Edit").first)
    film.hold(1800)
    # The composer's menu commits the chat's folder or opens a pull request of it.
    film.click(app.locator("#more-btn"))
    film.hold(300)
    film.point(app.locator("#create-pr-btn"))
    film.hold(1200)
    film.press("Escape")
    film.hold(300)


# True in the chat page once the editor, or the diff editor, shows coloured code.
EDITOR_PAINTED = "!!document.querySelector('.monaco-editor .view-line span[class*=mtk]')"
DIFF_PAINTED = "!!document.querySelector('.monaco-diff-editor .view-line span[class*=mtk]')"
# True once the chat page gave up on the editor and shows the text plain instead: the
# CDN it loads the editor from did not deliver (``appendCodeFallback`` in ``main.js``).
EDITOR_MISSING = "!!document.querySelector('.content-code-fallback')"
# What a scene that needs the editor says then.
NO_EDITOR = "the editor's CDN did not deliver the editor: the chat page shows plain text instead"
TERMINAL_OPEN = (
    "!!window.__daemon.content.terminalTab && !!document.querySelector('.xterm-rows')"
)


def explorer_row(film: Film, path: str) -> Locator:
    """Return the Explorer's row of ``path``, a path inside the storefront repository."""
    return film.app.locator(f'.explorer-row[data-explorer-path="{world.STOREFRONT}/{path}"]')


def settle_painted(film: Film, painted: str) -> None:
    """Wait, off the film, until the editor shows coloured code.

    The chat page that cannot load the editor shows the text plain, and
    stays so: waiting on is no use, and the timeout would not say why.

    Args:
        film: The film.
        painted: ``EDITOR_PAINTED`` or ``DIFF_PAINTED``.

    Raises:
        RuntimeError: The chat page shows plain text instead (``NO_EDITOR``).
        TimeoutError: Neither came in time.
    """
    film.settle(f"{painted} || {EDITOR_MISSING}")
    if not film.app.evaluate(painted):
        raise RuntimeError(NO_EDITOR)


def code(film: Film) -> None:
    """The repository beside the chat: a file in the editor, a commit's diff, a terminal."""
    app = film.app
    show_view(film, "explorer")
    film.settle("!!document.querySelector('#explorer-tree .explorer-row')")
    for folder in ("storefront", "storefront/checkout"):
        film.click(explorer_row(film, folder))
        film.hold(100)
    film.click(explorer_row(film, world.CHECKOUT_FILE))
    settle_painted(film, EDITOR_PAINTED)
    film.hold(1000)
    show_view(film, "scm")
    film.settle("!!document.querySelector('#scm-graph .scm-commit')")
    film.hold(600)
    film.click(app.locator("#scm-graph .scm-commit").first)
    film.settle("!!document.querySelector('.scm-commit-files .scm-row')")
    film.hold(300)
    film.click(app.locator(".scm-commit-files .scm-row", has_text="coupons.py").first)
    settle_painted(film, DIFF_PAINTED)
    film.hold(1300)
    film.click(show_view(film, "launcher").locator("#terminal-btn"))
    film.settle(TERMINAL_OPEN)
    film.hold(300)
    # The terminal fills the window, its prompt on one line, for the test run.
    film.click(app.locator("#content-tab-bar .kiss-expand-btn"))
    film.hold(300)
    tab = app.evaluate("() => window.__daemon.content.terminalTab")
    for chunk in app.evaluate("() => window.__daemon.data.content.terminal.chunks"):
        film.hold(chunk["ms"])
        film.emit({"type": "terminalData", "tab_id": tab, "data": chunk["data"]})
    film.hold(1000)
    film.press("Escape")
    film.hold(300)


YESTERDAY = (world.NOW - timedelta(days=1)).date().isoformat()
# The apps the tour shows: the pane, what the pointer
# then goes to (its tooltip tells more), and the film time it rests there.
PANELS = (
    ("schedule", "#meta-schedule-list li:nth-child(2) .sched-last", 1000),
    ("machines", ".machines-row:nth-child(2)", 1000),
    ("skills", "#meta-skills-list li:first-child .skill-description", 600),
    ("spend", f".spend-cell[data-spend-date='{YESTERDAY}']", 1100),
)
# The close-up they are shown in: the Chats panel leaves the picture, and the
# chat and the right sidebar fill its width.
RIGHT_SIDE = stage.close_up(FILM, (FILM.width - FILM.side) / (FILM.window_w - FILM.sidebar_w))
# The same close-up moved down to the foot of the right sidebar.
RIGHT_FOOT = stage.Camera(RIGHT_SIDE.x, FILM.window_h * (1 - RIGHT_SIDE.scale), RIGHT_SIDE.scale)
# The strip's drop-down of machines, once it offers a registered one after the laptop.
MACHINES = "#chat-machine-wrap:has(option:nth-child(2)) .strip-select-btn"


def view(film: Film, name: str, detail: str, ms: int) -> None:
    """Show the view ``name`` and rest the pointer on its ``detail``.

    Args:
        film: The film.
        name: The view, as its ids name it (``show_view``).
        detail: What the pointer rests on, a selector inside the view.
        ms: The film time the pointer rests there.
    """
    shown = show_view(film, name)
    # The whole view is on show before a tooltip covers part of it: the pointer goes to
    # the app's name, off the row that took the tile's place under it.
    film.point(film.app.locator("#meta-app-host .kapp:not([hidden]) .kapp-title"))
    film.hold(400)
    film.point(shown.locator(detail))
    film.hold(ms)


def machines(film: Film) -> None:
    """Rest the pointer on the top strip's drop-down of machines, which stays shut.

    The strip's line stands in the middle of the window's top edge: the camera
    goes to the close-up of that middle (``MIDDLE``) for the rest, and back.
    """
    close = film.camera
    film.zoom(MIDDLE, 200)
    film.point(film.app.locator(MACHINES))
    film.hold(1000)
    film.zoom(close, 200)


def connector(film: Film) -> None:
    """Open the window of the Slack accounts: one takes tasks from a channel, one could."""
    show_view(film, "apps")
    film.hold(400)
    film.click(film.app.locator(".app-tile[data-app='slack']"))
    film.settle("!!document.querySelector('.app-accounts .app-account-channel')")
    film.hold(400)
    film.point(film.app.locator(".app-accounts .app-account-channel").last)
    film.hold(1600)
    film.click(film.app.locator(".app-accounts-close"))
    film.hold(200)


def panels(film: Film) -> None:
    """Show jobs, Slack accounts, machines, skills and spend in their apps."""
    # Without its tabs their pane goes, and the chat has the room again.
    close_tabs(film)
    film.hold(200)
    film.zoom(RIGHT_SIDE, 200)
    schedule, *others = PANELS
    view(film, *schedule)
    connector(film)
    for other in others:
        view(film, *other)
    film.zoom(stage.home(FILM), 200)


# The enlargement of ``RIGHT_SIDE`` on the window's middle: the column of a chat that
# fills the window is as wide as the picture.
MIDDLE = stage.Camera(FILM.side - FILM.window_w * (RIGHT_SIDE.scale - 1) / 2, 0, RIGHT_SIDE.scale)
# Pixels of the chat page left under what the wheel brings to the picture's foot.
FOOT_ROOM = 12
# Stage pixels between an element and the pointer that rests beside it (``beside``).
BESIDE = 10


def rows_shown(camera: stage.Camera) -> float:
    """Return how many pixel rows of the chat page ``camera`` shows, counted from its top."""
    return (FILM.height - FILM.caption_h - camera.y) / camera.scale - FILM.titlebar_h


def beside(film: Film, target: Locator) -> None:
    """Rest the pointer right after an element of the chat page, whose text stays readable."""
    box = target.bounding_box()
    assert box is not None, f"not on the page: {target}"
    x, y = box["x"] + box["width"] + BESIDE, box["y"] + box["height"] / 2
    film.glide(x, y, stage.glide_ms(math.hypot(x - film.cursor_x, y - film.cursor_y)))


def pick_machine(film: Film, name: str) -> None:
    """Pick ``name`` in the top strip's drop-down of machines: the chat's tasks run there."""
    app = film.app
    film.click(app.locator(MACHINES))
    film.hold(300)
    film.click(app.locator(".search-select-item", has_text=name))
    film.hold(400)


def listed(names: list[str]) -> str:
    """Return ``names`` as a phrase: "a", "a and b", "a, b and c"."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def day_line(day: int) -> str:
    """Return the caption's second line ``day`` days into the long build: what the day brought."""
    hour = 24 * day
    before = data_build.built(hour - 24)
    new = [area for area in data_build.built(hour) if area not in before]
    verb = "is" if len(new) == 1 else "are"
    return f"Day {day}: {listed(new)} {verb} built, {data_build.passing(hour):,} tests pass"


def look(film: Film, hour: int) -> None:
    """Cut to ``hour`` hours into the long build, one of ``data_build.LOOKS``."""
    story(film, last_step(film, f"look-{hour}"), 0)


def cut(film: Film, admin: RemotePage, day: int) -> None:
    """Cut to ``day`` days into the long build: the task is that far, and so is what it serves."""
    hour = 24 * day
    look(film, hour)
    admin.page.evaluate("areas => window.admin.show(areas)", data_build.built(hour))
    film.sub = day_line(day)


# Characters of the long build's prompt typed in one frame: its typing is a time lapse.
PROMPT_KEYS = 8
# The film's first look at the long build, at the chat alone (the later ones, one a
# day, are at what the task serves), and the caption's line then.
FIRST_LOOK = data_build.LOOKS[0]
FIRST_LOOK_LINE = f"{FIRST_LOOK} hours in: sub-agents are building the shell"
# The days the film cuts to once the admin fills the window, each with the area
# opened then: one that the day brought.
BUILD_DAYS = ((2, "orders"), (3, "inventory"), (4, "sales reports"))
# The caption's line when the build is done.
BUILT_LINE = (
    f"{data_build.DAYS} days {data_build.HOURS} hours later: a pull request, "
    f"{data_build.FILES} files and {data_build.TESTS:,} tests"
)


def build(film: Film) -> None:
    """One prompt, sent to a cloud machine, and the days it works there, as a time lapse.

    The task plans and hands the work to sub-agents; half a day in, its
    Live card tells how far it is.  Once the shell is built it serves
    its branch and shows the page in a Browser tab, which Maya gives the
    window: with every day the film cuts to, the admin has more areas,
    and she opens one of them.  At the end the task puts its page away,
    the pane goes with its only tab, and the chat shows the result: Maya
    gives the chat the window, and a close-up of its column (``MIDDLE``)
    shows the result large enough to read.  The scene ends there, for
    ``shipped`` to go on from.

    The film cuts through the days (``story`` with no pause), so the
    time between sending and the result stays far under a minute of
    film: Task Info then tells the build's own time to the minute.
    """
    app = film.app
    # The Apps grid again, in the place of the app that ``panels`` left open: the
    # tour ends on the picture it began with.
    show_view(film, "launcher")
    film.click(app.locator("#new-chat-btn"))
    film.hold(300)
    pick_machine(film, world.BUILD_MACHINE)
    film.click(app.locator("#task-input"))
    film.type(world.ADMIN_TASK, PROMPT_KEYS)
    film.hold(1200)
    film.click(app.locator("#send-btn"))
    # Away from the button, whose tooltip would stay on show.
    film.point(app.locator("#output"), 300)
    story(film, last_step(film, "plan"), 50)
    film.hold(500)
    look(film, FIRST_LOOK)
    film.sub = FIRST_LOOK_LINE
    film.hold(2200)
    # The call is played, the tab opens, the result is played: as with the real tool.
    story(film, last_step(film, "show"), 0)
    admin = RemotePage(film, "admin", 1, world.BUILD_MACHINE)
    cut(film, admin, 1)
    film.hold(1200)
    width = app.evaluate(f"() => {VIEWPORT}.width")
    film.click(app.locator("#content-tab-bar .kiss-expand-btn"))
    film.settle(f"{VIEWPORT}.width !== {width}")
    film.hold(1400)
    for day, area in BUILD_DAYS:
        cut(film, admin, day)
        film.hold(900)
        admin.click(f'nav [data-area="{area}"]')
        film.hold(1500)
    story(film, last_step(film, "hide"), 0)
    admin.hide()
    story(film, last_step(film, "done"), 0)
    film.sub = BUILT_LINE
    film.click(app.locator("#app > .kiss-expand-btn"))
    film.hold(400)
    film.zoom(MIDDLE, 300)
    film.hold(2600)


# The chart of the chat's Timeline line, and true once the page has loaded it.
CHART = "#output .compact-timeline-img"
CHART_SHOWN = f"(chart => !!chart && chart.naturalWidth > 0)(document.querySelector('{CHART}'))"


def shipped(film: Film) -> None:
    """The finished build's chat: its time, machine and cost, and the chart of its sub-agents.

    The chat fills the window, in the close-up ``build`` ended in, for Task
    Info and for the chart of the Timeline line, which is as wide as the
    column and taller than the window: the wheel turns it through to its foot.
    Escape puts the chat back beside its panels, and the wheel turns it back
    to its top, the prompt over the chart, for the next scene.
    """
    app = film.app
    task_info = app.locator("#task-info > .tc-h")
    film.click(task_info)
    film.hold(300)
    beside(film, app.locator("#meta-time"))
    film.hold(1800)
    film.click(task_info)
    film.hold(200)
    film.click(app.locator("#output .compact-timeline > .tc-h"))
    film.settle(CHART_SHOWN)
    film.hold(1000)
    foot: float = app.locator(CHART).evaluate("chart => chart.getBoundingClientRect().bottom")
    film.scroll(app.locator("#output"), round(foot - rows_shown(MIDDLE)) + FOOT_ROOM, 1500)
    film.hold(1800)
    film.zoom(stage.home(FILM), 300)
    film.press("Escape")
    film.hold(400)
    pane = app.locator("#output")
    film.scroll(pane, -round(pane.evaluate("pane => pane.scrollTop")), 500)
    film.hold(300)


def themes(film: Film) -> None:
    """The same work in the light theme."""
    film.click(film.app.locator("#theme-btn"))
    film.hold(1600)


def outro(film: Film) -> None:
    """A new chat on the laptop: the welcome page in light, then dark as the tour began."""
    app = film.app
    film.click(app.locator("#new-chat-btn"))
    film.hold(500)
    # A new chat is for the machine picked last: the laptop again, as in the first frame.
    pick_machine(film, world.MACHINE)
    film.click(app.locator("#theme-btn"))
    film.hold(1200)


TOUR = (
    Scene(
        "One assistant for all of your work",
        "Code, research, writing, errands: ask in plain words",
        welcome,
    ),
    Scene(
        "Ask in plain words",
        "It completes your sentence, with the model you choose",
        ask,
    ),
    Scene(
        "It plans, then works in parallel",
        "Three sub-agents research flights, hotels and the venue at once",
        delegate,
    ),
    Scene(
        "Check in while it works",
        "A progress report when you ask, more budget without a restart",
        check_in,
    ),
    Scene(
        "It browses the web for you",
        "Watch the browser it drives, beside the chat or full window",
        browse,
    ),
    Scene(
        "It asks when it needs you",
        "One answer, and it carries on to the result",
        decide,
    ),
    Scene(
        "It fixes bugs in your code",
        "Finds the cause, edits the files, runs the tests, opens the pull request",
        fix,
    ),
    Scene(
        "Your code, beside the chat",
        "Files, an editor, source control, diffs and a terminal",
        code,
    ),
    Scene(
        "Schedule it, run it anywhere, reach it from chat",
        "Jobs, a Slack channel that takes tasks, machines, skills and the costs",
        panels,
    ),
    Scene(
        "A whole product from one prompt",
        "Sent to a cloud machine, which works on it for days",
        build,
    ),
    Scene(
        "Days of work, all on record",
        f"The time, the machine, the cost and a chart of all {len(data_build.AGENTS)} sub-agents",
        shipped,
    ),
    Scene(
        "Light or dark",
        "The same work in the theme you like",
        themes,
    ),
    Scene(
        "KISS Sorcar",
        "When simplicity becomes your superpower",
        outro,
    ),
)


# The backdrop stays put in the tour.  The product lets it drift while a task runs
# (main.css: aurora-drift), which moves about one pixel in a hundred of every frame
# by a shade: a third of the GIF's bytes for a motion that its 256 colours do not show.
NO_DRIFT = "#app::before { animation-play-state: paused !important; }"


def play(film: Film, scenes: int) -> None:
    """Play the tour's first ``scenes`` scenes on ``film``, its backdrop held (``NO_DRIFT``)."""
    film.app.add_style_tag(content=NO_DRIFT)
    for index, scene in enumerate(TOUR[:scenes]):
        film.caption(index, scene.title, scene.sub)
        scene.play(film)

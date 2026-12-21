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
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta

from playwright.sync_api import Locator
from showcase import data_content, stage, world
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
    """Bring the page to what the still picture shows: the welcome page, the connectors open."""
    film.app.locator("#meta-apps .meta-section-toggle").click()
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
    pause, cut to ``pause_cap`` ms.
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
        if pause_ms:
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
    report = "document.querySelector('.compact-live-report').textContent"
    # Until a report is written the card says when the first one is due.
    placeholder = app.evaluate(f"() => {report}")
    film.click(app.locator(".compact-live-refresh"))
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


def unfold(film: Film, header: Locator) -> None:
    """Press the header of a folded section of the right sidebar, which opens the section.

    Under an open section the folded ones line up at the sidebar's foot, which a
    close-up of the window's top (``RIGHT_SIDE``) leaves under the picture: the
    camera then goes down to the foot (``RIGHT_FOOT``) for the press, and back.

    Args:
        film: The film.
        header: The section's ``.meta-section-toggle``.
    """
    header.scroll_into_view_if_needed()
    box = header.bounding_box()
    assert box is not None, "the section's header is not on the page"
    if box["y"] + box["height"] <= film.layout.height:
        film.click(header)
        return
    close = film.camera
    film.zoom(RIGHT_FOOT, 200)
    film.click(header)
    film.zoom(close, 200)


def show_view(film: Film, name: str) -> Locator:
    """Bring the view ``name`` of the right sidebar on show and return it.

    A view is a section of its own (``recommendations``: ``#meta-recommendations``),
    a tab of a section (``schedule``: the tab ``#meta-schedule-tab`` of
    Connectors · Schedule · Spend, with the pane ``#meta-schedule-pane``), or the
    pane of a section that has no tabs (``machines``: ``#meta-machines-pane``, a
    tab of its section only where the private features add tabs beside it).  The
    section is opened if it is folded, and the tab picked if another one is.

    Args:
        film: The film.
        name: The view, as its ids name it.
    """
    app = film.app
    tab = app.locator(f"#meta-{name}-tab")
    pane = app.locator(f"#meta-{name}-pane")
    owner = app.locator(f".meta-section:has(#meta-{name}-pane), #meta-{name}").first
    header = owner.locator(".meta-section-toggle")
    if header.get_attribute("aria-expanded") == "false":
        unfold(film, header)
    if tab.count() and tab.get_attribute("aria-selected") == "false":
        film.click(tab)
    return pane if pane.count() else owner


def close_tabs(film: Film) -> None:
    """Close the tabs beside the chat, the last one first: their pane goes with the last of them."""
    closes = film.app.locator("#content-tab-list .content-tab .chat-tab-close")
    for _ in range(closes.count()):
        film.click(closes.last)
        film.hold(100)


# The Browser tab's screen as its last ``browserViewport`` command reported it.
VIEWPORT = "window.__daemon.content.viewport"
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
    film.click(app.locator("#meta-scm-tab"))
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
# The views of the right sidebar the tour shows: the view, what the pointer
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
# The same close-up moved down to the window's bottom edge: the foot of the right
# sidebar, where the folded sections line up over the pinned Recommendations card.
RIGHT_FOOT = stage.Camera(RIGHT_SIDE.x, FILM.window_h * (1 - RIGHT_SIDE.scale), RIGHT_SIDE.scale)
# The same close-up on the window's bottom left corner, where the strip along the
# window's bottom edge begins.
LEFT_FOOT = stage.Camera(FILM.side, RIGHT_FOOT.y, RIGHT_SIDE.scale)
# The strip's drop-down of machines, once it offers a registered one after the laptop.
MACHINES = "#chat-machine-wrap:has(option:nth-child(2)) .strip-select-btn"


def view(film: Film, name: str, detail: str, ms: int) -> None:
    """Bring the view ``name`` of the right sidebar on show and rest the pointer on its ``detail``.

    Args:
        film: The film.
        name: The view, as its ids name it (``show_view``).
        detail: What the pointer rests on, a selector inside the view.
        ms: The film time the pointer rests there.
    """
    shown = show_view(film, name)
    # The whole view is on show before a tooltip covers part of it.
    film.hold(400)
    film.point(shown.locator(detail))
    film.hold(ms)


def machines(film: Film) -> None:
    """Rest the pointer on the bottom strip's drop-down of machines, which stays shut.

    The strip begins at the window's bottom left corner, which the close-up of
    the right sidebar leaves out of the picture: the camera goes there
    (``LEFT_FOOT``) for the rest, and back.
    """
    close = film.camera
    film.zoom(LEFT_FOOT, 200)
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
    """Jobs and Slack in one section of the right sidebar, then machines, skills, spend."""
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


def themes(film: Film) -> None:
    """The same work in the light theme."""
    film.click(film.app.locator("#theme-btn"))
    film.hold(1600)


def outro(film: Film) -> None:
    """A new chat: the welcome page in the light theme, then dark as the tour began."""
    app = film.app
    film.click(app.locator("#new-chat-btn"))
    film.hold(800)
    # Folded, the right sidebar is as the first frame shows it: the loop has no jump.
    film.click(app.locator(".meta-section:has(#meta-spend-tab) .meta-section-toggle"))
    film.hold(500)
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


def play(film: Film, scenes: int) -> None:
    """Play the tour's first ``scenes`` scenes on ``film``."""
    for index, scene in enumerate(TOUR[:scenes]):
        film.caption(index, scene.title, scene.sub)
        scene.play(film)

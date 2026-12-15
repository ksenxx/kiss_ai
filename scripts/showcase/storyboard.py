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


def show_view(film: Film, name: str) -> Locator:
    """Bring the view ``name`` of the right sidebar on show and return it.

    A view is a section of its own (``recommendations``: ``#meta-recommendations``)
    or a tab of a section (``schedule``: the tab ``#meta-schedule-tab`` of
    Connectors · Schedule · Spend, with the pane ``#meta-schedule-pane``).  The
    section is opened if it is folded, and the tab picked if another one is.

    Args:
        film: The film.
        name: The view, as its ids name it.
    """
    app = film.app
    tab = app.locator(f"#meta-{name}-tab")
    tabbed = tab.count() > 0
    owner = app.locator(".meta-section", has=tab) if tabbed else app.locator(f"#meta-{name}")
    if owner.locator(".meta-section-toggle").get_attribute("aria-expanded") == "false":
        film.click(owner.locator(".meta-section-toggle"))
    if tabbed and tab.get_attribute("aria-selected") == "false":
        film.click(tab)
    return app.locator(f"#meta-{name}-pane") if tabbed else owner


def close_tabs(film: Film) -> None:
    """Close the tabs beside the chat, the last one first: their pane goes with the last of them."""
    closes = film.app.locator("#content-tab-list .content-tab .chat-tab-close")
    for _ in range(closes.count()):
        film.click(closes.last)
        film.hold(100)


# True in the chat page once the Browser tab shows a picture of its page.
BROWSER_PAINTED = "(i => !!i && i.naturalWidth > 0)(document.querySelector('img.browser-frame'))"


def browse(film: Film) -> None:
    """The Browser tab beside the chat: the hotel search a sub-agent is on."""
    app = film.app
    film.click(show_view(film, "launcher").locator("#browser-btn"))
    film.settle("!!window.__daemon.content.viewport")
    view = app.evaluate("() => window.__daemon.content.viewport")
    browser = film.page.context.browser
    assert browser is not None, "the film's page has no browser"
    frames = data_content.render_browser_frames(
        browser, view["scale"], view["width"], view["height"]
    )
    app.evaluate("frames => window.__daemon.content.setBrowserFrames(frames)", frames)
    film.settle(BROWSER_PAINTED)
    film.hold(2200)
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
    film.hold(2000)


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
    tab = app.evaluate("() => window.__daemon.content.terminalTab")
    for chunk in app.evaluate("() => window.__daemon.data.content.terminal.chunks"):
        film.hold(chunk["ms"])
        film.emit({"type": "terminalData", "tab_id": tab, "data": chunk["data"]})
    film.hold(800)


YESTERDAY = (world.NOW - timedelta(days=1)).date().isoformat()
# The views of the right sidebar the tour shows: the view, what the pointer
# then goes to (its tooltip tells more), and the film time it rests there.
PANELS = (
    ("schedule", "#meta-schedule-list li:nth-child(2) .sidebar-panel-sub", 1000),
    ("skills", "#meta-skills-list li:first-child .skill-description", 600),
    ("apps", ".app-tile[data-app='slack']", 700),
    ("spend", f".spend-cell[data-spend-date='{YESTERDAY}']", 1100),
)
# The close-up they are shown in: the Chats panel leaves the picture, and the
# chat and the right sidebar fill its width.
RIGHT_SIDE = stage.close_up(FILM, (FILM.width - FILM.side) / (FILM.window_w - FILM.sidebar_w))
# The chat header's drop-down of machines, once it offers a registered one after the laptop.
MACHINES = "#chat-machine:has(option:nth-child(2))"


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
    """Rest the pointer on the chat header's drop-down of machines.

    The drop-down stays shut.  Its list is a menu the browser draws outside the
    page: a photograph shows it on Linux and not on macOS, where headless
    Chromium opens none, so a film that opened it would differ from one system
    to the next.
    """
    film.point(film.app.locator(MACHINES))
    film.hold(1000)


def panels(film: Film) -> None:
    """Jobs in the right sidebar, machines in the chat header, then skills, connectors, spend."""
    # Without its tabs their pane goes, and the chat has the room again.
    close_tabs(film)
    film.hold(200)
    film.zoom(RIGHT_SIDE, 200)
    schedule, *others = PANELS
    view(film, *schedule)
    machines(film)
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
    film.hold(1100)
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
        "It browses the web for you",
        "Watch the browser it drives, in a tab beside the chat",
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
        "Schedule it, run it anywhere, extend it",
        "Jobs, machines, skills, connectors and what it all costs",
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

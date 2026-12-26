# Author: Koushik Sen (ksen@berkeley.edu)
# ruff: noqa: F811  (the module fixtures are imported and used by parameter name)
"""The assistant of KISS Slides asked by a person and answered by a model of KISS Sorcar.

A live daemon serves the real Sorcar page to Chromium, the page frames a real ``kiss-office``
behind a real ``kiss-relay`` (``OFFICE_BIN_DIR``, as ``test_office_ai.py`` takes it), and the
machine's user does in the office what a person does: makes a presentation in Drive, writes
its title, opens the assistant and asks.  The office is started as KISS Sorcar starts it,
without a model of its own: ``claude-haiku-5-5`` answers over the bridge
(``Office.ai.chat``), as it does for KISS Sheets, and the presentation editor asks it through
``singularity/office/web/slides-model.js``.  Where a model that the user picked must answer,
``claude-haiku-4-5`` is the one that Sorcar would take, so that a pick that did not reach the
daemon shows.  Nothing is mocked: what the bridge carries is listened to (``_listen``), and a
daemon that is slow to answer is the real one, held where it takes the request (``Pause``).
The fixture ``spend`` prints what a run of the module cost and fails one that costs a
quarter of a dollar.

What the assistant makes of an answer, and the office that stands alone and asks the model
that its server was started with, is in ``singularity/office/tests/test_ui_slides_ai.py``,
``test_ui_slides_compose.py`` and ``test_ui_slides_tweak.py``.

Not reached by any test: a model of KISS Sorcar that refuses a question because it has
pictures (the editor then asks that model without them, and shows pictures to another model
that is picked, also one picked while the refusal was on its way: ``ask`` and ``sees`` of
``slides-model.js``).  Every model that the key of these tests reaches takes pictures; the
office's tests show the refusal with the model of an office that stands alone.
"""

from __future__ import annotations

import contextlib
import functools
import re
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import BrowserContext, Frame, Locator, Page, expect

from kiss.server import office_ai
from kiss.tests.conftest import (
    goto_retrying_network_change,
    requires_anthropic_api_key,
    wait_for,
)
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_office_ai import (
    ANSWERED,
    MODEL,
    OTHER,
    ROUTER,
    ROUTERS,
    _carried,
    _chats_settle_at,
    _drop_pages,
    _listen,
    _office_frame,
    _open_office,
    _spent,
    _turn,
    _until,
    routers_picked,
)
from kiss.tests.webapp.test_office_tab import (
    BIN,
    USER,
    hand_over,
    login,  # noqa: F401  (fixture of ``office``, and used by param name)
    office,  # noqa: F401  (fixture used by param name)
    the_tile_opens_the_office,
)
from kiss.tests.webapp.test_remote_terminal_tab import (
    _open_page,
    browser,  # noqa: F401  (module fixture used by param name)
)

pytestmark = [
    pytest.mark.live_api,
    requires_anthropic_api_key,
    pytest.mark.skipif(
        not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries"
    ),
    the_tile_opens_the_office,  # every test opens the office from the tile
]

PATIENCE = 180_000  # the milliseconds a model has for one request of the user
STORED_MODEL = "kiss-office-slides-ai-model"  # what the page keeps the model its user chose as
# The name under which the page keeps it: after `name`, the workspace and the user of the page.
OWN = (
    "(name) => `${name}/${encodeURIComponent(Office.me.workspace)}"
    "/${encodeURIComponent(Office.me.user)}`"
)
SECOND = "cy@example.com"  # whom the machine is signed in as once it has changed hands
TITLE = "Tea prices in spring"
# The presentation editor stands, with its assistant.
EDITOR = "Boolean(window.OfficeSlides && OfficeSlides.ed && OfficeSlides.ed.parts.ai)"
# The assistant asks a model now, and it asks nobody.
BUSY = "OfficeSlides.ed.parts.ai.busy()"
IDLE = f"!{BUSY}"
# What the first slide says, as a reader sees it.
SLIDE = "OfficeSlides.ed.deck.plain(OfficeSlides.ed.deck.slides()[0].id)"
QUESTION = "Which season does the title name? One word."
WHOSE = "the AI model of your KISS Sorcar"  # where the page says that the words of the slides go
# The Sorcar page has its daemon: it connects again by itself after it lost it.
CONNECTED = "document.getElementById('kiss-server-loading').style.display === 'none'"
# What stands before the caret where the next words are asked for.  What a model says cannot
# be foretold, and nothing is an answer too: the first place that gets words is enough.
PLACES = ["Why now\nOur revenue grew", "Next steps\nWe will hire", "Summary\nThe port handled"]
# Asks for the words that follow `before` in the title of the slide, as the text editor does
# when the writing pauses.
NEXT = """(before) => {
  const ed = OfficeSlides.ed;
  const at = { before, after: '', slide: ed.slideId, item: ed.deck.items(ed.slideId)[0].id };
  return ed.parts.compose.next(at);
}"""
# Where a control begins, down the frame: two that stand in one row begin within a pixel
# of each other (a row centres what is in it, and their heights differ by less than that).
TOP = "(one) => one.getBoundingClientRect().top"


@pytest.fixture(scope="module", autouse=True)
def spend(harness: ExplorerHarness) -> Iterator[None]:
    """What the requests of the module cost in all, on the two models that answer them: printed
    (``-s`` shows it) and bounded, so that a conversation that runs away fails the run instead
    of the budget."""
    before = sum(_spent(harness, model)["cost"] for model in (MODEL, OTHER))
    yield
    cost = sum(_spent(harness, model)["cost"] for model in (MODEL, OTHER)) - before
    print(f"\nthe assistant's requests cost ${cost:.4f} on {MODEL} and {OTHER}")
    assert cost < 0.25


def _made(page: Page, framed: Frame) -> None:
    """Make the presentation Tea in the office's Drive, as its user does: its editor stands,
    with the keyboard on its first slide."""
    framed.get_by_role("button", name="New", exact=True).click()
    framed.get_by_role("menuitem", name="New presentation").click()
    named = framed.get_by_role("dialog", name="New presentation")
    named.get_by_role("textbox", name="Name").fill("Tea")
    page.keyboard.press("Enter")
    _until(framed, EDITOR)
    # The marks of the stage lie over the slide and take the press, as they do for a person.
    framed.locator(".ks-slide").first.click(force=True)


def _presentation(page: Page, framed: Frame) -> Locator:
    """Make the presentation Tea, write the title of its first slide and open the assistant;
    its panel.  The office's frame in the Sorcar page is narrow (383 CSS pixels in a window
    of 1300), where the bar of the editor has no room for the button of the assistant: its
    keys open the prompt bar, which opens the panel."""
    _made(page, framed)
    page.keyboard.type(TITLE)
    page.keyboard.press("Escape")
    page.keyboard.press("Control+j")
    framed.locator(".sl-ai-bar").get_by_role("button", name="Open the conversation").click()
    panel = framed.locator(".sl-ai")
    expect(panel).to_be_visible()
    return panel


def _stored(framed: Frame) -> str | None:
    """The model that the page keeps as its user's choice; None for Sorcar's choice."""
    read = f"(name) => localStorage.getItem(({OWN})(name))"
    kept: str | None = framed.evaluate(read, STORED_MODEL)
    return kept


def _first(names: list[str], start: str) -> int:
    """Where the first of *names* that begins with *start* stands."""
    return next(at for at, name in enumerate(names) if name.startswith(start))


def _pick(framed: Frame, picker: Locator, name: str) -> None:
    """Choose *name* among the models of the assistant, as its user does in the panel: the
    panel names it from then on, and the browser keeps it."""
    picker.click()
    framed.get_by_role("menuitemradio", name=name, exact=True).click()
    expect(picker).to_have_text(name)
    assert _stored(framed) == name


def _asked(op: str, held: dict[str, Any]) -> bool:
    """Whether the daemon takes the request *op* of the AI bridge: a *matching* of ``Pause``
    at ``office_ai.handle``, bound to *op* with ``partial``.  The daemon is slow with that
    one request, as a busy one is, and with nothing else."""
    return bool(held["cmd"].get("op") == op)


def _slow(op: str) -> Pause:
    """The daemon held where it takes the first request *op* of the AI bridge, until it is
    released or the block is left."""
    return Pause(office_ai.handle.__code__, functools.partial(_asked, op))


# Counts in `pieces` the pieces of an answer that the office's frame has been sent.
PIECES_SEEN = """() => {
  window.pieces = 0;
  addEventListener('message', ({data}) => {
    pieces += Boolean(data && data.kissOfficeAi === 1 && data.type === 'text');
  });
}"""


def _piece_by_piece(
    sent: list[None], go: threading.Event, turn: threading.Semaphore, frame_locals: dict[str, Any]
) -> bool:
    """Let the daemon send a piece of a model's answer only on its *turn* (60 s at most), until
    *go* is set, and count in *sent* the pieces let go: a *matching* of ``Pause`` at
    ``office_ai._reply``, bound with ``partial``.  It never pauses: every piece waits."""
    if frame_locals["event"] == "text" and not go.is_set():
        turn.acquire(timeout=60)
        sent.append(None)
    return False


def _has(sent: list[None], count: int) -> bool:
    """Whether *sent* has *count* items: a predicate of ``wait_for``, bound with ``partial``."""
    return len(sent) >= count


# How many elements of the frame the CSS selector `css` names while the office still waits
# for the answer to its hello, counted in the task that saw it wait; null once it has its
# answer or gave up (after HELLO_MS of ai.js).
GREETING = """(css) => Promise.race([
  Office.ai.ready.then(() => null),
  new Promise((done) => setTimeout(() => done(document.querySelectorAll(css).length))),
])"""


def _send(page: Page, panel: Locator, text: str) -> None:
    """Type *text* into the field of the assistant and send it with Enter."""
    panel.locator(".sl-ai-entry textarea").click()
    page.keyboard.type(text)
    page.keyboard.press("Enter")


def _ask(page: Page, framed: Frame, panel: Locator, text: str) -> Locator:
    """Send *text* to the assistant and wait for the model; the conversation."""
    _send(page, panel, text)
    _until(framed, IDLE)
    return panel.locator(".sl-ai-thread")


def _next_user(
    context: BrowserContext,
    harness: ExplorerHarness,
    office: str,
    login: Path,
    user: str,
    tmp_path: Path,
) -> tuple[Page, Frame]:
    """Sign the machine in as *user*, who opens the Sorcar page and its Office tab in the
    browser *context* that the user before left: the page and the office's frame.  The
    office is at the address it had for the user before, so the browser keeps what its
    pages store in the place where it kept that user's.  The relay, whose state is under
    *tmp_path*, knows the machine as *user*'s from then on: the office opens on a machine's
    word for its owner alone."""
    hand_over(tmp_path, login, user)
    page = context.new_page()
    goto_retrying_network_change(page, harness.base_url + "/")
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    _dismiss_toasts(page)
    framed = _office_frame(page, office)
    assert framed.evaluate("Promise.all([Office.ai.ready, Office.me.user])") == [True, user]
    return page, framed


def test_a_question_about_a_slide_is_answered_by_the_model_that_sorcar_would_take(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The office has no model of its own, and KISS Sorcar stands around it: the assistant of a
    presentation is there, its panel names the model that Sorcar would take, in the row of
    what the question is about, and a question about the slide is answered by that model."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        assert framed.evaluate("Office.limits.ai") is False
        panel = _presentation(page, framed)
        picker = panel.get_by_role("button", name="Model of the assistant")
        expect(picker).to_have_text(f"Sorcar\u2019s choice ({MODEL})")
        # A row of its own would take room that the conversation has little of in this frame.
        about = panel.get_by_role("button", name="What the question is about")
        assert picker.evaluate(TOP) == pytest.approx(about.evaluate(TOP), abs=1)
        expect(panel.locator(".sl-ai-notice:visible")).to_have_count(0)
        # Until the first question the panel says where the words of the slides go.
        sent = panel.locator(".sl-ai-privacy")
        expect(sent).to_have_text(f"The text of your slides is sent to {WHOSE}.")
        thread = _ask(page, framed, panel, QUESTION)
        expect(thread).to_contain_text(re.compile("spring", re.I), timeout=PATIENCE)
        expect(sent).to_be_hidden()
        assert _stored(framed) is None
        assert _chats_settle_at(0, 10)
    finally:
        context.close()


def test_a_router_of_sorcars_picker_is_chosen_in_the_panel_and_its_model_answers(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The routers of the picker of KISS Sorcar head the models of the assistant, each with the
    model that its chats run on. One that is chosen is kept as the choice, and a question
    names it to the daemon and is answered by its model, which is another than the one that
    Sorcar would take."""
    monkeypatch.setenv("KISS_MODEL", OTHER)
    with routers_picked(tmp_path, ROUTERS):
        context, page, framed = _open_office(browser, harness, office)
        try:
            panel = _presentation(page, framed)
            picker = panel.get_by_role("button", name="Model of the assistant")
            expect(picker).to_have_text(f"Sorcar\u2019s choice ({OTHER})")
            picker.click()
            offered = framed.locator(".sl-menu-list .sl-item")
            router = offered.filter(has_text=ROUTER)
            expect(router).to_contain_text(f"runs on {MODEL}")
            # The routers stand before the models, as in the picker of KISS Sorcar.
            names = offered.evaluate_all("(all) => all.map((one) => one.textContent.trim())")
            assert _first(names, "Sorcar") < _first(names, ROUTER) < _first(names, MODEL), names
            router.click()
            expect(picker).to_have_text(ROUTER)
            assert _stored(framed) == ROUTER
            _listen(page, framed)
            thread = _ask(page, framed, panel, QUESTION)
            expect(thread).to_contain_text(re.compile("spring", re.I), timeout=PATIENCE)
            assert _carried(page, framed) == ([ROUTER], [MODEL])
            expect(picker).to_have_text(ROUTER)
            assert _stored(framed) == ROUTER
        finally:
            context.close()


def test_a_model_that_sorcar_offers_no_more_gives_way_to_sorcars_choice(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The model that the user chose on an earlier visit is gone from the settings of KISS
    Sorcar: the panel forgets it as soon as Sorcar has said what it offers. A router that the
    user chooses then leaves Sorcar's picker while the presentation is open: the daemon
    refuses the question that names it, the question is asked once more, of the model that
    Sorcar would take, which answers instead of an error, and the choice is forgotten. Sorcar
    is asked again what it offers: the router is gone from the models of the panel."""
    monkeypatch.setenv("KISS_MODEL", OTHER)
    usual = f"Sorcar\u2019s choice ({OTHER})"
    with contextlib.ExitStack() as stack:
        with routers_picked(tmp_path, ROUTERS):
            context, page, framed = _open_office(browser, harness, office)
            stack.callback(context.close)
            keep = f"(name) => localStorage.setItem(({OWN})(name), 'a-model-of-last-year')"
            framed.evaluate(keep, STORED_MODEL)
            panel = _presentation(page, framed)
            picker = panel.get_by_role("button", name="Model of the assistant")
            expect(picker).to_have_text(usual)
            assert _stored(framed) is None
            _pick(framed, picker, ROUTER)
        _listen(page, framed)
        thread = _ask(page, framed, panel, QUESTION)
        expect(thread).to_contain_text(re.compile("spring", re.I), timeout=PATIENCE)
        assert _carried(page, framed) == ([ROUTER, ""], ["model_not_allowed", OTHER])
        expect(picker).to_have_text(usual)
        assert _stored(framed) is None
        _until(framed, "window.listings === 1")
        picker.click()
        expect(framed.get_by_role("menuitemradio", name=OTHER, exact=True)).to_be_visible()
        expect(framed.get_by_role("menuitemradio", name=ROUTER, exact=True)).to_have_count(0)


def test_a_model_chosen_while_sorcar_refuses_the_one_before_is_kept_and_asked(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A router that the user chose leaves Sorcar's picker while the presentation is open, and
    the daemon is slow to refuse the question that names it. The user chooses another model
    meanwhile: the refusal of the old choice does not undo the new one. The question is asked
    once more, of the model that is chosen now, and that stays the choice."""
    monkeypatch.setenv("KISS_MODEL", OTHER)
    with contextlib.ExitStack() as stack:
        with routers_picked(tmp_path, ROUTERS):
            context, page, framed = _open_office(browser, harness, office)
            stack.callback(context.close)
            panel = _presentation(page, framed)
            picker = panel.get_by_role("button", name="Model of the assistant")
            expect(picker).to_have_text(f"Sorcar\u2019s choice ({OTHER})")
            _pick(framed, picker, ROUTER)
        _listen(page, framed)
        with _slow("chat") as refusal:
            _send(page, panel, QUESTION)
            assert refusal.paused.wait(10)
            _pick(framed, picker, MODEL)
        _until(framed, IDLE)
        thread = panel.locator(".sl-ai-thread")
        expect(thread).to_contain_text(re.compile("spring", re.I), timeout=PATIENCE)
        assert _carried(page, framed) == ([ROUTER, MODEL], ["model_not_allowed", MODEL])
        expect(picker).to_have_text(MODEL)
        assert _stored(framed) == MODEL


def test_a_model_that_one_user_chose_is_not_the_choice_of_the_next_user_of_the_browser(
    browser,
    harness: ExplorerHarness,
    office: str,
    login: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Two users of one browser reach the office at one address, where the browser keeps what
    the office's pages store in one place. The first chooses a model and leaves. The machine
    is signed in as the next, who opens the office in that browser: the panel names the model
    that Sorcar would take, and a question names none to the daemon, although the browser
    also held a choice under no user's name, as a page left it before a choice had an
    owner: nobody reads that one, and it is gone. A choice that the next user makes and takes
    back is that user's alone: the first, back in that browser, finds the model she chose."""
    monkeypatch.setenv("KISS_MODEL", OTHER)
    usual = f"Sorcar\u2019s choice ({OTHER})"
    context, page, framed = _open_office(browser, harness, office)
    try:
        picker = _presentation(page, framed).get_by_role("button", name="Model of the assistant")
        expect(picker).to_have_text(usual)
        _pick(framed, picker, MODEL)
        page.close()
        page, framed = _next_user(context, harness, office, login, SECOND, tmp_path)
        keep = "([key, model]) => localStorage.setItem(key, model)"
        framed.evaluate(keep, [STORED_MODEL, MODEL])  # nobody's: no user is named with it
        panel = _presentation(page, framed)
        picker = panel.get_by_role("button", name="Model of the assistant")
        expect(picker).to_have_text(usual)
        assert framed.evaluate("(key) => localStorage.getItem(key)", STORED_MODEL) is None
        _listen(page, framed)
        thread = _ask(page, framed, panel, QUESTION)
        expect(thread).to_contain_text(re.compile("spring", re.I), timeout=PATIENCE)
        assert _carried(page, framed) == ([""], [OTHER])
        expect(picker).to_have_text(usual)
        _pick(framed, picker, MODEL)
        picker.click()
        framed.get_by_role("menuitemradio", name=usual, exact=True).click()
        expect(picker).to_have_text(usual)
        assert _stored(framed) is None
        page.close()
        page, framed = _next_user(context, harness, office, login, USER, tmp_path)
        picker = _presentation(page, framed).get_by_role("button", name="Model of the assistant")
        expect(picker).to_have_text(MODEL)
        assert _stored(framed) == MODEL
    finally:
        context.close()


def test_what_is_asked_for_before_sorcar_has_answered_for_its_models_waits_for_the_answer(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KISS Sorcar's daemon is slow to answer the hello of the office, and its user is quick:
    the presentation is made and the assistant asked for before the Sorcar page has answered
    for its models (the office waits ten seconds for that). What is another thing with a
    model than without is not made meanwhile: neither the start strip nor the brief of a new
    presentation. Once the page has answered, the brief is the one that asks a model, and
    says which; and the start strip has the assistant's way to begin."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    # A setup slower than the office's wait (a busy machine) is tried again with a new page:
    # the office has given up on the hello then, and its answer would not change it.
    for _attempt in range(3):
        context, page = _open_page(browser, harness)
        try:
            framed = _made_before_hello(page, office)
        except BaseException:
            context.close()
            raise
        if framed is not None:
            break
        context.close()
    else:
        pytest.fail("three setups outlasted the ten seconds the office waits for its hello")
    try:
        assert framed is not None
        strip = framed.locator(".sl-tools-strip-row")
        panel = framed.locator(".sl-ai")
        form = panel.locator(".sl-ai-form")
        about = form.locator("textarea")
        expect(about).to_be_focused()
        expect(about).to_have_attribute("placeholder", "A topic, or your notes or an outline")
        expect(panel.get_by_role("button", name="Draft outline")).to_be_visible()
        expect(panel.locator(".sl-ai-privacy:visible")).to_have_text(
            f"Draft outline and Build now send your words and files to {WHOSE}. "
            "Smart build sends nothing."
        )
        picker = panel.get_by_role("button", name="Model of the assistant")
        expect(picker).to_have_text(f"Sorcar\u2019s choice ({MODEL})")
        # The start strip is back when the user leaves the assistant and has made nothing.
        framed.get_by_role("button", name="Close panel").click()
        expect(strip.locator(".sl-btn").filter(has_text="Build from notes")).to_have_count(1)
    finally:
        context.close()


def _made_before_hello(page: Page, office: str) -> Frame | None:
    """Open the office of *page* while the daemon holds its hello, make a presentation and
    open the assistant, and check that nothing of a model is offered meanwhile; the office's
    frame once the hello is answered, or None when the office gave up waiting for the answer
    first (the hello is let go then too): a setup slower than its ten seconds."""
    with _slow("hello") as hello:
        framed = _office_frame(page, office)
        assert hello.paused.wait(10)
        _made(page, framed)
        strips = framed.evaluate(GREETING, ".sl-tools-strip-row")
        if strips is None:
            return None
        assert strips == 0
        page.keyboard.press("Escape")
        page.keyboard.press("Control+j")
        expect(framed.locator(".sl-ai")).to_be_visible()
        forms = framed.evaluate(GREETING, ".sl-ai .sl-ai-form")
        if forms is None:
            return None
        assert forms == 0 and framed.evaluate("Office.ai.available") is False
    assert not hello.expired
    return framed if framed.evaluate(ANSWERED.format(promise="Office.ai.ready")) else None


def test_an_outline_shows_while_the_model_writes_it_and_stop_ends_the_chat_at_the_daemon(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Who asks for the assistant in a new presentation gets the brief of one, which says that
    its words go to a model of KISS Sorcar, and the bar under it which model that is. The
    slides of the outline show one after the other while the model still writes: its answer
    comes piece by piece over the bridge. Stop ends it at once, keeps the slides that were
    whole by then, and the daemon asks the model no longer."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _made(page, framed)
        page.keyboard.press("Escape")
        page.keyboard.press("Control+j")
        panel = framed.locator(".sl-ai")
        form = panel.locator(".sl-ai-form")
        expect(form.locator("textarea")).to_be_focused()
        expect(panel.locator(".sl-ai-privacy:visible")).to_have_text(
            f"Draft outline and Build now send your words and files to {WHOSE}. "
            "Smart build sends nothing."
        )
        picker = panel.get_by_role("button", name="Model of the assistant")
        expect(picker).to_have_text(f"Sorcar\u2019s choice ({MODEL})")
        ask = panel.get_by_role("button", name="Ask instead")  # the place to ask from is a bar
        assert picker.evaluate(TOP) == pytest.approx(ask.evaluate(TOP), abs=1)
        page.keyboard.type("The history of the bicycle, for students")
        # As many slides as the form offers: the model is still writing when the user stops it.
        form.get_by_role("button", name="Slides", exact=True).click()
        framed.get_by_role("menuitemradio", name="30", exact=True).click()
        # The pieces of the answer are let go one at a time until two slides show; the next
        # piece waits at the daemon while the user stops, however fast the model writes.
        rows = panel.locator(".sl-ai-row")
        sent: list[None] = []
        go, turn = threading.Event(), threading.Semaphore(0)
        framed.evaluate(PIECES_SEEN)
        pieces = functools.partial(_piece_by_piece, sent, go, turn)
        with Pause(office_ai._reply.__code__, pieces):
            try:
                panel.get_by_role("button", name="Draft outline").click()
                while rows.count() < 2:
                    let_go = len(sent) + 1
                    turn.release()
                    assert wait_for(functools.partial(_has, sent, let_go), PATIENCE / 1000)
                    _until(framed, f"pieces >= {let_go}")
                    _turn(framed)
                panel.locator(".sl-ai-entry .sl-ai-stop button").click()
                _until(framed, IDLE)
                said = panel.locator(".sl-ai-note .sl-ai-text").last
                expect(said).to_have_text("Stopped. Nothing was changed.")
                assert 2 <= rows.count() < 30
            finally:
                go.set()
                turn.release(1000)
        assert _chats_settle_at(0, 10)
    finally:
        context.close()


def test_a_change_that_the_model_proposes_is_made_once_the_user_takes_it(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a model of KISS Sorcar answers to a request for a change is read as the actions
    that it names: the conversation shows what they would change, the slide stays as it is,
    and Replace makes the change."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        panel = _presentation(page, framed)
        _ask(page, framed, panel, "Change the title of this slide to: Tea prices in summer")
        proposal = panel.locator(".sl-ai-proposal")
        expect(proposal).to_be_visible(timeout=PATIENCE)
        assert framed.evaluate(SLIDE).strip() == TITLE
        proposal.get_by_role("button", name="Replace", exact=True).click()
        _until(framed, f"{SLIDE}.trim() === 'Tea prices in summer'")
    finally:
        context.close()


def test_the_next_words_while_writing_come_from_a_model_of_sorcar(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The office has no model of its own, and still the user can have the next words
    suggested: a model of KISS Sorcar says them, in one piece."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _presentation(page, framed)
        suggest = "OfficeSlides.ed.enabled('compose.suggest')"
        assert framed.evaluate(suggest)
        framed.evaluate("OfficeSlides.ed.run('compose.suggest', true)")
        assert framed.evaluate("OfficeSlides.ed.parts.compose.on()")
        words = ""
        for before in PLACES:
            words = framed.evaluate(NEXT, before)
            if words:
                break
        assert re.search(r"\w", words) and len(words) <= 80, words
        assert _chats_settle_at(0, 10)
    finally:
        context.close()


def test_the_sliders_of_a_slide_are_named_by_a_model_of_sorcar(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tab Tweaks has a model of KISS Sorcar name sliders for what the slide holds: three
    to six show in the place of the standard ones. What a model says cannot be foretold: it
    is asked three times at most, and the first answer that fits is enough."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _presentation(page, framed)
        framed.evaluate("OfficeSlides.ed.run('tools.tweak')")
        tab = framed.locator(".sl-tweak")
        expect(tab).to_be_visible()
        alerts = tab.locator(".sl-tweak-note[role=alert]:visible")
        for _ in range(3):
            tab.get_by_role("button", name="Suggest sliders", exact=True).click()
            expect(tab.locator(".sl-spinner")).to_have_count(0, timeout=PATIENCE)
            if not alerts.count():
                break
        expect(alerts).to_have_count(0)
        expect(tab.get_by_role("button", name="Standard sliders", exact=True)).to_be_visible()
        assert 3 <= tab.locator(".sl-tweak-row").count() <= 6
    finally:
        context.close()


def test_a_daemon_that_goes_away_is_said_in_words_and_retry_asks_again(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KISS Sorcar's daemon drops its pages while the model answers (a restart): the question
    ends with a sentence and a way to ask again, and nothing of the daemon asks the model any
    more. The Sorcar page connects again by itself: Retry gets the answer, and the panel
    still names the model that Sorcar would take."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        panel = _presentation(page, framed)
        picker = panel.get_by_role("button", name="Model of the assistant")
        expect(picker).to_have_text(f"Sorcar\u2019s choice ({MODEL})")
        _send(page, panel, QUESTION)
        _until(framed, BUSY)
        harness.run(_drop_pages(harness))
        _until(framed, IDLE)
        failed = panel.locator(".sl-ai-error")
        expect(failed.locator(".sl-ai-text")).to_have_text("KISS Sorcar cannot be asked now.")
        assert _chats_settle_at(0, 10)
        page.wait_for_function(CONNECTED)
        failed.get_by_role("button", name="Retry").click()
        _until(framed, IDLE)
        thread = panel.locator(".sl-ai-thread")
        expect(thread).to_contain_text(re.compile("spring", re.I), timeout=PATIENCE)
        expect(picker).to_have_text(f"Sorcar\u2019s choice ({MODEL})")
    finally:
        context.close()

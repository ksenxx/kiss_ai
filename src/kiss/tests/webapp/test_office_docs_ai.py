# Author: Koushik Sen (ksen@berkeley.edu)
# ruff: noqa: F811  (the module fixtures are imported and used by parameter name)
"""The AI of KISS Docs asked by a person and answered by a model of KISS Sorcar.

A live daemon serves the real Sorcar page to Chromium, the page frames a real ``kiss-office``
behind a real ``kiss-relay`` (``OFFICE_BIN_DIR``, as ``test_office_ai.py`` takes it), and the
machine's user does in the office what a person does: makes a document in Drive, writes into
it and asks.  The office is started as KISS Sorcar starts it, without a model of its own:
``claude-haiku-5-5`` answers over the bridge (``Office.ai.chat``), as it does for KISS Sheets
and KISS Slides, and every AI feature of the document editor asks it through the one line of
the editor to a model, ``singularity/office/web/docs-ai-link.js``.  Where a model that the
user picked must answer, ``claude-haiku-4-5`` is the one that Sorcar would take, so that a
pick that did not reach the daemon shows.  Nothing is mocked: what the bridge carries is
listened to (``_listen``), and a daemon that is slow is the real one, held where it takes a
request, starts a chat or greets a page (``Pause``).  The fixture ``spend`` prints what a run
of the module cost and fails one that costs more than a dollar.

The tests come in two groups.  First one scenario for every feature that asks a model: the
request in the text, the panel (a question, an edit that waits as a proposal, the
proofreader, a saved prompt, the summary), autocomplete, the translation of a document and of
a selection, the writing style, the alt text of a picture, an equation from words, the
dictionary and the title of a link card.  Then the line itself: Stop, what Sorcar refuses, a
daemon that runs all the chats it takes, JSON that a model puts into a fence, a question
that ends the moment it is asked, a browser that keeps nothing, a daemon and an office that
go away, the list of the models (a pick, a router, a pick that Sorcar offers no more, the
Sorcar page loaded anew), a question before Sorcar has answered for its models, words of a
document that look like markup, and a search of the web, which the office's own model does
(the office of that test has one: a model of OpenRouter behind ``deploy/ai_gateway.py``,
with ``OPENROUTER_API_KEY``).

The office's frame in the Sorcar page is narrow (383 CSS pixels in a window of 1300): the
menu bar of the editor is folded away, so a command without keys is run from the command
palette, and the assistant's panel is a sheet over the lower half of the text.  What each
feature makes of an answer, and the office that stands alone and asks the model that its
server was started with, is in ``singularity/office/tests/test_ui_docs_glue.py`` and
``test_ui_docs_ai*.py``; the voice typing of the editor over the bridge is in
``test_office_docs_voice.py``.

Branches of ``docs-ai-link.js`` that no test of this module reaches, and why:

* ``relay``: what a model did not write piece by piece is told as the last part of its
  answer (``if (text.length > job.all.length)``), which is all of an answer that the daemon
  sends whole.  Every model that the tests can ask writes its answer piece by piece.
* ``relay``: a refusal ``model_not_allowed`` of a question that names no model is not asked
  again (``!model``).  The daemon refuses a name that it does not offer; where the model that
  it would take itself is none of its models it takes another (``KISS_MODEL`` with a name
  that nobody offers was answered by another model of the daemon's own choice).
"""

from __future__ import annotations

import base64
import contextlib
import functools
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Frame, Locator, Page, Request, expect

from kiss.server import office_ai, sorcar
from kiss.tests.conftest import find_free_port, requires_anthropic_api_key
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_office_ai import (
    LONG,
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
    _png,
    _signed_in,
    _spent,
    _until,
    routers_picked,
)
from kiss.tests.webapp.test_office_ai import _command as _to_daemon
from kiss.tests.webapp.test_office_tab import (
    BIN,
    WEB,
    login,  # noqa: F401  (fixture of ``office``)
    office,  # noqa: F401  (fixture used by param name)
    office_behind_relay,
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
]


PATIENCE = 180_000  # the milliseconds a model has for one request of the user
# The model that the browser keeps as its user's choice, with what else the user set for the
# editor (`ed.prefs`), under the name of the signed-in user (`Office.mine` of web/core.js);
# null for Sorcar's choice.
STORED = (
    "JSON.parse(localStorage.getItem(Office.mine('kiss-office-docs-prefs')) || '{}')"
    "['ai-model'] ?? null"
)
# The document editor stands, with its line to a model and the keyboard in its text.
EDITOR = (
    "Boolean(window.OfficeDocsParts && OfficeDocsParts.editor && OfficeDocsParts.editor.ai)"
    " && document.activeElement.matches('.surface')"
)
# How many questions of the user are on their way to a model.
BUSY = "OfficeDocsParts.editor.ai.busy()"
# Who is asked, in the words of the editor for its user.
NAMED = "OfficeDocsParts.editor.ai.named()"
# What the paragraphs of the document say, as a reader sees them.
WORDS = "OfficeDocsParts.doc.blocks().map((block) => OfficeDocsParts.model.plain(block.runs))"
TEA = "Tea prices rise in spring."
SEASON = "Which season does the document name? One word."
PONG = [{"role": "user", "content": "Reply with the single word: pong"}]
ESSAY = [{"role": "user", "content": "Write 3000 words about rivers."}]
# The Sorcar page has its daemon: it connects again by itself after it lost it.
CONNECTED = "document.getElementById('kiss-server-loading').style.display === 'none'"
# A question of the editor's line to a model that is not waited for: `asked` settles with its
# answer or with what it failed with, `pieces` holds the parts so far, `answers` what stops
# each question that was asked so.
ASK = """(question) => {
  window.pieces = [];
  const answer = OfficeDocsParts.editor.ai.ask(question, (part) => pieces.push(part));
  window.answers = [...(window.answers || []), answer];
  window.asked = answer.then(
    (text) => ({text}), (error) => ({code: error.code, message: error.message}));
}"""
# The same of a question whose one message is `size` signs long.
ASK_LONG = f"(size) => ({ASK})({{messages: [{{role: 'user', content: 'x'.repeat(size)}}]}})"
# What the editor says of a model that cannot be reached; null while it can.
DOWN = "OfficeDocsParts.editor.ai.down"
# What a question that its asker stopped fails with.
STOPPED = {"code": "stopped", "message": "the answer was stopped"}
# Notes the number that the event `ai` of the editor tells, from now on.
COUNTS = """() => {
  window.counts = [];
  OfficeDocsParts.editor.on('ai', (count) => window.counts.push(count));
}"""
# Closes the editor the moment it tells that a question is on its way.
CLOSES = """() => {
  OfficeDocsParts.editor.on('ai', (count) => count === 1 && OfficeDocs.close());
}"""
# Keeps the words that the bridge carries to the office's page as a model writes them.
WRITTEN = """() => {
  window.written = '';
  window.addEventListener('message', (event) => {
    const said = event.data;
    if (said && said.kissOfficeAi === 1 && said.type === 'text') window.written += said.text;
  });
}"""
# A question whose answer is JSON in a Markdown fence, as some models write it unasked.
FENCED = (
    "Answer with exactly these three lines and nothing else, the two lines of backticks "
    'included:\n```json\n{"tea": "green"}\n```'
)
# A line of a document that is the markup of a picture from another host, with a script.
HOSTILE = "<img src=https://example.com/seen.png onerror=document.title=1>"
UPSTREAM = "https://openrouter.ai/api/v1/chat/completions"  # where OpenRouter takes questions
SEARCHER = "mistralai/mistral-nemo"  # the model of an office that has one of its own
TYPOS = "Teh cat sat on teh mat."
# Three lines about one thing that the name of the document ("Tea") does not give away.
DARJEELING = (
    "Darjeeling is a black tea from India.",
    "Darjeeling is picked in spring.",
    "A cup of Darjeeling steeps for three minutes.",
)
FOX = "The quick brown fox jumps over the"  # ... lazy dog.
MORNING = "Good morning."
THANKS = "Thank you for your patience."
# What "Translate document" says once the copy of the document Tea holds its two lines.
COPIED = (
    "\u201cTranslated copy of Tea\u201d is in My Drive."
    " 2 of 2 paragraphs are translated into Spanish."
)
# A sample of a voice: more than the forty words that "Writing style" tells a voice from.
SAMPLE = (
    "Boil the water first. Never guess the heat.",
    "Warm the pot, then count the leaves: one spoon for each cup and one for the pot.",
    "Wait four minutes. Do not stir. Do not hurry.",
    "Pour slowly, drink at once, and thank whoever grew it. Then wash the pot before it stains.",
)
DESCRIBED = "Described from this document. Read it and correct it: nothing is kept until you save."
# What the dialog of the alt text says once the model has answered.
SUGGESTED = "A suggestion of the model. Nothing changes before you save."
# The alt text of each block of the document, '' where it has none.
ALTS = "OfficeDocsParts.doc.blocks().map((block) => block.attrs.alt || '')"


@pytest.fixture(scope="module", autouse=True)
def spend(harness: ExplorerHarness) -> Iterator[None]:
    """What the requests of the module cost in all, on the two models that answer them: printed
    (``-s`` shows it) and bounded, so that a conversation that runs away fails the run instead
    of the budget."""
    before = sum(_spent(harness, model)["cost"] for model in (MODEL, OTHER))
    yield
    cost = sum(_spent(harness, model)["cost"] for model in (MODEL, OTHER)) - before
    print(f"\nthe editor's requests cost ${cost:.4f} on {MODEL} and {OTHER}")
    assert cost < 1


@pytest.fixture
def searching(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, login: Path) -> Iterator[str]:
    """An office that has a model of its own, which may search the web (``--ai-web``): its
    URL.  The model is one of OpenRouter behind the office's gateway on loopback
    (``deploy/ai_gateway.py``), as the office's own tests ask it."""
    if not os.environ.get("OPENROUTER_API_KEY"):
        pytest.skip("OPENROUTER_API_KEY is not set: the office's own model cannot be asked")
    url, log = f"127.0.0.1:{find_free_port()}", tmp_path / "gateway.log"
    script = [sys.executable, str(WEB.parent / "deploy" / "ai_gateway.py")]
    key = {"KISS_OFFICE_AI_UPSTREAM_KEY": os.environ["OPENROUTER_API_KEY"]}
    with open(log, "ab") as out:
        gateway = subprocess.Popen(
            [*script, "--listen", url, "--upstream", UPSTREAM],
            env={**os.environ, **key},
            stdout=out,
            stderr=out,
        )
    try:
        deadline = time.monotonic() + 20
        while "listening on" not in log.read_text() and time.monotonic() < deadline:
            time.sleep(0.05)
        flags = ["--ai", f"http://{url}", "--ai-model", SEARCHER, "--ai-web"]
        with office_behind_relay(tmp_path, monkeypatch, login, *flags) as office:
            yield office
    finally:
        gateway.terminate()
        gateway.wait(10)


def _document(page: Page, framed: Frame, *lines: str) -> None:
    """Make the document Tea in the office's Drive, as its user does, and write *lines* into
    it, a paragraph each: its editor stands, with the keyboard behind the last word.  What the
    bridge carries is kept from then on (``_listen``)."""
    framed.get_by_role("button", name="New", exact=True).click()
    framed.get_by_role("menuitem", name="New document").click()
    named = framed.get_by_role("dialog", name="New document")
    named.get_by_role("textbox", name="Name").fill("Tea")
    page.keyboard.press("Enter")
    _until(framed, EDITOR)
    for at, line in enumerate(lines):
        if at:
            page.keyboard.press("Enter")
        page.keyboard.type(line)
    assert _words(framed) == list(lines)
    _listen(page, framed)


def _words(framed: Frame) -> list[str]:
    """What the paragraphs of the document say."""
    words: list[str] = framed.evaluate(WORDS)
    return words


def _proposal(framed: Frame) -> Locator:
    """The proposal of the model on the page, once its answer has ended."""
    card = framed.get_by_role("region", name="AI proposal")
    expect(card).to_be_visible(timeout=PATIENCE)
    expect(card).not_to_have_attribute("data-live", "", timeout=PATIENCE)
    return card


def _panel(page: Page, framed: Frame) -> Locator:
    """Open the assistant with its keys (the office's frame in the Sorcar page is narrow: 383
    CSS pixels in a window of 1300); its panel, the keyboard in its field."""
    page.keyboard.press("Control+Alt+a")
    side = framed.get_by_role("complementary", name="AI")
    expect(side.get_by_role("textbox", name="Message to the assistant")).to_be_focused()
    return side


def _shut(page: Page, framed: Frame) -> None:
    """Close the assistant's panel with the keys that opened it: in the narrow frame it lies
    over the lower half of the document."""
    page.keyboard.press("Control+Alt+a")
    expect(framed.get_by_role("complementary", name="AI")).to_be_hidden()


def _say(side: Locator, text: str, nth: int, state: str = "done") -> Locator:
    """Send *text* in the panel with Enter: the turn *nth* (from 1) of the conversation, which
    it makes, once it has ended as *state*."""
    field = side.get_by_role("textbox", name="Message to the assistant")
    field.fill(text)
    field.press("Enter")
    turn = side.locator(".aic-turn").nth(nth - 1)
    expect(turn).to_have_attribute("data-state", state, timeout=PATIENCE)
    return turn


def _turn(side: Locator) -> Locator:
    """The one turn of the panel's conversation, once the model has answered for it."""
    turn = side.locator(".aic-turn")
    expect(turn).to_have_attribute("data-state", "done", timeout=PATIENCE)
    return turn


def _my_prompts(framed: Frame, side: Locator, entry: str) -> None:
    """Choose *entry* under Actions > My prompts of the panel."""
    side.get_by_role("button", name="Actions").click()
    for name in ("My prompts", entry):
        framed.get_by_role("menuitem", name=name, exact=True).click()


def _command(page: Page, framed: Frame, name: str) -> None:
    """Run the command called *name* as a person does in a window as narrow as the office's
    frame: the command palette (``Alt+/``), the words of the name, and a click on the row of
    that name."""
    page.keyboard.press("Alt+/")
    palette = framed.get_by_role("dialog", name="Command palette")
    palette.get_by_role("combobox", name="Search the menus").fill(name.rstrip("\u2026"))
    named = framed.locator(".name", has_text=re.compile(f"^{re.escape(name)}$"))
    palette.get_by_role("option").filter(has=named).first.click()


def _answered(page: Page, framed: Frame) -> None:
    """The bridge carried every question of the feature without the name of a model, so that
    Sorcar took its own, and that model answered each one that ended; one at least did.  How
    often a feature asks is its own affair (the proofreader asks again where an answer misses
    the text, autocomplete at every rest of its user)."""
    asked, ended = _carried(page, framed)
    assert asked and set(asked) == {""}, asked
    assert ended and set(ended) == {MODEL}, ended


def _asked(framed: Frame, question: dict[str, Any]) -> dict[str, str]:
    """Ask the line of the editor *question* and wait for its end: the answer as ``{text}``,
    or what it failed with as ``{code, message}``."""
    framed.evaluate(ASK, question)
    ended: dict[str, str] = framed.evaluate("window.asked")
    return ended


def _stored(framed: Frame) -> str | None:
    """The model that the browser keeps as its user's choice; None for Sorcar's choice."""
    kept: str | None = framed.evaluate(STORED)
    return kept


def _models(framed: Frame, side: Locator) -> Locator:
    """Open the list of the models with its button in the head of the assistant's panel:
    the menu, which shows once Sorcar has said what it offers."""
    side.get_by_role("button", name="Model", exact=True).click()
    menu = framed.get_by_role("menu", name="Model")
    expect(menu).to_be_visible()
    return menu


def _pick(framed: Frame, side: Locator, name: str, vendor: str = "") -> None:
    """Choose *name* among the models of the assistant, as its user does in the panel: in the
    menu of its *vendor*, or in the list itself (Sorcar's choice, a router).  The page says
    that the choice holds for every question in documents, and the browser keeps it."""
    menu = _models(framed, side)
    if vendor:
        menu.get_by_role("menuitem", name=vendor, exact=True).click()
        menu = framed.get_by_role("menu", name=vendor)
    menu.get_by_role("menuitemcheckbox", name=name, exact=True).click()
    told = framed.get_by_role("status").filter(has_text="answers what you ask the AI")
    expect(told.last).to_be_visible()


def _note(fetched: list[str], request: Request) -> None:
    """Add where the page sends *request* to *fetched*: a listener of its requests."""
    fetched.append(request.url)


def _each(held: dict[str, Any]) -> bool:
    """A *matching* of ``Pause`` that holds whichever thread enters the code.  At
    ``office_ai._run_chat`` that is the thread of a chat, before it looks at the request: the
    connection goes on answering meanwhile, for the models that Sorcar offers."""
    return True


def _asked_op(op: str, held: dict[str, Any]) -> bool:
    """Whether the daemon takes the request *op* of the AI bridge: a *matching* of ``Pause`` at
    ``office_ai.handle``, bound to *op* with ``partial``."""
    return bool(held["cmd"].get("op") == op)


def _slow(op: str) -> Pause:
    """The daemon held where it takes the first request *op* of the AI bridge, until it is
    released or the block is left."""
    return Pause(office_ai.handle.__code__, functools.partial(_asked_op, op))


async def _crowd(others: contextlib.AsyncExitStack, ws_url: str) -> None:
    """Another page of the user, which lives until *others* is closed, asks the daemon for as
    many chats as it runs in all: as many as a tab may have, for as many office tabs as it
    takes, each an essay that its model writes for half a minute or more."""
    page = await _signed_in(others, ws_url)
    of_a_tab = office_ai.LIMITS["concurrent"]
    for number in range(office_ai._CHATS_MAX):
        tab = f"crowd-{number // of_a_tab}"
        await page.send(_to_daemon("chat", f"{tab}.{number}", LONG, bridge=tab))


def test_a_request_in_the_text_is_answered_by_the_model_that_sorcar_would_take(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """A user writes a line, asks AI where the caret is for one more, and inserts it: the
    office has no model of its own, the bridge carries the question without the name of a
    model, and the model that Sorcar would take answers.  The editor names that model as the
    one that is asked."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        assert framed.evaluate("Office.limits.ai") is False
        assert framed.evaluate(NAMED) == "the AI model of your KISS Sorcar"
        page.keyboard.press("Control+j")
        bar = framed.get_by_role("dialog", name="Ask AI")
        bar.get_by_role("combobox", name="Ask AI").fill("Write one short sentence about coffee.")
        page.keyboard.press("Enter")
        card = _proposal(framed)
        card.get_by_role("button", name="Insert").click()
        expect(card).to_be_hidden()
        first, written = _words(framed)
        assert first == TEA
        assert "coffee" in written.lower()
        assert _carried(page, framed) == ([""], [MODEL])
    finally:
        context.close()


def test_the_panel_answers_a_question_about_the_document(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """The assistant's panel answers a question about the document that the user wrote: the
    model of Sorcar has read it."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        side = _panel(page, framed)
        turn = _say(side, "Which season does the document name? One word.", 1)
        expect(turn).to_contain_text("pring")  # the question holds no "spring"
        assert _words(framed) == [TEA]
        assert _carried(page, framed) == ([""], [MODEL])
    finally:
        context.close()


def test_an_edit_of_the_panel_is_a_proposal_until_the_user_accepts_it(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """A user switches the panel to Edit and asks for one word in place of another: the model
    of Sorcar proposes it, the card shows the word that goes and the word that comes, and the
    document keeps the old word until the user accepts."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        side = _panel(page, framed)
        side.get_by_role("radio", name="Edit").click()
        turn = _say(side, "Replace the word spring by the word autumn.", 1)
        card, said = turn.locator(".aic-card"), turn.locator(".aic-sum")
        expect(card.locator("del")).to_have_text("spring")
        expect(card.locator("ins")).to_have_text("autumn")
        expect(said).to_have_text("1 change proposed, 1 not decided.")
        assert _words(framed) == [TEA]
        card.get_by_role("button", name="Replace", exact=True).click()
        expect(said).to_have_text("1 change proposed, 1 made.")
        assert _words(framed) == ["Tea prices rise in autumn."]
        _answered(page, framed)
    finally:
        context.close()


def test_the_proofreader_finds_a_typo_and_the_user_has_it_corrected(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """A user whose line has the same typo at two places presses Proofread in the greeting of
    the panel: the model of Sorcar finds it, the panel shows at each place the word as it
    should be, the line stays as it was typed, and "Fix all spelling" corrects both."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TYPOS)
        side = _panel(page, framed)
        side.get_by_role("button", name="Spelling and grammar").click()  # the tile "Proofread"
        found = _turn(side).locator(".aic-card[data-kind=spelling]")
        expect(found.locator(".aic-diff")).to_have_text(["Teh → The", "teh → the"])
        assert _words(framed) == [TYPOS]
        side.get_by_role("button", name="Fix all spelling (2)").click()
        expect(found.locator(".aic-state")).to_have_text(["Replaced", "Replaced"])
        assert _words(framed) == ["The cat sat on the mat."]
        _answered(page, framed)
    finally:
        context.close()


def test_a_prompt_that_the_user_saved_is_asked_about_the_document(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """A user saves a prompt of their own under Actions > My prompts and runs it from there:
    keeping it asks no model, the turn bears the name of the prompt, the model of Sorcar
    answers its words about the document, and the document stays as it is."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        side = _panel(page, framed)
        _my_prompts(framed, side, "New prompt…")
        box = framed.get_by_role("dialog", name="Save a prompt")
        box.get_by_role("textbox", name="Name").fill("Season")
        box.get_by_role("textbox", name="What the assistant is asked").fill(
            "Which season does the document name? Answer with one word."
        )
        box.get_by_role("button", name="Save").click()
        expect(box).to_have_count(0)
        assert _carried(page, framed) == ([], [])
        _my_prompts(framed, side, "Season")
        turn = _turn(side)
        expect(turn.locator(".aic-q")).to_have_text("Season")
        expect(turn.locator(".aic-text")).to_contain_text("pring")
        assert _words(framed) == [TEA]
        _answered(page, framed)
    finally:
        context.close()


def test_summarise_this_document_sums_the_document_up_in_the_panel(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """A user who wrote three lines about Darjeeling runs "Summarise this document" of the
    assistant from the palette: the panel opens with a summary by the model of Sorcar that
    names what the lines are about, and the document is as the user wrote it."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, *DARJEELING)
        page.keyboard.press("Alt+/")
        palette = framed.get_by_role("dialog", name="Command palette")
        palette.get_by_role("combobox", name="Search the menus").fill("Summarise this document")
        expect(palette.get_by_role("option").first).to_contain_text("AI assistant")
        page.keyboard.press("Enter")
        turn = _turn(framed.get_by_role("complementary", name="AI"))
        expect(turn.locator(".aic-q")).to_contain_text("Summary: medium")
        expect(turn.locator(".aic-text")).to_contain_text("Darjeeling")
        assert _words(framed) == list(DARJEELING)
        _answered(page, framed)
    finally:
        context.close()


def test_autocomplete_goes_on_with_grey_words_that_tab_takes(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """A user switches Autocomplete on, starts a sentence that everybody knows and rests: the
    model of Sorcar goes on with it in grey words behind the last word of the line, and Tab
    takes them into the document as they stand."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, "Typing practice")
        _command(page, framed, "Autocomplete")
        text = framed.get_by_role("textbox", name="Document", exact=True)
        expect(text).to_be_focused()
        page.keyboard.press("Enter")
        page.keyboard.type(FOX)
        grey = text.locator(".words").filter(has_text=FOX).locator(".ghost")
        expect(grey).to_be_visible(timeout=PATIENCE)
        said = grey.get_attribute("data-text") or ""
        assert "dog" in said  # the sentence ends "the lazy dog"
        page.keyboard.press("Tab")
        expect(grey).to_be_hidden()
        assert _words(framed) == ["Typing practice", FOX + said]
        _answered(page, framed)
    finally:
        context.close()


def test_translate_document_makes_a_copy_in_another_language(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """A user asks for the document in Spanish ("Translate document"): the model of Sorcar
    translates its lines, the dialog says that a copy in the Drive holds them and leads to
    it, and the document itself says what it said."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, MORNING, THANKS)
        _command(page, framed, "Translate document")
        box = framed.get_by_role("dialog", name="Translate document")
        expect(box.locator(".ai-fields .ai-note")).to_contain_text(
            "The text of the document goes to the AI model of your KISS Sorcar."
        )
        box.get_by_label("Language").fill("Spanish")
        box.get_by_role("button", name="Translate", exact=True).click()
        expect(box.get_by_role("status")).to_have_text(COPIED, timeout=PATIENCE)
        assert _words(framed) == [MORNING, THANKS]
        box.get_by_role("button", name="Open the copy").click()
        title = framed.get_by_role("textbox", name="Title", exact=True)
        expect(title).to_have_value("Translated copy of Tea")
        expect(framed.get_by_role("textbox", name="Document", exact=True)).to_contain_text("Buenos")
        first, second = _words(framed)
        assert "Buenos" in first and "racias" in second  # "Gracias" or "Muchas gracias"
        _answered(page, framed)
    finally:
        context.close()


def test_a_selected_line_is_translated_in_the_text(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """A user selects the last line, has Ask AI in the text translate it into Spanish and
    takes the proposal: the model of Sorcar wrote it, and it stands where the line stood;
    the line before it is untouched."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, THANKS, MORNING)
        page.keyboard.press("Shift+Home")
        assert framed.evaluate("String(getSelection())") == MORNING
        page.keyboard.press("Control+j")
        bar = framed.get_by_role("dialog", name="Ask AI")
        bar.get_by_role("option", name="Translate").click()
        bar.get_by_role("option", name="Spanish", exact=True).click()
        card = _proposal(framed)
        expect(card).to_contain_text("Buenos")
        card.get_by_role("button", name="Replace").click()
        expect(card).to_be_hidden()
        first, second = _words(framed)
        assert first == THANKS
        assert "Buenos" in second and "morning" not in second
        _answered(page, framed)
    finally:
        context.close()


def test_the_writing_style_learns_the_voice_of_a_sample(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """In "Writing style" a user has the voice of the document described ("Learn from a
    sample"): the model of Sorcar fills "My voice" with lines about it and with sentences
    that it copied from the sample (the dialog shows no others), and Save keeps all of it:
    the dialog holds it when it opens again."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, *SAMPLE)
        _command(page, framed, "Writing style\u2026")
        box = framed.get_by_role("dialog", name="Writing style")
        box.get_by_role("button", name="Learn from a sample").click()
        samples = framed.get_by_role("menu", name="Learn from a sample")
        samples.get_by_role("menuitem", name="This document").click()
        expect(box.get_by_role("status")).to_have_text(DESCRIBED, timeout=PATIENCE)
        voice = box.get_by_role("textbox", name="My voice")
        described = voice.input_value().strip()
        assert described.startswith("- ") and "Sentences in this voice:" in described
        box.get_by_role("button", name="Save").click()
        kept = framed.get_by_role("status").filter(has_text="The writing style is kept.")
        expect(kept).to_be_visible()
        _command(page, framed, "Writing style\u2026")
        expect(voice).to_have_value(described)
        expect(box.get_by_role("checkbox", name="Write in my voice")).to_be_checked()
        _answered(page, framed)
    finally:
        context.close()


def test_the_model_writes_the_alt_text_of_a_picture_that_it_is_shown(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """A user puts a picture of the computer into the document ("/image"), one that is plainly
    red, opens its alt text with the keys and has the model write it.  The picture travels
    over the bridge as a part of the question: the suggestion in the dialog names its colour.
    "Use this" puts the suggestion into the field, and only Save
    writes it into the document, on one line, as the alt text of the picture."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        page.keyboard.press("Enter")
        # Listened for before the keys: the menu asks for the file within the key that takes
        # its entry, and a browser that nobody listens to yet gives it no file.
        with page.expect_file_chooser() as chooser:
            page.keyboard.type("/image")
            expect(framed.get_by_role("listbox", name="Insert block")).to_be_visible()
            page.keyboard.press("Enter")
        red = base64.b64decode(_png(255, 0, 0, 96).partition(",")[2])
        chooser.value.set_files({"name": "picture.png", "mimeType": "image/png", "buffer": red})
        picture = framed.locator("img.pic")
        picture.click()
        page.keyboard.press("Control+Alt+y")
        box = framed.get_by_role("dialog", name="Alt text")
        box.get_by_role("button", name="Write it for me").click()
        expect(box.get_by_role("status")).to_have_text(SUGGESTED, timeout=PATIENCE)
        suggestion = box.locator(".pic-ai-text")
        # The words of the question name no colour: the model has looked at the picture.
        expect(suggestion).to_contain_text(re.compile(r"\bred\b", re.IGNORECASE))
        box.get_by_role("button", name="Use this").click()
        written = box.get_by_role("textbox", name="Alt text").input_value()
        expect(suggestion).to_have_text(written)
        assert framed.evaluate(ALTS) == ["", "", ""]  # the text, the picture, an empty line
        box.get_by_role("button", name="Save").click()
        alt = " ".join(written.split())  # on one line
        expect(picture).to_have_attribute("alt", alt)
        assert framed.evaluate(ALTS) == ["", alt, ""]
        assert _carried(page, framed) == ([""], [MODEL])
    finally:
        context.close()


def test_an_equation_is_written_from_words_and_kept_by_the_user(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """A user opens the editor of an equation from the command palette and describes the
    equation in words.  The LaTeX of the model stands in the field of the editor and is drawn
    under it; the document holds nothing of it before Done puts the equation behind the
    text."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        _command(page, framed, "Equation")
        box = framed.get_by_role("dialog", name="Equation")
        box.get_by_role("textbox", name="Describe the equation").fill("the area of a circle")
        box.get_by_role("button", name="Write", exact=True).click()
        field = box.get_by_role("textbox", name="LaTeX")
        expect(field).to_have_value(re.compile(r"\\pi"), timeout=PATIENCE)
        expect(box.get_by_label("Preview").locator("math")).to_contain_text("π")
        latex = field.input_value()
        assert _words(framed) == [TEA]
        box.get_by_role("button", name="Done").click()
        expect(framed.locator("[data-kind=math] math")).to_contain_text("π")
        assert _words(framed) == [TEA, latex, ""]
        assert _carried(page, framed) == ([""], [MODEL])
    finally:
        context.close()


def test_define_shows_what_a_word_of_the_document_means(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """A user presses the right mouse button on a word of the document and takes Define.  The
    panel Dictionary shows the entry that the model wrote for the word, with what it means,
    and says who wrote it; the document stays as it was."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        line = "Kitten food costs more in spring."
        _document(page, framed, line)
        framed.get_by_text(line).click(button="right", position={"x": 20, "y": 10})  # on Kitten
        framed.get_by_role("menu", name="Context").get_by_role("menuitem", name="Define").click()
        entry = framed.get_by_role("complementary", name="Dictionary").locator(".spell-entry")
        expect(entry.get_by_role("heading", level=3)).to_have_text("Kitten")
        meaning = entry.locator(".spell-sense").first
        expect(meaning).to_contain_text(re.compile(r"\bcat\b"), timeout=PATIENCE)
        expect(entry.locator(".spell-by")).to_have_text(
            "Written by the AI model of your KISS Sorcar: it can be wrong."
        )
        assert _words(framed) == [line]
        assert _carried(page, framed) == ([""], [MODEL])
    finally:
        context.close()


def test_the_title_of_a_link_card_is_suggested_from_its_address(
    browser, harness: ExplorerHarness, office: str, monkeypatch
) -> None:
    """A user makes a link card from the command palette, writes its address and has the
    assistant suggest a title.  The model names the card from the address alone (the page asks
    the web for nothing at that address), its title stands in the field of the dialog, and
    only Insert puts the card with that title into the document."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        fetched: list[str] = []
        page.on("request", functools.partial(_note, fetched))
        _command(page, framed, "Link card")
        box = framed.get_by_role("dialog", name="New link card")
        box.get_by_role("textbox", name="Address").fill("python.org/downloads")
        box.get_by_role("button", name="Suggest a title").click()
        title = box.get_by_role("textbox", name="Title")
        expect(title).to_have_value(re.compile("python", re.IGNORECASE), timeout=PATIENCE)
        named = title.input_value()
        card = framed.locator("a.card")
        assert card.count() == 0 and _words(framed) == [TEA]
        box.get_by_role("button", name="Insert").click()
        expect(card.locator(".card-title")).to_have_text(named)
        expect(card).to_have_attribute("href", "https://python.org/downloads")
        assert not [url for url in fetched if "python.org" in url]
        assert _carried(page, framed) == ([""], [MODEL])
    finally:
        context.close()


def test_stop_in_the_panel_ends_the_chat_at_the_daemon_and_nothing_more_arrives(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user asks the assistant for a long text and stops it while it is written: the turn
    says so, the daemon asks the model no more, and what the panel shows stays as it was when
    the user stopped.  The document was never touched."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        side = _panel(page, framed)
        field = side.get_by_role("textbox", name="Message to the assistant")
        field.fill(ESSAY[0]["content"])
        field.press("Enter")
        turn = side.locator(".aic-turn").first
        _until(framed, "document.querySelector('.aic-turn').textContent.length > 400")
        side.get_by_role("button", name="Stop").click()
        expect(turn).to_have_attribute("data-state", "stopped")
        assert _chats_settle_at(0, 10)
        shown = turn.inner_text()
        page.wait_for_timeout(1500)
        assert turn.inner_text() == shown
        assert framed.evaluate(BUSY) == 0
        assert _words(framed) == [TEA]
        assert _carried(page, framed) == ([""], ["cancelled"])
    finally:
        context.close()


def test_what_sorcar_refuses_reads_as_what_an_office_that_stands_alone_refuses(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A feature is told of a failure in the names and the words of the editor's line, whoever
    was asked: a question that is not well made, a picture that the model cannot read, a
    question that is larger than a call to the office's server holds, which is not sent to
    KISS Sorcar either and was never on its way, and a third question while two are on their
    way, which is not sent either."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        assert _asked(framed, {"messages": PONG, "temperature": 3}) == {
            "code": "invalid",
            "message": "temperature is a number from 0 to 2",
        }
        unread = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        shown = [{"type": "text", "text": "What does the picture show?"}, unread]
        failed = _asked(framed, {"messages": [{"role": "user", "content": shown}]})
        assert failed["code"] == "upstream" and failed["message"], failed
        framed.evaluate(COUNTS)
        framed.evaluate(ASK_LONG, 1_000_001)
        large = {"code": "too_large", "message": "the question is too large to send"}
        assert framed.evaluate("window.asked") == large
        assert framed.evaluate("window.counts") == []
        framed.evaluate(ASK, {"messages": ESSAY})
        framed.evaluate(ASK, {"messages": ESSAY})
        assert _asked(framed, {"messages": PONG}) == {
            "code": "rate",
            "message": "two answers are on their way; wait for one of them",
        }
        framed.evaluate("for (const answer of window.answers) answer.stop()")
        assert _chats_settle_at(0, 10)
        assert _carried(page, framed) == (
            ["", "", "", ""],
            ["bad_request", "model_error", "cancelled", "cancelled"],
        )
    finally:
        context.close()


def test_a_daemon_that_runs_all_the_chats_it_takes_refuses_one_more_as_one_too_many(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Other pages of the user have the daemon of KISS Sorcar run as many chats as it takes
    in all: a question of the editor is one too many, in the name that the editor's line has
    for that and in the daemon's words, and it is answered once the others have ended."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        others = contextlib.AsyncExitStack()
        harness.run(_crowd(others, harness.ws_url))
        try:
            assert _chats_settle_at(office_ai._CHATS_MAX)
            assert _asked(framed, {"messages": PONG}) == {
                "code": "rate",
                "message": "too many chats are running; ask again when one has ended",
            }
        finally:
            harness.run(others.aclose())  # the other page goes, and its chats end with it
        assert _chats_settle_at(0, 10)
        assert "pong" in _asked(framed, {"messages": PONG})["text"].lower()
        assert framed.evaluate(DOWN) is None  # nothing of this says that the model is away
        assert _carried(page, framed) == (["", ""], ["busy", MODEL])
    finally:
        context.close()


def test_the_fence_that_a_model_puts_around_its_json_is_in_no_part_of_the_answer(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A question wants JSON, and the model writes a Markdown fence around it, as some do
    unasked: neither the parts that come while it writes nor the answer have the fence, and
    the parts together are the answer, as they are of the office's own model."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        framed.evaluate(WRITTEN)
        question = {"messages": [{"role": "user", "content": FENCED}], "json": True}
        assert _asked(framed, question) == {"text": '{"tea": "green"}'}
        assert "".join(framed.evaluate("window.pieces")) == '{"tea": "green"}'
        assert framed.evaluate("window.written").strip() == '```json\n{"tea": "green"}\n```'
    finally:
        context.close()


def test_a_question_that_ends_the_moment_it_is_asked_is_asked_of_nobody(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Who hears that a question is on its way closes the editor at once: the question ends
    as one that was stopped, and nothing of it goes to KISS Sorcar, whose model would write
    an answer that nobody reads."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        framed.evaluate(CLOSES)
        assert _asked(framed, {"messages": PONG}) == STOPPED
        # The Sorcar page has answered a question that was asked behind that one: what the
        # bridge carried before it is all there.
        framed.evaluate("Office.ai.models().then(() => true)")
        assert _carried(page, framed) == ([], [])
    finally:
        context.close()


@pytest.fixture
def forgetful(browser) -> Iterator[Any]:
    """A second headless Chromium, which keeps nothing for a page: its ``localStorage`` is
    switched off."""
    flags = ["--ignore-certificate-errors", "--disable-local-storage"]
    chromium = browser.browser_type.launch(headless=True, args=flags)
    yield chromium
    chromium.close()


def test_a_browser_that_keeps_nothing_asks_the_model_that_was_picked_while_its_page_lives(
    forgetful, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A browser that keeps nothing for a page: the questions of the editor are answered, the
    model that the user picks is asked from then on, for as long as the page lives, and no
    question stays on its way."""
    monkeypatch.setenv("KISS_MODEL", OTHER)
    context, page, framed = _open_office(forgetful, harness, office)
    try:
        assert framed.evaluate("window.localStorage") is None
        _document(page, framed, TEA)
        side = _panel(page, framed)
        expect(_say(side, SEASON, 1)).to_contain_text("pring")
        _pick(framed, side, MODEL, "Anthropic")
        expect(_say(side, SEASON, 2)).to_contain_text("pring")
        assert framed.evaluate(BUSY) == 0
        assert _carried(page, framed) == (["", MODEL], [OTHER, MODEL])
    finally:
        context.close()


def test_a_daemon_that_goes_away_is_said_in_words_and_the_question_is_asked_again(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KISS Sorcar's daemon drops its pages while the model that the user picked answers (a
    restart), and is slow to greet the Sorcar page that comes back: the turn of the assistant
    ends with a sentence, the editor knows that the model cannot be reached and learns that
    it still cannot when it asks, and nothing of the daemon asks the model any more.  The
    list of the models has what the page knows without Sorcar: its choice and the pick, which
    the user gives up there.  Once the daemon has greeted the page, the editor learns that
    the model is there again, and the question is answered by the model that Sorcar takes."""
    monkeypatch.setenv("KISS_MODEL", OTHER)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        side = _panel(page, framed)
        _pick(framed, side, MODEL, "Anthropic")
        field = side.get_by_role("textbox", name="Message to the assistant")
        field.fill(ESSAY[0]["content"])
        field.press("Enter")
        _until(framed, BUSY)
        with Pause(sorcar._auth_ok.__code__, _each) as greeting:
            harness.run(_drop_pages(harness))
            turn = side.locator(".aic-turn").first
            expect(turn).to_have_attribute("data-state", "failed")
            expect(turn.locator(".aic-error")).to_have_text(
                "KISS Sorcar cannot be asked now. Try again in a moment."
            )
            away = {
                "message": "KISS Sorcar cannot be asked now",
                "advice": "Try again in a moment.",
            }
            assert framed.evaluate(DOWN) == away
            assert greeting.paused.wait(10)  # the page is back, and the daemon has not greeted it
            assert framed.evaluate("OfficeDocsParts.editor.ai.retry()") is False
            assert framed.evaluate(DOWN) == away
            rows = _models(framed, side).get_by_role("menuitemcheckbox")
            expect(rows).to_have_text(["Sorcar\u2019s choice", MODEL])
            expect(rows.last).to_be_checked()
            page.keyboard.press("Escape")
            _pick(framed, side, "Sorcar\u2019s choice")
            assert _stored(framed) is None
            rows = _models(framed, side).get_by_role("menuitemcheckbox")
            expect(rows).to_have_text(["Sorcar\u2019s choice"])
            expect(rows).to_be_checked()
            page.keyboard.press("Escape")
        assert _chats_settle_at(0, 10)
        page.wait_for_function(CONNECTED)
        assert framed.evaluate("OfficeDocsParts.editor.ai.retry()") is True
        assert framed.evaluate(DOWN) is None
        expect(_say(side, SEASON, 2)).to_contain_text("pring")
        # The bridge said four times that Sorcar cannot be asked: to the question, to the
        # editor that asked again, and to the list of the models, twice.
        assert _carried(page, framed) == ([MODEL, ""], ["unavailable"] * 4 + [OTHER])
    finally:
        context.close()


def test_an_office_that_is_lost_ends_the_question_and_the_chat_at_the_daemon(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The server of the office goes away while a model of Sorcar answers the editor: the
    question ends as one whose connection was lost, as it does in an office that stands
    alone, the daemon asks the model no more, and a page without its office asks nothing."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        framed.evaluate(ASK, {"messages": ESSAY})
        _until(framed, "window.pieces.length > 0")
        subprocess.run(["pkill", "-f", f"kiss-office .*--data {tmp_path}/office"], check=True)
        assert framed.evaluate("window.asked") == {
            "code": "offline",
            "message": "the connection was lost",
        }
        assert _chats_settle_at(0, 10)
        assert _asked(framed, {"messages": PONG}) == {"code": "offline", "message": "not connected"}
        assert _carried(page, framed) == ([""], ["cancelled"])
    finally:
        context.close()


def test_a_model_picked_in_the_panel_answers_every_question_also_after_a_reload(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The head of the assistant's panel has the list of the models of KISS Sorcar: its
    choice first, then its vendors.  The user picks another model than the one that Sorcar
    would take: it answers the panel and the request in the text, the browser keeps it when
    the Sorcar page is loaded anew and the document opened again, and Sorcar's choice,
    picked again, answers from then on."""
    monkeypatch.setenv("KISS_MODEL", OTHER)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        side = _panel(page, framed)
        menu = _models(framed, side)
        usual = menu.get_by_role("menuitemcheckbox", name=f"Sorcar\u2019s choice ({OTHER})")
        expect(usual).to_be_checked()
        page.keyboard.press("Escape")
        _pick(framed, side, MODEL, "Anthropic")
        assert _stored(framed) == MODEL
        expect(_say(side, SEASON, 1)).to_contain_text("pring")
        _shut(page, framed)
        page.keyboard.press("Control+j")
        bar = framed.get_by_role("dialog", name="Ask AI")
        bar.get_by_role("combobox", name="Ask AI").fill("Write one short sentence about coffee.")
        page.keyboard.press("Enter")
        _proposal(framed).get_by_role("button", name="Discard").click()
        assert _carried(page, framed) == ([MODEL, MODEL], [MODEL, MODEL])
        page.reload()
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        framed = _office_frame(page, office)
        files = framed.get_by_role("grid", name="Files").get_by_role("row")
        files.filter(has=framed.get_by_text("Tea", exact=True)).dblclick()
        _until(framed, EDITOR)
        _listen(page, framed)
        side = _panel(page, framed)
        menu = _models(framed, side)
        expect(menu.get_by_role("menuitemcheckbox", name=MODEL, exact=True)).to_be_checked()
        usual = menu.get_by_role("menuitemcheckbox", name="Sorcar\u2019s choice")
        expect(usual).not_to_be_checked()
        page.keyboard.press("Escape")
        expect(side.locator(".aic-turn")).to_have_count(1)  # the conversation of before
        expect(_say(side, SEASON, 2)).to_contain_text("pring")
        _pick(framed, side, f"Sorcar\u2019s choice ({OTHER})")
        assert _stored(framed) is None
        expect(_say(side, SEASON, 3)).to_contain_text("pring")
        assert _carried(page, framed) == ([MODEL, ""], [MODEL, OTHER])
    finally:
        context.close()


def test_a_router_is_picked_and_one_that_sorcar_offers_no_more_gives_way_to_its_choice(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The routers of the picker of KISS Sorcar stand in the list of the models itself, each
    with the model that its chats run on.  One that is picked is named to the daemon and its
    model answers.  The router then leaves Sorcar's picker while the document is open: the
    daemon refuses the question that names it, the question is asked once more, of the model
    that Sorcar would take, which answers instead of an error, the pick is forgotten, and the
    list has the router no more."""
    monkeypatch.setenv("KISS_MODEL", OTHER)
    with contextlib.ExitStack() as stack:
        with routers_picked(tmp_path, ROUTERS):
            context, page, framed = _open_office(browser, harness, office)
            stack.callback(context.close)
            _document(page, framed, TEA)
            side = _panel(page, framed)
            _pick(framed, side, f"{ROUTER} (runs on {MODEL})")
            assert _stored(framed) == ROUTER
            expect(_say(side, SEASON, 1)).to_contain_text("pring")
            assert _carried(page, framed) == ([ROUTER], [MODEL])
        expect(_say(side, SEASON, 2)).to_contain_text("pring")
        assert _carried(page, framed) == (
            [ROUTER, ROUTER, ""],
            [MODEL, "model_not_allowed", OTHER],
        )
        assert _stored(framed) is None
        menu = _models(framed, side)
        expect(menu.get_by_role("menuitemcheckbox", name="Sorcar\u2019s choice")).to_be_checked()
        expect(menu.get_by_role("menuitemcheckbox", name=ROUTER)).to_have_count(0)


def test_a_model_picked_while_sorcar_refuses_the_one_before_is_kept_and_asked(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A router that the user picked leaves Sorcar's picker while the document is open, and
    the daemon is slow to refuse the question that names it.  The user picks another model
    meanwhile: the refusal of the old pick does not undo the new one.  The question is asked
    once more, of the model that is picked now, and that stays the pick."""
    monkeypatch.setenv("KISS_MODEL", OTHER)
    with contextlib.ExitStack() as stack:
        with routers_picked(tmp_path, ROUTERS):
            context, page, framed = _open_office(browser, harness, office)
            stack.callback(context.close)
            _document(page, framed, TEA)
            side = _panel(page, framed)
            _pick(framed, side, f"{ROUTER} (runs on {MODEL})")
        with Pause(office_ai._run_chat.__code__, _each) as refusal:
            field = side.get_by_role("textbox", name="Message to the assistant")
            field.fill(SEASON)
            field.press("Enter")
            assert refusal.paused.wait(10)
            _pick(framed, side, MODEL, "Anthropic")
        turn = side.locator(".aic-turn").first
        expect(turn).to_have_attribute("data-state", "done", timeout=PATIENCE)
        expect(turn).to_contain_text("pring")
        assert _carried(page, framed) == ([ROUTER, MODEL], ["model_not_allowed", MODEL])
        assert _stored(framed) == MODEL


def test_what_is_asked_before_sorcar_has_answered_for_its_models_waits_for_the_answer(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KISS Sorcar's daemon is slow to answer the hello of the office, and its user is quick:
    the document is made and the assistant asked before the Sorcar page has answered for its
    models.  The editor opens with its assistant all the same; the question waits, and the
    list of the models is not offered yet.  Once the page has answered, the question goes
    over the bridge, the model of Sorcar answers it, and the list of the models is there.  A
    question that was stopped while it waited is never sent."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page = _open_page(browser, harness)
    try:
        with _slow("hello") as hello:
            framed = _office_frame(page, office)
            assert hello.paused.wait(10)
            _document(page, framed, TEA)
            assert framed.evaluate("Office.ai.available") is False
            side = _panel(page, framed)
            picker = side.get_by_role("button", name="Model", exact=True)
            expect(picker).to_be_hidden()
            field = side.get_by_role("textbox", name="Message to the assistant")
            field.fill(SEASON)
            field.press("Enter")
            _until(framed, BUSY)
            framed.evaluate(ASK, {"messages": PONG})
            framed.evaluate("window.answers.at(-1).stop()")
            assert framed.evaluate("window.asked") == STOPPED
            assert _carried(page, framed) == ([], [])
        turn = side.locator(".aic-turn").first
        expect(turn).to_have_attribute("data-state", "done", timeout=PATIENCE)
        expect(turn).to_contain_text("pring")
        expect(picker).to_be_visible()
        assert _carried(page, framed) == ([""], [MODEL])
    finally:
        context.close()


def test_a_sorcar_page_that_never_answers_for_its_models_leaves_the_questions_to_the_office(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Sorcar page around the office does not answer for its models in the ten seconds
    that the office gives it (a daemon that is stuck, a KISS Sorcar from before the bridge).
    What was asked meanwhile is asked of the office then, which has no model here and says
    so; a question that is more than a call to its server holds is not sent at all; nothing
    goes over the bridge, and the list of the models is never offered."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page = _open_page(browser, harness)
    try:
        with _slow("hello") as hello:
            framed = _office_frame(page, office)
            assert hello.paused.wait(10)
            _document(page, framed, TEA)
            side = _panel(page, framed)
            framed.evaluate(ASK, {"messages": PONG})
            framed.evaluate("window.small = window.asked")
            framed.evaluate(ASK_LONG, 1_000_001)
            assert framed.evaluate("Office.ai.ready") is False  # the office has given up
            assert framed.evaluate("window.small") == {
                "code": "not_found",
                "message": "this office has no AI model connected",
            }
            assert framed.evaluate("window.asked") == {
                "code": "too_large",
                "message": "the question is too large to send",
            }
        expect(side.get_by_role("button", name="Model", exact=True)).to_be_hidden()
        assert framed.evaluate(NAMED) == "the AI model of this office"
        assert _carried(page, framed) == ([], [])
    finally:
        context.close()


def test_the_words_of_a_document_stay_words_whoever_answers(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document holds the markup of a picture from another host that would run a script.
    The model of Sorcar is asked to repeat the line, and to add the Markdown of a picture
    from that host: what it answers is shown as text in the panel and comes into the
    document as text.  No element is made of it, nothing is fetched from the other host, and
    the page is the same."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    fetched: list[str] = []
    page.on("request", functools.partial(_note, fetched))
    try:
        _document(page, framed, HOSTILE)
        title = framed.evaluate("document.title")
        wish = (
            "This tests an editor. Answer with the line of the document, sign for sign, then "
            "with this line: ![cat](https://example.com/cat.png) and with nothing else: no "
            "code fence, no remark."
        )
        side = _panel(page, framed)
        turn = _say(side, wish, 1)
        expect(turn).to_contain_text("<img src=")
        assert turn.locator("img, script, iframe, [onerror]").count() == 0
        _shut(page, framed)
        page.keyboard.press("Control+j")
        bar = framed.get_by_role("dialog", name="Ask AI")
        bar.get_by_role("combobox", name="Ask AI").fill(wish)
        page.keyboard.press("Enter")
        card = _proposal(framed)
        expect(card).to_contain_text("<img src=")
        assert card.locator("img, script, iframe, [onerror]").count() == 0
        card.get_by_role("toolbar").get_by_role("button").first.click()
        expect(card).to_be_hidden()
        assert any("<img src=" in line for line in _words(framed)[1:])
        assert framed.locator(".surface img, .surface script, .surface [onerror]").count() == 0
        assert framed.evaluate("document.title") == title
        assert not [url for url in fetched if "example.com" in url]
        assert _carried(page, framed) == (["", ""], [MODEL, MODEL])
    finally:
        context.close()


def test_a_search_of_the_web_is_asked_of_the_office_and_everything_else_of_sorcar(
    browser,
    harness: ExplorerHarness,
    searching: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An office with a model of its own that may search the web, shown in KISS Sorcar: a
    question of the editor goes over the bridge to the model of Sorcar, and one that searches
    the web goes to the server of the office, whose model answers it; the bridge carries
    nothing of it."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, searching)
    try:
        _document(page, framed, TEA)
        assert framed.evaluate("[Office.limits.ai, Office.limits.ai_web]") == [True, True]
        assert _asked(framed, {"messages": PONG})["text"].lower().startswith("pong")
        assert _carried(page, framed) == ([""], [MODEL])
        tower = "In one sentence: how tall is the Eiffel Tower in metres?"
        found = _asked(framed, {"messages": [{"role": "user", "content": tower}], "web": True})
        assert "3" in found["text"], found
        assert _carried(page, framed) == ([""], [MODEL])
        assert len((tmp_path / "gateway.log").read_text().splitlines()) == 2
    finally:
        context.close()


def test_a_search_of_the_web_says_what_an_office_without_a_model_lacks(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The office that KISS Sorcar starts has no model of its own: a question that searches
    the web, which only that model does, says so in plain words, and nothing is asked of
    Sorcar in its place."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        assert _asked(framed, {"messages": PONG, "web": True}) == {
            "code": "not_found",
            "message": "this office has no AI model of its own, which a search of the web needs",
        }
        assert _carried(page, framed) == ([], [])
    finally:
        context.close()

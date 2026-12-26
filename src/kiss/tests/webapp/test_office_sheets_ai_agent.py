# Author: Koushik Sen (ksen@berkeley.edu)
# ruff: noqa: F811  (the module fixtures are imported and used by parameter name)
"""The assistant of KISS Sheets asked by a person and answered by a real model.

A live daemon serves the real Sorcar page to Chromium, the page frames a real ``kiss-office``
behind a real ``kiss-relay`` (``OFFICE_BIN_DIR``, as ``test_office_ai.py`` takes it), and the
machine's user does in the office what a person does: makes a spreadsheet in Drive, opens the
assistant and asks.  ``claude-haiku-5-5`` answers over the bridge (``Office.ai.chat``) and
calls the tools of the assistant (``singularity/office/web/sheets-ai*.js``), which run in the
office's page on a draft of the workbook.  Nothing is mocked.  The office's frame in the
Sorcar page is narrow (383 CSS pixels in a window of 1300): the panel lies over the grid, as
on a phone.  A run of the module asks the model about thirty times and costs about half a
cent (the fixture ``spend`` prints the sum and fails a run that costs a quarter of a dollar).

What needs no model is in ``singularity/office/tests/scenarios/test_sheets_ai_agent*.py``:
the draft against what collaborators do meanwhile, the comparison with the workbook, the keys
of the review, the tools one by one, a viewer, the office without KISS Sorcar around it.

Not reached here, and why: the refusals ``busy``, ``timeout`` and ``too_large`` of the bridge
(``explain`` in ``sheets-ai-loop.js`` has a sentence for each).  Only a daemon that runs
thirty-two chats, a model that is silent for minutes or a conversation beyond the bridge's
size would give them, and the conversation is cut to fit before it is sent.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Frame, Locator, Page, expect

from kiss.server import office_ai
from kiss.tests.conftest import requires_anthropic_api_key
from kiss.tests.server.pause import Pause, any_call
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_office_ai import (
    MODEL,
    OTHER,
    ROUTER,
    ROUTERS,
    _carried,
    _chats_settle_at,
    _drop_pages,
    _listen,
    _open_office,
    _spent,
    _until,
    routers_picked,
    spent_at_least,
)
from kiss.tests.webapp.test_office_sheets_ai_cells import _answered, _enter
from kiss.tests.webapp.test_office_slides_ai import OWN, SECOND, _next_user
from kiss.tests.webapp.test_office_tab import (
    BIN,
    USER,
    login,  # noqa: F401  (fixture used by param name, and of ``office``)
    office,  # noqa: F401  (fixture used by param name)
    the_tile_opens_the_office,
)
from kiss.tests.webapp.test_remote_terminal_tab import (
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
ROWS = [["Item", "Price", "Qty"], ["Tea", 4, 10], ["Coffee", 9, 3], ["Milk", 2, 25]]
# Sales as a person leaves them: a name with spaces around it, a row twice, one figure far out.
MESSY = [
    ["Region", "Month", "Units", "Price"],
    ["North", "Jan", 10, 2.5], ["South", "Jan", 4, 3], ["West", "Jan", 7, 1.5],
    ["North", "Feb", 12, 2.5], ["South", "Feb", 5, 3], ["West", "Feb", 9, 1.5],
    [" North ", "Mar", 11, 2.5], ["South", "Mar", 6, 3], ["West", "Mar", 300, 1.5],
    ["South", "Mar", 6, 3],
]
COUNT = "Count from 1 to 40, one number per line, and nothing else. Call no tool."
ESSAY = "Write 3000 words about rivers, as plain text. Call no tool."
LONG = "Count from 1 to 2000, one number per line, and nothing else. Call no tool."
BUDGET = (
    "Make a new sheet called Budget with the headers Month, Income and Costs in its first row. "
    "Before you build it, ask me with ask_user whether Costs is to be split into Rent and Food, "
    "and offer the options Yes and No."
)
FLORINS = "Money is counted in florins here. Never say dollars or euros."
THREE = "What do all three items cost together, one of each, and in which currency? One sentence."
STORED_MODEL = "kiss-office-ai-agent-model"  # where the page keeps the model its user chose
CELLS_MODEL = "kiss-office-ai-cells-model"  # and the one its user chose for the AI cells
# What the browser keeps for the assistant, by the first part of each key (whose it is and the
# spreadsheet follow it).
STORE = """() => Object.fromEntries(Object.keys(localStorage)
  .filter((key) => key.startsWith('kiss-office-ai-agent-'))
  .map((key) => [key.split('/')[0], localStorage.getItem(key)]))"""
IDLE = "Boolean(window.OfficeSheets) && OfficeSheets.idle()"
GO = "([r, c]) => OfficeSheets.commands.context().selection.go(r, c)"
# The rows of a block from A1 on, as one step of the workbook's user.
FILL = """(rows) => {
  const ctx = OfficeSheets.commands.context();
  const range = [0, 0, rows.length - 1, rows[0].length - 1];
  return ctx.run('draft.write', {sheet: ctx.sheet, range, rows});
}"""
# The user names the prices, B2:B4, "Prices".
NAME = """() => {
  const ctx = OfficeSheets.commands.context();
  return ctx.run('name_add', {name: 'Prices', sheet: ctx.sheet, range: [1, 1, 3, 1]});
}"""
# What a cell of the active sheet shows and what it holds (the text of the formula bar).
CELL = """([r, c]) => {
  const ctx = OfficeSheets.commands.context();
  const cell = ctx.query('cell', {sheet: ctx.sheet, r, c});
  return [cell.text, cell.edit];
}"""
# The cells of the active sheet that say something, as a box of rows and columns; null when
# the sheet holds nothing.
USED = """() => {
  const ctx = OfficeSheets.commands.context();
  return ctx.query('draft.used', {sheet: ctx.sheet});
}"""
# What every cell of that box shows and holds, row by row.
HELD = """() => {
  const ctx = OfficeSheets.commands.context();
  const [top, left, bottom, right] = ctx.query('draft.used', {sheet: ctx.sheet});
  const rows = [];
  for (let r = top; r <= bottom; r++) {
    rows.push([]);
    for (let c = left; c <= right; c++) {
      const cell = ctx.query('cell', {sheet: ctx.sheet, r, c});
      rows.at(-1).push([cell.text, cell.edit]);
    }
  }
  return rows;
}"""
# The cells that the draft makes different, by their address in the workbook: the kind of each.
DRAFTED = """async () => {
  const ai = OfficeSheets.commands.context().ai;
  await ai.settled();
  const diff = ai.view().diff;
  const cells = {};
  for (const sheet of diff ? diff.sheets.values() : []) {
    for (const one of sheet.cells.values()) {
      cells[OfficeSheets.aiRef.range([one.rr, one.rc, one.rr, one.rc])] = one.kind;
    }
  }
  return cells;
}"""
# The charts of the workbook, by their type.
CHARTS = """() => {
  const ctx = OfficeSheets.commands.context();
  return ctx.sheets().flatMap(
    (sheet) => ctx.query('charts', {sheet: sheet.id}).charts.map((one) => one.props.type));
}"""
# Notes the length of the answer of a request when it first shows while the request still runs.
WATCH = """() => {
  window.early = 0;
  const thread = document.querySelector('.sheet-ai-thread');
  const seen = () => {
    const answer = thread.querySelector('.sheet-ai-reply[data-state=working] .sheet-ai-answer');
    if (answer && !window.early) window.early = answer.textContent.length;
  };
  new MutationObserver(seen).observe(thread, {childList: true, subtree: true, characterData: true});
}"""
# The page's own account: the selection as the name box says it, the names of the sheets, the
# revision of the workbook at the server, what the conversation cost so far.
STATE = """() => {
  const ctx = OfficeSheets.commands.context();
  return {
    selected: ctx.selection.a1(), sheets: ctx.sheets().map((sheet) => sheet.name),
    rev: ctx.sync.rev, spent: ctx.ai.loop.spent, undo: ctx.history.undo,
  };
}"""


@pytest.fixture(scope="module", autouse=True)
def spend(harness: ExplorerHarness) -> Iterator[None]:
    """What the requests of the module cost in all: printed (``-s`` shows it) and bounded, so
    that a conversation that runs away fails the run instead of the budget."""
    before = _spent(harness)
    yield
    cost = _spent(harness)["cost"] - before["cost"]
    print(f"\nthe assistant's requests cost ${cost:.4f} on {MODEL}")
    assert cost < 0.25


def _shop(page: Page, framed: Frame) -> None:
    """Make the spreadsheet Shop in the office's Drive, as its user does, and put ROWS in."""
    framed.get_by_role("button", name="New", exact=True).click()
    framed.get_by_role("menuitem", name="New spreadsheet").click()
    framed.get_by_role("dialog", name="New spreadsheet").get_by_role("textbox", name="Name").fill(
        "Shop"
    )
    page.keyboard.press("Enter")
    _until(framed, IDLE)
    framed.evaluate(FILL, ROWS)
    _until(framed, IDLE)


def _picker(framed: Frame, usual: str) -> Locator:
    """Open the assistant with the button of the title row: the picker of its model, once the
    bridge has listed the models. The first choice names the user's default, *usual*, then."""
    framed.get_by_role("button", name="Ask AI").click()
    panel = framed.get_by_role("complementary", name="Assistant")
    picker = panel.get_by_label("Model of the assistant")
    expect(picker.locator("option").first).to_have_text(f"Sorcar\u2019s choice ({usual})")
    return picker


def _assistant(framed: Frame) -> Locator:
    """Open the assistant with the button of the title row and choose the model; its panel."""
    picker = _picker(framed, MODEL)
    assert picker.locator("option").count() > 2
    picker.select_option(MODEL)
    return framed.get_by_role("complementary", name="Assistant")


def _cells_picker(page: Page, framed: Frame, usual: str) -> Locator:
    """Ask a cell a question, which brings the chip of the AI cells, and open the chip: the
    picker of the model of the cells, once its first choice names the user's default, *usual*."""
    framed.evaluate(GO, [5, 0])
    framed.evaluate("() => OfficeSheets.commands.context().focus()")
    _enter(page, framed, '=AI("Is 3 greater than 2?")')
    _answered(framed, 1)
    framed.get_by_role("button", name="AI in cells: every answer is in.").click()
    box = framed.get_by_role("dialog", name="AI in cells")
    picker = box.get_by_role("combobox", name="Model for AI cells")
    expect(picker.locator("option").first).to_have_text(f"Sorcar's choice ({usual})")
    return picker


def _kept(framed: Frame, key: str) -> str | None:
    """What the browser keeps under *key* for the user of the page; None for nothing."""
    kept: str | None = framed.evaluate(f"(name) => localStorage.getItem(({OWN})(name))", key)
    return kept


def _ask(panel: Locator, text: str) -> None:
    """Type *text* into the box of the assistant and send it with Enter."""
    box = panel.get_by_role("textbox", name="Ask the assistant")
    box.fill(text)
    box.press("Enter")


def _ended(panel: Locator, index: int, state: str = "done") -> Locator:
    """Wait until request number *index* of the conversation has ended, as *state*; its reply."""
    reply = panel.locator(".sheet-ai-reply").nth(index)
    expect(reply).to_have_attribute(
        "data-state", re.compile("done|stopped|failed"), timeout=PATIENCE
    )
    assert reply.get_attribute("data-state") == state, reply.text_content()
    return reply


def _cell(framed: Frame, row: int, col: int) -> list[str]:
    """What the cell at *row* and *col* (from 0) shows and holds, once the page is idle."""
    _until(framed, IDLE)
    cell: list[str] = framed.evaluate(CELL, [row, col])
    return cell


def test_a_question_is_answered_from_the_cells_with_references_and_its_cost(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model reads the cells with a tool (a named range of the request among them), answers
    in words that name their cells, and the panel shows what the request cost; a reference
    leads to its cells."""
    monkeypatch.setenv("KISS_MODEL", MODEL)  # the user's default, where no setting names another
    before = _spent(harness)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _shop(page, framed)
        framed.evaluate(NAME)
        panel = _assistant(framed)
        # `@` offers what a request can name: the named range is written by its name.
        box = panel.get_by_role("textbox", name="Ask the assistant")
        box.press_sequentially("What is the sum of @")
        framed.get_by_role("menuitem", name="Prices (Sheet1!B2:B4)").click()
        expect(box).to_have_value("What is the sum of Prices ")
        box.press_sequentially("and which item brings in the most money, price times quantity?")
        box.press("Enter")
        reply = _ended(panel, 0)
        expect(reply.locator(".sheet-ai-steps summary")).to_have_text(re.compile(r"\d+ steps?"))
        answer = reply.locator(".sheet-ai-answer")
        expect(answer).to_contain_text("15")
        expect(answer).to_contain_text("Milk")
        # Nothing was asked to change: no draft waits, and the workbook is as it was.
        expect(panel.get_by_role("region", name="Changes that wait for your review")).to_be_hidden()
        state = framed.evaluate(STATE)
        assert not (state["undo"] or "").startswith("AI edit")
        # The cost is the bridge's: on the request and, summed up, at the head of the panel.
        spent = state["spent"]
        shown = f"${spent:.4f}"
        assert spent > 0
        expect(reply.locator(".sheet-ai-meta")).to_have_text(f"{shown} \u00b7 {MODEL}")
        expect(panel.locator(".sheet-ai-spent")).to_have_text(shown)
        # A reference of the answer selects its cells. The panel lay over them: it makes way,
        # and a word leads back to the conversation.
        chip = answer.locator(".sheet-ai-cite").first
        cited = chip.text_content() or ""
        chip.click()
        assert cited.removeprefix("Sheet1!") == framed.evaluate(STATE)["selected"]
        expect(panel).to_be_hidden()
        framed.get_by_role("button", name="Back to the assistant").click()
        expect(panel.locator(".sheet-ai-answer")).to_contain_text("Milk")
    finally:
        context.close()
    after = _spent(harness)
    assert spent_at_least(after["cost"] - before["cost"], spent), (after, before, spent)


def test_a_change_is_drafted_for_review_and_lands_as_one_step_when_accepted(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the model writes goes to a draft: the workbook has none of it until its user accepts,
    then all of it as one step of undo, which the server keeps."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _shop(page, framed)
        panel = _assistant(framed)
        _ask(
            panel,
            "Put the header Total into D1 and into D2, D3 and D4 the formula that multiplies "
            "the price of the row with its quantity.",
        )
        reply = _ended(panel, 0)
        expect(reply.locator(".sheet-ai-meta")).to_contain_text(re.compile(r"\d changes? drafted"))
        review = panel.get_by_role("region", name="Changes that wait for your review")
        expect(review.get_by_role("heading")).to_have_text(re.compile(r"^\d changes?$"))
        drafted = framed.evaluate(DRAFTED)
        assert [drafted.get(cell) for cell in ("D1", "D2", "D3", "D4")] == ["added"] * 4
        column = [[0, 3], [1, 3], [2, 3], [3, 3]]
        assert [_cell(framed, *at) for at in column] == [["", ""]] * 4
        rev = framed.evaluate(STATE)["rev"]

        review.get_by_role("button", name="Accept all").click()
        expect(review).to_be_hidden()
        # The button that decided went with the review: the box to ask in has the keyboard.
        expect(panel.get_by_role("textbox", name="Ask the assistant")).to_be_focused()
        expect(panel.locator(".sheet-ai-notice").last).to_contain_text(
            "in the spreadsheet as one step"
        )
        held = [_cell(framed, *at) for at in column]
        assert [shows for shows, _ in held] == ["Total", "40", "27", "50"]
        assert all(text.startswith("=") for _, text in held[1:])  # formulas, not numbers worked out
        state = framed.evaluate(STATE)
        assert state["undo"].startswith("AI edit") and state["rev"] > rev

        tools = framed.get_by_role("toolbar", name="Formatting tools")
        tools.get_by_role("button", name=re.compile("^Undo AI edit")).click()
        assert [_cell(framed, *at) for at in column] == [["", ""]] * 4
        tools.get_by_role("button", name=re.compile("^Redo AI edit")).click()
        assert _cell(framed, 3, 3)[0] == "50"
        # A cell that a formula made can be asked where its number comes from: the answer
        # names the cells that the formula reads.
        origin = panel.get_by_role("button", name="Where does this come from?")
        framed.evaluate(GO, [0, 0])
        expect(origin).to_be_hidden()  # A1 is typed in
        framed.evaluate(GO, [3, 3])
        origin.click()
        told = _ended(panel, 1).locator(".sheet-ai-answer")
        for word in ("B4", "C4", "50"):
            expect(told).to_contain_text(word)
        expect(framed.locator(".sheet-saved")).to_have_text(re.compile("all changes saved", re.I))
    finally:
        context.close()
    # The server has it: a page that never saw the draft opens the spreadsheet and reads the same.
    context, page, framed = _open_office(browser, harness, office)
    try:
        framed.get_by_role("grid", name="Files").get_by_text("Shop", exact=True).dblclick()
        expect(framed.get_by_role("button", name="Ask AI")).to_be_visible()
        assert [_cell(framed, *at) for at in column] == held
    finally:
        context.close()


def test_an_answer_shows_as_it_is_written_and_stop_ends_the_model_at_once(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the model writes shows while it writes. The button that sends is the button that
    stops while the model works: the request ends at once, the daemon stops asking, and the
    conversation goes on. A new chat begun while the model works starts clean, and an answer
    that is longer than one answer may be says that it is cut."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _shop(page, framed)
        panel = _assistant(framed)
        framed.evaluate(WATCH)
        _ask(panel, COUNT)
        written = _ended(panel, 0).locator(".sheet-ai-answer").text_content() or ""
        assert re.findall(r"\d+", written) == [str(n) for n in range(1, 41)]
        assert 0 < framed.evaluate("early") < len(written)

        # Words that wait in the box are not lost to a command that opens the assistant with the
        # start of a request (Create a table with AI, found in the command palette): its words
        # come under them, on a line of their own, and the caret stands behind them.
        box = panel.get_by_role("textbox", name="Ask the assistant")
        options = framed.get_by_role("dialog", name="Command palette").get_by_role("option")
        box.fill("Please group by city")
        box.press("Escape")
        expect(panel).to_be_hidden()
        page.keyboard.press("Control+k")
        expect(options.first).to_be_visible()
        page.keyboard.type("Create a table with AI")
        expect(options.first).to_contain_text("Create a table with AI")
        page.keyboard.press("Enter")
        waits = "Please group by city\nCreate a table for "
        expect(box).to_have_value(waits)
        expect(box).to_be_focused()
        assert box.evaluate("(one) => one.selectionStart") == len(waits)

        # The daemon's worker of the request is held before it asks the model, so the request
        # is still working at every step below however fast a model would answer.
        with Pause(office_ai._run_chat.__code__, any_call) as held:
            _ask(panel, ESSAY)
            assert held.paused.wait(30)  # the daemon has taken the request
            # The box keeps the keyboard while the assistant works: what is typed there waits
            # (Enter sends nothing, and it stops nothing either).
            expect(box).to_be_focused()
            box.fill("And lakes?")
            box.press("Enter")
            expect(box).to_have_value("And lakes?")
            expect(panel.locator(".sheet-ai-reply")).to_have_count(2)
            expect(panel.locator(".sheet-ai-reply").nth(1)).to_have_attribute(
                "data-state", "working"
            )
            # However often the panel is closed while the request runs, one message says that
            # the assistant keeps working: none is left behind to stop a later request.
            working = framed.get_by_role("status").filter(has_text="The assistant keeps working")
            box.press("Escape")
            # Ctrl+J opens a panel that is closed: one that is still closing would not tell
            expect(panel).to_be_hidden()
            expect(working).to_have_count(1)
            page.keyboard.press("Control+j")
            expect(box).to_have_value("And lakes?")  # what was typed is there again
            box.press("Escape")
            expect(panel).to_be_hidden()
            expect(working).to_have_count(1)
            # A request made meanwhile (words typed into the command palette) is neither asked
            # nor lost: it waits in the box under what was typed there, and a message says why.
            # Enter runs what the palette offers first: the keys wait until it offers it.
            page.keyboard.press("Control+k")
            expect(options.first).to_be_visible()
            page.keyboard.type("which item is the cheapest")
            expect(options).to_have_text([re.compile("^Ask AI: which item is the cheapest")])
            page.keyboard.press("Enter")
            expect(box).to_have_value("And lakes?\nwhich item is the cheapest")
            expect(
                framed.get_by_role("status").filter(has_text="The assistant is still working.")
            ).to_have_text(
                "The assistant is still working. Your request is in the box: "
                "send it when the answer is there."
            )
            expect(panel.locator(".sheet-ai-reply")).to_have_count(2)
            expect(panel.locator(".sheet-ai-reply").nth(1)).to_have_attribute(
                "data-state", "working"
            )
            box.fill("")
            panel.get_by_role("button", name="Stop").click()
            reply = panel.locator(".sheet-ai-reply").nth(1)
            expect(reply).to_have_attribute("data-state", "stopped")
            expect(reply.locator(".sheet-ai-meta")).to_contain_text("Stopped")
        assert not held.expired
        assert _chats_settle_at(0, 10)  # the stopped worker never asks the model
        _ask(panel, "Reply with the single word: pong")
        expect(_ended(panel, 2).locator(".sheet-ai-answer")).to_contain_text(
            re.compile("pong", re.I)
        )

        # A new chat while the model works ends that request, and the next one is answered:
        # what the model reads then has nothing of the request that was left.
        with Pause(office_ai._run_chat.__code__, any_call) as held:
            _ask(panel, ESSAY)
            assert held.paused.wait(30)
            panel.get_by_role("button", name="New chat").click()
            expect(panel.locator(".sheet-ai-reply")).to_have_count(0)
            expect(panel.get_by_role("button", name="Ask", exact=True)).to_be_visible()
        assert not held.expired
        assert _chats_settle_at(0, 10)
        _ask(panel, "Reply with the single word: ping")
        expect(_ended(panel, 0).locator(".sheet-ai-answer")).to_contain_text(
            re.compile("ping", re.I)
        )

        # An answer may have so many tokens (16,000; 800 here, to have the case for a
        # fraction of a cent: enough for what the model reasons before it writes, and far
        # less than the numbers need). One that needs more shows as far as it came and says so.
        framed.evaluate("() => { OfficeSheets.commands.context().ai.loop.limit = 800; }")
        _ask(panel, LONG)
        cut = _ended(panel, 1)
        numbers = re.findall(r"\d+", cut.locator(".sheet-ai-answer").text_content() or "")
        assert numbers[:3] == ["1", "2", "3"] and len(numbers) < 2000
        expect(cut).to_contain_text("The answer was cut off: it is longer than one answer")
    finally:
        context.close()


def test_the_assistant_asks_before_it_builds_and_a_rejected_draft_leaves_no_trace(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A question of the model waits in the panel for the user's answer, or the request is
    stopped there and the question offers nothing more; the sheet the model builds after an
    answer exists in the draft alone, and rejecting the draft sends nothing to the server."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _shop(page, framed)
        rev = framed.evaluate(STATE)["rev"]
        panel = _assistant(framed)
        _ask(panel, BUDGET)
        left = panel.locator(".sheet-ai-ask").first
        expect(left).to_be_visible(timeout=PATIENCE)
        # The request is stopped at its question: the card says so and has no button left that
        # could answer a later question.
        left.get_by_role("button", name="Stop the request").click()
        _ended(panel, 0, "stopped")
        expect(left).to_contain_text("Not answered: the request ended first.")
        expect(left.get_by_role("button")).to_have_count(0)

        _ask(panel, BUDGET)
        card = panel.locator(".sheet-ai-ask").nth(1)
        expect(card).to_be_visible(timeout=PATIENCE)
        expect(panel.get_by_role("textbox", name="Ask the assistant")).to_have_attribute(
            "placeholder", "Answer the question\u2026"
        )
        card.get_by_role("button", name=re.compile("^No")).click()
        reply = _ended(panel, 1)
        expect(card.locator(".sheet-ai-said")).to_have_text(re.compile("^No"))
        review = panel.get_by_role("region", name="Changes that wait for your review")
        expect(review).to_contain_text("New sheet \u201cBudget\u201d")
        assert framed.evaluate(STATE)["sheets"] == ["Sheet1"]

        review.get_by_role("button", name="Reject all").click()
        expect(review).to_be_hidden()
        expect(panel.locator(".sheet-ai-notice").last).to_contain_text(
            "Nothing in the spreadsheet changed"
        )
        state = framed.evaluate(STATE)
        assert state["sheets"] == ["Sheet1"] and state["rev"] == rev
        expect(reply.locator(".sheet-ai-meta")).to_contain_text(MODEL)
    finally:
        context.close()


def test_what_the_data_holds_is_offered_and_cleaning_and_a_chart_are_drafted(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty conversation offers requests that the engine made from the data: the figure
    that lies far out, the group that holds the most, what could be cleaned. The offers follow
    the data when it changes under them. Cleaning is drafted with the engine's own commands
    and lands when accepted; a chart asked for in words is drafted as a chart of the workbook;
    the server keeps both."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _shop(page, framed)
        panel = _assistant(framed)
        offered = panel.locator(".sheet-ai-starter")
        expect(offered.first).to_have_text(re.compile("^Summarise Sheet1"))
        # Other data comes under the open welcome. Its offers follow: not under the pointer of
        # somebody who is about to choose one, but once the pointer is off them.
        offered.first.hover()
        early = offered.all_text_contents()
        framed.evaluate(FILL, MESSY)
        _until(framed, IDLE)
        page.wait_for_timeout(1500)
        assert offered.all_text_contents() == early
        panel.get_by_label("Model of the assistant").hover()
        expect(offered).to_have_text([
            re.compile("^Summarise Sheet1"),
            "Look into the unusual values of Units1 value far from the rest, such as 300",
            "Compare Units by MonthMar holds 87% of the total",  # 323 of the 370 units
            "Clean this dataRemove extra whitespace from 1 cell \u00b7 Remove 1 duplicate row",
        ])
        offered.last.click()
        _ended(panel, 0)
        review = panel.get_by_role("region", name="Changes that wait for your review")
        assert _cell(framed, 7, 0)[0] == " North "  # drafted, not written
        review.get_by_role("button", name="Accept all").click()
        expect(review).to_be_hidden()
        assert _cell(framed, 7, 0)[0] == "North"
        assert _cell(framed, 10, 0) == ["", ""]  # the row that stood twice

        _ask(panel, "Draft a column chart of the Units per Region.")
        _ended(panel, 1)
        expect(review).to_contain_text(re.compile("Column chart of"))
        assert framed.evaluate(CHARTS) == []
        review.get_by_role("button", name="Accept all").click()
        expect(review).to_be_hidden()
        assert framed.evaluate(CHARTS) == ["column"]
        expect(framed.locator(".sheet-saved")).to_have_text(re.compile("all changes saved", re.I))
    finally:
        context.close()
    # The server has both: a page that never saw the drafts reads the cleaned cells and the chart.
    context, page, framed = _open_office(browser, harness, office)
    try:
        framed.get_by_role("grid", name="Files").get_by_text("Shop", exact=True).dblclick()
        expect(framed.get_by_role("button", name="Ask AI")).to_be_visible()
        assert _cell(framed, 7, 0)[0] == "North" and _cell(framed, 10, 0) == ["", ""]
        assert framed.evaluate(CHARTS) == ["column"]
    finally:
        context.close()


def test_what_the_assistant_should_know_goes_with_a_request_and_a_saved_request_is_asked_again(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The box says what a step will cost before anything is sent; what its user tells the
    assistant about the spreadsheet goes with every request and is there on the next visit; a
    request that ends while the panel is closed is announced; a saved request is offered by a
    new chat, asked again with a click, and forgotten when told."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _shop(page, framed)
        panel = _assistant(framed)
        expect(panel.locator(".sheet-ai-price")).to_have_text(
            re.compile(rf"^About \$0\.\d{{4}} a step with {MODEL}$")
        )
        know = panel.get_by_role("button", name="What the assistant should know")
        notes = panel.get_by_role(
            "textbox", name="What the assistant should know about this spreadsheet"
        )
        know.click()
        notes.fill(FLORINS)
        know.click()
        expect(notes).to_be_hidden()
        # Escape is the frame's key and closes the panel: the request runs on and says so, and
        # its end is told with a way back to the answer.
        box = panel.get_by_role("textbox", name="Ask the assistant")
        box.fill(THREE)
        box.press("Enter")
        expect(box).to_be_focused()
        box.press("Escape")
        expect(panel).to_be_hidden()
        working = framed.get_by_role("status").filter(has_text="The assistant keeps working")
        expect(working.get_by_role("button", name="Stop")).to_be_visible()
        answered = framed.get_by_role("status").filter(has_text="The assistant has answered")
        expect(answered).to_be_visible(timeout=PATIENCE)
        expect(working).to_have_count(0)
        answered.get_by_role("button", name="Show").click()
        answer = _ended(panel, 0).locator(".sheet-ai-answer")
        expect(answer).to_contain_text("15")
        expect(answer).to_contain_text(re.compile("florin", re.I))  # only the note says so

        panel.locator(".sheet-ai-turn").first.hover()
        pin = panel.get_by_role("button", name="Save this request")
        pin.click()
        expect(pin).to_have_attribute("aria-pressed", "true")
        panel.get_by_role("button", name="New chat").click()
        panel.get_by_role("button", name=f"{THREE} Saved request").click()
        expect(_ended(panel, 0).locator(".sheet-ai-answer")).to_contain_text("15")
        panel.get_by_role("button", name="New chat").click()
        panel.get_by_role("button", name=f"Forget the saved request: {THREE}").click()
        expect(panel.locator(".sheet-ai-saved")).to_have_count(0)
        kept = framed.evaluate(STORE)
        assert kept["kiss-office-ai-agent-saved"] == "[]"
        assert kept["kiss-office-ai-agent-notes"] == FLORINS
        # The next visit to the spreadsheet finds the note where it was left.
        framed.get_by_role("button", name="Back to Drive", exact=True).click()
        framed.get_by_role("grid", name="Files").get_by_text("Shop", exact=True).dblclick()
        panel = _assistant(framed)
        panel.get_by_role("button", name="What the assistant should know").click()
        expect(
            panel.get_by_role(
                "textbox", name="What the assistant should know about this spreadsheet"
            )
        ).to_have_value(FLORINS)
    finally:
        context.close()


def test_a_model_the_user_has_no_more_gives_way_to_sorcars_choice(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Words typed into the command palette that no command answers to are a request to the
    assistant. The model the user chose on an earlier visit is gone from the settings: the
    bridge refuses it, and the user's default answers instead of an error."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        keep = f"(key) => localStorage.setItem(({OWN})(key), 'a-model-of-last-year')"
        framed.evaluate(keep, STORED_MODEL)
        _shop(page, framed)
        page.keyboard.press("Control+k")
        page.keyboard.type("reply with the single word pong")
        page.keyboard.press("Enter")
        panel = framed.get_by_role("complementary", name="Assistant")
        reply = _ended(panel, 0)
        expect(reply.locator(".sheet-ai-answer")).to_contain_text(re.compile("pong", re.I))
        expect(reply.locator(".sheet-ai-meta")).to_contain_text(MODEL)
        expect(panel.get_by_label("Model of the assistant")).to_have_value("")
        assert _kept(framed, STORED_MODEL) == ""
    finally:
        context.close()


def test_the_models_that_one_user_chose_are_not_the_choice_of_the_next_user_of_the_browser(
    browser,
    harness: ExplorerHarness,
    office: str,
    login: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Two users of one browser reach the office at one address, where the browser keeps what
    the office's pages store in one place. The first chooses a model for the AI cells of a
    spreadsheet and one for its assistant, and leaves. The machine is signed in as the next,
    who opens the office in that browser: the chip of the cells and the assistant name the
    model that Sorcar would take, and what they ask names none to the daemon, although the
    browser also held both choices under no user's name, as a page left them before a choice
    had an owner: nobody reads those, and they are gone. The first, back in that browser,
    finds the models she chose."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    both = (CELLS_MODEL, STORED_MODEL)
    cells = "OfficeSheets.commands.context().aiCells.model()"  # the model that cells are asked with
    context, page, framed = _open_office(browser, harness, office)
    try:
        _shop(page, framed)
        _cells_picker(page, framed, MODEL).select_option(OTHER)
        page.keyboard.press("Escape")
        _picker(framed, MODEL).select_option(OTHER)
        for key in both:  # nobody's: no user is named with it
            framed.evaluate("([key, model]) => localStorage.setItem(key, model)", [key, OTHER])
        page.close()
        page, framed = _next_user(context, harness, office, login, SECOND, tmp_path)
        _listen(page, framed)
        _shop(page, framed)
        assert framed.evaluate(cells) == ""
        expect(_cells_picker(page, framed, MODEL)).to_have_value("")
        page.keyboard.press("Escape")
        picker = _picker(framed, MODEL)
        expect(picker).to_have_value("")
        panel = framed.get_by_role("complementary", name="Assistant")
        _ask(panel, "Reply with the single word pong. Call no tool.")
        expect(_ended(panel, 0).locator(".sheet-ai-meta")).to_contain_text(MODEL)
        assert _carried(page, framed) == (["", ""], [MODEL, MODEL])
        expect(picker).to_have_value("")
        held = "(keys) => keys.map((key) => localStorage.getItem(key))"
        assert framed.evaluate(held, both) == [None, None]
        assert not any(_kept(framed, key) for key in both)  # the next user chose none
        page.close()
        page, framed = _next_user(context, harness, office, login, USER, tmp_path)
        framed.get_by_role("grid", name="Files").get_by_text("Shop", exact=True).dblclick()
        expect(_picker(framed, MODEL)).to_have_value(OTHER)
        assert framed.evaluate(cells) == OTHER
        assert [_kept(framed, key) for key in both] == [OTHER, OTHER]
    finally:
        context.close()


def test_a_router_of_sorcars_picker_is_chosen_and_its_model_answers(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The routers of the picker of KISS Sorcar head the models of the assistant, each with the
    model that it runs on. One that is chosen is kept as the choice, the box says what a step
    costs with it, and a request is answered by its model, which is another than the one that
    Sorcar would take."""
    monkeypatch.setenv("KISS_MODEL", OTHER)
    runs = f"{ROUTER} (runs on {MODEL})"
    with routers_picked(tmp_path, ROUTERS):
        context, page, framed = _open_office(browser, harness, office)
        try:
            _shop(page, framed)
            framed.get_by_role("button", name="Ask AI").click()
            panel = framed.get_by_role("complementary", name="Assistant")
            picker = panel.get_by_label("Model of the assistant")
            expect(picker.locator("option").first).to_have_text(f"Sorcar\u2019s choice ({OTHER})")
            expect(picker.locator(f"option[value={ROUTER}]")).to_have_text(runs)
            # The routers stand before the models, as in the picker of KISS Sorcar.
            names = picker.locator("option").evaluate_all("(all) => all.map((one) => one.value)")
            assert names.index(ROUTER) < names.index(MODEL)
            picker.select_option(ROUTER)
            expect(panel.locator(".sheet-ai-price")).to_have_text(
                re.compile(rf"^About \$0\.\d{{4}} a step with {re.escape(runs)}$")
            )
            _ask(panel, "Reply with the single word pong. Call no tool.")
            reply = _ended(panel, 0)
            expect(reply.locator(".sheet-ai-answer")).to_contain_text(re.compile("pong", re.I))
            expect(reply.locator(".sheet-ai-meta")).to_contain_text(MODEL)  # what answered
            expect(picker).to_have_value(ROUTER)
            assert _kept(framed, STORED_MODEL) == ROUTER
        finally:
            context.close()


def test_a_daemon_that_goes_away_is_told_and_the_request_can_be_tried_again(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KISS Sorcar's daemon drops its pages while the model works (a restart): the request
    ends with a sentence a person can act on, and works when it is tried again. It stands
    twice in the conversation then, and both show whether it is saved."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _shop(page, framed)
        panel = _assistant(framed)
        # The daemon has taken the request, and its worker is held before the model is asked,
        # when the pages are dropped: the request is in flight then, not unsent nor answered.
        with Pause(office_ai._run_chat.__code__, any_call) as held:
            _ask(panel, "Which item is the cheapest? One sentence.")
            assert held.paused.wait(30)
            harness.run(_drop_pages(harness))
            reply = _ended(panel, 0, "failed")
            expect(reply.get_by_role("alert")).to_contain_text(
                "KISS Sorcar stopped answering while the assistant worked. Try again in a moment."
            )
        assert not held.expired
        assert _chats_settle_at(0, 10)
        # The Sorcar page connects again by itself.
        page.wait_for_function(
            "document.getElementById('kiss-server-loading').style.display === 'none'"
        )
        _until(framed, "Office.ai.available")
        reply.get_by_role("button", name="Try again").click()
        expect(_ended(panel, 1).locator(".sheet-ai-answer")).to_contain_text("Milk")
        # The request stands twice in the conversation now, and its bookmark is one: saved on
        # the second and taken off on the first, both show the same each time.
        pins = panel.get_by_role("button", name="Save this request")
        pressed = panel.locator(".sheet-ai-pin[aria-pressed=true]")
        panel.locator(".sheet-ai-turn").last.hover()
        pins.last.click()
        expect(pressed).to_have_count(2)
        panel.locator(".sheet-ai-turn").first.hover()
        pins.first.click()
        expect(pressed).to_have_count(0)
        assert framed.evaluate(STORE)["kiss-office-ai-agent-saved"] == "[]"
    finally:
        context.close()


def test_a_blank_spreadsheet_is_built_from_the_words_of_its_start_dock(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spreadsheet that holds nothing shows the start dock, and where an assistant can be
    asked the dock begins with a line to say what to build. The words go to the assistant as
    a request and the dock leaves; what the model builds waits as a draft, and it is in the
    workbook, formulas and all, once its user accepts it."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        # The office's frame is narrow here: its dock shows where the frame is 760 px high.
        page.set_viewport_size({"width": 1300, "height": 1000})
        framed.get_by_role("button", name="New", exact=True).click()
        framed.get_by_role("menuitem", name="New spreadsheet").click()
        named = framed.get_by_role("dialog", name="New spreadsheet")
        named.get_by_role("textbox", name="Name").fill("Fruit")
        page.keyboard.press("Enter")
        _until(framed, IDLE)
        dock = framed.get_by_role("region", name="Start this spreadsheet")
        expect(dock.get_by_role("heading", name="What do you want to make?")).to_be_visible()
        expect(dock.get_by_role("button", name="Build with AI")).to_be_visible()
        line = dock.get_by_role("textbox", name="Describe the spreadsheet you want")
        line.fill("A list of three fruits with the price of each and the total of the prices")
        line.press("Enter")

        panel = framed.get_by_role("complementary", name="Assistant")
        expect(panel.locator(".sheet-ai-turn").first).to_contain_text(
            "Build this spreadsheet in the sheet that is open: A list of three fruits"
        )
        expect(dock).to_have_count(0)
        reply = _ended(panel, 0)
        expect(reply.locator(".sheet-ai-meta")).to_contain_text(MODEL)
        review = panel.get_by_role("region", name="Changes that wait for your review")
        expect(review.get_by_role("heading")).to_have_text(re.compile(r"^\d+ changes?$"))
        state = framed.evaluate(STATE)
        assert framed.evaluate(USED) is None and not (state["undo"] or "").startswith("AI edit")

        review.get_by_role("button", name="Accept all").click()
        expect(review).to_be_hidden()
        _until(framed, IDLE)
        held = framed.evaluate(HELD)
        # A header row and three fruits at least, in two columns or more.
        assert sum(any(shows for shows, _ in row) for row in held) >= 4 and len(held[0]) >= 2, held
        formulas = [text for row in held for _, text in row if text.startswith("=")]
        assert formulas, held  # the total is calculated, not typed in
        assert not any(shows.startswith("#") for row in held for shows, _ in row), held
        assert framed.evaluate(STATE)["undo"].startswith("AI edit")
        expect(dock).to_have_count(0)
        expect(framed.locator(".sheet-saved")).to_have_text(re.compile("all changes saved", re.I))
    finally:
        context.close()


def test_a_question_about_the_selected_cells_starts_from_their_menu(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The menu of the selected cells begins with "Ask AI about" and their range: the
    assistant opens with the cells named in its box and the keyboard behind them, and the
    model answers about those cells."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _open_office(browser, harness, office)
    try:
        _shop(page, framed)
        # Move off Drive's New spreadsheet row before testing the keyboard:
        # the cell menu appears under that same point in the frame.
        page.mouse.move(5, 5)
        framed.evaluate(GO, [1, 1])
        framed.evaluate("() => OfficeSheets.commands.context().focus()")
        page.keyboard.press("Shift+ArrowDown")
        page.keyboard.press("Shift+ArrowDown")
        assert framed.evaluate(STATE)["selected"] == "B2:B4"
        page.keyboard.press("Shift+F10")
        first = framed.get_by_role("menu", name="Cell actions").get_by_role("menuitem").first
        expect(first).to_have_text("Ask AI about B2:B4")
        expect(first).to_be_focused()
        page.keyboard.press("Enter")

        panel = framed.get_by_role("complementary", name="Assistant")
        box = panel.get_by_role("textbox", name="Ask the assistant")
        expect(box).to_have_value("About Sheet1!B2:B4: ")
        expect(box).to_be_focused()
        page.keyboard.type("what is their sum? Answer with the number.")
        page.keyboard.press("Enter")
        expect(panel.locator(".sheet-ai-turn").first).to_contain_text(
            "About Sheet1!B2:B4: what is their sum? Answer with the number."
        )
        reply = _ended(panel, 0)
        expect(reply.locator(".sheet-ai-answer")).to_contain_text("15")
        expect(reply.locator(".sheet-ai-meta")).to_contain_text(MODEL)
        # A question changes nothing: no draft waits.
        expect(panel.get_by_role("region", name="Changes that wait for your review")).to_be_hidden()
    finally:
        context.close()

# Author: Koushik Sen (ksen@berkeley.edu)
# ruff: noqa: F811  (the module fixtures are imported and used by parameter name)
"""AI in the cells of KISS Sheets with a real model (``web/sheets-ai-cells*.js`` of the office).

As in ``test_office_ai.py``: a live daemon serves the real Sorcar page to Chromium, the page
frames a real ``kiss-office`` behind a real ``kiss-relay`` (``OFFICE_BIN_DIR``), and what the
spreadsheet asks goes over the AI bridge to ``claude-haiku-5-5``.  Nothing is mocked.  A user
makes a spreadsheet in the Drive and works in it with the keyboard, the menus and the palette;
the tests read what the cells show.  The prompts are a line each and their answers are facts
that no model gets wrong (the days of a week, the capital of France), so that an assertion on
an answer is an assertion on the page, not on the model.  A run of the module asks the model
about a dozen times, takes half a minute and costs less than a tenth of a cent ($0.0005 on
2026-12-17).

What the scenarios of the office itself cover without a model (``singularity/office/tests/
scenarios/test_sheets_ai_cells*.py``) is not repeated here: states, limits, failures, undo,
several editors, viewers, sizes and colours.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from playwright.sync_api import Frame, Page, expect

from kiss.tests.conftest import requires_anthropic_api_key
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_office_ai import (
    MODEL,
    _carried,
    _chats_settle_at,
    _listen,
    _open_office,
    _spent,
    _until,
)
from kiss.tests.webapp.test_office_tab import (
    BIN,
    login,  # noqa: F401  (fixture of ``office``)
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

# Whether the open workbook has nothing under way: saved, calculated, painted.
IDLE = "Boolean(window.OfficeSheets) && OfficeSheets.idle()"
# How far the questions of the AI cells are, and what the session spent on them.
PUMP = "OfficeSheets.commands.context().aiCells.state()"
# What the dialog "Import a table" is at.
IMPORT = "OfficeSheets.commands.context().aiImport.state()"
# What a cell of the shown sheet shows, and what it holds as its user typed it.
CELL = """([r, c]) => {
  const ctx = OfficeSheets.commands.context();
  const cell = ctx.query('cell', { sheet: ctx.sheet, r, c });
  return { text: cell.text, edit: cell.edit };
}"""
# A table as a page shows it: what the import reads from its picture.
TABLE = """<table style="font: 28px sans-serif; border-collapse: collapse; background: white">
  <tr><th>Item</th><th>Qty</th><th>Price</th></tr>
  <tr><td>Pen</td><td>3</td><td>1.50</td></tr>
  <tr><td>Book</td><td>2</td><td>12.00</td></tr>
</table>
<style>td, th { border: 2px solid black; padding: 10px 28px; color: black }</style>"""


def _new_sheet(
    browser, harness: ExplorerHarness, office: str, name: str
) -> tuple[Any, Page, Frame]:
    """Open the Office tab and make the spreadsheet *name* in its Drive, as a user does.

    Returns the browser context, the Sorcar page and the office's frame, with the new
    spreadsheet open and the keyboard in its cell A1.
    """
    context, page, framed = _open_office(browser, harness, office)
    try:
        framed.get_by_role("button", name="New", exact=True).click()
        framed.get_by_role("menuitem", name="New spreadsheet", exact=True).click()
        named = framed.get_by_role("dialog", name="New spreadsheet")
        named.get_by_role("textbox", name="Name").fill(name)
        page.keyboard.press("Enter")
        _until(framed, IDLE)
    except BaseException:  # the caller gets no context to close
        context.close()
        raise
    return context, page, framed


def _enter(page: Page, framed: Frame, *texts: str) -> None:
    """Type each of *texts* into the active cell and press Enter, which goes one cell down."""
    for text in texts:
        page.keyboard.type(text)
        page.keyboard.press("Enter")
    _until(framed, IDLE)


def _click(page: Page, framed: Frame, a1: str) -> None:
    """Click the middle of the cell *a1*."""
    box = framed.get_by_role("gridcell", name=a1, exact=True).bounding_box()
    assert box, f"{a1} is not in the window"
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)


def _cell(framed: Frame, a1: str) -> dict[str, str]:
    """What the cell *a1* shows (``text``) and holds (``edit``), once the workbook is idle."""
    _until(framed, IDLE)
    cell: dict[str, str] = framed.evaluate(CELL, [int(a1[1:]) - 1, ord(a1[0]) - ord("A")])
    return cell


def _shown(framed: Frame, *cells: str) -> list[str]:
    """What each of *cells* shows."""
    return [_cell(framed, a1)["text"] for a1 in cells]


def _answered(framed: Frame, cells: int) -> dict[str, Any]:
    """Wait until *cells* AI cells have their answer and no question is open; the pump's state."""
    _until(
        framed,
        f"(() => {{ const now = {PUMP};"
        f" return now.counts.done === {cells} && now.queued + now.running === 0; }})()",
    )
    state: dict[str, Any] = framed.evaluate(PUMP)
    return state


def _palette(page: Page, title: str) -> None:
    """Run the command *title* from the palette, with the keyboard alone."""
    page.keyboard.press("Control+k")
    page.keyboard.type(title)
    page.keyboard.press("Enter")


def _menu(framed: Frame, *path: str) -> None:
    """Choose from the menu bar as a user does: the menu ``path[0]``, then each item below it.

    The office is narrow inside the Sorcar page, and its bar folds the menus that do not fit
    into "More menus": a menu that is not in the bar is opened from there.  (The window of
    these tests has one size, so the other case, a bar that shows the menu, does not occur
    here; the scenarios of the office choose from a wide bar.)
    """
    bar = framed.get_by_role("menubar")
    if not bar.get_by_role("menuitem", name=path[0], exact=True).is_visible():
        bar.get_by_role("menuitem", name="More menus", exact=True).click()
    for name in path:
        framed.get_by_role("menuitem", name=name, exact=True).click()


def _choose(page: Page, framed: Frame, name: str, kind: str, content: bytes) -> None:
    """Open "Import a table" and choose a file there, in the browser's own dialog."""
    _palette(page, "Import a table from a PDF or an image")
    box = framed.get_by_role("dialog", name="Import a table")
    with page.expect_file_chooser() as chooser:
        box.get_by_role("button", name="Choose a file").click()
    chooser.value.set_files({"name": name, "mimeType": kind, "buffer": content})


def test_cells_are_answered_typed_kept_and_charged(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``=AI()`` and ``=GOOGLETRANSLATE()`` get their answers from the user's model: a number
    is a number and a yes is TRUE, the chip says what the session cost and that is what the
    daemon charged, the model the user picks for cells is asked by its name, and a page that
    opens the file later shows the answers without asking anything."""
    monkeypatch.setenv("KISS_MODEL", MODEL)  # the user's default: "Sorcar's choice" in the chip
    before = _spent(harness)
    context, page, framed = _new_sheet(browser, harness, office, "Answers")
    try:
        _enter(
            page,
            framed,
            '=AI("How many days does a week have?")',
            '=AI("The capital of France, in one word.")',
            '=GOOGLETRANSLATE("good morning", "en", "fr")',
            "=ISNUMBER(A1)",
        )
        state = _answered(framed, 3)
        week, capital, morning, number = _shown(framed, "A1", "A2", "A3", "A4")
        assert (week, number) == ("7", "TRUE")
        assert capital.strip(". ").lower() == "paris"
        assert "bonjour" in morning.lower()
        # Equal functions go out together: at most one call for each cell, and one per function
        # when the three cells were in before the first call left.
        assert state["spent"]["answers"] == 3 and state["spent"]["calls"] in (2, 3)

        framed.get_by_role("button", name="AI in cells: every answer is in.").click()
        box = framed.get_by_role("dialog", name="AI in cells")
        line = re.fullmatch(
            r"This session: (\d) calls, 3 answers, \$(0\.\d{4})",
            box.locator(".sheet-aicells-spent").text_content() or "",
        )
        assert line and int(line[1]) == state["spent"]["calls"]
        assert _chats_settle_at(0)
        charged = _spent(harness)["cost"] - before["cost"]
        assert charged > 0 and state["spent"]["cost"] == pytest.approx(charged)
        assert float(line[2]) == pytest.approx(charged, abs=0.00006)

        picker = box.get_by_role("combobox", name="Model for AI cells")
        expect(picker.locator("option").first).to_have_text(f"Sorcar's choice ({MODEL})")
        picker.select_option(MODEL)
        page.keyboard.press("Escape")
        expect(box).to_be_hidden()
        _click(page, framed, "B1")
        _enter(page, framed, '=AI("Is 3 greater than 2?")')
        state = _answered(framed, 4)
        assert _shown(framed, "B1") == ["TRUE"]
        assert state["spent"]["answers"] == 4
        framed.get_by_role("button", name="AI in cells: every answer is in.").click()
        expect(picker).to_have_value(MODEL)
        assert _chats_settle_at(0)
        paid = _spent(harness)
        assert paid["cost"] - before["cost"] == pytest.approx(state["spent"]["cost"])

        other, _, fresh = _open_office(browser, harness, office)
        try:
            fresh.get_by_role("grid", name="Files").get_by_text("Answers", exact=True).dblclick()
            _until(fresh, IDLE)
            assert _shown(fresh, "A1", "A2", "A3", "A4", "B1") == [
                week,
                capital,
                morning,
                "TRUE",
                "TRUE",
            ]
            later = fresh.evaluate(PUMP)
            assert later["counts"] == {"waiting": 0, "failed": 0, "done": 4}
            assert later["queued"] + later["running"] == 0 and later["spent"]["calls"] == 0
            assert _chats_settle_at(0) and _spent(harness) == paid
        finally:
            other.close()
    finally:
        context.close()


def test_a_prompt_fills_a_column_from_the_cells_of_each_row(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'Fill with AI' writes one formula per row; the model reads the names of the columns
    with the cells of the row, the three rows go out as one call, and one Undo takes the
    fill back."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _new_sheet(browser, harness, office, "Cities")
    try:
        _enter(page, framed, "City", "Paris", "Tokyo", "Cairo")
        _click(page, framed, "B2")
        _menu(framed, "Tools", "AI", "Fill with AI")
        box = framed.get_by_role("dialog", name="Fill with AI")
        expect(box.get_by_role("status")).to_contain_text("Fills 3 cells of B2:B4.")
        page.keyboard.type("The country, in English.")
        page.keyboard.press("Control+Enter")
        expect(box).to_be_hidden()
        state = _answered(framed, 3)
        assert _shown(framed, "B2", "B3", "B4") == ["France", "Japan", "Egypt"]
        assert _cell(framed, "B3")["edit"] == '=AI("The country, in English.", $A$1, $A3)'
        assert state["spent"]["calls"] == 1 and state["spent"]["answers"] == 3

        page.keyboard.press("Control+z")
        assert _shown(framed, "B2", "B3", "B4") == ["", "", ""]
    finally:
        context.close()


def test_stop_ends_the_call_that_runs(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop in the chip ends the model's work in the daemon, not only the wait of the page; the
    cell then waits for "Generate"."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _new_sheet(browser, harness, office, "Stopped")
    try:
        _enter(page, framed, '=AI("Write a story of 3000 words about a river.")')
        _until(framed, f"{PUMP}.running === 1")
        assert _chats_settle_at(1)
        framed.get_by_role("button", name="AI in cells: 0 of 1 question answered.").click()
        box = framed.get_by_role("dialog", name="AI in cells")
        box.get_by_role("button", name="Stop").click()
        _until(framed, f"{PUMP}.running === 0")
        assert _chats_settle_at(0)
        state = framed.evaluate(PUMP)
        assert state["counts"] == {"waiting": 1, "failed": 0, "done": 0}
        assert state["spent"]["answers"] == 0
        assert _shown(framed, "A1") == ["Loading..."]
        expect(box.get_by_role("button", name="Generate")).to_be_visible()
        expect(
            framed.get_by_role("button", name="AI in cells: 1 cell waits for an answer.")
        ).to_be_visible()
    finally:
        context.close()


def test_words_after_the_equals_sign_become_a_formula(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plain words typed after ``=`` get a formula under the editor, with what it would show;
    Tab takes it and Enter commits it: the cell holds a formula, never a typed-in value.  A
    formula that the sheet reads by itself (``=TRUE + FALSE``) asks no model."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _new_sheet(browser, harness, office, "Words")
    try:
        _enter(page, framed, "10", "20", "30")
        _click(page, framed, "B1")
        page.keyboard.type("=add up the numbers in A1 to A3")
        offer = framed.get_by_role("button", name=re.compile("^Use the formula ="))
        offer.wait_for(timeout=60000)
        expect(offer).to_contain_text("Shows\u00a060")
        page.keyboard.press("Tab")
        expect(offer).to_be_hidden()
        page.keyboard.press("Enter")
        total = _cell(framed, "B1")
        assert total["text"] == "60"
        assert total["edit"].startswith("=") and "add up" not in total["edit"]
        _click(page, framed, "A2")
        _enter(page, framed, "25")
        assert _shown(framed, "B1") == ["65"]  # a formula: it follows its cells

        _click(page, framed, "C1")
        _listen(page, framed)
        page.keyboard.type("=TRUE + FALSE")  # a formula of the sheet's own: no model is asked
        page.wait_for_timeout(1500)  # twice the rest after which words get a suggestion
        expect(framed.locator(".sheet-aicells-ghost")).to_be_hidden()
        page.keyboard.press("Enter")
        assert _shown(framed, "C1") == ["1"]
        assert _carried(page, framed) == ([], [])  # no chat was asked for, none answered
    finally:
        context.close()


def test_a_formula_is_explained_in_words(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'Explain formula' lists what the formula reads, from the workbook itself, and says in
    the model's words what it does."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _new_sheet(browser, harness, office, "Explained")
    try:
        _enter(page, framed, "10", "20", "30")
        _click(page, framed, "B1")
        _enter(page, framed, "=SUM(A1:A3)*2")
        _click(page, framed, "B1")
        _palette(page, "Explain formula")
        box = framed.get_by_role("dialog", name="Explain \u00b7 B1")
        expect(box.locator(".sheet-aicells-reads-list")).to_contain_text("A1:A3")
        words = box.locator(".sheet-aicells-words")
        expect(words).not_to_have_attribute("aria-busy", "true", timeout=60000)
        said = (words.text_content() or "").lower()
        assert "in short:" in said
        # Both things the formula does are named, in whatever form of the verb; the numbers
        # of the steps ("2.") are not the two of "times two".
        told = re.sub(r"(?m)^\s*\d+[.)]\s*", "", said)
        sums = r"\b(sum(s|med|ming)?|add(s|ed|ing|ition)?|total(s|ed|led|ing|ling)?)\b"
        assert re.search(sums, told)
        assert re.search(r"\b(doubl\w*|twice|two|2|times|multipl\w*)\b", told)
    finally:
        context.close()


def test_an_error_gets_a_fix_that_the_sheet_has_tried(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'Fix error' proposes another formula for the cell, says what the cell will show with
    it (tried on a copy of the workbook), and writes it as one step of Undo."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _new_sheet(browser, harness, office, "Fixed")
    try:
        _enter(page, framed, "10", "0")
        _click(page, framed, "B1")
        _enter(page, framed, "=A1/A2")
        assert _shown(framed, "B1") == ["#DIV/0!"]
        _click(page, framed, "B1")
        _palette(page, "Fix error")
        box = framed.get_by_role("dialog", name="Fix \u00b7 B1")
        apply = box.get_by_role("button", name="Apply to B1")
        apply.wait_for(timeout=60000)
        told = box.get_by_role("status").text_content() or ""
        promised = re.fullmatch(r"B1 will show (.+)", told)
        assert promised and not promised[1].startswith("#")
        apply.click()
        expect(box).to_be_hidden()
        fixed = _cell(framed, "B1")
        assert fixed["edit"].startswith("=") and fixed["edit"] != "=A1/A2"
        assert fixed["text"] == ("" if promised[1] == "nothing" else promised[1])

        page.keyboard.press("Control+z")
        assert _cell(framed, "B1") == {"text": "#DIV/0!", "edit": "=A1/A2"}
    finally:
        context.close()


def test_a_table_in_a_picture_is_read_into_the_sheet(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'Import a table' sends the picture to a model that sees, shows the table it read and
    puts it into the sheet as values: the numbers are numbers."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _new_sheet(browser, harness, office, "Imported")
    try:
        drawn = context.new_page()
        drawn.set_content(TABLE)
        picture = drawn.locator("table").screenshot()
        drawn.close()
        _choose(page, framed, "prices.png", "image/png", picture)
        _until(framed, f"{IMPORT}.phase === 'read'")
        box = framed.get_by_role("dialog", name="Import a table")
        read = framed.evaluate(IMPORT)
        assert (read["rows"], read["cols"]) == (3, 3)
        box.get_by_role("button", name="Insert").click()
        expect(box).to_be_hidden()
        shown = _shown(framed, "A1", "B1", "C1", "A2", "A3", "B2", "C2", "B3", "C3")
        assert shown[:5] == ["Item", "Qty", "Price", "Pen", "Book"]
        # 1.50 may come as a number or as the text "1.50": the cell holds 1.5 either way
        assert [float(text) for text in shown[5:]] == [3, 1.5, 2, 12]
        _click(page, framed, "C1")
        page.keyboard.press("ArrowRight")
        _enter(page, framed, "=SUM(B2:C3)")
        assert _shown(framed, "D1") == ["18.5"]
    finally:
        context.close()


def test_a_table_in_a_pdf_is_read_into_the_sheet(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A PDF goes to the model as the file it is (the bridge passes a user's PDF): the table
    on its page is read and put into the sheet as values, as the table of a picture is."""
    monkeypatch.setenv("KISS_MODEL", MODEL)
    context, page, framed = _new_sheet(browser, harness, office, "Report")
    try:
        drawn = context.new_page()
        drawn.set_content(TABLE)
        printed = drawn.pdf()
        drawn.close()
        _choose(page, framed, "prices.pdf", "application/pdf", printed)
        _until(framed, f"{IMPORT}.phase === 'read'")
        box = framed.get_by_role("dialog", name="Import a table")
        read = framed.evaluate(IMPORT)
        assert (read["rows"], read["cols"]) == (3, 3)
        box.get_by_role("button", name="Insert").click()
        expect(box).to_be_hidden()
        shown = _shown(framed, "A1", "B1", "C1", "A2", "A3", "B2", "C2", "B3", "C3")
        assert shown[:5] == ["Item", "Qty", "Price", "Pen", "Book"]
        assert [float(text) for text in shown[5:]] == [3, 1.5, 2, 12]
    finally:
        context.close()

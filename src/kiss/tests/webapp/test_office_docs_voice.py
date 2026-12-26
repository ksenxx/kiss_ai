# Author: Koushik Sen (ksen@berkeley.edu)
# ruff: noqa: F811  (the module fixtures are imported and used by parameter name)
"""Voice typing of KISS Docs end to end: what is said to a document is written down by Sorcar.

In a frame of KISS Sorcar the voice typing of the document editor (``voice`` in
``singularity/office/web/docs-tools.js``) hears the microphone of the office's page
(``Office.ai.listen`` of ``ai.js``) and has every utterance written down by the speech-to-text
of the user's Sorcar, as the speaker notes of KISS Slides do (``test_office_voice.py``, whose
setting this module takes over): a live daemon serves the real Sorcar page to a Chromium whose
microphone is a sound file of the test, the page frames a real ``kiss-office --capture``
behind a real ``kiss-relay`` (``OFFICE_BIN_DIR``), and the two models of the speech-to-text
are the scripted local server of that module (``Scribe``), so nothing leaves the machine and
no key is needed.  Nothing is mocked.  A browser whose user has not answered the question for
the microphone yet is Chromium with that question held back in the office's page (``WAITS``):
a headless browser answers it at once.

What the voice typing makes of words that were heard (signs and breaks by their names, the
commands, a field that has the keyboard), and the office that stands alone and asks the
speech recognition of the browser, is in ``singularity/office/tests/test_ui_docs_tools.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Frame, Locator, Page, expect

from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_office_ai import _open_office, _until
from kiss.tests.webapp.test_office_docs_ai import EDITOR, TEA, WORDS, _document
from kiss.tests.webapp.test_office_tab import (
    BIN,
    login,  # noqa: F401  (fixture of ``office``)
    office,  # noqa: F401  (fixture used by param name)
    office_behind_relay,
)
from kiss.tests.webapp.test_office_voice import (
    ASKS_SEEN,
    DID_NOT_ANSWER,
    ENDS_SEEN,
    HINDI,
    Scribe,
    _sounds,
    _told,
    _wait,
    browser,  # noqa: F401  (module fixture used by param name)
    microphone,  # noqa: F401  (fixture of ``browser``)
    scribe,  # noqa: F401  (fixture used by param name)
)
from kiss.tests.webapp.test_office_voice import _say as _spoken

pytestmark = [
    pytest.mark.skipif(
        not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries"
    ),
]

# Has the question of the office's page for the microphone wait until `window.give()` is
# called, as it waits in a browser whose user has not answered it yet.
WAITS = """() => {
  const ask = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
  navigator.mediaDevices.getUserMedia = async (what) => {
    await new Promise((given) => { window.give = given; });
    return ask(what);
  };
}"""
# Keeps the tracks of every microphone that the browser hands the office's page, in
# `window.given`.
HANDED = """() => {
  const ask = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
  window.given = [];
  navigator.mediaDevices.getUserMedia = async (what) => {
    const stream = await ask(what);
    window.given.push(...stream.getTracks());
    return stream;
  };
}"""
OFF = (
    "Voice typing is switched off on this office. Its administrator can switch it on with "
    "--capture."
)
NOT_YET = "The browser does not listen yet. Allow the microphone where it asks for it."


@pytest.fixture
def hearing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, login: Path) -> Iterator[str]:
    """A real office behind a real relay whose pages may hear the microphone (``--capture``);
    its URL."""
    with office_behind_relay(tmp_path, monkeypatch, login, "--capture") as url:
        yield url


def _voice(page: Page, framed: Frame) -> tuple[Locator, Locator]:
    """Start the voice typing with its keys; its box and the line of the box that says how it
    goes."""
    page.keyboard.press("Control+Shift+S")
    box = framed.get_by_role("region", name="Voice typing")
    expect(box).to_be_visible()
    return box, box.get_by_role("status")


def test_a_document_is_typed_by_voice_with_the_speech_to_text_of_sorcar(
    browser: Any, harness: ExplorerHarness, hearing: str, scribe: list[dict[str, Any]]
) -> None:
    """Ctrl+Shift+S has the page hear its microphone, and the speech-to-text of KISS Sorcar
    writes down every utterance: its words are typed where the caret is, in the script they
    were said in, set off from the words before; a break that is said by its name in English
    is made, and the keyboard writes on meanwhile.  There is no language to choose.  A press
    on the microphone ends the listening, and what was said until then is still written.  A
    speech-to-text that does not answer ends it too: the box says so, and how to go on."""
    context, page, framed = _open_office(browser, harness, hearing)
    try:
        Scribe.lines = []  # the test says what is heard, sound by sound
        _document(page, framed, TEA)
        page.evaluate(ASKS_SEEN)  # the sounds asked and answered from now on, for `_told`
        framed.evaluate(ENDS_SEEN)
        box, note = _voice(page, framed)
        expect(note).to_have_text("Listening\u2026")
        mic = box.get_by_role("button", name="Stop listening")
        expect(mic).to_have_attribute("aria-pressed", "true")
        expect(box.get_by_role("combobox", name="Language you speak")).to_be_hidden()
        _spoken("hello world")
        _wait(framed, WORDS, [f"{TEA} Hello world"])
        _spoken(HINDI, "hi")
        _wait(framed, WORDS, [f"{TEA} Hello world {HINDI}"])
        _spoken("new paragraph")
        _spoken("second line", "")  # the speech-to-text names no language: the document's
        _wait(framed, WORDS, [f"{TEA} Hello world {HINDI}", "Second line"])
        page.keyboard.type(", typed")  # the keyboard writes on
        _sounds(scribe, len(Scribe.lines) + 1)  # an utterance waits to be written down
        mic.click()  # a press on the microphone ends the listening,
        expect(note).to_have_text("Click the microphone and speak.")
        again = box.get_by_role("button", name="Click to speak")
        expect(again).to_have_attribute("aria-pressed", "false")
        _spoken("and the rest")  # and what was said until then is still written
        _wait(framed, f"{WORDS}[1]", "Second line, typed and the rest")
        _told(page, framed, scribe)
        again.click()
        expect(note).to_have_text("Listening\u2026")
        Scribe.down.set()  # the speech-to-text does not answer: the box says so
        expect(note).to_have_text(f"{DID_NOT_ANSWER} Click the microphone to try again.")
        expect(again).to_have_attribute("aria-pressed", "false")
    finally:
        context.close()


def test_voice_typing_says_what_keeps_it_from_listening(
    browser: Any, harness: ExplorerHarness, office: str, scribe: list[dict[str, Any]]
) -> None:
    """An office that does not let its pages hear the microphone (no ``--capture``) says so
    in the box of the voice typing, in a KISS Sorcar too, and asks nobody for a microphone."""
    context, page, framed = _open_office(browser, harness, office)
    try:
        _document(page, framed, TEA)
        box, note = _voice(page, framed)
        expect(note).to_have_text(OFF)
        mic = box.get_by_role("button", name="Click to speak")
        expect(mic).to_have_attribute("aria-pressed", "false")
        assert scribe == []
    finally:
        context.close()


def test_a_browser_whose_user_has_not_answered_for_the_microphone_is_waited_for(
    browser: Any, harness: ExplorerHarness, hearing: str, scribe: list[dict[str, Any]]
) -> None:
    """The browser asks its user for the microphone and the user takes a while: the box says
    that the browser does not listen yet and where to allow it, without a word about a
    service of the browser, which a KISS Sorcar does not need.  Once the microphone is given,
    the editor listens and writes."""
    context, page, framed = _open_office(browser, harness, hearing)
    try:
        Scribe.lines = []
        _document(page, framed, TEA)
        framed.evaluate(WAITS)
        _, note = _voice(page, framed)
        expect(note).to_have_text("Getting the microphone\u2026")
        expect(note).to_have_text(NOT_YET, timeout=15000)
        framed.evaluate("window.give()")
        expect(note).to_have_text("Listening\u2026")
        _spoken("at last")
        _wait(framed, WORDS, [f"{TEA} At last"])
    finally:
        context.close()


def test_a_document_that_is_left_gives_the_microphone_back_and_takes_no_late_words(
    browser: Any, harness: ExplorerHarness, hearing: str, scribe: list[dict[str, Any]]
) -> None:
    """The user leaves the document while it listens: the page gives the microphone back at
    once, and what was said and not written down yet is given up.  So are the last words of a
    listening that the user stopped before leaving: the speech-to-text writes them down when
    the document is closed, and they are typed nowhere, whatever has the keyboard by then."""
    context, page, framed = _open_office(browser, harness, hearing)
    try:
        Scribe.lines = []
        _document(page, framed, TEA)
        page.evaluate(ASKS_SEEN)  # the sounds asked and answered from now on, for `_told`
        framed.evaluate(ENDS_SEEN)
        framed.evaluate(HANDED)
        _, note = _voice(page, framed)
        expect(note).to_have_text("Listening\u2026")
        _sounds(scribe, 1)  # an utterance waits to be written down
        framed.get_by_role("button", name="Back").click()
        _wait(framed, "window.given.map((track) => track.readyState)", ["ended"])
        _told(page, framed, scribe, "never written")
        files = framed.get_by_role("grid", name="Files").get_by_role("row")
        files.filter(has=framed.get_by_text("Tea", exact=True)).dblclick()
        _until(framed, EDITOR)
        assert framed.evaluate(WORDS) == [TEA]
        box, note = _voice(page, framed)
        expect(note).to_have_text("Listening\u2026")
        _sounds(scribe, len(Scribe.lines) + 1)  # an utterance waits to be written down
        box.get_by_role("button", name="Stop listening").click()
        expect(note).to_have_text("Click the microphone and speak.")
        framed.get_by_role("button", name="Back").click()
        search = framed.get_by_role("searchbox", name="Search in Drive")
        search.click()
        _told(page, framed, scribe, "late words")
        expect(search).to_have_value("")
        files.filter(has=framed.get_by_text("Tea", exact=True)).dblclick()
        _until(framed, EDITOR)
        assert framed.evaluate(WORDS) == [TEA]
    finally:
        context.close()

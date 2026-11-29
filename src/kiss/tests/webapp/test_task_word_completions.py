# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` and `browser` module fixtures are imported
#   and used by parameter name)
"""E2E test in a real browser: a word of an earlier task completes the word being typed.

The daemon offers the words and symbols of the tasks the user ran so far
as completions of type ``word``.  The popup over the text box lists them
under "From your tasks", each with an icon, and accepting one replaces
the letters of it typed so far.  The daemon reads the history on a
background thread, so a task's words are offered a moment after it is
stored: the test types once the daemon's lookup has them.

Real ``RemoteAccessServer`` with a history database of its own + headless
Chromium.  ``test/fast_complete_picker.test.js`` covers the popup's
groups, icons and splicing branch by branch, and
``tests/server/test_prompt_vocabulary.py`` what the daemon offers.
"""

from __future__ import annotations

from kiss.agents.sorcar import persistence
from kiss.server.prompt_vocabulary import vocabulary_matches
from kiss.tests.conftest import wait_for
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_workspace_sections import (
    _open_page,
    browser,  # noqa: F401  (module fixture used by param name)
)

_WORD = "zebrafishTokenizer"
# The popup's entry for a word: the heading of its group and whether it
# has an icon; null while the popup does not list the word.
_ENTRY_JS = """
word => {
  const item = Array.from(document.querySelectorAll('#autocomplete .ac-item'))
    .find(el => el.dataset.text === word);
  if (!item) return null;
  let heading = item.previousElementSibling;
  while (heading && !heading.classList.contains('ac-section')) {
    heading = heading.previousElementSibling;
  }
  return {
    heading: heading ? heading.textContent : '',
    icon: item.querySelectorAll('.ac-icon svg').length,
  };
}
"""


def test_a_word_of_an_earlier_task_is_listed_under_from_your_tasks_and_completes_the_word(
    browser, harness,
):
    persistence._add_task(
        f"refactor the {_WORD} before the release",
        "chat-earlier",
        {"work_dir": str(harness.work_dir)},
    )
    assert wait_for(lambda: vocabulary_matches("rename zebraf", 20) == [_WORD])
    context, page, _ = _open_page(browser, harness)
    try:
        page.click("#task-input")
        page.keyboard.type("rename zebraf")
        item = page.locator(f"#autocomplete .ac-item[data-text='{_WORD}']")
        item.wait_for(state="visible", timeout=30000)
        assert page.evaluate(_ENTRY_JS, _WORD) == {"heading": "From your tasks", "icon": 1}
        item.click()
        assert page.input_value("#task-input") == f"rename {_WORD} "
        assert page.is_hidden("#autocomplete")
    finally:
        context.close()

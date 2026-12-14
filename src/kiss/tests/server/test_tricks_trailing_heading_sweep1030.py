# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: a promptlet whose last line is a bare ``##`` is refused.

The Inject promptlet panel's Add and edit buttons store the trimmed
body as a ``## Trick`` section of a real ``MY_INJECTION.md``
(``KISS_HOME`` pinned to a temp dir).  The reader splits sections at
every line that starts with ``##`` and whitespace, a newline included,
so a body ending in ``\\n## `` (trimmed to ``\\n##``) used to be stored
and read back cut short, the ``##`` left behind as an empty section.
It is refused like any other ``##`` heading line; a ``###`` line, which
the reader does not split at, is still stored as typed.
"""

from __future__ import annotations

from kiss.server import tricks
from kiss.tests.server.test_tricks_add_promptlet import _TricksHome

_HEADING_ERROR = "Promptlet must not contain a line starting with '## '"


class TestTrailingHeadingLine(_TricksHome):
    """A bare ``##`` last line is a heading the reader would split at."""

    def test_add_refuses_a_body_ending_in_a_bare_heading(self) -> None:
        self.assertEqual(
            tricks.append_my_injection_trick("Check the docs\n## "), _HEADING_ERROR,
        )
        self.assertFalse(self.user_file.exists())
        self.assertNotIn("Check the docs", tricks.read_tricks_data()["tricks"])

    def test_edit_refuses_a_body_ending_in_a_bare_heading(self) -> None:
        self.assertIsNone(tricks.append_my_injection_trick("Write tests first."))
        before = self.user_text()
        self.assertEqual(
            tricks.edit_my_injection_trick("Write tests first.", "Check the docs\n##"),
            _HEADING_ERROR,
        )
        self.assertEqual(self.user_text(), before)

    def test_a_deeper_heading_line_is_stored_as_typed(self) -> None:
        self.assertIsNone(tricks.append_my_injection_trick("Check the docs\n###"))
        self.assertIn("Check the docs\n###", tricks.read_tricks_data()["tricks"])


class TestStoredTrailingHeadingLine(_TricksHome):
    """A stored promptlet that ends the file with a bare ``##`` keeps that line.

    A hand-edited file may end in ``##`` without a newline, which the
    reader shows as the last promptlet's last line.  An add or a delete
    of another promptlet puts a newline behind it: stored as it was, the
    line would become a heading and the promptlet be cut short.
    """

    def _mine(self) -> list[str]:
        data = tricks.read_tricks_data()
        return data["tricks"][: data["userCount"]]

    def test_add_then_delete_of_another_promptlet_keeps_it(self) -> None:
        self.user_file.write_text("## Trick\n\nKeep\n##", encoding="utf-8")
        self.assertEqual(self._mine(), ["Keep\n##"])
        self.assertIsNone(tricks.append_my_injection_trick("Keep"))
        self.assertEqual(self._mine(), ["Keep\n##", "Keep"])
        self.assertIsNone(tricks.delete_my_injection_trick("Keep"))
        self.assertEqual(self._mine(), ["Keep\n##"])

    def test_delete_of_an_earlier_promptlet_keeps_it(self) -> None:
        self.user_file.write_text("## Trick\nDelete\n\n## Trick\nKeep\n##", encoding="utf-8")
        self.assertIsNone(tricks.delete_my_injection_trick("Delete"))
        self.assertEqual(self._mine(), ["Keep\n##"])
        self.assertIsNone(tricks.delete_my_injection_trick("Keep\n##"))
        self.assertEqual(self._mine(), [])

    def test_text_no_newline_is_put_behind_keeps_its_bytes(self) -> None:
        # An edit of an earlier promptlet adds no newline at the end of the file.
        for last in ("## Trick\nKeep\n##", "## Notes\nKeep\n##"):
            self.user_file.write_text(f"## Trick\nOld\n\n{last}", encoding="utf-8")
            self.assertIsNone(tricks.edit_my_injection_trick("Old", "New"))
            self.assertTrue(self.user_text().endswith(f"\n{last}"), self.user_text())
        # A section that is no promptlet has no body to keep: an add spells it as it was.
        self.assertIsNone(tricks.append_my_injection_trick("Added"))
        self.assertIn(f"\n{last}\n\n## Trick\n", self.user_text())
        self.assertEqual(self._mine(), ["New", "Added"])

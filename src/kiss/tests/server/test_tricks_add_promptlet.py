# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end tests for the Inject promptlet panel's Add button backend.

Covers :func:`kiss.server.tricks.append_my_injection_trick` against a
real ``MY_INJECTION.md`` (``KISS_HOME`` pinned to a temp dir) and the
daemon's ``addTrick`` command handler in ``kiss.server.commands``,
including its catalog entry in ``kiss.server.sorcar.API`` and the
``tricksData`` / ``error`` events it answers with.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
import stat
import threading
import time
import unittest
from typing import Any

from kiss.core.file_lock import exclusive_file_lock
from kiss.server import tricks
from kiss.server.commands import _CommandsMixin, broadcast_to_conn
from kiss.server.sorcar import API, validate_command
from kiss.tests.conftest import is_root, posix_only
from kiss.tests.server.conftest import EntryGate
from kiss.tests.server.promptlet_harness import (
    TricksCommandHome,
    TricksEndpoint,
    TricksHome,
    queued_on_publish_lock,
)


def _edit_in_sibling(home: str, op: str, start: Any) -> None:
    """One sibling process's 30 edits of the file in *home*, begun together with the others'."""
    os.environ["KISS_HOME"] = home  # importing this module pinned the child's own
    start.wait(60)
    for i in range(30):
        if op == "edit":
            tricks.edit_my_injection_trick(f"edit {i}", f"edited {i}")
        elif op == "delete":
            tricks.delete_my_injection_trick(f"delete {i}")
        else:
            tricks.append_my_injection_trick(f"{op} {i}")


def _reap(siblings: list[Any], start: Any) -> None:
    """End every started sibling of *siblings* and release its handles.

    Survivors are terminated, then killed; none is left for the
    interpreter's exit to wait on, nor waiting at the barrier *start*.
    """
    start.abort()
    for sibling in siblings:
        if sibling.is_alive():
            sibling.terminate()
            sibling.join(10)
        if sibling.is_alive():
            sibling.kill()
            sibling.join(10)
        sibling.close()


class TestAppendMyInjectionTrick(TricksHome):
    """The helper appends one ``## Trick`` section per call."""

    def test_seeds_missing_file_then_appends(self) -> None:
        self.assertFalse(self.user_file.exists())
        self.assertIsNone(tricks.append_my_injection_trick("  Be terse.  "))
        self.assertEqual(
            self.user_text(),
            tricks.DEFAULT_MY_INJECTION + "\n## Trick\n\nBe terse.\n",
        )
        self.assertEqual(
            tricks.read_tricks_data()["tricks"],
            [
                tricks.MY_INJECTION_DEFAULT_BODY,
                "Be terse.",
                "Bundled promptlet one.",
                "Bundled two.",
            ],
        )

    def test_appends_after_file_without_trailing_newline(self) -> None:
        self.user_file.write_text("## Trick\n\nFirst.", encoding="utf-8")
        self.assertIsNone(tricks.append_my_injection_trick("Second."))
        self.assertEqual(
            self.user_text(), "## Trick\n\nFirst.\n\n## Trick\n\nSecond.\n"
        )
        self.assertEqual(tricks.read_tricks_data()["tricks"][:2], ["First.", "Second."])

    def test_appends_to_empty_file(self) -> None:
        self.user_file.write_text("", encoding="utf-8")
        self.assertIsNone(tricks.append_my_injection_trick("Only one."))
        self.assertEqual(self.user_text(), "\n## Trick\n\nOnly one.\n")
        self.assertEqual(tricks.read_tricks_data()["tricks"][0], "Only one.")

    def test_multiline_body_survives_the_round_trip(self) -> None:
        body = "Line one.\nLine two with `code`."
        self.assertIsNone(tricks.append_my_injection_trick(body))
        self.assertIn(body, tricks.read_tricks_data()["tricks"])

    def test_rejects_empty_body_without_touching_file(self) -> None:
        self.assertEqual(
            tricks.append_my_injection_trick("   \n"),
            "Promptlet must not be empty",
        )
        self.assertFalse(self.user_file.exists())

    def test_rejects_body_that_starts_a_section(self) -> None:
        error = tricks.append_my_injection_trick("Do this.\n## Trick\nSneaky.")
        self.assertEqual(
            error, "Promptlet must not contain a line starting with '## '"
        )
        self.assertFalse(self.user_file.exists())

    def test_rejects_duplicate_of_existing_user_trick(self) -> None:
        self.assertIsNone(tricks.append_my_injection_trick("Twice."))
        before = self.user_text()
        self.assertEqual(
            tricks.append_my_injection_trick("Twice."),
            "That promptlet is already in ~/.kiss/MY_INJECTION.md",
        )
        self.assertEqual(self.user_text(), before)

    def test_crlf_body_is_the_same_trick_as_its_lf_twin(self) -> None:
        # Edit/delete already normalise CRLF; a Windows client's add must
        # not duplicate an existing LF section (nor store ``\r`` bytes).
        self.assertIsNone(tricks.append_my_injection_trick("Line one.\nLine two."))
        before = self.user_text()
        self.assertEqual(
            tricks.append_my_injection_trick("Line one.\r\nLine two.\r\n"),
            "That promptlet is already in ~/.kiss/MY_INJECTION.md",
        )
        self.assertEqual(self.user_text(), before)
        self.assertIsNone(tricks.append_my_injection_trick("Fresh.\r\nBody."))
        self.assertNotIn(b"\r", self.user_file.read_bytes())
        self.assertIn("Fresh.\nBody.", tricks.read_tricks_data()["tricks"])

    def test_every_line_break_the_reader_knows_is_stored_as_lf(self) -> None:
        # The file is read with universal newlines and its sections are
        # parsed with ``str.splitlines``: a lone CR or a form feed in a
        # stored body comes back as LF.  Stored raw, a heading behind a
        # lone CR became a section of its own on the next read (the rest
        # of the promptlet gone from the panel) and a retry was no
        # duplicate of what the first add listed.
        self.assertEqual(
            tricks.append_my_injection_trick("First line\r## Sneaky\rtail"),
            "Promptlet must not contain a line starting with '## '",
        )
        self.assertFalse(self.user_file.exists())
        self.assertIsNone(tricks.append_my_injection_trick("One\rTwo\x0cThree"))
        self.assertTrue(
            self.user_file.read_bytes().endswith(b"\n## Trick\n\nOne\nTwo\nThree\n")
        )
        self.assertIn("One\nTwo\nThree", tricks.read_tricks_data()["tricks"])
        self.assertEqual(
            tricks.append_my_injection_trick("One\rTwo\x0cThree"),
            "That promptlet is already in ~/.kiss/MY_INJECTION.md",
        )

    def test_markdown_escapes_round_trip_verbatim(self) -> None:
        # The reader strips CommonMark backslash escapes, so the writer
        # doubles the backslashes that would be stripped: the panel
        # shows exactly what was typed, and a retry is a duplicate.
        body = "Keep the escape \\* and the path C:\\dir\\.hidden literal"
        self.assertIsNone(tricks.append_my_injection_trick(body))
        self.assertIn(body, tricks.read_tricks_data()["tricks"])
        self.assertIn(
            "Keep the escape \\\\* and the path C:\\dir\\\\.hidden literal\n",
            self.user_text(),
        )
        self.assertEqual(
            tricks.append_my_injection_trick(body),
            "That promptlet is already in ~/.kiss/MY_INJECTION.md",
        )
        # A backslash before a non-escapable character is stored as is.
        self.assertIsNone(tricks.append_my_injection_trick("Say \\n here"))
        self.assertIn("\n## Trick\n\nSay \\n here\n", self.user_text())
        self.assertIn("Say \\n here", tricks.read_tricks_data()["tricks"])

    def test_concurrent_identical_adds_write_one_section(self) -> None:
        body = "Only once, please."
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(tricks.append_my_injection_trick, [body] * 8)
            )
        self.assertEqual(results.count(None), 1, results)
        self.assertEqual(
            [r for r in results if r is not None],
            ["That promptlet is already in ~/.kiss/MY_INJECTION.md"] * 7,
        )
        self.assertEqual(self.user_text().count(body), 1)

    def test_edits_of_sibling_processes_all_survive(self) -> None:
        """Processes sharing the brand home (two daemons) lose none of each other's edits.

        Two adders, an editor and a deleter start together, each rewriting
        the whole file from the text it read.  A lock that another process
        keeps costs the caller the bounded wait, not a hang.
        """
        for i in range(30):
            tricks.append_my_injection_trick(f"edit {i}")
            tricks.append_my_injection_trick(f"delete {i}")
        spawn = multiprocessing.get_context("spawn")
        ops = ("add", "also add", "edit", "delete")
        start = spawn.Barrier(len(ops))
        siblings: list[Any] = []
        self.addCleanup(_reap, siblings, start)
        for op in ops:
            sibling = spawn.Process(target=_edit_in_sibling, args=(str(self.kiss_dir), op, start))
            sibling.start()
            siblings.append(sibling)
        deadline = time.monotonic() + 120
        for sibling in siblings:
            sibling.join(max(0.0, deadline - time.monotonic()))
        self.assertEqual([sibling.exitcode for sibling in siblings], [0] * len(ops))
        self.assertCountEqual(
            tricks.read_tricks_data()["tricks"][1:-2],
            [f"{kind} {i}" for kind in ("add", "also add", "edited") for i in range(30)],
        )
        with exclusive_file_lock(self.user_file.with_suffix(".lock")):
            with self.assertRaises(TimeoutError):
                tricks.append_my_injection_trick("Too late.")

    def test_non_utf8_file_reports_error_without_writing(self) -> None:
        self.user_file.write_bytes(b"## Trick\n\n\xff\xfe broken\n")
        before = self.user_file.read_bytes()
        self.assertEqual(
            tricks.append_my_injection_trick("New."),
            "~/.kiss/MY_INJECTION.md is not UTF-8 text",
        )
        self.assertEqual(self.user_file.read_bytes(), before)

    def test_bundled_duplicate_is_still_added_to_user_file(self) -> None:
        # Only the user's own file is deduplicated: a copy of a bundled
        # trick is how a user pins it above the bundled list.
        self.assertIsNone(tricks.append_my_injection_trick("Bundled two."))
        self.assertEqual(tricks.read_tricks_data()["tricks"].count("Bundled two."), 2)

    @posix_only("directory and file permission bits")
    @unittest.skipIf(is_root(), "root ignores directory permissions")
    def test_unwritable_home_reports_error(self) -> None:
        # Nothing seeded: the missing file cannot be created.
        mode = self.kiss_dir.stat().st_mode
        self.kiss_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            self.assertEqual(
                tricks.append_my_injection_trick("Nope."),
                "Could not write ~/.kiss/MY_INJECTION.md",
            )
        finally:
            self.kiss_dir.chmod(mode)


class TestAddTrickCommand(TricksCommandHome):
    """The daemon's ``addTrick`` writes the file and answers the panel."""

    def test_command_is_in_the_catalog_and_handler_table(self) -> None:
        self.assertEqual(API["addTrick"].required, ("text",))
        self.assertEqual(API["addTrick"].handler, "forward")
        self.assertIn("addTrick", _CommandsMixin._HANDLERS)
        self.assertIsNone(validate_command({"type": "addTrick", "text": "x"}))
        self.assertIsNotNone(validate_command({"type": "addTrick"}))

    def test_add_writes_file_and_broadcasts_unstamped_list(self) -> None:
        self.server._cmd_add_trick({"text": "Ship it.", "connId": "c1"})
        msg = self.last("tricksData")
        assert msg is not None
        self.assertNotIn(
            "connId", msg, "adds repaint every window, not only the sender"
        )
        self.assertEqual(
            msg["tricks"],
            [
                tricks.MY_INJECTION_DEFAULT_BODY,
                "Ship it.",
                "Bundled promptlet one.",
                "Bundled two.",
            ],
        )
        self.assertIn("\n## Trick\n\nShip it.\n", self.user_text())
        self.assertIsNone(self.last("error"))

    def test_rejected_body_answers_sender_with_error(self) -> None:
        self.server._cmd_add_trick({"text": "   ", "connId": "c9"})
        err = self.last("error")
        assert err is not None
        self.assertEqual(err["connId"], "c9")
        self.assertEqual(err["text"], "Promptlet must not be empty")
        # Stamped with the command it answers, so the page relays it to
        # that one pending operation (not to a custom-model save or a
        # promptlet edit awaiting their own answers).
        self.assertEqual(err["command"], "addTrick")
        # The error is followed by the list on disk, for the sender only.
        resync = self.events[-1]
        self.assertEqual(resync["type"], "tricksData")
        self.assertEqual(resync["connId"], "c9")
        self.assertEqual(resync["userCount"], 1)
        self.assertEqual(self.user_text(), tricks.DEFAULT_MY_INJECTION)

    def test_non_string_text_is_treated_as_empty(self) -> None:
        self.server._cmd_add_trick({"text": 42})
        err = self.last("error")
        assert err is not None
        self.assertNotIn("connId", err)
        self.assertEqual(err["text"], "Promptlet must not be empty")
        self.assertEqual(err["command"], "addTrick")

    @posix_only("directory permission bits")
    @unittest.skipIf(is_root(), "root ignores file permissions")
    def test_os_error_on_write_answers_error_not_crash(self) -> None:
        # The seeded file exists but its directory is not writable: the
        # seeding step succeeds (it only checks existence), the lock is
        # taken, and the atomic rewrite cannot stage its temp file.
        self.user_file.write_text(tricks.DEFAULT_MY_INJECTION, encoding="utf-8")
        with self.read_only_home():
            self.server._cmd_add_trick({"text": "Blocked.", "connId": "c2"})
        err = self.last("error")
        assert err is not None
        self.assertEqual(err["connId"], "c2")
        self.assertTrue(
            err["text"].startswith("Could not write ~/.kiss/MY_INJECTION.md: ")
        )
        resync = self.last("tricksData")
        assert resync is not None
        self.assertEqual(resync["connId"], "c2")
        self.assertNotIn("Blocked.", resync["tricks"])
        self.assertEqual(self.user_text(), tricks.DEFAULT_MY_INJECTION)

    def test_an_older_list_is_never_sent_after_a_newer_one(self) -> None:
        """A promptlet deleted while its add still holds the older list stays deleted on screen."""
        prior_hook = threading.getprofile()
        gate = EntryGate(broadcast_to_conn.__code__)
        parked = gate.start(self.server._cmd_add_trick, {"text": "First."})
        newer = threading.Thread(
            target=self.server._cmd_delete_trick, args=({"text": "First."},), daemon=True,
        )
        try:
            self.assertTrue(gate.reached.wait(30), "the first add never read the list")
            threading.setprofile(prior_hook)  # only ``parked`` carries the gate
            newer.start()
            self.assertTrue(
                queued_on_publish_lock(newer, _CommandsMixin._edit_my_injection),
                "the delete was not held behind the add's list",
            )
        finally:
            threading.setprofile(prior_hook)
            gate.release.set()
            parked.join(30)
            if newer.ident is not None:
                newer.join(30)
        self.assertFalse(parked.is_alive() or newer.is_alive())
        msg = self.last("tricksData")
        assert msg is not None
        self.assertNotIn("First.", msg["tricks"])
        self.assertEqual(msg["tricks"], tricks.read_tricks_data()["tricks"])


class TestAddTrickOverLocalEndpoint(TricksEndpoint):
    """``addTrick`` travels the real transport: local WSS → catalog → handler."""

    def test_add_over_the_wire_writes_file_and_returns_list(self) -> None:
        event = self.roundtrip(
            {"type": "addTrick", "text": "Over the wire."}, "tricksData"
        )
        self.assertEqual(
            event["tricks"],
            [
                tricks.MY_INJECTION_DEFAULT_BODY,
                "Over the wire.",
                "Bundled promptlet one.",
                "Bundled two.",
            ],
        )
        self.assertIn("\n## Trick\n\nOver the wire.\n", self.user_text())

    def test_missing_text_is_rejected_by_the_catalog(self) -> None:
        event = self.roundtrip({"type": "addTrick"}, "error")
        self.assertEqual(
            event["text"], "Invalid addTrick command: missing text"
        )
        self.assertFalse(self.user_file.exists())

    def test_rejected_body_error_reaches_the_sender(self) -> None:
        event = self.roundtrip({"type": "addTrick", "text": " "}, "error")
        self.assertEqual(event["text"], "Promptlet must not be empty")


if __name__ == "__main__":
    unittest.main()

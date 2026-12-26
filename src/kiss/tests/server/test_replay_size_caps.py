# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: tool output and replays are bounded in size.

A ``cat`` of a large file used to land in the events table as ONE
``system_output`` event of up to 100 MB (the Bash tool streams its raw
output), and every replay of the chat re-read, re-serialized and
re-sent it in one uncapped ``task_events`` frame.  The three caps
pinned here:

* :class:`JsonPrinter` cuts the output one tool call streams at
  ``MAX_SYSTEM_OUTPUT_CHARS`` (a marker line ends the stream; the next
  tool call starts a fresh budget);
* :func:`persistence._select_event_rows` never loads a row
  above ``MAX_EVENT_ROW_CHARS`` into Python: SQLite returns the event
  type and the head of its text, and the row becomes a clipped event
  (or a ``system_output`` note when it carries no text).  It tells the
  rows that are whole for sure by their size in bytes and reads only
  a row of more bytes again, to count its characters;
* :func:`server._coalesced_replay_events` clips every delta event's
  text and keeps only the newest events that fit the frame budget,
  with a note standing in for the omitted prefix.
"""

from __future__ import annotations

import copy
import json
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import db_files, history_archive, task_digest
from kiss.agents.sorcar.event_text import SerialisedEvent
from kiss.agents.sorcar.local_endpoint import frame_text
from kiss.agents.sorcar.useful_tools import UsefulTools
from kiss.server import server as server_mod
from kiss.server.json_printer import (
    MAX_SYSTEM_OUTPUT_CHARS,
    SYSTEM_OUTPUT_CAP_MARKER,
    JsonPrinter,
)
from kiss.tests.agents.sorcar.test_events_split import _put_back_as_one_file
from kiss.tests.persistence_helpers import redirect_db, restore_db


class _CapturingPrinter(JsonPrinter):
    """JsonPrinter that captures every broadcast event."""

    def __init__(self) -> None:
        super().__init__()
        self.captured: list[dict[str, Any]] = []
        self._captured_lock = threading.Lock()

    def broadcast(self, event: dict[str, Any]) -> None:
        """Capture a copy of the (taskId-injected) event, then record it."""
        event = self._inject_task_id(event)
        with self._captured_lock:
            self.captured.append(dict(event))
        super().broadcast(event)


def _system_output_text(events: list[dict[str, Any]]) -> str:
    """Join the ``system_output`` texts of *events* in order."""
    return "".join(
        e.get("text", "") for e in events if e.get("type") == "system_output"
    )


def _delete_row_read_again(
    other: sqlite3.Connection, task_id: str, seq: int, statement: str,
) -> None:
    """Trace callback: delete the row at *seq* as the long rows are about to be read again.

    The statement that reads them takes their ``seq`` values as a JSON array.
    """
    if "json_each" in statement:
        other.execute("DELETE FROM events WHERE task_id = ? AND seq = ?", (task_id, seq))


def _replay_frame(task_id: str) -> str:
    """The ``task_events`` frame the server replays the stored task *task_id* as."""
    events = server_mod._stored_replay_events(server_mod._task_row(task_id), lazy=False, live=False)
    return frame_text({"type": "task_events", "events": events, "tabId": "t"})


def _event_rows(path: str) -> int:
    """How many events the database file *path* holds itself."""
    with closing(sqlite3.connect(path)) as conn:
        return int(conn.execute("SELECT count(*) FROM events").fetchone()[0])


class StreamCapTest(unittest.TestCase):
    """One tool call's streamed output stops at the cap."""

    def _printer(self) -> _CapturingPrinter:
        printer = _CapturingPrinter()
        printer._thread_local.task_id = "task-cap"
        printer.start_recording()
        return printer

    def test_bash_stream_is_cut_at_the_cap_per_tool_call(self) -> None:
        """A real Bash command printing 3x the cap yields ~1x plus a marker."""
        printer = self._printer()
        chunk = "x" * 1000
        line_count = (3 * MAX_SYSTEM_OUTPUT_CHARS) // 1001

        def _stream(text: str) -> None:
            printer.print(text, type="bash_stream")

        tools = UsefulTools(stream_callback=_stream)
        printer.print("Bash", type="tool_call", tool_input={"command": "yes"})
        tools.Bash(
            f"yes {chunk} | head -n {line_count}",
            description="flood the stream",
            timeout_seconds=60,
            max_output_chars=2000,
        )
        # A second call gets its own budget.
        printer.print("Bash", type="tool_call", tool_input={"command": "echo"})
        tools.Bash("echo second_call_visible", description="after the flood")
        printer.print("Read", type="tool_call", tool_input={})
        events = printer.stop_recording()

        call_indexes = [
            i for i, e in enumerate(events) if e.get("type") == "tool_call"
        ]
        self.assertGreaterEqual(len(call_indexes), 2, events[:3])
        first_call = _system_output_text(events[: call_indexes[1]])
        self.assertIn(SYSTEM_OUTPUT_CAP_MARKER, first_call)
        self.assertEqual(first_call.count(SYSTEM_OUTPUT_CAP_MARKER), 1)
        self.assertLessEqual(
            len(first_call), MAX_SYSTEM_OUTPUT_CHARS + len(SYSTEM_OUTPUT_CAP_MARKER),
        )
        self.assertTrue(first_call.endswith(SYSTEM_OUTPUT_CAP_MARKER))
        self.assertIn("second_call_visible", _system_output_text(events))

    def test_tool_result_resets_the_budget(self) -> None:
        """Fragments after the cap are dropped until a tool_result arrives."""
        printer = self._printer()
        printer.print("a" * (MAX_SYSTEM_OUTPUT_CHARS - 10), type="bash_stream")
        printer.print("b" * 100, type="bash_stream")
        printer.print("c" * 100, type="bash_stream")
        printer._flush_bash()
        text = _system_output_text(printer.captured)
        self.assertTrue(text.endswith(SYSTEM_OUTPUT_CAP_MARKER))
        body = text[: -len(SYSTEM_OUTPUT_CAP_MARKER)]
        self.assertEqual(len(body), MAX_SYSTEM_OUTPUT_CHARS)
        self.assertEqual(body.count("b"), 10)
        self.assertNotIn("c", body)
        # A capped stream is no substitute for the result: the bounded
        # result (the only copy of the tail) is shown, not blanked as
        # it is for a stream that was shown in full.
        printer.print(
            "tail FATAL_BUILD_ERROR", type="tool_result", tool_name="Bash",
            tool_input={"command": "x"},
        )
        results = [e for e in printer.captured if e.get("type") == "tool_result"]
        self.assertEqual(results[-1]["content"], "tail FATAL_BUILD_ERROR")
        # The tool result resets the budget for the next command.
        printer.print("d" * 50, type="bash_stream")
        printer._flush_bash()
        self.assertIn("d" * 50, _system_output_text(printer.captured))
        # A stream shown in full still blanks its (duplicate) result.
        printer.print(
            "d" * 50, type="tool_result", tool_name="Bash",
            tool_input={"command": "y"},
        )
        results = [e for e in printer.captured if e.get("type") == "tool_result"]
        self.assertEqual(results[-1]["content"], "")
        printer.stop_recording()

    def test_fragment_landing_exactly_on_the_cap_still_gets_a_marker(self) -> None:
        """The cut is marked even when the cap falls on a fragment boundary."""
        printer = self._printer()
        printer.print("e" * MAX_SYSTEM_OUTPUT_CHARS, type="bash_stream")
        printer.print("omitted", type="bash_stream")
        printer._flush_bash()
        text = _system_output_text(printer.captured)
        self.assertEqual(text, "e" * MAX_SYSTEM_OUTPUT_CHARS + SYSTEM_OUTPUT_CAP_MARKER)
        printer.stop_recording()


class OversizedRowTest(unittest.TestCase):
    """Legacy rows above the row cap are clipped by SQLite, not loaded."""

    def setUp(self) -> None:
        self._dir = Path(tempfile.mkdtemp(prefix="kiss_replay_caps_"))
        self.addCleanup(shutil.rmtree, self._dir, True)
        # Cleanups run last-in first-out: the private owner marker and
        # connections are released before the directory is removed.
        self.addCleanup(restore_db, redirect_db(self._dir))

    def _insert_raw_row(
        self, task_id: str, event_json: str | bytes, timestamp: object = 1.0,
    ) -> None:
        db = th._get_db()
        with th._rw_lock.write_lock():
            db.execute(
                "INSERT INTO events (task_id, seq, timestamp, event_json) "
                "VALUES (?, (SELECT COALESCE(MAX(seq), 0) + 1 FROM events "
                "WHERE task_id = ?), ?, ?)",
                (task_id, task_id, timestamp, event_json),
            )
            db.commit()

    def test_oversized_rows_come_back_clipped(self) -> None:
        task_id, _chat = th._add_task("big output task")
        big = "y" * (th.MAX_EVENT_ROW_CHARS + 100)
        self._insert_raw_row(task_id, json.dumps({"type": "prompt", "text": "p"}))
        self._insert_raw_row(
            task_id,
            json.dumps({"type": "system_output", "text": big, "kept": [1, 2]}),
        )
        self._insert_raw_row(
            task_id,
            json.dumps({"type": "tool_call", "content": big, "tool": "Write"}),
        )
        self._insert_raw_row(task_id, "{" + big)  # malformed, oversized
        self._insert_raw_row(task_id, json.dumps({"type": "text", "text": "end"}))
        row = th._load_chat_events_by_task_id(task_id)
        assert row is not None
        events = row["events"]
        assert isinstance(events, list)
        self.assertEqual(
            [e["type"] for e in events],
            ["prompt", "system_output", "system_output", "text"],
        )
        clipped = events[1]["text"]
        self.assertTrue(clipped.startswith("y" * th.MAX_EVENT_TEXT_CHARS))
        self.assertLess(len(clipped), th.MAX_EVENT_TEXT_CHARS + 200)
        self.assertIn("truncated", clipped)
        self.assertEqual(events[1]["kept"], [1, 2], "the small fields survive")
        self.assertIn("tool_call event", events[2]["text"])
        self.assertIn("was not replayed", events[2]["text"])
        self.assertTrue(all("_timestamp" in e for e in events))

    def test_oversized_text_row_with_large_other_fields_keeps_the_text(self) -> None:
        task_id, _chat = th._add_task("big text and big rest")
        big = "y" * (th.MAX_EVENT_ROW_CHARS + 100)
        self._insert_raw_row(task_id, json.dumps({
            "type": "text_delta", "text": big, "blob": "b" * (th.MAX_EVENT_REST_CHARS + 1),
        }))
        row = th._load_chat_events_by_task_id(task_id)
        assert row is not None
        events = row["events"]
        assert isinstance(events, list)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "text_delta")
        self.assertNotIn("blob", events[0])
        self.assertTrue(events[0]["text"].startswith("y" * th.MAX_EVENT_TEXT_CHARS))

    def test_a_row_is_measured_in_characters_whatever_its_bytes(self) -> None:
        """A row of more bytes than the cap and no more characters is loaded whole.

        One of more characters is clipped at a count of characters.
        Every loader returns the same events, a part of the transcript
        too.
        """
        task_id, _chat = th._add_task("accents")
        wide = "\u00e9" * (th.MAX_EVENT_ROW_CHARS // 2 + 1000)
        long = "\u00e9" * (th.MAX_EVENT_ROW_CHARS + 100)
        stored = [
            {"type": "prompt", "text": "p"},
            {"type": "text_delta", "text": wide},
            {"type": "system_output", "text": long, "kept": [1, 2]},
            {"type": "tool_call", "content": long, "tool": "Write"},
            {"type": "text", "text": "end"},
        ]
        for event in stored:
            self._insert_raw_row(task_id, json.dumps(event, ensure_ascii=False))
        self._insert_raw_row(task_id, "{" + long)  # malformed, oversized: left out
        self.assertGreater(len(json.dumps(stored[1], ensure_ascii=False).encode()),
                           th.MAX_EVENT_ROW_CHARS)

        session = th._load_chat_events_by_task_id(task_id)
        assert session is not None
        events = session["events"]
        assert isinstance(events, list)
        self.assertEqual(
            [e["type"] for e in events],
            ["prompt", "text_delta", "system_output", "system_output", "text"],
        )
        # The long texts are compared outside assertEqual: its message would hold them.
        self.assertTrue(events[1]["text"] == wide)
        self.assertTrue(
            events[2]["text"] == "\u00e9" * th.MAX_EVENT_TEXT_CHARS
            + "\n... [truncated: this system_output event was 4 MB] ...\n",
        )
        self.assertEqual(events[2]["kept"], [1, 2])
        self.assertEqual(events[3]["text"], "[a tool_call event of 4 MB was not replayed]")
        self.assertEqual([e["_timestamp"] for e in events], [1.0] * 5)

        digest = task_digest.load_task(task_id)
        assert digest is not None
        self.assertTrue(digest["events"] == events)
        by_seq = th._load_task_events_by_seq(task_id, [(1, 6)])
        self.assertEqual(list(by_seq), [1, 2, 3, 4, 5])
        self.assertTrue(list(by_seq.values()) == events)
        part = th._load_task_events_by_seq(task_id, [(2, 3), (5, 9)])
        self.assertEqual(list(part), [2, 3, 5])
        self.assertTrue(all(part[seq] == by_seq[seq] for seq in part))

    def test_a_row_that_is_not_one_bare_json_value_decodes_as_before(self) -> None:
        """White space, bytes, a BOM, trailing data: as ``json.loads`` has them.

        A row is read by one call of the JSON decoder, which takes one
        value with nothing around it; any other row is left to
        ``json.loads``, which decodes or refuses it.  A row neither
        decodes is left out: one cut short, one nested too deep, one
        with an integer of more digits than Python converts.
        """
        task_id, _chat = th._add_task("odd texts")
        # The default limit, whatever limit this interpreter was started with.
        self.addCleanup(sys.set_int_max_str_digits, sys.get_int_max_str_digits())
        sys.set_int_max_str_digits(4300)
        stored: list[tuple[str | bytes, bool]] = [
            ('{"type": "text", "text": "bare"}', True),
            (' \n{"type": "text", "text": "space before"}', True),
            ('{"type": "text", "text": "space after"}\n ', True),
            (b'{"type": "text", "text": "bytes"}', True),
            (b'\xef\xbb\xbf{"type": "text", "text": "bytes after a BOM"}', True),
            ('\ufeff{"type": "text", "text": "text after a BOM"}', False),
            ('{"type": "text", "text": "two values"}{"type": "text"}', False),
            ('{"type": "text", "text": "then prose"} and prose', False),
            ('{"type": "text", "text": "cut', False),
            ('{"type": "text", "text": "deep", "in": ' + "[" * 100_000 + "]" * 100_000 + "}",
             False),
            ('{"type": "text", "text": "long number", "n": ' + "9" * 5000 + "}", False),
            ('{"type": "text", "text": "last"}', True),
        ]
        for value, _shown in stored:
            self._insert_raw_row(task_id, value)
        shown = {seq: value for seq, (value, kept) in enumerate(stored, 1) if kept}
        texts = ["bare", "space before", "space after", "bytes", "bytes after a BOM", "last"]
        want = [{"type": "text", "text": text, "_timestamp": 1.0} for text in texts]

        session = th._load_chat_events_by_task_id(task_id)
        assert session is not None
        self.assertEqual(session["events"], want)
        self.assertEqual(
            th._load_task_events_by_seq(task_id, [(1, len(stored))]), dict(zip(shown, want)),
        )

    def test_a_long_row_is_replayed_as_the_text_it_was_stored_as(self) -> None:
        """A replay sends a long stored row as its text with the stamps added, not written anew.

        The frame is what ``json.dumps`` writes for its events, as it
        was: that is how a row is stored.  A row some other writer
        stored travels in its own spelling of the same value.  A row
        that is short, not ASCII or not bare, one whose time stamp is
        not a finite number or stands for a field of its own, and one
        a stage of the replay replaces are written anew.
        """
        task_id, _chat = th._add_task("long rows")
        long = "o" * th.KEPT_ROW_CHARS
        at = 1797889417.25
        picture = {"b64": "aGk=", "mime": "image/png", "path": "p.png"}
        clipped = long + "y" * server_mod.MAX_REPLAY_EVENT_TEXT_CHARS
        rows: list[tuple[str, object, bool]] = [
            (json.dumps({"type": "tool_result", "content": f'"é" \\ 😀 {long}'}), at, True),
            (json.dumps({"type": "tool_call", "command": "short"}), at, False),
            (json.dumps({"type": "tool_result", "content": "é" + long}, ensure_ascii=False), at,
             False),
            (json.dumps({"type": "tool_result", "sizes": [1, 2.5], "content": long},
                        separators=(",", ":")), 7, True),
            (json.dumps({"type": "tool_result", "content": long}) + "\n", at, False),
            (json.dumps({"type": "tool_result", "content": long, "ts": 5}), at, True),
            (json.dumps({"type": "tool_result", "content": long, "_timestamp": 3}), at, False),
            (json.dumps({"type": "tool_result", "content": long}), "junk", False),
            (json.dumps({"type": "tool_result", "content": long}), float("inf"), False),
            (json.dumps({"type": "system_output", "text": clipped}), at, True),
            (json.dumps({"type": "tool_result", "content": long, "images": [picture]}), at, True),
        ]
        for text, timestamp, _kept in rows:
            self._insert_raw_row(task_id, text, timestamp)
        session = th._load_chat_events_by_task_id(task_id)
        assert session is not None
        events = session["events"]
        assert isinstance(events, list)
        self.assertEqual(
            [dict(ev) for ev in events],
            [{**json.loads(text), "_timestamp": timestamp} for text, timestamp, _kept in rows],
        )
        self.assertEqual(
            [type(ev) is SerialisedEvent and bool(ev.text) for ev in events],
            [kept for _text, _timestamp, kept in rows],
        )
        self.assertEqual({type(ev) for ev in events}, {dict, SerialisedEvent})
        self.assertEqual(events[0].text, f'{rows[0][0][:-1]}, "_timestamp": {at}}}')
        self.assertEqual(events[0].text, json.dumps(events[0]))
        by_seq = th._load_task_events_by_seq(task_id, [(1, 1), (4, 4)])
        self.assertEqual(
            [getattr(by_seq[seq], "text", None) for seq in (1, 4)],
            [events[0].text, events[3].text],
        )

        plain = server_mod._coalesced_replay_events([dict(ev) for ev in events], task_id)
        out = server_mod._coalesced_replay_events(events, task_id)
        self.assertEqual([dict(ev) for ev in out], [dict(ev) for ev in plain])
        self.assertEqual(
            [ev.get("ts") for ev in out],
            [1797889417250, 1797889417250, 1797889417250, 7000, 1797889417250, 5, 1797889417250,
             None, None, 1797889417250, 1797889417250],
        )
        self.assertIn(f"[{th.KEPT_ROW_CHARS} characters omitted from replay]", out[9]["text"])
        self.assertEqual(out[10]["images"][0]["lazy"], {"taskId": task_id, "index": 0})
        frame = {"type": "task_events", "events": out, "tabId": "t"}
        text = frame_text(frame)
        self.assertEqual(json.loads(text), json.loads(json.dumps(frame)))
        # The other writer's row in its own spelling, behind it the stamps.
        self.assertIn(f'{rows[3][0][:-1]}, "_timestamp": 7.0, "ts": 7000}}', text)
        del out[3]
        self.assertEqual(frame_text(frame), json.dumps({**frame, "events": plain[:3] + plain[4:]}))

    def test_long_stored_rows_are_cut_where_the_frame_budget_cut_them(self) -> None:
        """Rows that keep their text are measured by it: the same cut, the same frame."""
        task_id, _chat = th._add_task("more than a frame")
        megabyte = "m" * (1 << 20)
        for n in range(18):
            self._insert_raw_row(
                task_id, json.dumps({"type": "tool_result", "n": n, "content": megabyte}),
            )
        session = th._load_chat_events_by_task_id(task_id)
        assert session is not None
        events = session["events"]
        assert isinstance(events, list)
        plain = server_mod._coalesced_replay_events([dict(ev) for ev in events], task_id)
        out = server_mod._coalesced_replay_events(events, task_id)
        self.assertEqual([ev.get("n") for ev in out], [None, *range(3, 18)])
        self.assertIn("[3 earlier events are not shown", out[0]["text"])
        self.assertEqual([dict(ev) for ev in out], [dict(ev) for ev in plain])
        frame = {"type": "task_events", "events": out, "tabId": "t"}
        self.assertEqual(frame_text(frame), json.dumps({**frame, "events": plain}))

    def test_a_long_row_deleted_while_the_transcript_is_read_is_left_out(self) -> None:
        """A row that is gone when it is read again costs the read nothing else.

        Another process deletes the middle one of three long rows
        between the transcript's SELECT and the statement that reads
        the long rows again: a second connection, in an SQLite trace
        callback on the loader's connection.  It opens the database as
        any other process does, with the file of the events attached
        (``db_files.connect``): the history file alone has no such table.
        """
        task_id, _chat = th._add_task("deleted meanwhile")
        long = "y" * (th.MAX_EVENT_ROW_CHARS + 100)
        for n in range(3):
            self._insert_raw_row(task_id, json.dumps({"type": "text", "text": f"short {n}"}))
            self._insert_raw_row(
                task_id, json.dumps({"type": "system_output", "text": long, "n": n}),
            )
        db = th._get_db()
        with closing(db_files.connect(th._DB_PATH, isolation_level=None)) as other:
            db.set_trace_callback(partial(_delete_row_read_again, other, task_id, 4))
            try:
                session = th._load_chat_events_by_task_id(task_id)
            finally:
                db.set_trace_callback(None)
        assert session is not None
        events = session["events"]
        assert isinstance(events, list)
        self.assertEqual(
            [e["text"] if e["type"] == "text" else e["n"] for e in events],
            ["short 0", 0, "short 1", "short 2", 2],
        )
        self.assertEqual(list(th._load_task_events_by_seq(task_id, [(1, 6)])), [1, 2, 3, 5, 6])

    def test_a_replay_reads_the_rows_where_the_database_keeps_them(self) -> None:
        """A stored task is replayed as the same frame from each place its rows can lie in.

        The events of a database lie in the file beside its history
        file; those of a chat nobody used for a month in the archive,
        until a command names the chat; those of a database an earlier
        release wrote in the history file itself, until it is opened.
        The long row travels as the text it was stored as each time,
        and the oversized one is clipped by SQLite each time: in the
        archive too, where a digest reads the task without bringing it
        back.
        """
        task_id, chat_id = th._add_task("kept in three places")
        at = 1797889417.25
        long_row = json.dumps({"type": "tool_result", "content": "o" * th.KEPT_ROW_CHARS})
        oversized = {"type": "system_output", "text": "x" * (th.MAX_EVENT_ROW_CHARS + 100)}
        self._insert_raw_row(task_id, json.dumps({"type": "text", "text": "short"}), at)
        self._insert_raw_row(task_id, long_row, at)
        self._insert_raw_row(task_id, json.dumps(oversized), at)
        th._save_task_result("done", task_id, success=True)
        th._save_task_extra({"endTs": int(at * 1000)}, task_id=task_id)
        hist = str(th._DB_PATH)
        events_file = db_files.events_db_path(hist)
        beside = _replay_frame(task_id)
        self.assertIn(f'{long_row[:-1]}, "_timestamp": {at}, "ts": {int(at * 1000)}}}', beside)
        self.assertIn('"text": "short"', beside)
        self.assertIn("[truncated: this system_output event was 4 MB]", beside)
        self.assertLess(len(beside), th.MAX_EVENT_ROW_CHARS)
        self.assertEqual(_event_rows(events_file), 3)
        live = task_digest.load_task(task_id)
        assert live is not None
        self.assertEqual(
            [e["type"] for e in live["events"]], ["text", "tool_result", "system_output"],
        )

        self.assertEqual(history_archive.run(now=time.time() + 45 * 86400).tasks, 1)
        self.assertEqual(_event_rows(events_file), 0)
        self.assertIsNone(task_digest.load_task(task_id))
        with task_digest.where_task_is(task_id):
            archived = task_digest.load_task(task_id)
        assert archived is not None
        # The long texts are compared outside assertEqual: its message would hold them.
        self.assertTrue(archived["events"] == live["events"])
        self.assertEqual(_event_rows(events_file), 0)
        server_mod.AgentServer._bring_back_named({"type": "resumeSession", "chatId": chat_id})
        self.assertEqual(_event_rows(events_file), 3)
        self.assertTrue(_replay_frame(task_id) == beside)

        _put_back_as_one_file(hist)
        self.assertFalse(Path(events_file).exists())
        self.assertEqual(_event_rows(hist), 3)
        self.assertTrue(_replay_frame(task_id) == beside)
        self.assertEqual(_event_rows(events_file), 3)

    def test_metadata_only_load_reads_no_events(self) -> None:
        task_id, chat_id = th._add_task("meta only")
        self._insert_raw_row(task_id, json.dumps({"type": "prompt", "text": "p"}))
        row = th._load_latest_chat_events_by_chat_id(chat_id)
        assert row is not None
        self.assertEqual(row["task_id"], task_id)
        self.assertEqual(row["events"], [])
        self.assertEqual(th._load_subagent_rows_by_parent_task_id(task_id), [])


class BoundReplayEventsTest(unittest.TestCase):
    """The coalesced replay is clipped per event and bounded per frame."""

    def test_small_transcript_is_untouched(self) -> None:
        evs = [{"type": "prompt", "text": "p"}, {"type": "text_delta", "text": "a"}]
        out = server_mod._coalesced_replay_events(list(evs))
        self.assertEqual(out, evs)

    def test_delta_text_is_clipped_head_and_tail_without_mutating_input(self) -> None:
        big = "h" * 150_000 + "m" * 100_000 + "t" * 150_000
        src = {"type": "system_output", "text": big}
        out = server_mod._coalesced_replay_events([src])
        self.assertEqual(len(out), 1)
        self.assertEqual(src["text"], big, "the live recording entry was edited")
        text = out[0]["text"]
        self.assertTrue(text.startswith("h" * 100_000))
        self.assertTrue(text.endswith("t" * 100_000))
        self.assertIn("200000 characters omitted from replay", text)
        # Non-delta events keep their text whole.
        tool = {"type": "tool_call", "text": big}
        self.assertEqual(server_mod._coalesced_replay_events([tool])[0]["text"], big)

    def test_coalesced_stream_is_clipped_too(self) -> None:
        """Many small legacy chunks merge into one event, then get cut."""
        chunks = [{"type": "system_output", "text": "c" * 50_000} for _ in range(10)]
        out = server_mod._coalesced_replay_events(chunks)
        self.assertEqual(len(out), 1)
        self.assertLess(len(out[0]["text"]), server_mod.MAX_REPLAY_EVENT_TEXT_CHARS + 100)

    def test_frame_budget_keeps_the_newest_events(self) -> None:
        per_event = server_mod.MAX_REPLAY_EVENT_TEXT_CHARS
        count = server_mod.MAX_REPLAY_FRAME_BYTES // per_event + 5
        evs = [
            {"type": "tool_call", "text": "e" * per_event, "n": i, "ts": 1000 + i}
            for i in range(count)
        ]
        out = server_mod._coalesced_replay_events(evs)
        self.assertEqual(out[0]["type"], "system_output")
        self.assertIn("earlier events are not shown", out[0]["text"])
        self.assertEqual(out[0]["ts"], out[1]["ts"])
        kept = [e["n"] for e in out[1:]]
        self.assertEqual(kept, list(range(count - len(kept), count)))
        self.assertEqual(kept[-1], count - 1, "the newest event must survive")
        total = sum(len(json.dumps(e)) for e in out[1:])
        self.assertLessEqual(total, server_mod.MAX_REPLAY_FRAME_BYTES)
        self.assertIn(f"[{count - len(kept)} earlier events", out[0]["text"])

    def test_frame_budget_carries_the_latest_usage_totals(self) -> None:
        """The newest usage_info in the cut prefix survives: the run's
        cost must not vanish because a long tool output followed it."""
        per_event = server_mod.MAX_REPLAY_EVENT_TEXT_CHARS
        count = server_mod.MAX_REPLAY_FRAME_BYTES // per_event + 5
        older = {"type": "usage_info", "text": "", "cost": "$0.1000", "ts": 1}
        latest = {"type": "usage_info", "text": "", "cost": "$0.4000", "ts": 2}
        evs = [
            {"type": "prompt", "text": "p", "ts": 0},
            older,
            latest,
            *(
                {"type": "tool_call", "text": "e" * per_event, "n": i, "ts": 1000 + i}
                for i in range(count)
            ),
        ]
        out = server_mod._coalesced_replay_events(evs)
        self.assertEqual(out[0]["type"], "system_output")
        self.assertEqual(out[1], latest)
        self.assertEqual([e for e in out if e.get("type") == "usage_info"], [latest])
        self.assertEqual(out[-1]["n"], count - 1)
        # The note and the totals were not measured, the events behind
        # them were: the frame is one text all the same.
        frame = {"type": "task_events", "events": out, "tabId": "t"}
        self.assertEqual(frame_text(frame), json.dumps(frame))
        # A kept suffix that has its own totals carries nothing across.
        evs_with_totals = [*evs, {"type": "usage_info", "text": "", "cost": "$0.9000"}]
        out = server_mod._coalesced_replay_events(evs_with_totals)
        self.assertEqual(
            [e["cost"] for e in out if e.get("type") == "usage_info"], ["$0.9000"],
        )
        # No usage_info in the cut prefix: nothing to carry.
        out = server_mod._coalesced_replay_events(evs[3:])
        self.assertEqual([e for e in out if e.get("type") == "usage_info"], [])

    def test_each_event_holds_the_text_it_was_measured_by(self) -> None:
        """A replay's events are copies with their text; what was recorded is left as it was."""
        recorded = [
            {"type": "prompt", "text": 'say "hi" \\ é 😀', "ts": 5},
            {"type": "text_delta", "text": "a"},
            {"type": "text_delta", "text": "b"},
            {"type": "tool_call", "name": "Bash", "tool_input": {"sizes": [1, 2.5, None]}},
            {"type": "system_output", "text": "o" * (server_mod.MAX_REPLAY_EVENT_TEXT_CHARS + 2)},
        ]
        before = copy.deepcopy(recorded)
        out = server_mod._coalesced_replay_events(recorded)
        self.assertEqual(recorded, before)
        self.assertEqual({type(ev) for ev in recorded}, {dict})
        plain = [dict(ev) for ev in out]
        self.assertEqual(out, plain)
        self.assertEqual(
            [ev["type"] for ev in plain], ["prompt", "text_delta", "tool_call", "system_output"],
        )
        self.assertEqual(
            [ev.text for ev in out if isinstance(ev, SerialisedEvent)],
            [json.dumps(ev) for ev in plain],
        )
        frame = {"type": "task_events", "events": out, "tabId": "t"}
        self.assertEqual(frame_text(frame), json.dumps({**frame, "events": plain}))
        # An event that a later stage changes is sent as it is then.
        out[0]["text"] = "edited"
        self.assertEqual(frame_text(frame), json.dumps(frame))
        self.assertIn('"text": "edited"', frame_text(frame))

    def test_note_without_timestamp(self) -> None:
        per_event = server_mod.MAX_REPLAY_EVENT_TEXT_CHARS
        count = server_mod.MAX_REPLAY_FRAME_BYTES // per_event + 2
        evs = [{"type": "tool_call", "text": "e" * per_event} for _ in range(count)]
        out = server_mod._coalesced_replay_events(evs)
        self.assertNotIn("ts", out[0])

    def test_budget_counts_serialized_bytes_not_characters(self) -> None:
        """Non-ASCII text is escaped on the wire: six bytes per character."""
        emoji = "\U0001f600" * 100_000  # 100 k chars, 1.2 MB serialized
        evs = [{"type": "tool_call", "text": emoji, "n": i} for i in range(20)]
        out = server_mod._coalesced_replay_events(evs)
        self.assertEqual(out[0]["type"], "system_output")
        total = sum(len(json.dumps(e)) for e in out[1:])
        self.assertLessEqual(total, server_mod.MAX_REPLAY_FRAME_BYTES)
        self.assertLess(len(out), 21)
        self.assertEqual(out[-1]["n"], 19)

    def test_newest_event_survives_even_when_over_budget_alone(self) -> None:
        huge = {"type": "result", "summary": "s" * (server_mod.MAX_REPLAY_FRAME_BYTES + 1)}
        out = server_mod._coalesced_replay_events([{"type": "prompt", "text": "p"}, huge])
        self.assertEqual([e["type"] for e in out], ["system_output", "result"])
        self.assertEqual(out[1]["summary"], huge["summary"])
        alone = server_mod._coalesced_replay_events([dict(huge)])
        self.assertEqual(len(alone), 1)


if __name__ == "__main__":
    unittest.main()

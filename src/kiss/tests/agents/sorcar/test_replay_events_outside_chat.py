# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression test: a ChatSorcarAgent / ChatSorcarAgent run from
OUTSIDE a chat page still records a replayable event stream.

When the agent runs from a chat page, the daemon's
recording ``JsonPrinter`` / ``WebPrinter`` streams every event into the
``events`` table, so the chat can be reopened and replayed.  When the
agent runs OUTSIDE a chat page — the CLI, a third-party channel
agent, or an API invocation with a non-recording printer — no
events were persisted, so the chat page loaded a blank session even
though the task and its result were saved in ``task_history``.

``ChatSorcarAgent.run`` now synthesizes a minimal replayable event
stream (a ``prompt`` event followed by a ``result`` event) in its
``finally`` block whenever the run produced no events of its own, so
the run can still be opened and replayed in the chat page.  When a
recording printer already persisted the full event stream, the
synthesis is skipped so events are never duplicated.

The tests drive the REAL ``ChatSorcarAgent.run`` code path against a
real temp-dir SQLite database.  The model invocation is avoided purely
through inheritance (MRO): the offline agent multiply-inherits from
``ChatSorcarAgent`` and a ``SorcarAgent`` subclass whose ``run`` returns
a canned result, so ``ChatSorcarAgent.run``'s ``super().run()`` resolves
to the canned implementation — no mocks, patches, or monkeypatching.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
import yaml

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import (
    _add_task,
    _flush_chat_events,
    _load_chat_events_by_task_id,
    _load_latest_chat_events_by_chat_id,
    _write_event_batch_locked,
    task_end_ms,
)
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core import tool_interrupt
from kiss.core.file_lock import lock_exclusive
from kiss.server.json_printer import with_synthesized_events
from kiss.tests.conftest import is_root

_SYNTHESIS_CODE = ChatSorcarAgent._persist_replay_events_if_missing.__code__
_BATCH_INSERT_CODE = _write_event_batch_locked.__code__

_CANNED_RESULT: str = yaml.dump(
    {"success": True, "summary": "all done"}, sort_keys=False,
)
_CANNED_RESULT_WITH_SUGGESTION: str = yaml.dump(
    {"success": True, "summary": "all done", "suggested_next_task": "Ship it"},
    sort_keys=False,
)


class _CannedModelAgent(SorcarAgent):
    """A ``SorcarAgent`` whose ``run`` returns a canned YAML result.

    Stands in for the model-invoking ``SorcarAgent.run`` so the chat
    bookkeeping in ``ChatSorcarAgent.run`` can be exercised without a
    live model.  Optionally streams a ``result`` event through the
    printer to emulate the recording path of a real chat-page run.
    """

    broadcast_result_event = False
    canned_result = _CANNED_RESULT

    def run(self, *args: Any, **kwargs: Any) -> str:  # type: ignore[override]
        printer = kwargs.get("printer")
        if self.broadcast_result_event and printer is not None:
            printer.broadcast({"type": "result", "text": self.canned_result})
        return self.canned_result


class _OfflineChatAgent(ChatSorcarAgent, _CannedModelAgent):
    """Runs the real ``ChatSorcarAgent.run`` bookkeeping.

    Its MRO is ``[_OfflineChatAgent, ChatSorcarAgent, _CannedModelAgent,
    SorcarAgent, ...]`` so the ``super().run()`` call inside
    ``ChatSorcarAgent.run`` dispatches to ``_CannedModelAgent.run`` — no
    model is invoked and no test double is used.
    """


def _stop_at_allocation(task_id: str, chat_id: str) -> None:
    """``_on_task_id_allocated`` hook: deliver the runner's Stop as the row is allocated."""
    tool_interrupt.inject_async_exception(threading.get_ident(), KeyboardInterrupt)


class _SecondStopInSynthesis:
    """Profile hook: a second Stop at the *nth* return into the final save's event synthesis.

    Counts the returns of the functions ``_persist_replay_events_if_missing``
    calls directly (its transcript check, then its writes) and, inside
    the batch insert, the return of the ``INSERT`` itself (``nth`` of
    ``0``): the injection then lands with the transaction open.
    """

    def __init__(self, nth: int) -> None:
        self.nth = nth
        self.seen = 0
        self.fired = ""

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        caller = frame.f_back
        if event != "return" or caller is None:
            return
        if self.nth:
            if caller.f_code is not _SYNTHESIS_CODE:
                return
            self.seen += 1
            if self.seen != self.nth:
                return
        elif caller.f_code is not _BATCH_INSERT_CODE or frame.f_code.co_name != "executemany":
            return
        self.fired = frame.f_code.co_name
        sys.setprofile(None)
        tool_interrupt.inject_async_exception(threading.get_ident(), KeyboardInterrupt)


def _redirect(tmpdir: str) -> tuple:
    saved = (th._DB_PATH, th._KISS_DIR)
    kiss_dir = Path(tmpdir) / ".kiss"
    kiss_dir.mkdir(parents=True, exist_ok=True)
    th._KISS_DIR = kiss_dir
    th._DB_PATH = kiss_dir / "history.db"
    return saved


def _restore(saved: tuple) -> None:
    th._DB_PATH, th._KISS_DIR = saved


def _recorded_lines(task_id: str) -> list[str]:
    """Return the journal lines of a prompt and a result that *task_id* recorded."""
    return [
        json.dumps({
            "task_id": task_id,
            "event_json": json.dumps({"type": kind, "text": f"recorded {kind}"}),
            "timestamp": stamp,
            "origin_db_path": str(th._DB_PATH),
        }) + "\n"
        for stamp, kind in ((1.0, "prompt"), (2.0, "result"))
    ]


def _synthesize(task_id: str) -> None:
    """Run the final save's event synthesis for *task_id*."""
    ChatSorcarAgent("offline")._persist_replay_events_if_missing(
        task_id, "synthesized prompt", None, "synthesized result", usage=(0.0, 0, 0),
    )


def _replayed_events(task_id: str) -> list[dict[str, Any]]:
    """Return the events of *task_id* once a flush has emptied the journal."""
    _flush_chat_events()
    assert not th._journal_has_pending_rows(th._failed_events_path(str(th._DB_PATH)))
    loaded = _load_chat_events_by_task_id(task_id)
    assert loaded is not None
    events = loaded["events"]
    assert isinstance(events, list)
    return events


class TestReplayEventsOutsideChat:
    """Runs outside a chat page must still be replayable."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = _redirect(self.tmpdir)

    def teardown_method(self) -> None:
        th._close_thread_db()
        _restore(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_no_printer_run_persists_replayable_events(self) -> None:
        agent = _OfflineChatAgent("offline")
        result = agent.run(
            prompt_template="do the thing",
            model_name="canned",
            work_dir=str(self.tmpdir),
        )
        assert "all done" in result

        task_id = agent._last_task_id
        assert task_id is not None

        _flush_chat_events()
        loaded = _load_chat_events_by_task_id(task_id)
        assert loaded is not None
        events = loaded.get("events")
        assert isinstance(events, list)
        types = [str(e.get("type")) for e in events]
        assert "prompt" in types, types
        assert "result" in types, types

        prompt_ev = next(e for e in events if e.get("type") == "prompt")
        assert "do the thing" in str(prompt_ev.get("text", ""))

        result_ev = next(e for e in events if e.get("type") == "result")
        assert result_ev.get("success") is True
        assert result_ev.get("summary") == "all done"
        assert str(result_ev.get("cost", "")).startswith("$")

    def test_secret_in_synthesized_prompt_tags_the_task(self) -> None:
        """The tags are re-derived after the fallback events join the trajectory.

        The second run's agent prompt carries the chat history, so the
        token from the first result reaches the second task only through
        the synthesized ``prompt`` event, which is written after the
        run's ``endTs`` first derived the tags.
        """
        agent = _OfflineChatAgent("offline")
        agent.canned_result = yaml.dump(
            {"success": True, "summary": "the token is ghp_abcdefghijklmnopqrstuvwxyz0123456789"},
            sort_keys=False,
        )
        agent.run(prompt_template="show the token", model_name="canned", work_dir=self.tmpdir)
        first_id = agent._last_task_id
        agent.canned_result = _CANNED_RESULT
        agent.run(prompt_template="now list the files", model_name="canned", work_dir=self.tmpdir)
        second_id = agent._last_task_id
        assert first_id and second_id and first_id != second_id
        _flush_chat_events()
        db = th._get_db()
        tags = {
            r["id"]: r["tags"]
            for r in db.execute(
                "SELECT id, tags FROM task_history WHERE id IN (?, ?)", (first_id, second_id)
            )
        }
        assert tags[first_id] == "work,secret"  # the result column alone tags it
        assert "secret" in tags[second_id].split(","), tags
        loaded = _load_chat_events_by_task_id(second_id)
        assert loaded is not None
        events = loaded.get("events")
        assert isinstance(events, list)
        prompt_ev = next(e for e in events if e.get("type") == "prompt")
        assert "ghp_" in str(prompt_ev.get("text", ""))

    def test_chat_id_lookup_loads_outside_chat_run(self) -> None:
        agent = _OfflineChatAgent("offline")
        agent.run(
            prompt_template="research grills",
            model_name="canned",
            work_dir=str(self.tmpdir),
        )
        _flush_chat_events()
        latest = _load_latest_chat_events_by_chat_id(agent.chat_id)
        assert latest is not None
        loaded = _load_chat_events_by_task_id(str(latest["task_id"]))
        assert loaded is not None
        events = loaded.get("events")
        assert isinstance(events, list)
        assert any(e.get("type") == "result" for e in events), events

    def test_synthesis_waits_behind_a_transcript_the_journal_still_holds(self) -> None:
        """A recorded transcript whose replay is deferred is not shown twice.

        The database refused the run's events, which wait in the
        journal, and still refuses them as the run ends: the transcript
        check finds no event in the database.  The synthesized prompt
        and result used to be written at once, and the replay then
        added the recorded ones behind them.  They wait behind the
        journalled rows instead and are written only for a task those
        rows gave no transcript (its settings alone), once.
        """
        recorded, _ = _add_task("recorded")
        settings_only, _ = _add_task("settings only")
        origin = str(th._DB_PATH)
        th._journal_failed_events([
            (recorded, json.dumps({"type": "prompt", "text": "recorded prompt"}), 1.0, origin),
            (recorded, json.dumps({"type": "result", "text": "recorded result"}), 2.0, origin),
            (settings_only, json.dumps({"type": "task_settings"}), 3.0, origin),
        ], 4)
        db = th._get_db()
        db.execute(
            "CREATE TRIGGER refuse_recorded BEFORE INSERT ON events "
            "WHEN NEW.event_json LIKE '%recorded%' "
            "BEGIN SELECT RAISE(ABORT, 'disk I/O error'); END"
        )
        try:
            for task_id in (recorded, settings_only, settings_only):  # the last: a retried save
                _synthesize(task_id)
        finally:
            db.execute("DROP TRIGGER refuse_recorded")
        for task_id, texts in (
            (recorded, ["recorded prompt", "recorded result"]),
            (settings_only, [None, "synthesized prompt", "synthesized result"]),
        ):
            assert [e.get("text") for e in _replayed_events(task_id)] == texts

    @pytest.mark.skipif(os.name == "nt" or is_root(), reason="this user lists any directory")
    def test_synthesis_waits_behind_a_journal_that_cannot_be_listed(self) -> None:
        """A recording in a journal directory that cannot be listed is not shown twice.

        A replayer claimed the recording, so no file is left under the
        journal's own name, and the directory's names cannot be read as
        the run ends.  That used to count as an empty journal: the
        synthesized prompt and result were written at once, like an
        event the run still queued, and the recorded ones followed them
        once the names could be read again.  A directory that is not
        there still holds no journal.
        """
        recorded, _ = _add_task("recorded")
        sidecar = th._failed_events_path(str(th._DB_PATH))
        th._spill_journal_lines(sidecar, _recorded_lines(recorded))
        assert th._claim_journal_rows(sidecar)
        os.chmod(th._KISS_DIR, 0o300)  # files open by name; the names cannot be read
        try:
            th._queue_chat_event({"type": "task_settings"}, recorded)
            _synthesize(recorded)
        finally:
            os.chmod(th._KISS_DIR, 0o700)
        texts = [e.get("text") for e in _replayed_events(recorded)]
        assert texts == ["recorded prompt", "recorded result", None]
        gone = th._KISS_DIR / "gone" / "history.db"
        assert not th._journal_has_pending_rows(th._failed_events_path(str(gone)))

    def test_synthesis_waits_behind_a_spill_stamped_ahead_of_the_clock(self) -> None:
        """A recording spilled before the clock stepped back is not shown twice.

        A peer process holds the journal lock as the run ends, so the
        recording waits in a spill and the stub goes to one of its own.
        Spills are claimed in the order of their stamps, which were the
        wall clock's alone: after a step back the stub's was the lower
        one, so it was claimed first, found no transcript and was
        written ahead of the recorded one.
        """
        recorded, _ = _add_task("recorded")
        sidecar = th._failed_events_path(str(th._DB_PATH))
        ahead = time.time_ns() + 300 * 10**9
        Path(f"{sidecar}{th._SPILL_SUFFIX}{ahead:020d}-1-recorded").write_text(
            "".join(_recorded_lines(recorded)), encoding="utf-8",
        )
        with open(sidecar + ".lock", "a+", encoding="utf-8") as peer:
            assert lock_exclusive(peer, blocking=False)
            _synthesize(recorded)
        texts = [e.get("text") for e in _replayed_events(recorded)]
        assert texts == ["recorded prompt", "recorded result"]

    @pytest.mark.skipif(os.name == "nt" or is_root(), reason="this user writes any directory")
    def test_a_journal_that_can_take_nothing_holds_nothing_back(self) -> None:
        """Events and the stub are written at once where no journal file can be made.

        A journal directory that cannot be listed may hold rows, so new
        rows wait in a spill behind them.  Where no spill can be made
        either, waiting is losing: the events and the stub go to the
        database as they come, as they did before such a directory
        counted as a journal, and only rows the database refused as
        well are given up.
        """
        task_id, _ = _add_task("no journal")
        th._queue_chat_event({"type": "task_settings"}, task_id)
        _flush_chat_events(task_id)  # the writer thread has its connection
        refused = [(task_id, json.dumps({"type": "text"}), 1.0, str(th._DB_PATH))]
        os.chmod(th._KISS_DIR, 0o100)  # files open by name; none is listed, none created
        try:
            th._queue_chat_event({"type": "attachments"}, task_id)
            _synthesize(task_id)
            assert th._journal_failed_events(refused, 4) == refused
        finally:
            os.chmod(th._KISS_DIR, 0o700)
        kinds = [e.get("type") for e in _replayed_events(task_id)]
        assert kinds == ["task_settings", "attachments", "prompt", "result"]

    @pytest.mark.skipif(os.name == "nt" or is_root(), reason="this user writes any directory")
    @pytest.mark.parametrize(
        ("waits", "mode"), [("claimed", 0o100), ("live", 0o500), ("ahead", 0o300)],
    )
    def test_a_stub_written_ahead_of_its_recording_goes_when_the_recording_lands(
        self, waits: str, mode: int,
    ) -> None:
        """A stub the journal could not order behind the recording is not shown beside it.

        The recording waits in the journal as the run ends: in a
        snapshot a replayer claimed, while the directory can be neither
        listed nor written; in the live journal, while no spill can be
        made beside it; or in a spill stamped ahead of the clock, while
        the names cannot be read, so the stub's own spill gets the
        lower stamp.  Each time the stub is written first, and it used
        to stay there, the recorded prompt and result behind it.  The
        totals a late charge adds to a task after its stub leave the
        stub where it is.
        """
        recorded, _ = _add_task("recorded")
        charged, _ = _add_task("charged late")
        origin = str(th._DB_PATH)
        sidecar = th._failed_events_path(origin)
        lines = _recorded_lines(recorded)
        if waits == "claimed":
            th._spill_journal_lines(sidecar, lines)
            assert th._claim_journal_rows(sidecar)
        elif waits == "live":
            Path(sidecar).write_text("".join(lines), encoding="utf-8")
        else:
            ahead = time.time_ns() + 300 * 10**9
            Path(f"{sidecar}{th._SPILL_SUFFIX}{ahead:020d}-1-recorded").write_text(
                "".join(lines), encoding="utf-8",
            )
        os.chmod(th._KISS_DIR, mode)
        try:
            for task_id in (recorded, charged):
                _synthesize(task_id)
        finally:
            os.chmod(th._KISS_DIR, 0o700)
        totals = json.dumps(th.usage_totals_event(charged, 7, 0.5, 1))
        assert th._journal_failed_events([(charged, totals, time.time(), origin)], 4) == []
        texts = [e.get("text") for e in _replayed_events(recorded)]
        assert texts == ["recorded prompt", "recorded result"]
        # The recorded result carries no cost and the stub that did is gone: the reopened
        # chat still ends on the totals of the task's row (cost audit 2026-12-15).
        th._save_task_extra(
            {"cost": 0.75, "tokens": 25, "steps": 3, "endTs": 1_000}, task_id=recorded,
        )
        session = _load_chat_events_by_task_id(recorded)
        assert session is not None
        replay = with_synthesized_events(_replayed_events(recorded), session)
        assert replay[-1] == th.usage_totals_event(recorded, 25, 0.75, 3)
        kinds = [e.get("type") for e in _replayed_events(charged)]
        assert kinds == ["prompt", "result", "usage_info"]
        assert th._delete_task(charged) == 1
        noted = th._get_db().execute(
            "SELECT count(*) FROM stub_transcripts WHERE task_id IN (?, ?)", (recorded, charged),
        ).fetchone()[0]
        assert noted == 0  # the note of a stub goes with the stub, or with its task

    def test_persist_replay_events_is_idempotent(self) -> None:
        agent = ChatSorcarAgent("wt")
        agent.total_tokens_used = 5
        agent.budget_used = 0.25
        task_id, _ = _add_task("a worktree task")

        agent._persist_replay_events_if_missing(
            task_id=task_id,
            prompt="a worktree task",
            parsed=yaml.safe_load(_CANNED_RESULT),
            result_summary="all done",
            usage=agent.usage_snapshot(),
        )
        agent._persist_replay_events_if_missing(
            task_id=task_id,
            prompt="a worktree task",
            parsed=yaml.safe_load(_CANNED_RESULT),
            result_summary="all done",
            usage=agent.usage_snapshot(),
        )
        _flush_chat_events()
        loaded = _load_chat_events_by_task_id(task_id)
        assert loaded is not None
        events = loaded.get("events", [])
        assert isinstance(events, list)
        assert sum(1 for e in events if e.get("type") == "result") == 1, events
        assert sum(1 for e in events if e.get("type") == "prompt") == 1, events

    def test_suggested_next_task_is_persisted_after_result(self) -> None:
        agent = _OfflineChatAgent("offline")
        agent.canned_result = _CANNED_RESULT_WITH_SUGGESTION
        agent.run(
            prompt_template="do the thing",
            model_name="canned",
            work_dir=str(self.tmpdir),
        )
        task_id = agent._last_task_id
        assert task_id is not None
        _flush_chat_events()
        loaded = _load_chat_events_by_task_id(task_id)
        assert loaded is not None
        events = loaded.get("events", [])
        assert isinstance(events, list)
        types = [str(e.get("type")) for e in events if e.get("type") != "task_settings"]
        assert types == ["prompt", "result", "followup_suggestion"], types
        assert events[-1]["text"] == "Ship it"

    def test_no_suggestion_means_no_followup_event(self) -> None:
        agent = _OfflineChatAgent("offline")
        agent.run(
            prompt_template="do the thing",
            model_name="canned",
            work_dir=str(self.tmpdir),
        )
        task_id = agent._last_task_id
        assert task_id is not None
        _flush_chat_events()
        loaded = _load_chat_events_by_task_id(task_id)
        assert loaded is not None
        events = loaded.get("events", [])
        assert isinstance(events, list)
        assert not any(e.get("type") == "followup_suggestion" for e in events)

    def test_cleanup_retry_completes_an_interrupted_event_synthesis(self) -> None:
        """A second Stop anywhere in the synthesis leaves one prompt and one result.

        The runner's Stop lands at row allocation, so the run's cleanup
        synthesizes the replay events in its final save; a second Stop
        (the watchdog repeats its injection) lands in that synthesis,
        and the cleanup retries the save once.  The synthesized events
        used to be committed one by one, so a second Stop between the
        prompt's commit and the result's left a finished row whose
        replay had the prompt alone: the retry took the prompt for a
        recorded transcript.  The sweep places the second Stop after
        each call the synthesis makes, and inside its insert.
        """
        covered: list[str] = []
        hook = _SecondStopInSynthesis(1)
        while self._run_stopped_twice(hook):
            covered.append(hook.fired)
            hook = _SecondStopInSynthesis(len(covered) + 1)
        assert covered[0] == "_task_has_transcript_events" and len(covered) >= 3, covered
        hook = _SecondStopInSynthesis(0)
        assert self._run_stopped_twice(hook) and hook.fired == "executemany"

    def _run_stopped_twice(self, hook: _SecondStopInSynthesis) -> bool:
        """Run a chat agent stopped at allocation and again where *hook* fires; check its replay.

        Returns whether *hook* fired (a round past the last call of the
        synthesis sees no second Stop and ends the sweep).
        """
        agent = _OfflineChatAgent("stopped")
        sys.setprofile(hook)
        try:
            with pytest.raises(KeyboardInterrupt):
                agent.run(
                    prompt_template="stopped at allocation", model_name="canned",
                    work_dir=str(self.tmpdir), _on_task_id_allocated=_stop_at_allocation,
                )
        finally:
            sys.setprofile(None)
        task_id = agent._last_task_id
        assert task_id is not None
        _flush_chat_events()
        loaded = _load_chat_events_by_task_id(task_id)
        assert loaded is not None
        events = loaded.get("events")
        assert isinstance(events, list)
        types = [str(e.get("type")) for e in events]
        assert types.count("prompt") == 1 and types.count("result") == 1, (hook.fired, types)
        assert task_end_ms(task_id) > 0, hook.fired
        return bool(hook.fired)

    def test_suggestion_persistence_is_idempotent(self) -> None:
        agent = ChatSorcarAgent("wt")
        task_id, _ = _add_task("a worktree task")
        for _ in range(2):
            agent._persist_replay_events_if_missing(
                task_id=task_id,
                prompt="a worktree task",
                parsed=yaml.safe_load(_CANNED_RESULT_WITH_SUGGESTION),
                result_summary="all done",
                usage=agent.usage_snapshot(),
            )
        _flush_chat_events()
        loaded = _load_chat_events_by_task_id(task_id)
        assert loaded is not None
        events = loaded.get("events", [])
        assert isinstance(events, list)
        assert sum(1 for e in events if e.get("type") == "followup_suggestion") == 1, events

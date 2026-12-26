# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""A message's files are decoded by the thread that uses them, never by the handler.

Audit 2026-10-20 (C4-F1, review R2).  Decoding an attachment
(``Attachment.from_bytes``, a HEIC transcode of hundreds of
milliseconds) first ran under ``STATE_LOCK``, then was moved in front
of it, which opened two windows:

* ``_cmd_run`` decoded BEFORE registering a fresh run, so a Stop sent
  meanwhile found no run (``stop_ack`` with ``accepted=False``) and the
  run started anyway;
* ``_cmd_append_user_message`` decoded BEFORE choosing the running
  owner, so a task finishing meanwhile made the follow-up (prompt and
  files) vanish.

Now the handlers decode nothing: a running owner takes lazily decoded
``PendingAttachment``s in the same locked step that chooses it, and a
fresh run's worker decodes its own after the run is registered.

Each test parks a thread INSIDE the real decoder with a
:class:`~kiss.tests.server.pause.Pause` (a ``sys.monitoring`` hook:
nothing is replaced) so the interleaving is forced rather than timed.
The runs execute a real SEA whose ``settings`` hook blocks on a flag
file and then raises, so no model is ever called.
"""

from __future__ import annotations

import base64
import contextlib
import textwrap
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from kiss.core.models.model import Attachment
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer
from kiss.tests.conftest import wait_for
from kiss.tests.server.conftest import clear_tab_states, join_run_workers, stop_task
from kiss.tests.server.parallel_agent_harness import (
    CapturePrinter,
    IsolatedKissHome,
    join_workers,
)
from kiss.tests.server.pause import Pause

_TAB = "tab-decode-race"
_PDF = b"%PDF-1.4 decode race"
_UNKNOWN_MODEL = "decode-race-no-such-model"

_BLOCKING_SCRIPT = textwrap.dedent(
    """
    import pathlib
    import time

    from kiss.agents.seas.base.base_sea import BaseSea

    _DIR = pathlib.Path(__file__).resolve().parent


    class Sea(BaseSea):
        def settings(self, settings):
            \"\"\"Block until released, then raise so no model is called.\"\"\"
            (_DIR / "entered").write_text("1", encoding="utf-8")
            deadline = time.time() + 60
            while time.time() < deadline:
                if (_DIR / "release").exists():
                    raise RuntimeError("released")
                time.sleep(0.02)
            raise RuntimeError("timed out waiting for the release")
    """
)


class _RecordingRunsServer(AgentServer):
    """A real server that keeps every ``run`` command it is given."""

    def __init__(self, printer: JsonPrinter) -> None:
        super().__init__(printer=printer)
        self.runs: list[dict[str, Any]] = []

    def _cmd_run(self, cmd: dict[str, Any], allowed_chat: str = "") -> None:
        self.runs.append(dict(cmd))
        super()._cmd_run(cmd, allowed_chat)


def _find(printer: CapturePrinter, event_type: str, **fields: Any) -> dict[str, Any] | None:
    """The first captured *event_type* event for the test tab matching *fields*."""
    return next(
        (
            ev
            for ev in printer.events_of_type(event_type)
            if ev.get("tabId") == _TAB and all(ev.get(k) == v for k, v in fields.items())
        ),
        None,
    )


def _wait(
    printer: CapturePrinter, event_type: str, timeout: float, **fields: Any
) -> dict[str, Any] | None:
    """:func:`_find`, polled for up to *timeout* seconds."""
    deadline = time.monotonic() + timeout
    while (ev := _find(printer, event_type, **fields)) is None:
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.02)
    return ev


def _wait_file(path: Path, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() > deadline:
            raise AssertionError(f"{path.name} never appeared")
        time.sleep(0.02)


def _wire(data: bytes) -> dict[str, str]:
    return {
        "name": "spec.pdf",
        "mimeType": "application/pdf",
        "data": base64.b64encode(data).decode("ascii"),
    }


class TestAttachmentDecodeRace:
    def setup_method(self) -> None:
        self.home = IsolatedKissHome("kiss-decode-race-")
        clear_tab_states(_TAB)
        self.dir = self.home.tmpdir / "sea"
        self.dir.mkdir()
        self.script = self.dir / "agent.py"
        self.script.write_text(_BLOCKING_SCRIPT, encoding="utf-8")
        self.work_dir = self.dir / "work"
        self.work_dir.mkdir()
        self.printer = CapturePrinter()
        self.server = _RecordingRunsServer(self.printer)
        self.handlers: list[threading.Thread] = []
        self.earlier = set(threading.enumerate())
        # A file no other request decodes: only this test's run can take the pause.
        self.pdf = _PDF + uuid.uuid4().hex.encode("ascii")
        self.hooks = contextlib.ExitStack()
        # The first thread decoding the test's file is held there.
        self.decode = self.hooks.enter_context(
            Pause(Attachment.from_bytes.__code__, self._decodes_this_pdf)
        )

    def _decodes_this_pdf(self, frame_locals: dict[str, Any]) -> bool:
        """Match a decode of this test's :attr:`pdf`: a *matching* of :class:`Pause`.

        Any other thread decoding another file meanwhile is let through.
        """
        return frame_locals.get("data") == self.pdf

    def teardown_method(self) -> None:
        self.hooks.close()  # unhooks the decoder and lets a held thread go on
        (self.dir / "release").write_text("1", encoding="utf-8")
        try:
            # The handlers first (they admit the runs), then every worker,
            # a run re-dispatched by a finished owner included.
            try:
                join_workers(self.handlers, timeout=60)
            finally:
                join_run_workers(self.earlier, timeout=60)
        finally:
            clear_tab_states(_TAB)
        # Reached only once quiescent: a straggler keeps the home it uses.
        self.home.cleanup()

    def _start(self, target: Any, cmd: dict[str, Any]) -> threading.Thread:
        """Run the handler ``target(cmd)`` on a daemon thread that teardown joins."""
        handler = threading.Thread(target=target, args=(cmd,), daemon=True)
        handler.start()  # one that cannot start is not joined
        self.handlers.append(handler)
        return handler

    def _run_cmd(self, prompt: str, attachments: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "type": "run",
            "tabId": _TAB,
            "prompt": prompt,
            "workDir": str(self.work_dir),
            "useWorktree": False,
            "isParallel": False,
            "autoCommit": False,
            "classifyTasks": False,
            "seaPath": str(self.script),
            "attachments": attachments,
        }

    def test_stop_during_a_fresh_runs_attachment_decode_is_accepted(self) -> None:
        """The run is registered before its files are decoded, so the Stop lands."""
        # No SEA: the worker reaches the decode right after setup, and
        # the unknown model makes the run fail before any network call
        # should the Stop not get it first.
        cmd = {**self._run_cmd("go", [_wire(self.pdf)]), "model": _UNKNOWN_MODEL}
        del cmd["seaPath"]
        handler = self._start(self.server._cmd_run, cmd)
        assert self.decode.paused.wait(30), "the attachment was never decoded"

        # A thread is inside the decoder.  Only a registered run can
        # be stopped: with the decode in the handler, before the run
        # exists, the Stop found nothing and the run started anyway.
        stop_task(self.server, _TAB)
        ack = _find(self.printer, "stop_ack")
        assert ack is not None, "the stop was not acknowledged"
        assert ack["accepted"] is True, (
            "BUG: the Stop sent while the fresh run's attachment was being "
            "decoded found no run to stop"
        )

        self.decode.release()
        handler.join(timeout=30)
        assert not handler.is_alive()
        assert not self.decode.expired, "the decoder was held past its 60 s hold"
        result = _wait(self.printer, "result", timeout=30)
        assert result is not None, "the stopped run never ended"
        assert result["success"] is False
        assert _wait(self.printer, "status", timeout=30, running=False) is not None

    def test_followup_sent_while_the_owner_finishes_is_not_lost(self) -> None:
        """A follow-up with a file is queued the moment it arrives, before any decode."""
        self.server._cmd_run(self._run_cmd("first run", []))
        _wait_file(self.dir / "entered")
        with agent_state.STATE_LOCK:
            owner = agent_state.find_by_tab(_TAB)
        assert owner is not None and owner.running()

        followup = {
            "tabId": _TAB,
            "prompt": "also read this",
            "attachments": [_wire(self.pdf)],
        }
        handler = self._start(self.server._cmd_append_user_message, followup)
        # The handler either queued the message at once (fixed) or is
        # parked in the decoder with the owner not yet chosen (bug).
        assert wait_for(lambda: not handler.is_alive() or self.decode.paused.is_set()), (
            "the follow-up's handler neither returned nor reached the decoder"
        )

        # The owner finishes while the follow-up's file is decoded.
        # Queued already, the message is a leftover that
        # ``_release_run_state`` hands to the re-dispatch; still being
        # decoded, it finds no owner afterwards and is dropped.
        (self.dir / "release").write_text("1", encoding="utf-8")
        assert _wait(self.printer, "status", timeout=30, running=False) is not None
        self.decode.release()
        handler.join(timeout=30)
        assert not handler.is_alive()

        wait_for(lambda: len(self.server.runs) >= 2, timeout=10)
        assert len(self.server.runs) == 2, (
            "BUG: the follow-up sent while its owner finished was dropped instead of re-submitted"
        )
        redispatched = self.server.runs[1]
        assert redispatched["prompt"] == "also read this"
        assert [
            (a["mimeType"], base64.b64decode(a["data"])) for a in redispatched["attachments"]
        ] == [("application/pdf", self.pdf)]
        # The re-submitted run itself ends (its SEA raises at once).
        wait_for(lambda: len(self.printer.events_of_type("result")) >= 2)
        assert len(self.printer.events_of_type("result")) == 2


@pytest.mark.parametrize(
    "raw",
    [
        {"mimeType": "application/pdf", "data": "%%%not base64"},
        {"mimeType": "application/pdf", "data": "AAA"},
    ],
)
def test_pending_attachment_with_undecodable_base64_is_empty(raw: dict[str, str]) -> None:
    """Base64 that passes the shape check but fails to decode yields an empty file."""
    from kiss.server.task_runner import PendingAttachment

    att = PendingAttachment(raw)
    with pytest.raises(AttributeError):
        _ = att.name
    assert att.data == b""
    assert att.mime_type == "application/octet-stream"


def test_pending_attachments_shape_check() -> None:
    """Wrong-shaped entries are dropped up front; a good one decodes on first read."""
    from kiss.server.task_runner import PendingAttachment, pending_attachments

    assert pending_attachments("nope") is None
    assert pending_attachments([]) is None
    assert pending_attachments([1, {"data": 3}, {"mimeType": 4}]) is None
    pending = pending_attachments([_wire(_PDF), "junk"])
    assert pending is not None and len(pending) == 1
    att = pending[0]
    assert isinstance(att, PendingAttachment)
    # Nothing is decoded yet: the entry as it came, and where the file
    # was dragged from (nowhere here), which is no part of its bytes.
    assert att.__dict__ == {"_raw": _wire(_PDF), "path": ""}
    assert att.data == _PDF
    assert att.mime_type == "application/pdf"
    assert att.to_data_url() == Attachment(_PDF, "application/pdf").to_data_url()

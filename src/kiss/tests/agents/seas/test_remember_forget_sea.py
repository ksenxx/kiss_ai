# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the bundled ``/remember`` and ``/forget`` agents
(:mod:`kiss.agents.seas.remember.remember_sea`, :mod:`kiss.agents.seas.forget.forget_sea`)
and their storage layer (:mod:`kiss.agents.seas.agents_md`).

The tools write the real ``$KISS_HOME/AGENTS.md`` of the test session
(``KISS_HOME`` is a temporary directory, see ``conftest.py``).  The
agent-level tests run a real :class:`ChatSorcarAgent` ReAct loop against
the scripted local chat-completions server configured from each SEA's
methods, so the tools are really offered and executed, their replies
really reach the model as tool results, and the stored instruction
really reaches the next task's system prompt.  (The scripted model's
finish text is fixed, so what the model writes is not under test.)
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, Timer
from typing import Any

import pytest

from kiss.agents.seas import agents_md
from kiss.agents.seas.base.base_sea import BaseSea
from kiss.agents.seas.forget import forget_sea
from kiss.agents.seas.forget.forget_sea import ForgetSea
from kiss.agents.seas.remember import remember_sea
from kiss.agents.seas.remember.remember_sea import RememberSea
from kiss.agents.sorcar import sea_commands
from kiss.core.utils import (
    _publish_in_flight,
    read_bytes_if_file,
    read_bytes_waiting_for_writer,
    replace_waiting_for_readers,
)
from kiss.tests.agents.seas.conftest import run_sea
from kiss.tests.agents.seas.sea_contract import (
    assert_worker_contract,
    system_message,
    tool_names,
    tool_results,
)
from kiss.tests.agents.sorcar.local_model_server import finish_body, tool_call_body
from kiss.tests.server.pause import Pause, Pauses


@pytest.fixture(autouse=True)
def _fresh_agents_md() -> Iterator[Path]:
    """Start and end every test without a ``AGENTS.md`` in the test KISS_HOME."""
    path = agents_md.agents_md_path()
    path.unlink(missing_ok=True)
    yield path
    path.unlink(missing_ok=True)


def _run(sea: BaseSea, prompt: str, script: list[bytes], work_dir: Path) -> tuple[Any, list]:
    """Run *sea* on *prompt* against the scripted model; return (parsed result, requests)."""
    run = sea_commands.evaluate_sea([sea], prompt)
    assert run.prompt == prompt
    return run_sea(run, script, work_dir, max_steps=6)


def test_sea_methods_follow_the_contract() -> None:
    """Both SEAs pin their run: own prompt, own tool, bash profile, no extras."""
    # ``system_prompt`` replaces the assembled prompt; ``tools`` appends.
    assert RememberSea().system_prompt("ASSEMBLED") == remember_sea.SYSTEM_PROMPT
    assert "`remember_instruction`" in remember_sea.SYSTEM_PROMPT
    assert RememberSea().tools([print]) == [
        print,
        remember_sea.remember_instruction,
        agents_md.list_instructions,
    ]
    assert ForgetSea().system_prompt("ASSEMBLED") == forget_sea.SYSTEM_PROMPT
    assert "`forget_instruction`" in forget_sea.SYSTEM_PROMPT
    assert "`list_instructions`" in forget_sea.SYSTEM_PROMPT
    assert ForgetSea().tools([]) == [forget_sea.forget_instruction, agents_md.list_instructions]
    for module, sea in ((remember_sea, RememberSea()), (forget_sea, ForgetSea())):
        assert_worker_contract(module, sea, {"tool_profile": "bash", "max_budget": 1.0})


def test_remember_creates_the_file_and_appends_bullets(_fresh_agents_md: Path) -> None:
    """The first instruction creates the file with a heading; later ones append."""
    path = _fresh_agents_md
    assert agents_md.list_instructions() == f"No instructions are stored in {path}."
    assert agents_md.read_instructions() == []

    reply = remember_sea.remember_instruction("Always reply in British English")
    assert reply == f"Remembered in {path}: Always reply in British English"
    assert path.read_text() == "# User instructions\n\n- Always reply in British English\n"

    # Newlines and runs of spaces collapse into one bullet line; a
    # leading bullet marker typed by the user is not doubled.
    reply = remember_sea.remember_instruction("-   Run   tests\nbefore   finishing  ")
    assert reply == f"Remembered in {path}: Run tests before finishing"
    assert path.read_text() == (
        "# User instructions\n\n- Always reply in British English\n- Run tests before finishing\n"
    )
    assert agents_md.list_instructions() == (
        "1. Always reply in British English\n2. Run tests before finishing"
    )


def test_remember_rejects_empty_and_duplicate_instructions(_fresh_agents_md: Path) -> None:
    """An empty instruction writes nothing; a repeat (any case/spacing) writes nothing."""
    path = _fresh_agents_md
    assert remember_sea.remember_instruction("  \n ") == (
        "Error: the instruction is empty; nothing was remembered."
    )
    assert not path.exists()
    remember_sea.remember_instruction("Use uv, not pip")
    before = path.read_text()
    assert remember_sea.remember_instruction("use  UV, not PIP") == (
        f"Already remembered in {path}: use UV, not PIP"
    )
    assert path.read_text() == before
    # A hand-written bullet with odd spacing is normalized before comparing too.
    path.write_text("-   Use   uv\n")
    assert remember_sea.remember_instruction("use uv") == f"Already remembered in {path}: use uv"
    assert path.read_text() == "-   Use   uv\n"


def test_bullet_markers_never_become_instructions(_fresh_agents_md: Path) -> None:
    """Marker-only text is empty; nested markers are stripped on both store and remove."""
    path = _fresh_agents_md
    for marker_only in ("- ", "*\n ", "+\t", "- - ", "-"):
        assert remember_sea.remember_instruction(marker_only).startswith("Error: "), marker_only
    assert not path.exists()
    assert remember_sea.remember_instruction("- - Nested rule") == (
        f"Remembered in {path}: Nested rule"
    )
    # A nested bullet the user wrote by hand is matched by its text alone.
    path.write_text(path.read_text() + "- - Hand written\n")
    assert agents_md.read_instructions() == ["Nested rule", "- Hand written"]
    assert forget_sea.forget_instruction("- - Nested rule") == (f"Forgot from {path}: Nested rule")
    assert forget_sea.forget_instruction("hand written") == (f"Forgot from {path}: - Hand written")
    assert path.read_text() == "# User instructions\n\n"


def test_a_blank_bullet_of_many_spaces_is_read_in_linear_time(_fresh_agents_md: Path) -> None:
    """A marker followed by 100 000 spaces is no instruction and takes no time to read.

    The bullet pattern tried the rest of the line again from every one of
    those spaces (43 s of CPU time for this line), under the lock every
    ``/remember`` and ``/forget`` waits on.
    """
    path = _fresh_agents_md
    blank = "-" + " " * 100_000 + "\n"
    path.write_text(f"- Use uv\n{blank}-   Keep it\t \n")
    started = time.thread_time()
    assert agents_md.read_instructions() == ["Use uv", "Keep it"]
    assert time.thread_time() - started < 5.0
    assert forget_sea.forget_instruction("use uv") == f"Forgot from {path}: Use uv"
    assert path.read_text() == f"{blank}-   Keep it\t \n"


def test_edits_keep_foreign_bytes_and_crlf_endings(_fresh_agents_md: Path) -> None:
    """A cp1252 byte and CRLF endings in a hand-written file survive add and remove."""
    path = _fresh_agents_md
    original = b"# Mine\r\n\r\nProse with a cp1252 \x92 quote.\r\n- Old rule\r\n"
    path.write_bytes(original)
    assert remember_sea.remember_instruction("New rule").startswith("Remembered in ")
    assert path.read_bytes() == original + b"- New rule\r\n"
    assert agents_md.read_instructions() == ["Old rule", "New rule"]
    assert forget_sea.forget_instruction("old rule") == f"Forgot from {path}: Old rule"
    assert path.read_bytes() == (b"# Mine\r\n\r\nProse with a cp1252 \x92 quote.\r\n- New rule\r\n")


def test_edits_keep_every_other_line_byte_for_byte(_fresh_agents_md: Path) -> None:
    """Mixed endings, lone CRs and an unterminated last line are left as they are.

    Only the edited line changes: an added bullet gets the terminator of
    the file's last terminated line (after terminating a bare last line
    so the bullet starts a line of its own), and a removed bullet takes
    exactly its own terminator with it.
    """
    path = _fresh_agents_md
    mixed = b"# Mine\r\nProse \x92\n- Old rule\r\nTail without newline"
    path.write_bytes(mixed)
    remember_sea.remember_instruction("New rule")
    assert path.read_bytes() == mixed + b"\r\n- New rule\r\n"
    forget_sea.forget_instruction("Old rule")
    assert path.read_bytes() == b"# Mine\r\nProse \x92\nTail without newline\r\n- New rule\r\n"

    lone_cr = b"# Mine\rProse\r- Old rule\r"
    path.write_bytes(lone_cr)
    remember_sea.remember_instruction("New rule")
    assert path.read_bytes() == lone_cr + b"- New rule\r"
    assert agents_md.read_instructions() == ["Old rule", "New rule"]

    path.write_bytes(b"- Old rule\nUnrelated prose without trailing newline")
    forget_sea.forget_instruction("Old rule")
    assert path.read_bytes() == b"Unrelated prose without trailing newline"
    remember_sea.remember_instruction("Rule")
    assert path.read_bytes() == b"Unrelated prose without trailing newline\n- Rule\n"


def _in_a_child(
    scenario: str, timeout: float, startup: float = 120.0
) -> tuple[subprocess.Popen[str], str]:
    """Run this module's function *scenario* in a child interpreter; return (reaped child, output).

    The concurrency scenarios' executor threads are joined when their
    interpreter exits, and ``shutdown(wait=False, cancel_futures=True)``
    only skips queued work: a worker wedged by a locking regression would
    hang the pytest process itself once the Future timeout fired.  So the
    deadline is the parent's: a child still running *timeout* seconds
    after it started the scenario is killed and reaped, and comes back
    with a non-zero ``returncode`` (0 means every assertion of the
    scenario held).  The child says when it starts the scenario with a
    line of output, ``ready``: its imports, slow on a loaded machine, are
    no part of *timeout* and have *startup* seconds of their own, after
    which the child is killed and reaped as well.  The child inherits
    ``KISS_HOME`` and so works on the session's AGENTS.md, and imports
    this checkout's ``kiss``.
    """
    # Imported here, in pytest only: at import the conftest gives its process a KISS_HOME
    # of its own, and the child imports this module.
    from kiss.tests.conftest import source_pinned_env

    code = f"from {__name__} import {scenario}; print('ready', flush=True); {scenario}()"
    output = ""
    with subprocess.Popen(  # its exit closes the pipe and reaps the child
        [sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=source_pinned_env(),
    ) as child:
        assert child.stdout is not None
        limit = Timer(startup, child.kill)
        try:
            limit.start()
            for line in iter(child.stdout.readline, ""):  # up to ``ready``, or to the child's end
                output += line
                if line == "ready\n":
                    break
            limit.cancel()
            limit = Timer(timeout, child.kill)
            limit.start()
            output += child.stdout.read()  # up to the child's end, its own or the limit's
            child.wait()  # a child may close its output before it exits: the limit still holds
        finally:  # an interrupted read leaves neither a timer nor a child behind
            limit.cancel()
            child.kill()  # nothing to do for a child that was reaped
    return child, output


_STANDING = "- Always preserve this standing instruction"

#: How much earlier than its timeout a timed wait may end: on Windows the
#: kernel expires a wait on its 15.6 ms timer tick while ``time.monotonic()``
#: reads the high-resolution counter, so a 1 s ``Timer`` can measure 0.993 s.
WAIT_SLACK = 0.02


def test_readers_never_see_a_partial_file_during_updates(_fresh_agents_md: Path) -> None:
    """A task reading AGENTS.md while it is rewritten gets the old or the new text.

    The reader repeats the exact ``perform_task`` read while a writer
    adds and removes a transient rule 200 times.  The reader announces
    each round before the writer starts it, takes at least one snapshot
    per round and keeps sampling until the round's writes are done: that
    guarantees the sample count, not that a snapshot overlaps a given
    write (the scheduler decides that); every snapshot must still
    contain the standing instruction (an in-place truncating write would
    show empty snapshots).  On Windows this also exercises the
    sharing-violation handling on both sides: the writer's replace must
    wait out the reader's open handle and the reader's open must wait
    out the in-flight rename.  The rounds run in a child interpreter
    (see :func:`_in_a_child`) on the file this process prepared.
    """
    remember_sea.remember_instruction(_STANDING)
    child, output = _in_a_child("_readers_scenario", timeout=240)
    assert child.returncode == 0, output
    assert _fresh_agents_md.read_text() == f"# User instructions\n\n{_STANDING}\n"


def _readers_scenario() -> None:
    """The reader/writer rounds of :func:`test_readers_never_see_a_partial_file_during_updates`."""
    path = agents_md.agents_md_path()
    standing = _STANDING
    rounds = 200
    ready = [Event() for _ in range(rounds)]  # ``ready[i]``: the reader reached round i
    written = [Event() for _ in range(rounds)]  # ``written[i]``: round i's writes are done

    def write() -> None:
        try:
            for i in range(rounds):
                assert ready[i].wait(timeout=30), f"the reader never reached round {i}"
                agents_md.add_instruction(f"Transient {i}")
                agents_md.remove_instruction(f"Transient {i}")
                written[i].set()
        finally:
            for event in written:  # a writer failure must not leave the reader spinning
                event.set()

    def read() -> list[str]:
        snapshots = []
        for i in range(rounds):
            ready[i].set()
            while True:  # at least one snapshot per round, then as many as the round lasts
                text = read_bytes_waiting_for_writer(path).decode("utf-8", errors="replace")
                snapshots.append(text)
                if written[i].is_set():
                    break
        return snapshots

    pool = ThreadPoolExecutor(max_workers=2)
    try:  # a stuck worker is reported here; the parent's deadline then ends this interpreter
        writer = pool.submit(write)
        snapshots = pool.submit(read).result(timeout=120)
        writer.result(timeout=120)
    finally:
        for event in ready + written:  # a stuck worker must not block its peer
            event.set()
        pool.shutdown(wait=False, cancel_futures=True)
    assert len(snapshots) >= rounds, len(snapshots)
    bad = [s for s in snapshots if standing not in s]
    assert bad == [], f"{len(bad)} partial snapshots, e.g. {bad[0]!r}"


def _publishes(path: Path, frame_locals: dict[str, Any]) -> bool:
    """Whether the ``replace_waiting_for_readers`` just entered publishes *path*."""
    return Path(frame_locals["target"]) == path


def _misses(path: Path, missed: Event, frame_locals: dict[str, Any]) -> bool:
    """Set *missed* when the ``_publish_in_flight`` just entered is for *path*; hold nobody.

    A read enters it when it has found no file at *path*.
    """
    if frame_locals["path"] == path:
        missed.set()
    return False


@pytest.mark.skipif(sys.platform != "win32", reason="POSIX replaces a file without a gap")
def test_a_read_finding_no_file_while_an_update_is_published_waits_for_it(
    _fresh_agents_md: Path,
) -> None:
    """A task that finds AGENTS.md missing while an update is published gets the update.

    Windows's replace takes the old name away before the staged file has
    it: a loaded machine was seen without its ``AGENTS.md`` for 261 ms.
    The update is held as it starts its replace and the file is removed,
    which is that moment for as long as the test needs it: until the read
    has found no file.
    """
    remember_sea.remember_instruction(_STANDING)
    missed = Event()
    publishing = Pause(
        replace_waiting_for_readers.__code__, functools.partial(_publishes, _fresh_agents_md)
    )
    looking = Pause(
        _publish_in_flight.__code__, functools.partial(_misses, _fresh_agents_md, missed)
    )
    with ThreadPoolExecutor(max_workers=2) as pool, Pauses(publishing, looking):
        update = pool.submit(agents_md.add_instruction, "Transient")
        assert publishing.paused.wait(30), "the update never reached its replace"
        _fresh_agents_md.unlink()
        read = pool.submit(read_bytes_waiting_for_writer, _fresh_agents_md)
        assert missed.wait(30), "the read never found the file missing"
        publishing.release()
        text = read.result(timeout=30).decode()
        assert text == f"# User instructions\n\n{_STANDING}\n- Transient\n"
        assert update.result(timeout=30).startswith("Remembered in ")


def _reads(path: Path, frame_locals: dict[str, Any]) -> bool:
    """Whether the ``read_bytes_waiting_for_writer`` just entered reads *path*."""
    return Path(frame_locals["path"]) == path


def test_a_file_deleted_between_the_look_and_the_read_has_no_instructions(
    _fresh_agents_md: Path,
) -> None:
    """A file removed as it is about to be read is a file without instructions, not an error.

    The reader looked for the file and then opened it: a deletion in
    between raised ``FileNotFoundError`` out of the listing and the task
    prompt.  The read is held as it starts, which is that moment for as
    long as the test needs it, and the file is removed (no handle is on
    it yet, so Windows lets it go as well).  (The other half, Windows
    leaving the name absent while it publishes an update, is the read's
    own wait, which the look used to skip: the test above, on Windows
    only.)
    """
    _fresh_agents_md.write_text("- keep it short\n")
    assert agents_md.read_instructions() == ["keep it short"]
    reading = Pause(
        read_bytes_waiting_for_writer.__code__, functools.partial(_reads, _fresh_agents_md)
    )
    with ThreadPoolExecutor(max_workers=1) as pool, reading:
        read = pool.submit(agents_md.read_instructions)
        assert reading.paused.wait(30), "the read never started"
        _fresh_agents_md.unlink()
        reading.release()
        assert read.result(timeout=30) == []


@pytest.mark.skipif(sys.platform == "win32", reason="needs a named pipe in the file system")
def test_anything_but_a_file_at_the_path_holds_no_instructions(_fresh_agents_md: Path) -> None:
    """A directory or a pipe where AGENTS.md belongs is no file, and the pipe is not waited on.

    Nothing looks at the path before the read any more, so the read has to
    turn these down itself: a plain open of a pipe nobody writes to never
    returns.
    """
    _fresh_agents_md.mkdir()
    try:
        assert read_bytes_if_file(_fresh_agents_md) is None
    finally:
        _fresh_agents_md.rmdir()
    # A read that waits on the pipe would hang its interpreter: it reads in a child.
    child, output = _in_a_child("_pipe_scenario", timeout=30)
    assert child.returncode == 0, output


def _pipe_scenario() -> None:
    """The pipe half of :func:`test_anything_but_a_file_at_the_path_holds_no_instructions`."""
    path = agents_md.agents_md_path()
    os.mkfifo(path)
    assert read_bytes_if_file(path) is None
    assert agents_md.list_instructions().startswith("No instructions are stored in ")


def test_concurrent_remembers_all_land(_fresh_agents_md: Path) -> None:
    """Sixteen simultaneous adds each keep their line: the update is serialized."""
    child, output = _in_a_child("_concurrent_remembers_scenario", timeout=120)
    assert child.returncode == 0, output
    assert sorted(agents_md.read_instructions()) == sorted(
        f"Concurrent rule {i}" for i in range(16)
    )
    assert _fresh_agents_md.read_text().startswith("# User instructions\n\n- Concurrent rule ")


def _concurrent_remembers_scenario() -> None:
    """The sixteen simultaneous adds of :func:`test_concurrent_remembers_all_land`."""
    start = Barrier(16, timeout=30)

    def add(i: int) -> str:
        start.wait()
        return agents_md.add_instruction(f"Concurrent rule {i}")

    pool = ThreadPoolExecutor(max_workers=16)
    try:  # a stuck worker is reported here, well before the parent's deadline ends this interpreter
        replies = list(pool.map(add, range(16), timeout=60))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    assert all(r.startswith("Remembered in ") for r in replies), replies


def test_a_wedged_worker_fails_at_the_deadline_and_is_reaped() -> None:
    """A worker that never returns cannot hang pytest: the child is killed at the deadline, reaped.

    The child gets through its own Future timeout and ``shutdown(wait=False)``
    but never exits (the interpreter joins the wedged thread), which is the
    hang the parent's deadline is for.
    """
    deadline = 10.0  # of the scenario alone: the child's import of this module is not counted
    started = time.monotonic()
    child, output = _in_a_child("_wedged_scenario", timeout=deadline)
    assert time.monotonic() - started >= deadline  # ended by the parent, not by the child
    assert child.returncode not in (None, 0)  # killed, then reaped
    assert "TimeoutError" in output and "the interpreter now joins the wedged worker" in output


def _wedged_scenario() -> None:
    """A worker that never returns, in the scenarios' executor pattern."""
    running = Event()
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        wedged = pool.submit(_wedge, running)
        running.wait(30)  # a job still queued would be cancelled below, and wedge nothing
        wedged.result(timeout=0.1)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        print("the scenario gave up; the interpreter now joins the wedged worker", flush=True)


def _wedge(running: Event) -> None:
    """Set *running*, then never return."""
    running.set()
    Event().wait()


def _start_slowly(seconds: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the test's children say a word and sleep *seconds* before their first import.

    Their interpreter does both in the ``sitecustomize`` module put first on its path.
    """
    (tmp_path / "sitecustomize.py").write_text(
        f"import time\nprint('still starting', flush=True)\ntime.sleep({seconds})\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)


def test_a_child_that_never_starts_its_scenario_is_killed_and_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child stuck before its scenario cannot hang pytest either: its imports have a limit.

    The child never gets to its first import (see :func:`_start_slowly`).
    """
    _start_slowly(600, tmp_path, monkeypatch)
    started = time.monotonic()
    child, output = _in_a_child("_wedged_scenario", timeout=10.0, startup=1.0)
    # Ended by the parent, not by the child.
    assert time.monotonic() - started >= 1.0 - WAIT_SLACK
    assert child.returncode not in (None, 0)  # killed, then reaped
    assert output == "still starting\n"  # its word is no ``ready``


def test_a_slow_start_takes_nothing_from_the_scenario_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child whose start outlasts the scenario's deadline still gets the whole deadline.

    The deadline counts from ``ready``, not from the child's start: the
    scenario gets as far as its own Future timeout (0.1 s) and the child is
    killed a whole deadline after it said ``ready``.
    """
    deadline, slow_start = 2.0, 2.5  # counted from the start, the deadline would end first
    _start_slowly(slow_start, tmp_path, monkeypatch)
    started = time.monotonic()
    child, output = _in_a_child("_wedged_scenario", timeout=deadline)
    elapsed = time.monotonic() - started
    assert child.returncode not in (None, 0)  # killed, then reaped
    assert output.startswith("still starting\n")
    assert "TimeoutError" in output and "the interpreter now joins the wedged worker" in output
    assert elapsed >= slow_start + deadline  # ended by the parent, a deadline after ``ready``


def test_remember_appends_to_a_hand_written_file(_fresh_agents_md: Path) -> None:
    """A user-authored AGENTS.md keeps its text; bullets are appended after it."""
    path = _fresh_agents_md
    path.write_text("# Mine\n\nSome prose.\n* Existing bullet")  # no trailing newline
    remember_sea.remember_instruction("New rule")
    assert path.read_text() == "# Mine\n\nSome prose.\n* Existing bullet\n- New rule\n"
    assert agents_md.read_instructions() == ["Existing bullet", "New rule"]


def test_forget_removes_the_matching_bullet_only(_fresh_agents_md: Path) -> None:
    """Matching ignores case, marker and spacing; prose and other bullets stay."""
    path = _fresh_agents_md
    path.write_text(
        "# Mine\n\nSome prose.\n- Keep this\n- Remove   this one\n\n"
        "## Notes\n+ remove THIS one\nTrailing prose.\n"
    )
    reply = forget_sea.forget_instruction("*  remove this ONE")
    assert reply == f"Forgot from {path}: Remove   this one"
    assert path.read_text() == "# Mine\n\nSome prose.\n- Keep this\n\n## Notes\nTrailing prose.\n"
    assert agents_md.read_instructions() == ["Keep this"]


def test_forget_reports_misses_with_the_stored_list(_fresh_agents_md: Path) -> None:
    """No match or an empty text changes nothing and lists what is stored."""
    path = _fresh_agents_md
    assert forget_sea.forget_instruction("anything") == (
        f"Error: no instruction in {path} matches: anything\n"
        f"Stored instructions:\nNo instructions are stored in {path}."
    )
    assert not path.exists()
    remember_sea.remember_instruction("Rule A")
    remember_sea.remember_instruction("Rule B")
    before = path.read_text()
    assert forget_sea.forget_instruction("Rule") == (
        f"Error: no instruction in {path} matches: Rule\nStored instructions:\n1. Rule A\n2. Rule B"
    )
    assert forget_sea.forget_instruction("   ") == (
        "Error: the instruction is empty; nothing was forgotten."
    )
    assert path.read_text() == before


def test_remember_agent_stores_the_prompt_verbatim(tmp_path: Path, _fresh_agents_md: Path) -> None:
    """With the SEA's configuration the model sees Bash, finish and the two tools.

    The scripted model calls ``remember_instruction`` with the prompt and
    finishes; the file holds the instruction and the tool's reply reached
    the model as the tool result.
    """
    instruction = "Always write commit messages in the imperative mood"
    script = [
        tool_call_body("remember_instruction", {"instruction": instruction}, prompt_tokens=400),
        finish_body("<p>Remembered.</p>", prompt_tokens=500),
    ]
    parsed, agentic = _run(RememberSea(), instruction, script, tmp_path)
    assert parsed["success"] is True
    assert parsed["summary"] == "<p>Remembered.</p>"
    assert _fresh_agents_md.read_text() == f"# User instructions\n\n- {instruction}\n"

    assert len(agentic) == 2, [list(r) for r in agentic]
    for request in agentic:
        names = tool_names(request)
        assert names == {"Bash", "finish", "remember_instruction", "list_instructions"}, names
        assert system_message(request).startswith(remember_sea.SYSTEM_PROMPT)
    user = next(m for m in agentic[0]["messages"] if m["role"] == "user")
    assert instruction in str(user["content"])
    results = tool_results(agentic[1])
    assert len(results) == 1
    # The agent appends a usage line to every tool result; the reply comes first.
    assert results[0].startswith(
        f"Remembered in {_fresh_agents_md}: {instruction}\n"
    )


def test_forget_agent_removes_the_instruction_the_next_task_was_following(
    tmp_path: Path,
    _fresh_agents_md: Path,
) -> None:
    """A stored instruction is in the run's system prompt until ``/forget`` removes it.

    The scripted model first misses (a paraphrase), reads the stored list
    from the error, then removes the stored text exactly and finishes.
    """
    remember_sea.remember_instruction("Always reply in British English")
    remember_sea.remember_instruction("Prefer uv over pip")
    script = [
        tool_call_body(
            "forget_instruction",
            {"instruction": "the British English one"},
            prompt_tokens=400,
        ),
        tool_call_body(
            "forget_instruction",
            {"instruction": "Always reply in British English"},
            prompt_tokens=500,
        ),
        finish_body("<p>Forgot it.</p>", prompt_tokens=600),
    ]
    parsed, agentic = _run(ForgetSea(), "forget the British English one", script, tmp_path)
    assert parsed["success"] is True
    assert parsed["summary"] == "<p>Forgot it.</p>"
    assert _fresh_agents_md.read_text() == "# User instructions\n\n- Prefer uv over pip\n"

    assert len(agentic) == 3, [list(r) for r in agentic]
    for request in agentic:
        names = tool_names(request)
        assert names == {"Bash", "finish", "forget_instruction", "list_instructions"}, names
        system = system_message(request)
        assert system.startswith(forget_sea.SYSTEM_PROMPT)
        # perform_task appended AGENTS.md: the run itself followed both rules.
        assert "- Always reply in British English\n- Prefer uv over pip" in system
    results = tool_results(agentic[2])
    assert len(results) == 2
    assert results[0].startswith(
        f"Error: no instruction in {_fresh_agents_md} matches: the British English one\n"
        "Stored instructions:\n1. Always reply in British English\n2. Prefer uv over pip\n"
    )
    assert results[1].startswith(
        f"Forgot from {_fresh_agents_md}: Always reply in British English\n"
    )

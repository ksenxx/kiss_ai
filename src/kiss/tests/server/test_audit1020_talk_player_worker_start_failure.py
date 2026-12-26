# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a talk whose worker thread cannot start is not remembered as spoken.

``TalkPlayer.play`` recorded the ``talkId`` as spoken under the lock and
then started the playback worker (on the first talk).  When
``Thread.start`` raised (thread exhaustion), the id stayed in the
spoken set, so the same talk re-sent after the pressure passed was
deduped and never played (audit 2026-10-20 C5-F3).  The fix starts the
worker before recording the id, so a failed start leaves nothing
behind.

The failure is real: ``RLIMIT_NPROC`` is lowered to 1 around the first
``play`` (threads count against it for a non-root uid on Linux), so the
thread genuinely cannot start.  Playback is observed through
``KISS_SORCAR_PLAY_CMD`` pointing at a script that records its run.

A start that a task's Stop cuts short after the thread was spawned is
the other half (audit 2026-11-10 B/V7-F1): that thread is not alive
yet, the next ``play`` starts a second one, and both drained the queue.

A Stop landing once the id is recorded, before the clip is queued, left
the talk remembered and never played; and the module's ``shutdown``
forgot the shared player before it had stopped, so a second shutdown
returned with the clip still playing and a talk meanwhile got a fresh
player to play over it (audit 2026-12-13 V7-15, V7-16).
"""

from __future__ import annotations

import _thread
import base64
import os
import shlex
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import FrameType

import pytest

from kiss.server.talk_player import TalkPlayer
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.lock_injection import inject, inject_stop

MP3_B64 = base64.b64encode(b"ID3\x03\x00fake-mp3-" + bytes(range(32))).decode("ascii")


def _wait_for(predicate: Callable[[], bool], timeout: float) -> bool:
    """Poll *predicate* until it holds or *timeout* seconds have passed."""
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.02)
    return predicate()


@pytest.mark.skipif(
    not thread_start_can_be_starved(),
    reason="RLIMIT_NPROC does not starve threads here",
)
def test_talk_admitted_before_a_failed_worker_start_plays_on_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The talk is replayable after the worker could not be started for it."""
    played = tmp_path / "played.txt"
    script = tmp_path / "player.sh"
    script.write_text(f'#!/bin/sh\ncat "$1" >> {shlex.quote(str(played))}\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("KISS_SORCAR_PLAY_CMD", shlex.quote(str(script)))
    monkeypatch.delenv("KISS_SORCAR_PLAY_TIMEOUT", raising=False)
    player = TalkPlayer()
    event = {"talkId": "talk-1", "audioB64": base64.b64encode(b"talk ").decode("ascii")}
    last = {"talkId": "last", "audioB64": base64.b64encode(b"last ").decode("ascii")}
    try:
        with nproc_limit_lowered_to_one(), pytest.raises(RuntimeError):
            player.play(event)

        player.play(event)
        # The clips play in order: once the last one is in, a queued leftover
        # of the failed start would have played the talk a second time.
        player.play(last)
        assert _wait_for(lambda: played.exists() and "last" in played.read_text(), 30.0)
        assert played.read_text() == "talk last ", (
            "the re-sent talk was deduped against the failed admission, or played twice"
        )
    finally:
        player.shutdown()
    assert not player._worker or not player._worker.is_alive()


def test_a_worker_start_cut_short_by_a_stop_leaves_one_drainer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two clips queued after a Stop in ``Thread.start`` still play one after the other."""
    log, gate = tmp_path / "log", tmp_path / "gate"
    script = tmp_path / "player.py"
    script.write_text(
        "import os, time\n"
        f"open({str(log)!r}, 'a').write('start\\n')\n"
        "deadline = time.monotonic() + 60\n"
        f"while not os.path.exists({str(gate)!r}) and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
        f"open({str(log)!r}, 'a').write('end\\n')\n"
    )
    monkeypatch.setenv(
        "KISS_SORCAR_PLAY_CMD", f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"
    )
    monkeypatch.delenv("KISS_SORCAR_PLAY_TIMEOUT", raising=False)
    player = TalkPlayer()

    def stop_once_spawned(frame: FrameType, event: str, arg: object) -> None:
        if event == "c_return" and arg is _thread.start_joinable_thread:
            inject(threading.current_thread())  # the runner's Stop, the thread just spawned

    # A spawned thread comes alive once it gets the GIL: with a long switch
    # interval that is when this thread next blocks, inside the second play.
    interval = sys.getswitchinterval()
    profile = sys.getprofile()  # a profiler of the caller's, restored after the hook
    spawned = None
    try:
        sys.setswitchinterval(5)
        time.sleep(0.05)  # threads that asked for the GIL under the old interval get it here
        sys.setprofile(stop_once_spawned)
        try:
            with pytest.raises(KeyboardInterrupt):
                player.play({"talkId": "cancelled", "audioB64": MP3_B64})
            sys.setprofile(profile)
            spawned = player._worker
            player.play({"talkId": "second", "audioB64": MP3_B64})
        finally:
            sys.setprofile(profile)
            sys.setswitchinterval(interval)
        player.play({"talkId": "third", "audioB64": MP3_B64})
        workers = {spawned, player._worker}
        assert _wait_for(lambda: sum(w in threading.enumerate() for w in workers) == 1, 10.0), (
            "the thread of the interrupted start drains the queue beside its successor"
        )
        gate.write_text("go")
        assert _wait_for(lambda: log.exists() and log.read_text().count("end") == 2, 30.0)
        assert log.read_text().split() == ["start", "end", "start", "end"]
    finally:
        gate.write_text("go")
        player.shutdown()
    assert not any(w and w.is_alive() for w in (spawned, player._worker))


def test_a_stop_as_a_talk_is_admitted_does_not_silence_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The talk a Stop lands on is queued with its id: it plays once, re-sent or not."""
    played = tmp_path / "played.txt"
    script = tmp_path / "player.py"  # Python: Windows runs no ``#!/bin/sh`` script
    script.write_text(
        "import sys\n"
        f"with open(sys.argv[1], 'rb') as clip, open({str(played)!r}, 'ab') as log:\n"
        "    log.write(clip.read())\n"
    )
    monkeypatch.setenv(
        "KISS_SORCAR_PLAY_CMD", f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"
    )
    monkeypatch.delenv("KISS_SORCAR_PLAY_TIMEOUT", raising=False)
    player = TalkPlayer()
    first = {"talkId": "first", "audioB64": base64.b64encode(b"first ").decode("ascii")}
    last = {"talkId": "last", "audioB64": base64.b64encode(b"last ").decode("ascii")}

    profile = sys.getprofile()  # a profiler of the caller's, restored after the hook

    def stop_once_recorded(frame: FrameType, event: str, arg: object) -> None:
        if event == "return" and frame.f_code is TalkPlayer._admit_locked.__code__:
            sys.setprofile(profile)
            inject_stop(threading.current_thread())  # the runner's Stop

    try:
        sys.setprofile(stop_once_recorded)
        try:
            with pytest.raises(KeyboardInterrupt):
                player.play(first)
        finally:
            sys.setprofile(profile)
        player.play(first)  # sent again: the same talk
        player.play(last)
        assert _wait_for(lambda: played.exists() and "last" in played.read_text(), 30.0)
        assert played.read_text() == "first last "
    finally:
        player.shutdown()
    assert not player._worker or not player._worker.is_alive()


# A player that holds the device for a minute unless it is stopped; ``started`` names its pid.
_PLAYER = """
import os, time
with open("starting", "w") as pid:
    pid.write(str(os.getpid()))
os.replace("starting", "started")
time.sleep(60)
"""

# Two shutdowns of the shared player at once, in a process of its own (the
# player is the process's).  Each says when it waits for the worker, which
# is held as it goes to stop the player until both do.
_TWO_SHUTDOWNS = """
import os, sys, threading, time
from kiss.core.processes import pid_alive
from kiss.server import talk_player
from kiss.tests.server.pause import Pause, any_call

def shut_down(waits):
    def note_the_wait(frame, event, arg):
        if event == "call" and frame.f_code is threading.Thread.join.__code__:
            waits.set()
    sys.setprofile(note_the_wait)
    talk_player.shutdown()

player = talk_player.shared_player()
with Pause(talk_player.terminate_process_group.__code__, any_call) as stopping:
    player.play({"talkId": "playing", "audioB64": sys.argv[1]})
    while not os.path.exists("started"):
        time.sleep(0.02)
    with open("started") as pid:
        playing = int(pid.read())
    waits = [threading.Event(), threading.Event()]
    callers = [threading.Thread(target=shut_down, args=(wait,)) for wait in waits]
    callers[0].start()
    assert waits[0].wait(30), "the first shutdown never waited for the worker"
    assert talk_player.shared_player() is player, "a talk now would play over the clip"
    callers[1].start()
    assert waits[1].wait(30), "the second shutdown did not wait for the player the first one stops"
    assert callers[0].is_alive() and callers[1].is_alive() and pid_alive(playing)
    stopping.release()
    for caller in callers:
        caller.join(30)
        assert not caller.is_alive()
assert not pid_alive(playing), "a shutdown returned with the player still running"
assert talk_player.shared_player() is not player, "the next server gets a fresh player"
"""


@pytest.mark.timeout(180)
def test_a_second_shutdown_waits_for_the_player_the_first_one_stops(tmp_path: Path) -> None:
    """The shared player stays the shared one, closed, until its worker has ended.

    The worker is held as it goes to stop the player (the player itself
    cannot be: Windows ends one without a signal it could take its time
    on) until both shutdowns wait for it, so neither can be over before
    the other one came; the second one returned at once, the player
    forgotten, with the clip still playing.
    """
    (tmp_path / "player.py").write_text(_PLAYER)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(sys.path),
        KISS_SORCAR_PLAY_CMD=f"{shlex.quote(sys.executable)} player.py",
    )
    env.pop("KISS_SORCAR_PLAY_TIMEOUT", None)
    done = subprocess.run(
        [sys.executable, "-c", _TWO_SHUTDOWNS, MP3_B64],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=150,
    )
    assert done.returncode == 0, done.stderr

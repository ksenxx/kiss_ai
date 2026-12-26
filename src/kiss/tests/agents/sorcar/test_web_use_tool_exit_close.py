# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A browser step still under way as the interpreter exits opens no browser (T206-32).

The tool's ``atexit`` hook closes its browser from the main thread.  A
step of a thread the exit did not wait for then found no browser and
launched another one: no hook was left to close it, and the throwaway
profile of a sub-agent's tool, deleted by the close, was made again and
stayed on the disk.  Real headless Chromium, real interpreter exit.

The next two tests are the removal of that profile itself, which on
Windows waits for the files the ended browser still has open and goes
by the directory it began with, not by its name: real directories, a
real file in use, a real name that cannot be read.  The last one is
the close of a stopped driver's event loop, on asyncio's own loops.

Not reached without faking the system: a profile whose stat carries no
file id (an ``st_ino`` of 0; every filesystem these tests run on gives
one), and a proactor that keeps its operations under other names than
``_forget_finished_operations`` expects, or has nothing to call by
one of them (the asyncio of every Python this project runs on has them
all; the loop without a proactor of the last test is turned down as
such a proactor is, at the first of the names).
"""

import asyncio
import functools
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from kiss.agents.sorcar.web_use_tool import WebUseTool, _close_loop, _rmtree_when_free
from kiss.core.processes import kill_env_marked, run_process_group
from kiss.tests.conftest import IS_WINDOWS, source_pinned_env
from kiss.tests.server.pause import Pause, Pauses, noted, on_thread

_REFUSED = "Error navigating to about:blank: the interpreter is exiting: no browser is opened"

# One tool keeps loading a page on a daemon thread while the interpreter
# exits.  Exit hooks run last in, first out: the one registered before the
# tool is made runs once the tool's close has returned, and holds the exit
# until one more step has ended.  Every step is one JSON line of the report.
_STEPS_THROUGH_THE_EXIT = """\
import atexit, json, sys, threading
from kiss.agents.sorcar.web_use_tool import WebUseTool

closed, first, stepped = threading.Event(), threading.Event(), threading.Event()


def after_the_tools_close():
    closed.set()
    stepped.wait(120)


def step(tool, report):
    while not stepped.is_set():
        late = closed.is_set()
        result = tool.go_to_url("about:blank")
        with open(report, "a") as out:
            line = {"late": late, "result": result, "pid": tool._browser_pid}
            out.write(json.dumps({**line, "profile": tool._ephemeral_dir}) + "\\n")
        first.set()
        if late:
            stepped.set()
        closed.wait(0.05)


atexit.register(after_the_tools_close)
tool = WebUseTool(headless=True, ephemeral=True)
threading.Thread(target=step, args=(tool, sys.argv[1]), daemon=True).start()
assert first.wait(300), "the first page never loaded"
"""


def test_a_step_still_running_as_the_interpreter_exits_opens_no_browser(tmp_path: Path) -> None:
    home = str(tmp_path / "home")
    script, report = tmp_path / "scenario.py", tmp_path / "steps.jsonl"
    script.write_text(_STEPS_THROUGH_THE_EXIT)
    steps: list[dict[str, str | int | bool | None]] = []
    try:
        result = run_process_group(
            [sys.executable, str(script), str(report)],
            timeout=360,
            env=source_pinned_env(KISS_HOME=home, KISS_BROWSER_SCENARIO=home),
        )
        assert result.returncode == 0, result.stdout + result.stderr
        steps = [json.loads(line) for line in report.read_text().splitlines()]
        assert str(steps[0]["result"]).startswith("Page:"), steps
        assert steps[-1] == {**steps[-1], "late": True, "result": _REFUSED, "pid": None}, steps
        browsers = {step["pid"] for step in steps} - {None}
        assert len(browsers) == 1, f"a browser was launched while the interpreter exited: {steps}"
        profile = str(steps[0]["profile"])
        assert {step["profile"] for step in steps} == {profile}, steps
        assert not os.path.exists(profile), "the exit left the throwaway profile behind"
    finally:
        kill_env_marked(f"KISS_BROWSER_SCENARIO={home}")
        for step in steps:
            shutil.rmtree(str(step["profile"]), ignore_errors=True)


def _load_blank_page(tool: WebUseTool, results: list[str]) -> None:
    results.append(tool.go_to_url("about:blank"))


@pytest.mark.parametrize("held_at", ["_start_playwright", "_launch_browser"])
def test_a_launch_under_way_at_the_exit_close_leaves_no_browser(held_at: str) -> None:
    """The exit's close finds no browser yet.  A launch still starting its driver then asks
    for no browser (it used to open one and close it); one that was about to ask fails on
    the driver the close stopped (it used to leave its throwaway profile behind).  Neither
    leaves a browser, a driver or a profile."""
    tool = WebUseTool(headless=True, ephemeral=True)
    results: list[str] = []
    asked = threading.Event()
    worker = threading.Thread(target=_load_blank_page, args=(tool, results), daemon=True)
    held = Pause(getattr(WebUseTool, held_at).__code__, functools.partial(on_thread, worker))
    seen = Pause(WebUseTool._launch_browser.__code__, functools.partial(noted, asked))
    try:
        with Pauses(held, seen):
            worker.start()
            assert held.paused.wait(120), "the launch never came this far"
            assert tool.close(exiting=True) == "Browser closed."  # the call of the exit hook
            held.release()
            worker.join(300)
        assert not worker.is_alive(), "the launch never ended"
        assert results == [_REFUSED]
        assert (tool._playwright, tool._context, tool._browser_pid) == (None, None, None)
        assert asked.is_set() == (held_at == "_launch_browser")
        profile = tool._ephemeral_dir
        assert profile is None or not os.path.exists(profile), "a throwaway profile was left"
    finally:
        tool.close()


def _remove_profile(path: str, raised: list[OSError]) -> None:
    """Thread body: remove the profile *path* as a close does, and note what that raised."""
    try:
        _rmtree_when_free(path, 60.0)
    except OSError as exc:
        raised.append(exc)


@pytest.mark.skipif(
    not IS_WINDOWS, reason="Windows alone deletes no file in use, and has a removal tried again"
)
def test_a_removal_that_waits_leaves_the_directory_that_took_the_profiles_place(
    tmp_path: Path,
) -> None:
    """A removal is held in its first try, once it has looked at the profile.  The profile
    is taken away meanwhile and its name given to another directory, one of whose files is
    in use: the try fails on that file, and the removal waits.  It went by the name: it
    tried that directory again until the file was free, and deleted it."""
    profile, aside, other = tmp_path / "profile", tmp_path / "aside", tmp_path / "other"
    profile.mkdir()
    other.mkdir()
    (other / "theirs").write_text("kept")
    raised: list[OSError] = []
    worker = threading.Thread(target=_remove_profile, args=(str(profile), raised), daemon=True)
    # Held where a try compares what it found with the directory it began with.
    with Pause(os.path.samestat.__code__, functools.partial(on_thread, worker)) as held:
        worker.start()
        assert held.paused.wait(30), "the removal never came to its first try"
        profile.rename(aside)
        other.rename(profile)
        with (profile / "theirs").open():
            held.release()
            worker.join(30)
        worker.join(30)  # a removal still going on deletes the directory now
    assert not worker.is_alive(), "the removal never ended"
    assert (profile / "theirs").exists(), "the removal deleted the directory that took the place"
    assert [type(exc) for exc in raised] == [FileNotFoundError]


def test_a_removal_that_cannot_tell_its_directory_removes_nothing(tmp_path: Path) -> None:
    """The first look at the profile fails, and not because it is gone: its name leads
    through what cannot be read (a junction to itself on Windows, a file elsewhere).  The
    removal then has no directory to go by and ends with that error.  On Windows it used to
    try again, went by whatever had the name by then, and deleted it."""
    place, theirs = tmp_path / "place", tmp_path / "theirs"
    if IS_WINDOWS:
        junction = ["cmd", "/c", "mklink", "/J", str(place), str(place)]
        subprocess.run(junction, check=True, capture_output=True)
    else:
        place.write_text("a file where a directory is looked for")
    (theirs / "profile").mkdir(parents=True)
    (theirs / "profile" / "kept").write_text("kept")
    raised: list[OSError] = []
    profile = str(place / "profile")
    with pytest.raises(OSError) as look:
        os.lstat(profile)
    assert not isinstance(look.value, FileNotFoundError), "the profile reads as gone"
    worker = threading.Thread(target=_remove_profile, args=(profile, raised), daemon=True)
    worker.start()
    worker.join(5)  # a removal that waits looks again every 50 ms
    if IS_WINDOWS:
        os.rmdir(place)
    else:
        place.unlink()
    theirs.rename(place)
    worker.join(30)
    assert not worker.is_alive(), "the removal never ended"
    assert os.path.exists(os.path.join(profile, "kept")), "the removal deleted what took the name"
    assert [(type(exc), str(exc)) for exc in raised] == [(type(look.value), str(look.value))]


def test_a_drivers_loop_is_closed_only_where_its_close_is_known_to_end(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The loop asyncio makes by default and its selector loop are closed.  A loop of neither
    kind (asyncio's bare base loop: no selector, no proactor) is closed where no close waits
    for a completion port; on Windows it is left open with a warning.  It used to be taken
    for a selector loop there, and closed unchecked."""
    default, selector = asyncio.new_event_loop(), asyncio.SelectorEventLoop()
    other = asyncio.BaseEventLoop()
    try:
        with caplog.at_level(logging.WARNING, logger="kiss.agents.sorcar.web_use_tool"):
            for loop in (default, selector, other):
                _close_loop(loop)
        assert (default.is_closed(), selector.is_closed()) == (True, True)
        assert other.is_closed() != IS_WINDOWS
        warned = [record for record in caplog.records if "left open" in record.getMessage()]
        assert len(warned) == int(IS_WINDOWS), caplog.text
    finally:
        other.close()

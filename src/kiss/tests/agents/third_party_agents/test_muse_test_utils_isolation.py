# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What the thread helpers of ``muse_test_utils`` leave behind.

``traced_worker`` holds its own worker alone and frees it when the
block fails; ``held_at_config_lock`` returns with its call ended,
stopped when need be, whether the block passed or failed, and says
so when the call is still running.  Importing the module changes
nothing of the process that imports it.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from concurrent.futures import Future
from functools import partial
from pathlib import Path

import pytest

from kiss.agents.third_party_agents._channel_agent_utils import config_file_lock
from kiss.core.tool_interrupt import ToolCallInterrupted
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    HoldAt,
    held_at_config_lock,
    traced_worker,
)
from kiss.tests.conftest import source_pinned_env

# What a child that imports the helpers sees of its home and temp directory afterwards.
_IMPORTS_THE_HELPERS = """
import json, os, tempfile
import kiss.tests.agents.third_party_agents.muse_test_utils
print(json.dumps([os.environ["KISS_HOME"], os.environ["TMPDIR"], tempfile.gettempdir()]))
"""


def test_importing_the_helpers_keeps_the_home_and_temp_directory_of_a_child(
    tmp_path: Path,
) -> None:
    """A child interpreter that imports the helpers keeps the home and temp directory it got.

    The module used to import the test conftest, whose import makes a
    session temp directory and a ``KISS_HOME`` of its own: the child of
    the Drive tests (``test_google_drive_agent._in_child``) then ran
    its tool call under another home than the one its test signed in.
    """
    home, tmp = tmp_path / "home", tmp_path / "tmp"
    home.mkdir()
    tmp.mkdir()
    done = subprocess.run(
        [sys.executable, "-c", _IMPORTS_THE_HELPERS],
        env=source_pinned_env(KISS_HOME=str(home), TMPDIR=str(tmp)),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == [str(home), str(tmp), str(tmp)]
    assert list(tmp.iterdir()) == []


def _arrive(arrived: list[str], who: str) -> str:
    """The function the tests hold at its call: note that *who* got in."""
    arrived.append(who)
    return who


def test_traced_worker_holds_its_own_worker_only() -> None:
    """A thread the block starts runs the held function at once; the pool's worker waits.

    The hold used to be installed for every new thread: whichever
    thread called the function first took it, and the worker ran on.
    """
    hold = HoldAt(_arrive.__code__)
    arrived: list[str] = []
    with traced_worker(hold) as pool:
        outsider = threading.Thread(target=_arrive, args=(arrived, "outsider"), daemon=True)
        outsider.start()
        outsider.join(10)
        assert arrived == ["outsider"] and not hold.held.is_set()
        worker = pool.submit(_arrive, arrived, "worker")
        assert hold.held.wait(10) and arrived == ["outsider"]
        hold.release.set()
        assert worker.result(10) == "worker"
    assert arrived == ["outsider", "worker"]


def test_traced_worker_frees_its_held_worker_when_the_block_fails() -> None:
    """The error of a failing block gets out with the held worker let go, not after its hold.

    The pool used to wait for its worker before anything released the
    hold, so the error surfaced only when the hold had run out.
    """
    hold = HoldAt(_arrive.__code__)
    arrived: list[str] = []
    with pytest.raises(LookupError, match="the block failed"):
        with traced_worker(hold) as pool:
            pool.submit(_arrive, arrived, "worker")
            assert hold.held.wait(10)
            raise LookupError("the block failed")
    assert arrived == ["worker"] and not hold.expired


def _keep_lock(path: Path, release: threading.Event, ended: threading.Event) -> None:
    """Take the config lock of *path* and keep it until *release* is set; set *ended* at the end.

    It waits in one blocking call, where no Stop is raised before the call returns.
    """
    try:
        with config_file_lock(path):
            assert release.wait(60), "nothing let the kept lock go"
    finally:
        ended.set()


def test_a_failed_block_waits_for_its_call(tmp_path: Path) -> None:
    """The call has ended when the error of a failed block gets out, and the error is as raised."""
    path = tmp_path / "config.json"
    release, ended = threading.Event(), threading.Event()
    release.set()
    with pytest.raises(FileExistsError) as failure:
        with held_at_config_lock(path, partial(_keep_lock, path, release, ended)):
            raise FileExistsError("the block failed")
    assert ended.is_set() and not hasattr(failure.value, "__notes__")


@pytest.mark.parametrize("block_error", [FileExistsError("the block failed"), None])
def test_a_call_that_outlives_the_block_is_stopped(
    tmp_path: Path, block_error: Exception | None
) -> None:
    """A call still running after the block is stopped, and the block fails naming it.

    It used to be left on its thread, here with the config lock in its
    hands, while the next test ran; after a failed block nothing said so.
    A failed block keeps its own error and gets the note.  The call has
    ended when the block is left: the helper woke it from its wait, and
    what ended it is the Stop.
    """
    path = tmp_path / "config.json"
    release, ended = threading.Event(), threading.Event()
    keep = partial(_keep_lock, path, release, ended)
    kept: list[Future[None]] = []
    try:
        with pytest.raises(type(block_error or AssertionError())) as failure:
            with held_at_config_lock(path, keep, 0.2, wake=release.set) as outcome:
                kept.append(outcome)
                if block_error is not None:
                    raise block_error
        # ``ended`` is set once the call has let the config lock go.
        assert ended.is_set() and isinstance(kept[0].exception(0), ToolCallInterrupted)
        reported = getattr(failure.value, "__notes__", None) or failure.value.args
        assert list(reported) == ["the call held at the config lock never finished"]
    finally:
        release.set()


def test_a_call_that_no_stop_ends_fails_the_block_as_still_running(tmp_path: Path) -> None:
    """A call in a wait that nothing wakes outlives its Stop: the block fails saying so.

    The helper used to return as if the call had been stopped, while
    the call went on with the config lock in its hands.
    """
    path = tmp_path / "config.json"
    release, ended = threading.Event(), threading.Event()
    try:
        with pytest.raises(RuntimeError, match="is still running after its Stop"):
            with held_at_config_lock(path, partial(_keep_lock, path, release, ended), 0.2):
                pass
        assert not ended.is_set()
    finally:
        release.set()
    assert ended.wait(10)

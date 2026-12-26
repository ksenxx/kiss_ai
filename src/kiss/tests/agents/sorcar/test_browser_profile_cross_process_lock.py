# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The browser profile guard must be machine-wide, not per-process.

``_launch_browser`` once protected the check-then-use sequence
(``_resolve_user_data_dir`` → ``_clean_singleton_locks`` → launch) with a
``threading.RLock`` only; today the ``<profile>.lock`` file lock
(``_profile_lock``) is the sole guard, excluding threads and processes
alike since every holder opens its own file description.  The guarded
resource — the Chromium profile directory — is shared by *every* kiss process
on the machine (the ``kiss-web`` daemon, a CLI run, channel agents), so a
process-local lock gives no mutual exclusion at all: two processes both see a
lock-free profile, and the second one deletes the first one's live
``SingletonLock`` before opening the same profile a second time.  Chromium
then has one profile open twice, and the persisted logins the class promises
to preserve are corrupted.

These tests use two real OS processes, a real file lock, and two real
headless Chromium launches against a temp profile — never the user's real
``~/.kiss/browser_profile``.
"""

import functools
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.web_use_tool import WebUseTool, _read_lock_pid
from kiss.core.file_lock import exclusive_file_lock, lock_exclusive
from kiss.core.processes import (
    kill_env_marked,
    pid_alive,
    popen_process_group,
    run_process_group,
    terminate_process_group,
)
from kiss.tests.conftest import posix_only, source_pinned_env
from kiss.tests.server.pause import Pause, Pauses

#: Never a live process: above every POSIX pid_max (Linux caps it at 2**22,
#: macOS at 99998).  A reaped child's pid would do only until it is reused.
_DEAD_PID = 2**22 + 1

#: The children's wait for a file the test writes: bounded, so a test that
#: failed (or died) before writing it strands no child.
_WAIT_FOR = """
import os, sys, time
from pathlib import Path


def wait_for(path, timeout=300):
    deadline = time.monotonic() + timeout
    while not os.path.exists(path):
        if time.monotonic() > deadline:
            sys.exit(f"timed out waiting for {path}")
        time.sleep(0.02)
"""

#: Driver run in two concurrent processes.  Both wait for ``<gate>.go`` so
#: they enter the profile-resolution window together, then each writes to
#: ``<me>.open`` the command line of its Chromium, read over CDP
#: (``SystemInfo.getInfo``), and keeps the browser open until
#: ``<gate>.release``: the ``--user-data-dir`` there is the profile it
#: holds while the other holds its own.  Chromium's ``SingletonLock`` would
#: name it on POSIX only (Windows Chromium holds a ``lockfile`` instead),
#: and a second Chromium opening the same profile replaces the first one's
#: lock, so a doubly opened profile would show as held by one process only.
_BROWSER_DRIVER = (
    _WAIT_FOR
    + """
from kiss.agents.sorcar.web_use_tool import WebUseTool, _cdp_call

profile, gate, me = sys.argv[1:4]
Path(me + ".ready").write_text("")
wait_for(gate + ".go")
tool = WebUseTool(user_data_dir=profile, headless=True)
try:
    tree = tool.go_to_url("data:text/html,<h1>profile lock</h1>")
    assert "profile lock" in tree, tree
    browser = tool._context.browser
    cdp = _cdp_call(browser, browser._impl_obj.new_browser_cdp_session())
    command_line = _cdp_call(browser, cdp.send("SystemInfo.getInfo"))["commandLine"]
    Path(me + ".part").write_text(command_line, encoding="utf-8")
    os.replace(me + ".part", me + ".open")
    wait_for(gate + ".release")
finally:
    tool.close()
"""
)

#: Driver that holds the shared inter-process file lock from writing
#: ``<gate>.held`` until the test writes ``<gate>.release``.
_LOCK_HOLDER = (
    _WAIT_FOR
    + """
from kiss.core.file_lock import exclusive_file_lock

lock_path, gate = sys.argv[1:3]
with exclusive_file_lock(Path(lock_path)):
    Path(gate + ".held").write_text("")
    wait_for(gate + ".release")
"""
)


def _spawn(procs: list[subprocess.Popen], script: Path, *args: str, log: Path) -> None:
    """Start a child interpreter running *script* in its own process group, add it to *procs*.

    Its output goes to *log*; its home is the folder *script* is in.
    """
    env = {**os.environ, "KISS_HOME": str(script.parent)}
    with open(log, "w") as out:
        procs.append(
            popen_process_group(
                [sys.executable, str(script), *args], stdout=out, stderr=subprocess.STDOUT, env=env
            )
        )


def _logs(folder: Path) -> str:
    """The children's output: every ``*.log`` in *folder*."""
    return "\n".join(log.read_text() for log in sorted(folder.glob("*.log")))


@contextmanager
def _children(gate: Path) -> Iterator[list[subprocess.Popen]]:
    """A list for :func:`_spawn`; its children are released and ended at the end.

    The end writes ``<gate>.go`` and ``<gate>.release`` (a failed test
    has not), gives each child 120 s to exit and ends the process
    group of one still running.
    """
    procs: list[subprocess.Popen] = []
    try:
        yield procs
    finally:
        for name in ("go", "release"):
            Path(f"{gate}.{name}").write_text("")
        for proc in procs:
            try:
                proc.wait(120)
            except subprocess.TimeoutExpired:
                terminate_process_group(proc)


def _await(prefixes: list[Path], suffix: str, procs: list[subprocess.Popen]) -> None:
    """Wait up to 300 s for every ``<prefix><suffix>`` file; fail once a child of *procs* exits."""
    deadline = time.monotonic() + 300
    while not all(Path(f"{prefix}{suffix}").exists() for prefix in prefixes):
        exited = [proc.returncode for proc in procs if proc.poll() is not None]
        assert not exited, f"a child exited ({exited}) first:\n{_logs(prefixes[0].parent)}"
        assert time.monotonic() < deadline, f"no {suffix} file:\n{_logs(prefixes[0].parent)}"
        time.sleep(0.02)


def test_file_lock_excludes_other_processes(tmp_path):
    """The shared helper's lock, held by another OS process, is not this one's to take."""
    script = tmp_path / "lock_holder.py"
    script.write_text(_LOCK_HOLDER, encoding="utf-8")
    lock_path, gate = tmp_path / "shared.lock", tmp_path / "gate"
    with _children(gate) as procs:
        _spawn(procs, script, str(lock_path), str(gate), log=tmp_path / "holder.log")
        _await([gate], ".held", procs)
        with exclusive_file_lock(lock_path, blocking=False) as free:
            assert not free, "this process took the lock another one holds"
        Path(f"{gate}.release").write_text("")
        assert procs[0].wait(120) == 0, _logs(tmp_path)
    with exclusive_file_lock(lock_path, blocking=False) as free:
        assert free, "the lock outlived its holder"


def _held_profiles(command_line: str, profile: Path) -> list[str]:
    """Which of *profile* and its first two variants *command_line*'s ``--user-data-dir`` names.

    Matched whole, the path quoted or not (Windows quotes one with a
    space in it), so a path with spaces is neither cut short nor taken
    for the variant it is a prefix of.
    """
    candidates = [str(profile), f"{profile}_1", f"{profile}_2"]
    return [
        path
        for path in candidates
        if re.search(f'--user-data-dir="?{re.escape(path)}"?(?:\\s|$)', command_line)
    ]


def test_two_processes_never_share_one_browser_profile(tmp_path):
    """Concurrent kiss processes must not open the same profile directory.

    Both browsers are open when their profiles are read: each child
    keeps its own until the test has both command lines.
    """
    script = tmp_path / "browser_driver.py"
    script.write_text(_BROWSER_DRIVER, encoding="utf-8")
    profile = tmp_path / "browser profile"
    gate, children = tmp_path / "gate", [tmp_path / "one", tmp_path / "two"]
    with _children(gate) as procs:
        for me in children:
            _spawn(procs, script, str(profile), str(gate), str(me), log=Path(f"{me}.log"))
        _await(children, ".ready", procs)
        Path(f"{gate}.go").write_text("")
        _await(children, ".open", procs)
        held = [_held_profiles(Path(f"{me}.open").read_text("utf-8"), profile) for me in children]
    assert [proc.returncode for proc in procs] == [0, 0], _logs(tmp_path)
    assert [len(paths) for paths in held] == [1, 1], held
    assert held[0] != held[1], f"both processes opened the same Chromium profile: {held}"
    assert [str(profile)] in held, held


def _cleans(profile: str, entry: dict[str, Any]) -> bool:
    """A :class:`Pause` hook: the singleton files of *profile* are about to be removed."""
    return bool(entry["profile_dir"] == profile)


def _isolated_launch_test(test: Callable[..., None]) -> Callable[..., None]:
    """Keep a wedged browser launcher (and its descendants) out of the pytest process."""

    @functools.wraps(test)
    def run(tmp_path: Path, **kwargs: Any) -> None:
        home = str(tmp_path / "child-home")
        try:
            result = run_process_group(
                [
                    sys.executable,
                    "-c",
                    "import os, tempfile; from pathlib import Path; tmp = tempfile.gettempdir(); "
                    f"import {__name__} as t; "
                    "os.environ['TMPDIR'] = tempfile.tempdir = tmp; "
                    f"t.{test.__name__}.__wrapped__(Path({str(tmp_path)!r}), **{kwargs!r})",
                ],
                timeout=420,
                env=source_pinned_env(KISS_HOME=home, KISS_BROWSER_SCENARIO=home),
            )
            assert result.returncode == 0, result.stdout + result.stderr
        finally:
            # Chromium/Xvfb may start a new session, outside the child's group.
            kill_env_marked(f"KISS_BROWSER_SCENARIO={home}")

    return run


@contextmanager
def _launches(
    tools: list[WebUseTool],
) -> Iterator[tuple[list[threading.Thread], list[threading.Event], float]]:
    """Owners stay alive until explicit release under one shared scenario deadline.

    A missed deadline is a worker failure, not a silent early close. Cleanup
    collects worker errors and checks every started thread even when yield raises.
    The surrounding isolated scenario bounds a launcher that cannot be joined.
    """
    opened, close = [threading.Event() for _ in tools], threading.Event()
    errors: list[BaseException] = []
    deadline = time.monotonic() + 240

    def owner(tool: WebUseTool, event: threading.Event) -> None:
        try:
            try:
                tool._ensure_browser()
                event.set()
                assert close.wait(max(0, deadline - time.monotonic())), "owner was not released"
            finally:
                tool.close()
        except BaseException as exc:
            errors.append(exc)
        finally:
            event.set()  # wake the receiver on launch failure too

    threads = [
        threading.Thread(target=owner, args=(tool, event), daemon=True)
        for tool, event in zip(tools, opened)
    ]
    try:
        yield threads, opened, deadline
        assert time.monotonic() < deadline, "profile scenario exceeded its deadline"
    finally:
        close.set()
        cleanup_deadline = time.monotonic() + 60
        for thread in threads:
            if thread.ident is not None:
                thread.join(max(0, cleanup_deadline - time.monotonic()))
        if any(thread.is_alive() for thread in threads):
            errors.append(AssertionError("a launch outlived its close"))
        if errors:
            raise BaseExceptionGroup("profile launch workers failed", errors)


@posix_only("real browser launch worker cleanup")
@_isolated_launch_test
def test_launches_joins_on_parent_failure(tmp_path):
    """An assertion in the receiving thread still releases, closes and joins its owner."""
    tool = WebUseTool(user_data_dir=str(tmp_path / "prof"), headless=True)
    threads: list[threading.Thread] = []
    pid: int | None = None
    with pytest.raises(RuntimeError, match="parent failed"):
        with _launches([tool]) as (threads, opened, deadline):
            threads[0].start()
            assert opened[0].wait(max(0, deadline - time.monotonic()))
            pid = tool._browser_pid
            assert pid is not None and pid_alive(pid)
            raise RuntimeError("parent failed")
    assert not threads[0].is_alive()
    assert pid is not None and not pid_alive(pid)


@posix_only("real browser launch worker failure")
@_isolated_launch_test
def test_launches_propagates_worker_failure(tmp_path):
    """A real invalid profile path reports its exception instead of timing out silently."""
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("file")
    tool = WebUseTool(user_data_dir=str(blocked / "profile"), headless=True)
    threads: list[threading.Thread] = []
    with pytest.raises(BaseExceptionGroup, match="profile launch workers failed") as caught:
        with _launches([tool]) as (threads, opened, deadline):
            threads[0].start()
            assert opened[0].wait(max(0, deadline - time.monotonic()))
    assert not threads[0].is_alive()
    assert any(isinstance(error, OSError) for error in caught.value.exceptions), caught.value


def _enters_wait(
    thread: threading.Thread, lock: str, reached: threading.Event, frame_locals: dict[str, Any]
) -> bool:
    """A :class:`Pause` hook that holds nothing: set *reached* when *thread* comes to *lock*."""
    name = getattr(frame_locals["target"], "name", "")
    if threading.current_thread() is thread and os.path.realpath(name) == lock:
        reached.set()
    return False


@functools.cache
def _learn_user_agent() -> None:
    """Launch a browser, once in this process, so that none after it is launched twice.

    Without a virtual display (macOS) the first headless launch of a
    process is closed once it has reported its user agent and launched
    again with the headed one (``_reconcile_headless_user_agent``).  That
    second launch chooses its profile anew, no lock held since the first:
    which of two tools launching at once ends in which directory is then
    decided after the launch that :func:`_second_launch_waits` holds.
    The launch made here is that first one; the later ones are given the
    user agent up front.
    """
    tool = WebUseTool(user_data_dir=None, headless=True)
    try:
        tool._ensure_browser()
    finally:
        tool.close()


def _second_launch_waits(tools: list[WebUseTool], cleaned: Path, ends_in: str) -> None:
    """The second tool's launch waits for the first's, held where it cleans *cleaned*.

    Released, the first has *cleaned* and the second opens *ends_in*: each
    browser is launched once (:func:`_learn_user_agent`).
    """
    _learn_user_agent()
    contended = os.path.realpath(f"{os.path.realpath(cleaned)}.lock")  # the first one's
    reached = threading.Event()
    with _launches(tools) as (launches, opened, deadline):
        held = Pause(
            WebUseTool._clean_singleton_locks.__code__,
            functools.partial(_cleans, str(cleaned)),
        )
        waits = Pause(
            lock_exclusive.__code__,
            functools.partial(_enters_wait, launches[1], contended, reached),
        )
        with Pauses(held, waits):
            launches[0].start()
            assert held.paused.wait(60), "the first launch never reached the profile's cleanup"
            launches[1].start()
            assert reached.wait(45), "the second launch never came to the first one's lock"
            with exclusive_file_lock(Path(contended), blocking=False) as free:
                assert not free, "the lock the second launch came to is not held"
            assert not opened[1].wait(2), "the second launch did not wait for the lock"
            assert not held.expired, "the first launch's hold ran out"
            held.release()
            for event in opened:
                assert event.wait(max(0, deadline - time.monotonic())), "browser did not open"
        assert tools[0]._browser_pid and tools[1]._browser_pid
        assert _read_lock_pid(str(cleaned)) == tools[0]._browser_pid
        assert _read_lock_pid(ends_in) == tools[1]._browser_pid


@posix_only("a symlink to the profile; Chromium's SingletonLock names the profile's holder")
@_isolated_launch_test
def test_a_profile_and_a_link_to_it_are_one_profile_to_the_guard(tmp_path):
    """A launch through a symlink to a profile waits for the launch that has the profile (S18/F1).

    The lock file was named for the path as given, so the directory and
    a link to it were guarded by two locks: the launch through the link
    opened the profile the first launch had chosen and was about to
    clean, which then removed that browser's live ``SingletonLock`` and
    opened the profile a second time.  The first launch is held where
    it removes the singleton files, the lock its own.
    """
    actual, alias = tmp_path / "actual", tmp_path / "alias"
    actual.mkdir()
    alias.symlink_to(actual, target_is_directory=True)
    tools = [WebUseTool(user_data_dir=str(path), headless=True) for path in (actual, alias)]
    _second_launch_waits(tools, actual, f"{alias}_1")


@posix_only("Chromium's SingletonLock names the profile's holder; a symlink to a profile")
@pytest.mark.parametrize("linked", [False, True], ids=["named", "linked"])
@_isolated_launch_test
def test_a_variant_and_the_profile_it_also_is_are_one_profile_to_the_guard(tmp_path, linked):
    """A launch that moves on to ``<profile>_1`` holds off one of that directory as a profile.

    S15-10: the locks were named for the profile a tool is given alone.
    A tool whose profile was busy chose ``<profile>_1`` under its own; a
    tool given that directory itself (or the one a link of that name
    leads to) held another, so it opened the profile the first was
    about to clean, which then removed that browser's live
    ``SingletonLock`` and opened the profile a second time.  The first
    launch is held where it removes the singleton files of the variant,
    whose lock it has taken as well.
    """
    base, variant = tmp_path / "data", tmp_path / "data_1"
    base.mkdir()
    (base / "SingletonLock").symlink_to(f"testhost-{os.getpid()}")  # a live browser has it
    profile = variant
    if linked:
        profile = tmp_path / "elsewhere"
        profile.mkdir()
        variant.symlink_to(profile, target_is_directory=True)
    tools = [WebUseTool(user_data_dir=str(path), headless=True) for path in (base, profile)]
    _second_launch_waits(tools, variant, f"{profile}_1")


@posix_only("Chromium's SingletonLock names the profile's holder")
@_isolated_launch_test
def test_a_variant_under_launch_as_a_profile_is_neither_deleted_nor_chosen(tmp_path):
    """A launch leaves ``<profile>_1`` alone while another tool launches it as its profile.

    S15-10, the other order: a crashed browser's ``SingletonLock`` made
    the directory a stale variant to a launch of the busy ``<profile>``,
    which deleted it with all that the other tool had stored there, then
    chose it and opened it under the other tool's launch.  That launch is
    held where it removes the singleton files, the profile's lock its own.
    """
    base, variant = tmp_path / "data", tmp_path / "data_1"
    for path, pid in ((base, os.getpid()), (variant, _DEAD_PID)):  # a live browser's, a dead one's
        path.mkdir()
        (path / "SingletonLock").symlink_to(f"testhost-{pid}")
    (variant / "logins").write_text("stored")
    tools = [WebUseTool(user_data_dir=str(path), headless=True) for path in (variant, base)]
    with _launches(tools) as (launches, opened, deadline):
        cleanup = WebUseTool._clean_singleton_locks.__code__
        with Pause(cleanup, functools.partial(_cleans, str(variant))) as held:
            launches[0].start()
            assert held.paused.wait(60), "the profile's own launch never reached its cleanup"
            launches[1].start()
            # Pause expires after 60 s; never spend 120 s claiming this hold is live.
            assert opened[1].wait(45), "the launch of the busy profile found no variant"
            assert (variant / "logins").exists(), "the profile of a launch under way was deleted"
            assert _read_lock_pid(f"{base}_2") == tools[1]._browser_pid
            assert not held.expired, "the profile's own launch went on before the other opened"
            held.release()
            assert opened[0].wait(max(0, deadline - time.monotonic()))
        assert _read_lock_pid(str(variant)) == tools[0]._browser_pid


@posix_only("Chromium's SingletonLock names the profile's holder; a symlink")
@pytest.mark.parametrize("busy", [False, True], ids=["free", "busy"])
def test_a_variant_whose_lock_cannot_be_made_is_passed_over(tmp_path, busy):
    """A ``<profile>_1`` that leads where no lock file can be made costs a launch nothing.

    The lock of every variant there is was taken, wanted or not: one
    that could not be made (a link into what holds no file) failed the
    launch of the free profile beside it, and of a busy one, which has
    the next variant to open.
    """
    base = tmp_path / "data"
    (tmp_path / "plain").write_text("a file, where a folder would hold the lock")
    (tmp_path / "data_1").symlink_to(tmp_path / "plain" / "profile", target_is_directory=True)
    if busy:
        base.mkdir()
        (base / "SingletonLock").symlink_to(f"testhost-{os.getpid()}")  # a live browser has it
    tool = WebUseTool(user_data_dir=str(base), headless=True)
    try:
        assert tool.go_to_url("data:text/html,<title>there</title>").startswith("Page: there")
        assert _read_lock_pid(f"{base}_2" if busy else str(base)) == tool._browser_pid
    finally:
        tool.close()


def _take_profile_lock(tool: WebUseTool, taken: threading.Event) -> None:
    """Thread body: take *tool*'s profile lock and set *taken* while it is held."""
    with tool._profile_lock():
        taken.set()


@posix_only("a symlink to the profile")
def test_a_linked_profile_is_also_guarded_by_the_lock_named_for_the_link(tmp_path):
    """A daemon from before S18/F1 and this one exclude each other on a profile behind a link.

    That daemon locks ``<profile path as given>.lock``.  With the lock
    named for the resolved directory alone, a launch through a link no
    longer waited for the older daemon's launch through the same link
    (an upgrade leaves both running for a while): one profile, two
    browsers.  The lock named for the path as given is held as well,
    taken first.  Where the two names are one file (a link above the
    profile) it is locked once: a second open would wait for the first.
    """
    actual, alias = tmp_path / "actual", tmp_path / "alias"
    actual.mkdir()
    alias.symlink_to(actual, target_is_directory=True)
    linked, below = (WebUseTool(user_data_dir=str(path)) for path in (alias, alias / "below"))
    taken = threading.Event()
    waiter = threading.Thread(target=_take_profile_lock, args=(linked, taken), daemon=True)
    try:
        with exclusive_file_lock(Path(f"{alias}.lock")):  # the older daemon, launching
            waiter.start()
            assert not taken.wait(1), "the lock named for the link was not waited for"
        assert taken.wait(30), "the lock the older daemon released was never taken"
        waiter.join(30)
        with linked._profile_lock():  # under both names: the older daemon waits in turn
            for name in (alias, actual):
                with exclusive_file_lock(Path(f"{name}.lock"), blocking=False) as free:
                    assert not free, f"{name}.lock is not held"
        with below._profile_lock():  # times out when it locks its one file under both names
            pass
    finally:
        linked.close()
        below.close()

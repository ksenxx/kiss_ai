# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the 2026-11-01 audit of :mod:`kiss.server.signin` (V9 F2-F4).

1. A login hook that failed is reported to the window under the lock
   that :meth:`SigninLogin.start` and :meth:`SigninLogin.cancel` take:
   a retry that started between the relay's "still current" check and
   its ``signinError`` used to see the old failure delivered after its
   own ``signinUrl``, which the window takes for the retry's failure.
2. A login hook whose output is not UTF-8 ends the login with a
   ``signinError`` like one that prints no JSON; the strict decoding
   used to kill the relay thread, leaving the hook current and its
   pipes open, and the window waiting for an answer that never came.
3. A ``status`` hook that outlives :data:`STATUS_TIMEOUT` is ended
   with its process group: a child it started (a poller, a browser
   opener) used to live on after the hook was killed alone.

And of the 2026-11-05 audit (A13):

4. A cancel or retry that lands once the relay thread has reaped the
   hook (it exited on its own) signals nothing: the group's pid may
   already be a stranger's, and a helper the hook left behind (the
   user's browser) is left alone as after any natural exit.  The
   sign-in that hook had finished is still announced to every window,
   after the window it was taken from by another one has heard so
   (2026-11-10, A/V6-F1 and F2).
5. A login whose relay thread cannot start (thread exhaustion) is
   ended and reported as a ``signinError``; it used to live on with
   its pipes open and nobody reading them.
6. A cancel whose end thread cannot start still sees the hook out,
   bounded, and leaves nothing unstarted for ``shutdown`` to join; a
   SIGTERM-ignoring hook used to be forgotten alive and ``shutdown``
   raised on the never-started thread.

The hooks are real executables under a temporary ``KISS_HOME``.
"""

from __future__ import annotations

import contextlib
import gc
import inspect
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.core.processes import exited_unreaped, pid_alive, terminate_process_group
from kiss.server import signin
from kiss.server.signin import SIGNIN_HOOK, SigninLogin, send_signin
from kiss.tests.conftest import (
    nproc_limit_lowered_to_one,
    posix_only,
    thread_start_can_be_starved,
    wait_for,
)
from kiss.tests.core.test_terminate_process_group import _is_zombie
from kiss.tests.server.test_signin_window import forget_status

pytestmark = posix_only("the stub hooks are scripts with a shebang")

Event = dict[str, Any]

# The first ``login`` prints its URL, then fails; the second (the retry)
# prints its URL and waits for a paste like a real hook.
_FAILING_THEN_WAITING_HOOK = """#!/bin/sh
case "$1" in
  login)
    if [ ! -e "$KISS_HOME/first-login" ]; then
      : > "$KISS_HOME/first-login"
      echo '{"url": "http://127.0.0.1:1/old"}'
      echo '{"error": "OLD FAILURE"}'
      exit 1
    fi
    echo '{"url": "http://127.0.0.1:1/new"}'
    read -r line
    exit 0 ;;
esac
echo '{"logged_in": false}'
"""

_BINARY_OUTPUT_HOOK = f"""#!{sys.executable}
import os, sys
if sys.argv[1:2] == ["login"]:
    os.write(1, b"\\xff\\n")
    sys.exit(1)
print('{{"logged_in": false}}')
"""

# ``status`` starts a child that sleeps, records its pid (whole: renamed
# into place), and sleeps itself past the daemon's deadline.  Both expire
# on their own, so a regression leaks nothing for long.
_SLOW_STATUS_HOOK = """#!/bin/sh
case "$1" in
  status)
    sleep 60 &
    echo $! > "$KISS_HOME/child.pid.tmp" && mv "$KISS_HOME/child.pid.tmp" "$KISS_HOME/child.pid"
    exec sleep 60 ;;
esac
echo '{"logged_in": false}'
"""


# ``login`` prints its URL, starts a helper in its own group (the hook
# itself, re-run as ``helper``), and exits 0 with its success line once
# the test creates ``finish``.  The helper notes a SIGTERM in a file and
# leaves; once its handler is in it publishes its pid (renamed into
# place), answers each ``ping`` with a ``pong``, and leaves at ``stop``
# (or after a minute), noting ``helper-gone``.
_EXITING_WITH_HELPER_HOOK = f"""#!{sys.executable}
import os, signal, subprocess, sys, time
home = os.environ["KISS_HOME"]
if sys.argv[1:2] == ["helper"]:
    def noted(signum, frame):
        open(os.path.join(home, "helper-signalled"), "w").close()
        sys.exit(0)
    signal.signal(signal.SIGTERM, noted)
    with open(os.path.join(home, "helper.pid.tmp"), "w") as fh:
        fh.write(str(os.getpid()))
    os.replace(os.path.join(home, "helper.pid.tmp"), os.path.join(home, "helper.pid"))
    deadline = time.monotonic() + 60
    try:
        while time.monotonic() < deadline and not os.path.exists(os.path.join(home, "stop")):
            if os.path.exists(os.path.join(home, "ping")):
                open(os.path.join(home, "pong"), "w").close()
            time.sleep(0.02)
    finally:
        open(os.path.join(home, "helper-gone"), "w").close()
    sys.exit(0)
if sys.argv[1:2] == ["login"]:
    print('{{"url": "http://127.0.0.1:1/login"}}', flush=True)
    subprocess.Popen([sys.executable, sys.argv[0], "helper"])
    while not os.path.exists(os.path.join(home, "finish")):
        time.sleep(0.02)
    print('{{"logged_in": true, "email": "me@example.com"}}', flush=True)
    sys.exit(0)
print('{{"logged_in": false}}')
"""

# ``login`` prints its URL and waits for a paste like a real hook.
_WAITING_HOOK = """#!/bin/sh
case "$1" in
  login) echo '{"url": "http://127.0.0.1:1/login"}'; read -r line; exit 0 ;;
esac
echo '{"logged_in": false}'
"""

# ``login`` ignores SIGTERM, prints its URL, then sleeps for a minute.
_STUBBORN_HOOK = """#!/bin/sh
case "$1" in
  login) trap "" TERM; echo '{"url": "http://127.0.0.1:1/login"}'; exec sleep 60 ;;
esac
echo '{"logged_in": false}'
"""


@contextlib.contextmanager
def _thread_stacks_too_large_to_map() -> Iterator[None]:
    """Make ``Thread.start`` fail for real while ``subprocess.Popen`` keeps working.

    ``RLIMIT_NPROC`` cannot tell the two apart (a fork counts against it
    like a thread); a 256 TiB stack is beyond any address space, so
    ``pthread_create`` cannot map it and ``Thread.start`` raises
    ``RuntimeError`` exactly as under thread exhaustion.
    """
    previous = threading.stack_size()
    threading.stack_size(2**48)
    try:
        yield
    finally:
        threading.stack_size(previous)


def _huge_stack_starves_threads() -> bool:
    """Whether :func:`_thread_stacks_too_large_to_map` makes ``Thread.start`` fail here."""
    try:
        with _thread_stacks_too_large_to_map():
            probe = threading.Thread(target=lambda: None)
            try:
                probe.start()
            except RuntimeError:
                return True
            probe.join()
    except (ValueError, OverflowError):
        pass
    return False


def _install_hook(home: Path, body: str) -> Path:
    """Write the executable sign-in hook *body* under *home*."""
    hook = home / SIGNIN_HOOK
    hook.write_text(body)
    hook.chmod(0o755)
    return hook


def _waits_for_the_start_lock(thread: threading.Thread) -> bool:
    """Whether *thread* is parked at the ``with self._lock:`` of :meth:`SigninLogin.start`."""
    lines, first = inspect.getsourcelines(SigninLogin.start)
    at = first + next(i for i, line in enumerate(lines) if "with self._lock:" in line)
    frame = sys._current_frames().get(thread.ident or 0)
    return frame is not None and frame.f_code is SigninLogin.start.__code__ and (
        frame.f_lineno == at
    )


def _relay_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "signin-login"]


def _hook_processes(hook: Path) -> list[subprocess.Popen[str]]:
    """The ``Popen`` objects of *hook*'s logins (the suite's reaper keeps them referenced)."""
    return [
        o
        for o in gc.get_objects()
        if isinstance(o, subprocess.Popen) and isinstance(o.args, list) and o.args[0] == str(hook)
    ]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A temporary ``KISS_HOME`` with no cached ``status`` answer before or after."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    forget_status()
    yield tmp_path
    forget_status()


def test_a_replaced_logins_failure_is_not_reported_after_the_retrys_url(home: Path) -> None:
    """The old hook's ``signinError`` reaches the window before the retry's ``signinUrl``."""
    _install_hook(home, _FAILING_THEN_WAITING_HOOK)
    events: list[Event] = []
    delivering, release = threading.Event(), threading.Event()
    released_in_time: list[bool] = []

    def reply(event: Event, broadcast: bool) -> None:
        # The window's queue, held up once: the old hook's failure is at
        # the door while the user clicks again.
        if event.get("error") == "OLD FAILURE" and not delivering.is_set():
            delivering.set()
            released_in_time.append(release.wait(10))
        events.append(event)

    def new_url_delivered() -> bool:
        return any(str(e.get("url", "")).endswith("/new") for e in events)

    login = SigninLogin()
    retry = threading.Thread(target=login.start, args=("test", reply))
    try:
        login.start("test", reply)
        assert delivering.wait(10), events
        # The failure is being delivered under the login's lock, which
        # start() takes: a retry cannot get in until it has been sent.
        unlocked = login._lock.acquire(blocking=False)
        if unlocked:
            login._lock.release()
        assert not unlocked, "the old failure is delivered without the login's lock"
        retry.start()
        assert wait_for(lambda: _waits_for_the_start_lock(retry), 10.0), "the retry never tried"
        # Before the fix the retry went through here and its URL was
        # delivered while the old failure was still held up.
        assert not wait_for(new_url_delivered, 1.0), events
        release.set()
        retry.join(10)
        assert not retry.is_alive()
        assert wait_for(new_url_delivered, 10.0), events
    finally:
        release.set()
        if retry.ident is not None:
            retry.join(10)
        login.shutdown()
    assert released_in_time == [True], "the old failure's hold ran out on its own"
    assert [(e["type"], e.get("url", e.get("error"))) for e in events] == [
        ("signinUrl", "http://127.0.0.1:1/old"),
        ("signinError", "OLD FAILURE"),
        ("signinUrl", "http://127.0.0.1:1/new"),
    ]


def test_hook_output_that_is_not_utf8_ends_the_login_with_an_error(home: Path) -> None:
    """Undecodable output is "no sign-in page": a ``signinError``, the hook forgotten."""
    hook = _install_hook(home, _BINARY_OUTPUT_HOOK)
    events: list[Event] = []
    login = SigninLogin()
    try:
        login.start("test", lambda event, broadcast: events.append(event))
        # The relay ends the hook on its line, maybe before the hook's own
        # exit: then an end thread sees it out after a SIGTERM.
        assert wait_for(lambda: not _relay_threads() and not login._ending, 10.0), (
            "the relay or end thread did not finish"
        )
        assert [e["type"] for e in events] == ["signinError"], events
        assert events[0]["error"] == "the sign-in hook printed no sign-in page"
        assert login._proc is None
        (proc,) = _hook_processes(hook)
        assert proc.returncode in (1, -signal.SIGTERM)
        assert proc.stdin is not None and proc.stdin.closed
        assert proc.stdout is not None and proc.stdout.closed
    finally:
        login.shutdown()


def test_an_end_after_the_hooks_exit_signals_its_group_nothing(home: Path) -> None:
    """A cancel landing once the relay reaped the hook leaves its helper alone (item 4).

    Another window's cancel: the login's window hears of it, and the
    sign-in the hook had finished by then is announced all the same,
    with the ``status`` answer cached before it dropped.
    """
    _install_hook(home, _EXITING_WITH_HELPER_HOOK)
    events: list[Event] = []
    url_seen = threading.Event()

    def reply(event: Event, broadcast: bool) -> None:
        events.append({**event, "everyone": broadcast})
        if event["type"] == "signinUrl":
            url_seen.set()

    login = SigninLogin()
    pid_file = home / "helper.pid"
    try:
        send_signin(events.append)  # a page's ``ready``: "not logged in" is cached (no event)
        assert signin._status_cache is not None
        login.start("test", reply, "window-a")
        assert url_seen.wait(10), events
        assert wait_for(pid_file.exists, 10.0), "the helper did not install its handler"
        proc = login._proc
        assert proc is not None
        with login._lock:  # once it has seen the hook exit, the relay parks on this lock to reap it
            (home / "finish").touch()
            assert wait_for(lambda: exited_unreaped(proc), 10.0), "the hook did not exit"
            assert login._proc is proc
            login._end_locked("window-b")  # what cancel() and a start() do under the lock
            assert login._ending == [], "an end thread was started for a reaped hook"
        assert wait_for(lambda: not _relay_threads() and not login._ending, 10.0)
        assert proc.returncode == 0
        assert login._proc is None
        # A signal sent before the ping is handled before the helper sees it.
        (home / "ping").touch()
        assert wait_for((home / "pong").exists, 10.0), "the hook's helper did not survive the end"
        assert not (home / "helper-signalled").exists(), "the reaped hook's group was signalled"
    finally:
        (home / "stop").touch()
        if pid_file.exists():
            wait_for((home / "helper-gone").exists, 10.0)
        login.shutdown()
    assert [(e["type"], e["everyone"]) for e in events] == [
        ("signinUrl", False),
        ("signinError", False),
        ("signinDone", True),
    ], events
    assert events[1]["error"] == signin.ENDED_ELSEWHERE and events[1]["provider"] == "test"
    assert events[2]["email"] == "me@example.com"
    assert signin._status_cache is None, "the answer cached before the sign-in outlived it"
    assert proc.stdin is not None and proc.stdin.closed
    assert proc.stdout is not None and proc.stdout.closed


def test_a_cancelled_hook_is_reaped_by_the_thread_that_signals_its_group_alone(
    home: Path,
) -> None:
    """The end thread's group signal never names a pid the relay freed by reaping the hook.

    The hook dies on the SIGTERM of ``cancel``; the end thread is held
    (a profile hook on its first statement) until the relay thread is
    gone, which is when a relay that reaps the exited hook has done so,
    and then signals the group: the pid must still be the end thread's
    to reap, else a stranger could own it by then.
    """
    _install_hook(home, _WAITING_HOOK)
    events: list[Event] = []
    url_seen = threading.Event()
    reaped_before_signal: list[tuple[int | None, bool]] = []

    def reply(event: Event, broadcast: bool) -> None:
        events.append(event)
        if event["type"] == "signinUrl":
            url_seen.set()

    def hold_end_until_the_relay_is_gone(frame: Any, event: str, arg: Any) -> None:
        if (
            event == "call"
            and threading.current_thread().name == "signin-end"
            and frame.f_code is terminate_process_group.__code__
        ):
            relays = _relay_threads()
            for relay in relays:
                relay.join(10)
            relay_outlived = any(relay.is_alive() for relay in relays)
            reaped_before_signal.append((frame.f_locals["proc"].returncode, relay_outlived))

    login = SigninLogin()
    threading.setprofile(hold_end_until_the_relay_is_gone)
    try:
        login.start("test", reply)
        assert url_seen.wait(10), events
        proc = login._proc
        assert proc is not None
        login.cancel()
        assert wait_for(lambda: not login._ending and not _relay_threads(), 10.0)
    finally:
        threading.setprofile(None)
        login.shutdown()
    assert reaped_before_signal == [(None, False)], (
        "the relay reaped the hook before its group was signalled"
    )
    # The close of its stdin (EOF on ``read``) races the SIGTERM sent right
    # after it: a hook that sees the EOF first exits 0 on its own.
    assert proc.returncode in (0, -signal.SIGTERM)
    assert [e["type"] for e in events] == ["signinUrl"], events
    assert proc.stdin is not None and proc.stdin.closed
    assert proc.stdout is not None and proc.stdout.closed


@pytest.mark.skipif(
    not _huge_stack_starves_threads(), reason="an unmappable stack does not starve threads here"
)
def test_a_login_whose_relay_cannot_start_is_ended_and_reported(home: Path) -> None:
    """No relay thread: the hook is ended, its pipes closed, the window told (item 5)."""
    hook = _install_hook(home, _WAITING_HOOK)
    events: list[Event] = []
    login = SigninLogin()
    try:
        with _thread_stacks_too_large_to_map():
            login.start("test", lambda event, broadcast: events.append(event))
        assert [(e["type"], e["error"]) for e in events] == [
            ("signinError", "can't start new thread")
        ]
        assert login._proc is None
        assert login._ending == []
        assert not _relay_threads()
        (proc,) = _hook_processes(hook)
        # As after a cancel: the close of its stdin races the SIGTERM sent
        # right after it, and a hook that sees the EOF first exits 0.
        assert proc.returncode in (0, -signal.SIGTERM)
        assert proc.stdin is not None and proc.stdin.closed
        assert proc.stdout is not None and proc.stdout.closed
    finally:
        login.shutdown()


@pytest.mark.skipif(
    not thread_start_can_be_starved(), reason="RLIMIT_NPROC cannot starve Thread.start on this host"
)
def test_a_cancel_whose_end_thread_cannot_start_still_ends_the_hook(home: Path) -> None:
    """The SIGTERM-ignoring hook is killed, bounded; ``shutdown`` has nothing unstarted (item 6)."""
    _install_hook(home, _STUBBORN_HOOK)
    events: list[Event] = []
    url_seen = threading.Event()

    def reply(event: Event, broadcast: bool) -> None:
        events.append(event)
        if event["type"] == "signinUrl":
            url_seen.set()

    login = SigninLogin()
    login.start("test", reply)
    proc = login._proc
    assert proc is not None
    try:
        assert url_seen.wait(10), events
        started = time.monotonic()
        with nproc_limit_lowered_to_one():
            login.cancel()
        assert time.monotonic() - started < 2 * signin.HOOK_END_TIMEOUT + 5.0
        assert proc.returncode == -signal.SIGKILL
        assert login._ending == []
        assert login._proc is None
        login.shutdown()
        assert wait_for(lambda: not _relay_threads(), 10.0)
    finally:
        if proc.poll() is None:  # forgotten alive (the bug): not left to run out its minute
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(10)
        login.shutdown()
    assert [e["type"] for e in events] == ["signinUrl"], events
    assert proc.stdin is not None and proc.stdin.closed
    assert proc.stdout is not None and proc.stdout.closed


def test_status_hook_timeout_ends_the_hooks_descendants(home: Path) -> None:
    """A ``status`` hook killed at the deadline takes the child it started with it."""
    _install_hook(home, _SLOW_STATUS_HOOK)
    events: list[Event] = []
    pid_file = home / "child.pid"
    started = time.monotonic()
    send_signin(events.append)
    assert signin.STATUS_TIMEOUT <= time.monotonic() - started < signin.STATUS_TIMEOUT + 9.0
    assert events == []
    assert pid_file.exists(), "the hook never recorded its child"
    pid = int(pid_file.read_text())
    # The orphan is init's to reap: an exited one may stay a zombie for a while.
    assert wait_for(lambda: not pid_alive(pid) or _is_zombie(pid), 5.0), (
        "the hook's child outlived the deadline"
    )

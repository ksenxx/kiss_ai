"""``SigninLogin`` after the 2026-10-26 sweep.

1. ``_relay`` closes the hook's pipes when the hook finishes on its
   own.  They used to stay open until the ``Popen`` object was
   collected at the relay thread's exit, which CPython reports as
   ``ResourceWarning: unclosed file`` once per completed login.  Under
   pytest the suite's subprocess reaper keeps every ``Popen``
   referenced, so that finaliser never runs here; the test finds the
   hook's ``Popen`` and looks at its pipes directly.
2. ``paste`` never blocks: the hook's stdin pipe is non-blocking, so a
   paste that does not fit (the hook is not reading) is refused at
   once instead of parking the writer on the pipe.  A parked writer
   held the stream's buffer lock, and the relay's close of that stream
   after the hook's exit waited for it: a hook whose descendant
   inherited the pipe and lived on (a sleeping helper) kept
   ``signinDone`` from ever reaching the window.
3. ``_relay`` reads the hook's stdout only until the hook's exit, not
   until EOF: a helper the hook started with its stdout inherited (a
   browser opener) kept the pipe's write end open after the hook had
   printed its last line and exited 0, and ``signinDone`` waited for
   the helper's exit.  At the exit it reads what the pipe holds then,
   not until the pipe runs dry: a helper that keeps writing kept
   ``signinDone`` waiting just the same.
4. ``paste`` ends the login when its write is cut short: a write of
   more than ``PIPE_BUF`` bytes into a nearly full pipe is partial, and
   its prefix, with no newline, would be glued to the next paste the
   hook read.
"""

from __future__ import annotations

import functools
import gc
import os
import select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from kiss.server.signin import PASTE_LIMIT, SIGNIN_HOOK, SigninLogin
from kiss.tests.conftest import posix_only
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_audit1020_rf5_signin_end import _pipe_capacity
from kiss.tests.server.test_signin_window import forget_status

HOOK = """#!/bin/sh
case "$1" in
  login)
    echo '{"url": "http://127.0.0.1:1/login"}'
    echo '{"logged_in": true, "email": "me@example.com"}'
    exit 0 ;;
esac
echo '{"logged_in": false}'
"""


def _noted_relay(
    login: SigninLogin, entered: list[threading.Thread], seen: threading.Event,
    frame_locals: dict[str, object],
) -> bool:
    """Note the thread entering *login*'s relay; never pause (a *matching* of :class:`Pause`)."""
    if frame_locals.get("self") is login:
        entered.append(threading.current_thread())
        seen.set()
    return False


def _start(
    login: SigninLogin, reply: Callable[[dict[str, object], bool], None]
) -> threading.Thread:
    """Start a ``test`` login; return its relay thread, noted as it enters the relay."""
    entered: list[threading.Thread] = []
    seen = threading.Event()
    noting = functools.partial(_noted_relay, login, entered, seen)
    with Pause(SigninLogin._relay.__code__, noting):
        login.start("test", reply)
        # The relay may enter, or even end, after ``start`` returned.
        assert seen.wait(10), "the login's relay never started"
    return entered[0]


def _join_owned(threads: list[threading.Thread]) -> None:
    """Join *threads* against one 10 s deadline; fail if one still runs."""
    deadline = time.monotonic() + 10
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    alive = [thread.name for thread in threads if thread.is_alive()]
    assert not alive, f"still running past the test: {alive}"


def _assert_hook_finished(relay: threading.Thread, hook: Path, returncode: int) -> None:
    """*relay* ends; the one run of *hook* exited with *returncode*, both its pipes closed."""
    relay.join(10)
    assert not relay.is_alive(), "the login's relay thread never ended"
    (proc,) = [
        o for o in gc.get_objects()
        if isinstance(o, subprocess.Popen) and isinstance(o.args, list) and o.args[0] == str(hook)
    ]
    assert proc.returncode == returncode
    assert proc.stdin is not None and proc.stdin.closed
    assert proc.stdout is not None and proc.stdout.closed


# A helper the hooks start: it waits, at most 60 s, for the test to
# create ``$KISS_HOME/release`` (every test does, in its ``finally``),
# so it neither outlives the test nor needs a signal sent to a bare pid.
WAIT_FOR_RELEASE = """import os, time
release = os.path.join(os.environ["KISS_HOME"], "release")
deadline = time.monotonic() + 60
while not os.path.exists(release) and time.monotonic() < deadline:
    time.sleep(0.05)
"""

# The hook's part of publishing its helper: the pid file appears whole.
_PUBLISH_PID = """
    with open(os.path.join(home, "sleeper.pid.tmp"), "w") as fh:
        fh.write(str(child.pid))
    os.replace(os.path.join(home, "sleeper.pid.tmp"), os.path.join(home, "sleeper.pid"))
"""


@posix_only("the stub sign-in hook is a shell script")
def test_finished_hook_leaves_no_open_pipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    hook = tmp_path / SIGNIN_HOOK
    hook.write_text(HOOK)
    hook.chmod(0o755)
    events: list[dict[str, object]] = []
    done = threading.Event()

    def reply(event: dict[str, object], broadcast: bool) -> None:
        events.append(event)
        if event["type"] == "signinDone":
            done.set()

    login = SigninLogin()
    forget_status()
    try:
        relay = _start(login, reply)
        assert done.wait(10), events
        _assert_hook_finished(relay, hook, 0)
    finally:
        login.shutdown()
        forget_status()
    assert [e["type"] for e in events] == ["signinUrl", "signinDone"]
    assert events[1]["email"] == "me@example.com"


LINGERING_HOOK = f"""#!{sys.executable}
import os, subprocess, sys, time
home = os.environ["KISS_HOME"]
if sys.argv[1:2] == ["login"]:
    print('{{"url": "http://127.0.0.1:1/login"}}', flush=True)
    # Inherits the daemon's stdin pipe and never reads it; outlives the hook.
    child = subprocess.Popen(
        [sys.executable, "-c", {WAIT_FOR_RELEASE!r}],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
{_PUBLISH_PID}
    deadline = time.monotonic() + 60
    while not os.path.exists(os.path.join(home, "finish")) and time.monotonic() < deadline:
        time.sleep(0.02)
    print('{{"logged_in": true, "email": "me@example.com"}}', flush=True)
    sys.exit(0)
print('{{"logged_in": false}}')
"""


@posix_only("the stub sign-in hook is a script with a shebang")
def test_paste_the_hook_never_reads_cannot_delay_signin_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pastes fill the pipe and a descendant keeps it after the hook: ``signinDone`` still comes."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    hook = tmp_path / SIGNIN_HOOK
    hook.write_text(LINGERING_HOOK)
    hook.chmod(0o755)
    events: list[dict[str, object]] = []
    url_seen = threading.Event()
    done = threading.Event()

    def reply(event: dict[str, object], broadcast: bool) -> None:
        events.append(event)
        if event["type"] == "signinUrl":
            url_seen.set()
        if event["type"] == "signinDone":
            done.set()

    pastes: list[bool] = []

    def paste_until_refused(capacity: int) -> None:
        # Pastes of PIPE_BUF bytes (the line with its newline), which a
        # pipe takes whole or not at all; one more of them than the
        # pipe's capacity holds, and the hook reads none, so one is refused.
        for _ in range(capacity // select.PIPE_BUF + 2):
            ok = login.paste("u" * (select.PIPE_BUF - 1))
            pastes.append(ok)
            if not ok:
                return

    login = SigninLogin()
    forget_status()
    owned: list[threading.Thread] = []  # drained before the test's home goes
    try:
        relay = _start(login, reply)
        owned.append(relay)
        assert url_seen.wait(10), events
        assert login._proc is not None and login._proc.stdin is not None
        capacity = _pipe_capacity(login._proc.stdin.fileno())
        paster = threading.Thread(target=paste_until_refused, args=(capacity,), daemon=True)
        paster.start()
        owned.append(paster)
        paster.join(10)
        assert not paster.is_alive(), "a paste the hook never read blocked its writer"
        (tmp_path / "finish").touch()
        assert done.wait(10), (events, pastes)
        _assert_hook_finished(relay, hook, 0)
    finally:
        (tmp_path / "finish").touch()
        (tmp_path / "release").touch()
        login.shutdown()
        _join_owned(owned)
        forget_status()
    assert pastes[-1] is False and True in pastes, pastes
    assert [e["type"] for e in events] == ["signinUrl", "signinDone"]


# ``login`` prints its URL and its success line, starts a helper (the
# program in ``$SIGNIN_TEST_HELPER``) that inherits its stdout and
# outlives it (records its pid), and exits 0.  The hook writes nothing
# after the helper starts: the helper is the pipe's only writer.
STDOUT_HELPER_HOOK = f"""#!{sys.executable}
import os, subprocess, sys
home = os.environ["KISS_HOME"]
if sys.argv[1:2] == ["login"]:
    print('{{"url": "http://127.0.0.1:1/login"}}', flush=True)
    print('{{"logged_in": true, "email": "me@example.com"}}', flush=True)
    child = subprocess.Popen([sys.executable, "-c", os.environ["SIGNIN_TEST_HELPER"]])
{_PUBLISH_PID}
    sys.exit(0)
print('{{"logged_in": false}}')
"""

SILENT_HELPER = WAIT_FOR_RELEASE

# Writes blank lines to the inherited stdout for as long as the pipe has a
# reader, so the pipe never runs empty; once the reader is gone, waits
# for the release like the silent helper.  Each write is of PIPE_BUF bytes
# into a pipe with room for them (a writable pipe has a free PIPE_BUF
# slot, and no other writer takes it), so it never blocks: a reader that stops
# reading (the test failed) cannot keep the helper from the release or
# its 60 s deadline.
NOISY_HELPER = """import os, select, time
release = os.path.join(os.environ["KISS_HOME"], "release")
deadline = time.monotonic() + 60
while not os.path.exists(release) and time.monotonic() < deadline:
    if select.select([], [1], [], 0.05)[1]:
        try:
            os.write(1, b"\\n" * select.PIPE_BUF)
        except OSError:
            break
""" + WAIT_FOR_RELEASE


@posix_only("the stub sign-in hook is a script with a shebang")
@pytest.mark.parametrize("helper", [SILENT_HELPER, NOISY_HELPER], ids=["silent", "noisy"])
def test_a_helper_holding_the_finished_hooks_stdout_cannot_delay_signin_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, helper: str
) -> None:
    """The hook exited 0 after its last line; its helper keeps its stdout: ``signinDone`` comes.

    Whether the helper is silent or keeps the pipe readable: the relay
    reads what the pipe held at the hook's exit, not until it runs dry.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setenv("SIGNIN_TEST_HELPER", helper)
    hook = tmp_path / SIGNIN_HOOK
    hook.write_text(STDOUT_HELPER_HOOK)
    hook.chmod(0o755)
    events: list[dict[str, object]] = []
    done = threading.Event()

    def reply(event: dict[str, object], broadcast: bool) -> None:
        events.append(event)
        if event["type"] == "signinDone":
            done.set()

    login = SigninLogin()
    forget_status()
    relays: list[threading.Thread] = []  # drained before the test's home goes
    try:
        relay = _start(login, reply)
        relays.append(relay)
        assert done.wait(10), "signinDone waited for the helper holding the hook's stdout"
        _assert_hook_finished(relay, hook, 0)
        # The helper (the user's browser, say) lives on: it waits for the
        # release, so its pid is its own still.
        os.kill(int((tmp_path / "sleeper.pid").read_text()), 0)
    finally:
        (tmp_path / "release").touch()
        login.shutdown()
        _join_owned(relays)
        forget_status()
    assert [e["type"] for e in events] == ["signinUrl", "signinDone"]
    assert login._proc is None


# ``login`` prints its URL and waits for the sign-in without ever reading
# its stdin, so the pastes pile up in the pipe.
DEAF_HOOK = f"""#!{sys.executable}
import sys, time
if sys.argv[1:2] == ["login"]:
    print('{{"url": "http://127.0.0.1:1/login"}}', flush=True)
    time.sleep(60)
print('{{"logged_in": false}}')
"""


@posix_only("the stub sign-in hook is a script with a shebang")
def test_a_paste_cut_short_by_a_nearly_full_pipe_ends_the_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partial write leaves a line fragment in the hook's stdin: the login is ended, silently."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    hook = tmp_path / SIGNIN_HOOK
    hook.write_text(DEAF_HOOK)
    hook.chmod(0o755)
    events: list[dict[str, object]] = []
    url_seen = threading.Event()

    def reply(event: dict[str, object], broadcast: bool) -> None:
        events.append(event)
        if event["type"] == "signinUrl":
            url_seen.set()

    login = SigninLogin()
    forget_status()
    try:
        relay = _start(login, reply)
        assert url_seen.wait(10), events
        assert login._proc is not None and login._proc.stdin is not None
        capacity = _pipe_capacity(login._proc.stdin.fileno())
        line = PASTE_LIMIT + 1  # the paste with its newline, more than PIPE_BUF
        if capacity <= line:
            pytest.skip(f"a {capacity}-byte pipe cannot hold one whole paste")
        # Whole lines fill the pipe, line bytes at a time, until less than
        # a line is free; never nothing: an odd line never divides a pipe
        # of whole pages.  So the first write that does not fit whole is
        # written in part, not refused whole.
        pastes: list[bool] = []
        for _ in range(capacity // line + 1):
            pastes.append(login.paste("u" * PASTE_LIMIT))
            if not pastes[-1]:
                break
        assert pastes[-1] is False and True in pastes, pastes
        assert login._proc is None, "a cut-short paste left the login running on a corrupt stream"
        assert login.paste("VALID-RETRY") is False
        login.shutdown()
        _assert_hook_finished(relay, hook, -signal.SIGTERM)
    finally:
        login.shutdown()
        forget_status()
    assert [e["type"] for e in events] == ["signinUrl"], events

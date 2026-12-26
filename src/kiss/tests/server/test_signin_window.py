# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the sign-in window's daemon side (:mod:`kiss.server.signin`).

A brand's executable ``$KISS_HOME/signin`` answers ``status`` and runs
``login <provider>``; the daemon turns that into the ``signin`` event of
a ``ready``, and the ``signinLogin`` / ``signinPaste`` / ``signinCancel``
commands into ``signinUrl``, ``signinDone`` and ``signinError`` events.

The daemon is real (local transport); the hook is a stub shell script
whose ``status`` answer is a file the tests write, and whose ``login``
prints a page URL, then waits for one pasted line on stdin.  The
``signin`` event is the tail of a ``ready``, sent by a background task
once the tabs are restored (see ``test_audit1020_c12_signin_ready``);
:class:`SigninHookCase` is the shared harness.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path

from kiss.core.locked import locked_call
from kiss.server import signin
from kiss.server.signin import SIGNIN_HOOK
from kiss.tests.local_ws import LocalReader, LocalWriter
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_update_available_check import _UpdateCheckTestBase


def _read_then_restore(proc: subprocess.Popen[str], limit: int, read: list[list[str]]) -> None:
    """Add *proc*'s hook lines to *read*; then close its stdout and put *limit* back."""
    assert proc.stdout is not None
    try:
        read.append(list(signin._hook_lines(proc)))
    finally:
        proc.stdout.close()
        signin.OUTPUT_LIMIT = limit


HOOK = """#!/bin/bash
echo "$KISS_HOME" > "$KISS_HOME/hook-home"
case "$1" in
  status)
    echo run >> "$KISS_HOME/status-runs"
    [ -f "$KISS_HOME/status-sleep" ] && sleep "$(cat "$KISS_HOME/status-sleep")"
    if [ -f "$KISS_HOME/status-gate" ]; then
      touch "$KISS_HOME/status-held"; i=0
      while [ ! -f "$KISS_HOME/status-release" ] && [ $i -lt 600 ]; do sleep 0.05; i=$((i+1)); done
    fi
    cat "$KISS_HOME/status.json"
    exit "$(cat "$KISS_HOME/status-exit" 2>/dev/null || echo 0)"
    ;;
  login)
    case "$2" in
      nourl) echo '{"error": "unknown provider"}'; exit 1 ;;
      silent) exit 3 ;;
      crash) echo '{"url": "https://accounts.example/crash"}'; exit 4 ;;
      deaf)
        echo '{"url": "https://accounts.example/deaf"}'
        exec 0<&-; touch "$KISS_HOME/deaf-closed"; sleep 5; exit 5 ;;
      stubborn) trap "" TERM; echo '{"url": "https://accounts.example/stubborn"}'; exec sleep 30 ;;
      slow) sleep 0.5 ;;
      gated)
        touch "$KISS_HOME/gated-held"; i=0
        while [ ! -f "$KISS_HOME/gated-release" ] && [ $i -lt 600 ]; do
          sleep 0.05; i=$((i+1))
        done ;;
      waits) echo '{"status": "starting"}'; read -r line; exit 2 ;;
      blank) echo; read -r line; exit 2 ;;
      deep) printf '[%.0s' $(seq 200000); echo; exit 0 ;;
      late)
        trap 'echo "{\\"logged_in\\": true, \\"email\\": \\"late@example.com\\"}"; exit 0' TERM
        echo '{"url": "https://accounts.example/late"}'
        sleep 30 & wait; exit 2 ;;
    esac
    echo "{\\"url\\": \\"https://accounts.example/auth?p=$2\\"}"
    read -r line || exit 2
    echo "$line" > "$KISS_HOME/pasted"
    echo
    if [ "$line" = "bad" ]; then echo '{"error": "bad code"}'; exit 1; fi
    echo '{"logged_in": true, "email": "me@example.com"}'
    ;;
esac
"""

NOT_LOGGED_IN = {
    "logged_in": False,
    "title": "Sign in to the s10s hub",
    "providers": [
        {"id": "google", "label": "Login with Google"},
        {"id": "apple", "label": "Login with Apple"},
    ],
}


def forget_status() -> None:
    """Drop the cached ``status`` answer the way a ``signinDone`` does.

    Under the status lock, so a ``status`` run a previous test's daemon
    still has in flight is what gets dropped rather than what gets kept.
    """
    locked_call(signin._status_lock, setattr, signin, "_status_cache", None)


@unittest.skipIf(sys.platform == "win32", "the stub hook is a bash script")
class SigninHookCase(_UpdateCheckTestBase):
    """A real daemon whose ``$KISS_HOME`` holds the stub sign-in hook.

    The status cache is off (``STATUS_CACHE_TTL = 0``) so a test can
    change the hook's answer between two readies; the cache's own
    tests set the TTL they need.
    """

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.home = Path(self.tmpdir) / "kiss-home"
        self.home.mkdir()
        self._saved_home = os.environ.get("KISS_HOME")
        os.environ["KISS_HOME"] = str(self.home)
        self._saved_ttl = signin.STATUS_CACHE_TTL
        signin.STATUS_CACHE_TTL = 0.0
        forget_status()
        self._writers: list[LocalWriter] = []
        self._readers_writers: dict[LocalReader, LocalWriter] = {}

    async def asyncTearDown(self) -> None:
        signin.STATUS_CACHE_TTL = self._saved_ttl
        forget_status()
        for writer in self._writers:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
        if self._saved_home is None:
            os.environ.pop("KISS_HOME", None)
        else:
            os.environ["KISS_HOME"] = self._saved_home
        await super().asyncTearDown()

    def _install_hook(self, status: dict[str, object] | str = NOT_LOGGED_IN) -> Path:
        hook = self.home / SIGNIN_HOOK
        hook.write_text(HOOK)
        hook.chmod(0o755)
        self._set_status(status)
        return hook

    def _set_status(self, status: dict[str, object] | str) -> None:
        text = status if isinstance(status, str) else json.dumps(status)
        (self.home / "status.json").write_text(text + "\n")

    async def _connect(self) -> LocalReader:
        """A new local connection's reader (its writer is kept for :meth:`_send`)."""
        reader, writer = await self._connect_local()
        self._writers.append(writer)
        self._readers_writers[reader] = writer
        return reader

    async def _ready(self, tab_id: str) -> tuple[LocalReader, list[dict[str, object]]]:
        """Connect, send ``ready``, return the reader and every event it produced.

        The events up to ``tabs_state``, then the sign-in events of the
        ``ready``'s tail (:meth:`_settle`), in arrival order.
        """
        reader = await self._connect()
        await self._send_ready(self._readers_writers[reader], tab_id)
        events = await self._read_until(reader, "tabs_state")
        return reader, events + await self._settle(reader)

    async def _read_until(self, reader: LocalReader, kind: str) -> list[dict[str, object]]:
        """The events on *reader* up to and including the first of type *kind*.

        Bounded as a whole: a connection that keeps sending other frames
        fails here after 10 seconds instead of resetting a per-read timeout.
        """
        events: list[dict[str, object]] = []
        async with asyncio.timeout(10.0):
            for _ in range(200):
                line = await reader.readline()
                self.assertTrue(line, f"local connection closed before {kind}")
                msg = json.loads(line.decode("utf-8"))
                events.append(msg)
                if msg.get("type") == kind:
                    return events
        raise AssertionError(f"did not see {kind}")

    async def _signin_frames_until(self, reader: LocalReader, kind: str) -> list[dict[str, object]]:
        """The sign-in frames on *reader* up to and including the first of type *kind*."""
        events = await self._read_until(reader, kind)
        return [ev for ev in events if str(ev.get("type")).startswith("signin")]

    async def _settle(self, reader: LocalReader) -> list[dict[str, object]]:
        """The sign-in events the ``ready`` sent on *reader* produces, once its tail is done.

        A ping's answer proves the ``ready`` command itself has
        finished (commands run one at a time per connection), so its
        tail task exists; the daemon's background replies are then
        waited out, and a second ping flushes whatever the tail queued.
        """
        pending = await self._pending_signin_events(reader)
        replies = self.server._server_api._background_replies
        for _ in range(500):
            if not replies:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(replies, set(), "the ready's tail task never finished")
        return pending + await self._pending_signin_events(reader)

    async def _send(self, reader: LocalReader, cmd: dict[str, object]) -> None:
        writer = self._readers_writers[reader]
        writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await writer.drain()

    async def _pending_signin_events(self, reader: LocalReader) -> list[dict[str, object]]:
        """Send a ping; the sign-in events that arrive before its answer."""
        await self._send(reader, {"type": "ping"})
        return await self._signin_frames_until(reader, "pong")

    @staticmethod
    def _signin_events(events: list[dict[str, object]]) -> list[dict[str, object]]:
        return [ev for ev in events if ev.get("type") == "signin"]

    def _status_runs(self) -> int:
        """How many times the stub hook has answered ``status``."""
        runs = self.home / "status-runs"
        return len(runs.read_text().splitlines()) if runs.exists() else 0

    async def _wait_for_file(self, path: Path) -> None:
        for _ in range(500):
            if path.exists():
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"{path.name} never appeared")


class TestSigninWindow(SigninHookCase):
    """The ``signin`` event of a ``ready`` and the sign-in commands."""

    # ---- the ``signin`` event ----

    async def test_no_hook_sends_no_signin(self) -> None:
        _reader, events = await self._ready("tab-1")
        self.assertEqual(self._signin_events(events), [])
        self.assertIn("tipsData", [ev.get("type") for ev in events])

    async def test_hook_not_logged_in_sends_signin_with_the_providers(self) -> None:
        self._install_hook()
        _reader, events = await self._ready("tab-1")
        signin = self._signin_events(events)
        self.assertEqual(len(signin), 1)
        self.assertEqual(signin[0]["title"], "Sign in to the s10s hub")
        self.assertEqual(signin[0]["providers"], NOT_LOGGED_IN["providers"])
        # The hook ran with the daemon's KISS_HOME.
        self.assertEqual((self.home / "hook-home").read_text().strip(), str(self.home))
        # Every (re)connecting page gets it while the user is logged out...
        _reader, events = await self._ready("tab-2")
        self.assertEqual(len(self._signin_events(events)), 1)
        # ...and none once the hook says logged in.
        self._set_status({"logged_in": True, "email": "me@example.com"})
        _reader, events = await self._ready("tab-3")
        self.assertEqual(self._signin_events(events), [])

    async def test_signin_event_normalizes_the_providers(self) -> None:
        self._install_hook({
            "logged_in": False,
            "providers": [{"id": "google"}, {"label": "no id"}, "junk", {"id": "", "label": "x"}],
        })
        _reader, events = await self._ready("tab-1")
        signin = self._signin_events(events)[0]
        self.assertEqual(signin["title"], "Sign in")
        self.assertEqual(signin["providers"], [{"id": "google", "label": "google"}])
        # No provider to click: nothing to show.
        self._set_status({"logged_in": False, "providers": []})
        _reader, events = await self._ready("tab-2")
        self.assertEqual(self._signin_events(events), [])
        # Providers that are not a list: nothing to show, and the page still boots.
        self._set_status({"logged_in": False, "providers": 1})
        _reader, events = await self._ready("tab-3")
        self.assertEqual(self._signin_events(events), [])
        self.assertIn("tipsData", [ev.get("type") for ev in events])

    async def test_broken_hook_sends_no_signin(self) -> None:
        hook = self._install_hook("this is not json")
        _reader, events = await self._ready("tab-1")
        self.assertEqual(self._signin_events(events), [])
        self._set_status(NOT_LOGGED_IN)
        (self.home / "status-exit").write_text("1\n")
        _reader, events = await self._ready("tab-2")
        self.assertEqual(self._signin_events(events), [])
        (self.home / "status-exit").unlink()
        hook.chmod(0o644)
        _reader, events = await self._ready("tab-3")
        self.assertEqual(self._signin_events(events), [])
        hook.chmod(0o755)
        _reader, events = await self._ready("tab-4")
        self.assertEqual(len(self._signin_events(events)), 1)
        # JSON that is not an object, and a hook slower than STATUS_TIMEOUT.
        self._set_status("[1, 2]")
        _reader, events = await self._ready("tab-5")
        self.assertEqual(self._signin_events(events), [])
        self._set_status(NOT_LOGGED_IN)
        (self.home / "status-sleep").write_text("5\n")
        saved_timeout = signin.STATUS_TIMEOUT
        signin.STATUS_TIMEOUT = 0.5
        try:
            _reader, events = await self._ready("tab-6")
        finally:
            signin.STATUS_TIMEOUT = saved_timeout
        self.assertEqual(self._signin_events(events), [])
        (self.home / "status-sleep").unlink()
        # An answer past OUTPUT_LIMIT bytes is cut short: not trusted, whatever its tail says.
        self._set_status(" " * 2000 + json.dumps(NOT_LOGGED_IN))
        saved_limit = signin.OUTPUT_LIMIT
        signin.OUTPUT_LIMIT = 1000
        try:
            _reader, events = await self._ready("tab-8")
        finally:
            signin.OUTPUT_LIMIT = saved_limit
        self.assertEqual(self._signin_events(events), [])
        # A hook the OS cannot run (a bogus interpreter) is no hook.
        hook.write_text("#!/nonexistent/interpreter\n")
        _reader, events = await self._ready("tab-7")
        self.assertEqual(self._signin_events(events), [])

    async def test_a_line_without_its_newline_is_held_to_its_tail(self) -> None:
        """A hook that prints on without a newline costs the daemon at most OUTPUT_LIMIT bytes."""
        script = "for i in $(seq 40); do printf '%01000d' 0; sleep 0.02; done; echo; echo end"
        saved_limit = signin.OUTPUT_LIMIT
        signin.OUTPUT_LIMIT = 2000
        proc = subprocess.Popen(["bash", "-c", script], stdout=subprocess.PIPE, text=True)
        # A thread of its own, which no cancellation skips: the pipe and the
        # limit go back only once its read is over, however the test ends.
        read: list[list[str]] = []
        reader = threading.Thread(target=_read_then_restore, args=(proc, saved_limit, read))
        reader.start()
        try:
            await asyncio.to_thread(reader.join, 30)
        finally:
            # A stalled reader ends once the shell is gone: it reads to the exit.
            proc.kill()
            await asyncio.to_thread(reader.join, 10)
            await asyncio.to_thread(proc.wait, 10)
            self.assertFalse(reader.is_alive(), "the reader outlived the shell")
        (lines,) = read
        self.assertEqual(lines[-1], "end")
        self.assertLess(len(lines[0]), 40000)  # the head went while the line grew

    # ---- the sign-in commands ----

    async def test_login_url_to_the_clicker_and_done_to_every_window(self) -> None:
        self._install_hook()
        reader_a, _ = await self._ready("tab-a")
        reader_b, _ = await self._ready("tab-b")
        await self._send(reader_a, {"type": "signinLogin", "provider": "google"})
        url = await self._wait_for_event(reader_a, "signinUrl")
        self.assertEqual(url["provider"], "google")
        self.assertEqual(url["url"], "https://accounts.example/auth?p=google")
        # The paste reaches the hook's stdin and ends the sign-in.
        await self._send(reader_a, {"type": "signinPaste", "text": " http://127.0.0.1:1/?code=1 "})
        done_a = await self._wait_for_event(reader_a, "signinDone")
        self.assertEqual(done_a["email"], "me@example.com")
        events_b = await self._read_until(reader_b, "signinDone")
        self.assertEqual(events_b[-1]["email"], "me@example.com")
        self.assertNotIn("signinUrl", [ev.get("type") for ev in events_b])
        self.assertEqual((self.home / "pasted").read_text(), "http://127.0.0.1:1/?code=1\n")

    async def test_hook_failures_become_signin_errors(self) -> None:
        self._install_hook()
        reader, _ = await self._ready("tab-a")
        # A paste with no sign-in running.
        await self._send(reader, {"type": "signinPaste", "text": "x"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertIn("No sign-in is in progress", str(error["error"]))
        # The hook rejects the pasted code.
        await self._send(reader, {"type": "signinLogin", "provider": "apple"})
        url = await self._wait_for_event(reader, "signinUrl")
        self.assertEqual(url["url"], "https://accounts.example/auth?p=apple")
        await self._send(reader, {"type": "signinPaste", "text": "bad"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertEqual(error["provider"], "apple")
        self.assertEqual(error["error"], "bad code")
        # The hook fails before naming a page.
        await self._send(reader, {"type": "signinLogin", "provider": "nourl"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertEqual(error["error"], "unknown provider")
        # The hook exits without a word.
        await self._send(reader, {"type": "signinLogin", "provider": "silent"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertEqual(error["error"], "the sign-in hook printed no sign-in page")
        # The hook names the page, then dies without a verdict.
        await self._send(reader, {"type": "signinLogin", "provider": "crash"})
        url = await self._wait_for_event(reader, "signinUrl")
        self.assertEqual(url["url"], "https://accounts.example/crash")
        error = await self._wait_for_event(reader, "signinError")
        self.assertEqual(error["error"], "the sign-in hook exited with status 4")
        # The hook closed its stdin: the paste cannot be delivered.
        await self._send(reader, {"type": "signinLogin", "provider": "deaf"})
        await self._wait_for_event(reader, "signinUrl")
        await self._wait_for_file(self.home / "deaf-closed")
        await self._send(reader, {"type": "signinPaste", "text": "x"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertIn("No sign-in is in progress", str(error["error"]))
        await self._send(reader, {"type": "signinCancel"})
        # The hook prints a first line that names no page, then waits: it is ended.
        await self._send(reader, {"type": "signinLogin", "provider": "waits"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertEqual(error["error"], "the sign-in hook printed no sign-in page")
        self.assertIsNone(self.server._server_api.signin._proc)
        await self._send(reader, {"type": "signinLogin", "provider": "blank"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertEqual(error["error"], "the sign-in hook printed no sign-in page")
        # A first line nested deeper than the JSON parser recurses is no page either.
        await self._send(reader, {"type": "signinLogin", "provider": "deep"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertEqual(error["error"], "the sign-in hook printed no sign-in page")
        # A provider id the OS cannot pass on (a NUL in it).
        await self._send(reader, {"type": "signinLogin", "provider": "a\u0000b"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertIn("null byte", str(error["error"]))
        # A hook the OS cannot run.
        (self.home / SIGNIN_HOOK).write_text("#!/nonexistent/interpreter\n")
        await self._send(reader, {"type": "signinLogin", "provider": "google"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertIn("No such file or directory", str(error["error"]))
        # No hook at all.
        (self.home / SIGNIN_HOOK).unlink()
        await self._send(reader, {"type": "signinLogin", "provider": "google"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertEqual(error["error"], "no sign-in hook")

    async def test_attempt_token_is_echoed_on_the_clickers_answers(self) -> None:
        """A click's ``attempt`` comes back on its ``signinUrl`` / ``signinError``.

        The page tells one click's answers from an earlier click's by the
        token (a failure already on its way when the user clicks again
        must not end the retry); ``signinDone`` is every window's and
        carries none.  A click sending no token gets none back.
        """
        self._install_hook()
        reader, _ = await self._ready("tab-a")
        # A paste with no sign-in running: the paste's own token.
        await self._send(reader, {"type": "signinPaste", "text": "x", "attempt": "p1"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertEqual(error["attempt"], "p1")
        # The URL, and the failure of the pasted code, carry the click's.
        await self._send(reader, {"type": "signinLogin", "provider": "apple", "attempt": "a7"})
        url = await self._wait_for_event(reader, "signinUrl")
        self.assertEqual(url["attempt"], "a7")
        self.assertEqual(url["provider"], "apple")
        await self._send(reader, {"type": "signinPaste", "text": "bad", "attempt": "a7"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertEqual(error["attempt"], "a7")
        self.assertEqual(error["error"], "bad code")
        # A failure before any page, and the absent hook's: stamped too.
        await self._send(reader, {"type": "signinLogin", "provider": "nourl", "attempt": "a8"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertEqual(error["attempt"], "a8")
        (self.home / SIGNIN_HOOK).unlink()
        await self._send(reader, {"type": "signinLogin", "provider": "google", "attempt": "a9"})
        error = await self._wait_for_event(reader, "signinError")
        self.assertEqual((error["attempt"], error["error"]), ("a9", "no sign-in hook"))
        # Without a token nothing is stamped (an older page); one that is no text is none.
        self._install_hook()
        await self._send(reader, {"type": "signinLogin", "provider": "google", "attempt": 7})
        url = await self._wait_for_event(reader, "signinUrl")
        self.assertNotIn("attempt", url)
        await self._send(reader, {"type": "signinPaste", "text": " http://127.0.0.1:1/?code=1 "})
        done = await self._wait_for_event(reader, "signinDone")
        self.assertNotIn("attempt", done)

    async def test_cancel_and_restart_end_the_running_login_silently(self) -> None:
        self._install_hook()
        reader, _ = await self._ready("tab-a")
        await self._send(reader, {"type": "signinLogin", "provider": "google"})
        await self._wait_for_event(reader, "signinUrl")
        await self._send(reader, {"type": "signinCancel"})
        # The cancelled hook sends nothing; a paste now has nowhere to go.
        await self._send(reader, {"type": "signinPaste", "text": "x"})
        (error,) = await self._signin_frames_until(reader, "signinError")
        self.assertIn("No sign-in is in progress", str(error["error"]))
        self.assertFalse((self.home / "pasted").exists())
        # A second click ends the first hook; the paste goes to the second.
        # Every sign-in frame is kept: an error from the ended first hook
        # would show up among them.
        await self._send(reader, {"type": "signinLogin", "provider": "google"})
        await self._wait_for_event(reader, "signinUrl")
        await self._send(reader, {"type": "signinLogin", "provider": "apple"})
        (url,) = await self._signin_frames_until(reader, "signinUrl")
        self.assertEqual(url["provider"], "apple")
        await self._send(reader, {"type": "signinPaste", "text": "ok"})
        (done,) = await self._signin_frames_until(reader, "signinDone")
        self.assertEqual(done["email"], "me@example.com")
        self.assertEqual((self.home / "pasted").read_text(), "ok\n")
        # Nothing else (no error from the ended first hook) is pending.
        self.assertEqual(await self._pending_signin_events(reader), [])
        # A hook still working out its URL when it is replaced never names it:
        # only the replacement's URL reaches the window.  The gated hook is
        # held before its URL until it is replaced; its relay is then seen out.
        relays = {t for t in threading.enumerate() if t.name == "signin-login"}
        await self._send(reader, {"type": "signinLogin", "provider": "gated"})
        await self._wait_for_file(self.home / "gated-held")
        gated_relay = await self._new_relay(relays)
        await self._send(reader, {"type": "signinLogin", "provider": "apple"})
        (url,) = await self._signin_frames_until(reader, "signinUrl")
        self.assertEqual(url["provider"], "apple")
        (self.home / "gated-release").touch()  # a hook that outlived its end would speak now
        await asyncio.to_thread(gated_relay.join, 10)
        self.assertFalse(gated_relay.is_alive(), "the replaced hook's relay never ended")
        self.assertEqual(await self._pending_signin_events(reader), [])
        # A paste is cut to PASTE_LIMIT characters.
        await self._send(reader, {"type": "signinPaste", "text": "x" * (signin.PASTE_LIMIT + 50)})
        await self._wait_for_event(reader, "signinDone")
        self.assertEqual((self.home / "pasted").read_text(), "x" * signin.PASTE_LIMIT + "\n")

    async def test_a_replaced_login_that_succeeds_ends_its_replacement(self) -> None:
        """The user is signed in: the login started since waits for nothing, and is ended.

        The ``late`` hook answers the SIGTERM of the click that replaces
        it with a success; its ``signinDone`` closes every window, the
        replacement's included.
        """
        self._install_hook()
        reader, _ = await self._ready("tab-a")
        await self._send(reader, {"type": "signinLogin", "provider": "late"})
        await self._wait_for_event(reader, "signinUrl")
        await self._send(reader, {"type": "signinLogin", "provider": "google"})
        done = await self._wait_for_event(reader, "signinDone")
        self.assertEqual(done["email"], "late@example.com")
        self.assertIsNone(self.server._server_api.signin._proc)
        # A click that waits while the success is being announced runs no
        # hook: the ``signinDone`` closes its window.  A click after it does.
        await self._send(reader, {"type": "signinLogin", "provider": "google"})
        await self._wait_for_event(reader, "signinUrl")
        with Pause(signin._signed_in.__code__, lambda local: True) as announcing:
            await self._send(reader, {"type": "signinPaste", "text": "good"})
            self.assertTrue(await asyncio.to_thread(announcing.paused.wait, 30))
            await self._send(reader, {"type": "signinLogin", "provider": "apple"})
            await self._click_waiting_for_the_lock()
        (done,) = await self._signin_frames_until(reader, "signinDone")
        self.assertEqual(done["email"], "me@example.com")
        # The pong follows the waiting click's handler: it sent nothing, ran nothing.
        self.assertEqual(await self._pending_signin_events(reader), [])
        self.assertIsNone(self.server._server_api.signin._proc)
        await self._send(reader, {"type": "signinLogin", "provider": "slow"})
        url = await self._wait_for_event(reader, "signinUrl")
        self.assertEqual(url["url"], "https://accounts.example/auth?p=slow")
        running = self.server._server_api.signin._proc
        assert running is not None and isinstance(running.args, list)
        self.assertEqual(running.args[-1], "slow")

    async def _new_relay(self, before: set[threading.Thread]) -> threading.Thread:
        """The ``signin-login`` relay thread started since *before* was taken."""
        for _ in range(500):
            new = [
                t for t in threading.enumerate()
                if t.name == "signin-login" and t not in before
            ]
            if new:
                (relay,) = new
                return relay
            await asyncio.sleep(0.01)
        raise AssertionError("the login's relay thread never started")

    async def _click_waiting_for_the_lock(self) -> None:
        """Wait until a :meth:`SigninLogin.start` waits for the login's lock.

        Its frame then stands on the ``with self._lock:`` line, so it read
        the announcement count (the line before) while the announcement
        still holds the lock.
        """
        code = signin.SigninLogin.start.__code__
        lines, first = inspect.getsourcelines(signin.SigninLogin.start)
        lock_line = first + next(
            i for i, text in enumerate(lines) if text.strip() == "with self._lock:"
        )
        for _ in range(1000):
            for frame in sys._current_frames().values():
                if frame.f_code is code and frame.f_lineno == lock_line:
                    return
            await asyncio.sleep(0.01)
        raise AssertionError("the click never waited for the login's lock")

    async def test_a_paste_reaches_only_the_login_of_its_own_click(self) -> None:
        """Another window's paste, and an earlier click's, never reach the running hook.

        Window A's login is replaced by window B's.  A paste of A's that
        was on its way is answered to A and leaves B's hook alone,
        whether it names no click or one counted like B's (every page
        counts its clicks from 1, so the tokens of two windows collide);
        B's own earlier click is told from its current one by the token.
        """
        self._install_hook()
        reader_a, _ = await self._ready("tab-a")
        reader_b, _ = await self._ready("tab-b")
        for reader, provider, attempt in (
            (reader_a, "google", "signin-1"),
            (reader_b, "google", "signin-1"),
            (reader_b, "apple", "signin-2"),
        ):
            await self._send(
                reader, {"type": "signinLogin", "provider": provider, "attempt": attempt}
            )
            await self._wait_for_event(reader, "signinUrl")
        ended = await self._wait_for_event(reader_a, "signinError")
        self.assertEqual(ended["error"], signin.ENDED_ELSEWHERE)
        for reader, token in (
            (reader_a, {"attempt": "signin-2"}),
            (reader_a, {}),
            (reader_b, {"attempt": "signin-1"}),
        ):
            await self._send(reader, {"type": "signinPaste", "text": "bad", **token})
            error = await self._wait_for_event(reader, "signinError")
            self.assertIn("No sign-in is in progress", str(error["error"]))
            self.assertEqual(error.get("attempt"), token.get("attempt"))
        self.assertFalse((self.home / "pasted").exists())
        # B's login is untouched: its own paste ends it.
        await self._send(reader_b, {"type": "signinPaste", "text": "ok", "attempt": "signin-2"})
        await self._wait_for_event(reader_b, "signinDone")
        self.assertEqual((self.home / "pasted").read_text(), "ok\n")

    async def test_a_page_that_reconnected_pastes_into_the_login_it_started(self) -> None:
        """The page keeps its paste row over a reconnect, so its new connection may paste.

        That connection has clicked nothing: it is told by the attempt
        alone, and a paste naming none or another one is refused.
        """
        self._install_hook()
        reader, _ = await self._ready("tab-a")
        await self._send(
            reader, {"type": "signinLogin", "provider": "google", "attempt": "signin-1"}
        )
        await self._wait_for_event(reader, "signinUrl")
        self._readers_writers[reader].close()
        await self._readers_writers[reader].wait_closed()
        again, _ = await self._ready("tab-a")
        for token in ({}, {"attempt": "signin-2"}):
            await self._send(again, {"type": "signinPaste", "text": "bad", **token})
            error = await self._wait_for_event(again, "signinError")
            self.assertIn("No sign-in is in progress", str(error["error"]))
        await self._send(again, {"type": "signinPaste", "text": "ok", "attempt": "signin-1"})
        await self._wait_for_event(again, "signinDone")
        self.assertEqual((self.home / "pasted").read_text(), "ok\n")

    async def test_shutdown_ends_the_running_login(self) -> None:
        self._install_hook()
        reader, _ = await self._ready("tab-a")
        await self._send(reader, {"type": "signinLogin", "provider": "google"})
        await self._wait_for_event(reader, "signinUrl")
        proc = self.server._server_api.signin._proc
        assert proc is not None
        await self.server._server_api.cancel_background_replies()
        self.assertIsNotNone(await asyncio.to_thread(proc.wait, 5))
        self.assertIsNone(self.server._server_api.signin._proc)

    async def test_a_click_still_on_its_way_at_shutdown_starts_no_login(self) -> None:
        """A click whose thread gets to the hook after the shutdown runs nothing.

        The thread is held (a :class:`Pause` hook) where it looks the
        hook up, while the daemon shuts down and finds no login to end.
        Let go, it started one, which outlived the daemon.  That takes
        an installed hook, this module's stub (a brand ships its own);
        the click that finds none, after it, is not answered either.
        """
        self._install_hook()
        reader, _ = await self._ready("tab-a")
        api = self.server._server_api
        with Pause(signin.signin_hook.__code__, lambda local: True) as click:
            await self._send(reader, {"type": "signinLogin", "provider": "google"})
            self.assertTrue(await asyncio.to_thread(click.paused.wait, 30))
            await api.cancel_background_replies()
            await asyncio.to_thread(api.signin.shutdown)
        # The pong follows the click's handler: the held thread is done by then.
        self.assertEqual(await self._pending_signin_events(reader), [])
        self.assertIsNone(api.signin._proc)
        # Nor is a click that finds no hook answered once the daemon has shut down.
        (self.home / SIGNIN_HOOK).unlink()
        await self._send(reader, {"type": "signinLogin", "provider": "google"})
        self.assertEqual(await self._pending_signin_events(reader), [])


if __name__ == "__main__":
    unittest.main()

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the authentication hand-off to the user.

Every connector's sign-in ends on a page of the service.  The agents
open that page in the user's own browser: where the kiss-web daemon
reaches it (its user-browser opener: the user's Chrome through the
extension, which the agent then drives itself), else in the default
browser of the machine, and only when there is none in the Browser tab
streamed to every KISS surface; and they word the agent's instructions
accordingly (the agent completes a page it can drive and asks the user
only for a secret; no URL to open when the user already sees the page).
These tests run the real code paths with a scripted
browser installed through ``$BROWSER`` (the ``webbrowser`` convention)
that records every URL it is asked to open, and with recording
user-browser and Browser-tab openers registered through the daemon's
real registration API, so nothing is mocked: the launcher really forks the browser
process, the consent sessions really start, Google's consent page
really comes from a local stand-in for Google.  The daemon's own
opener (a real streamed browser) is exercised in
``tests/server/test_browser_tab_service.py`` and, for a Stop landing
as a page is claimed, here.

Not covered here, and why:

* ``sys.platform == "darwin"`` / ``"win32"`` openers (``open``,
  ``os.startfile``): platform-specific; only reachable on those hosts.
* Opening with no ``$BROWSER`` set on a machine with a display: it would
  launch the real ``xdg-open`` of the test host.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import web_stealth
from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.agents.third_party_agents._device_auth import (
    ConsentSession,
    consent_instructions,
    consent_required,
)
from kiss.agents.third_party_agents.brave.brave_sea import BraveSearchAgent
from kiss.agents.third_party_agents.discord.discord_sea import DiscordAgent
from kiss.agents.third_party_agents.gcal.gcal_sea import GoogleCalendarAgent
from kiss.agents.third_party_agents.signal.signal_sea import SignalAgent
from kiss.agents.third_party_agents.slack.slack_sea import SlackAgent
from kiss.agents.third_party_agents.telegram.telegram_sea import TelegramAgent
from kiss.agents.third_party_agents.whatsapp.whatsapp_sea import _qr_handoff
from kiss.core import browser_handoff as _browser_handoff
from kiss.core.browser_handoff import (
    BROWSER_TAB,
    DEFAULT_BROWSER,
    MY_CHROME,
    NOT_OPENED,
    _launch_commands,
    browser_handoff_note,
    my_chrome_page,
    my_chrome_tab,
    open_for_user,
    open_in_default_browser,
    portal_handoff,
    set_browser_tab_opener,
    set_user_browser_opener,
)
from kiss.core.tool_interrupt import call_without_injection, inject_async_exception
from kiss.server.browser_tab import BrowserTabService
from kiss.tests.agents.third_party_agents.conftest import FAKE_SIGNAL_LINK_CLI
from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools, wait_until
from kiss.tests.conftest import IS_WINDOWS, install_cli_script
from kiss.tests.conftest import read_browser_launches as _opened
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.pause import Pause, on_thread

_FAKE_BROWSER = """#!/usr/bin/env python3
# Scripted stand-in for the user's browser: records the URLs it is asked
# to open (one JSON line per launch) and exits like a real opener would.
import json
import os
import sys
import time

here = os.path.dirname(os.path.abspath(sys.argv[0]))
# A lingering opener stays up (like a browser that is its own launcher)
# until the test removes the marker.  It records its pid so the test can
# reap it: atomically and before the log line, so a test that saw the
# launch always finds the complete pid.
linger = os.path.exists(os.path.join(here, "linger"))
if linger:
    pid_file = os.path.join(here, "linger-pid")
    tmp_file = f"{pid_file}.{os.getpid()}"
    with open(tmp_file, "w") as fh:
        fh.write(str(os.getpid()))
    os.replace(tmp_file, pid_file)
with open(os.path.join(here, "browser-log"), "a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
if os.path.exists(os.path.join(here, "refuse")):
    sys.exit(1)
if linger:
    deadline = time.monotonic() + 30
    while os.path.exists(os.path.join(here, "linger")) and time.monotonic() < deadline:
        time.sleep(0.02)
"""


@pytest.fixture()
def fake_browser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Install the recording browser as ``$BROWSER`` on a non-headless host.

    Yields:
        The directory holding the script, its ``browser-log`` and the
        ``refuse`` / ``linger`` behaviour markers.  A ``linger`` opener
        the test started is released and reaped at teardown, whether or
        not the test's assertions passed.
    """
    # A folder name with a space: ``$BROWSER`` is a command line, so the
    # path is quoted once (the form both of its parsers read).
    home = tmp_path / "my browser"
    home.mkdir()
    script = home / "browser"
    install_cli_script(script, _FAKE_BROWSER)
    launcher = script.with_name("browser.cmd") if IS_WINDOWS else script
    monkeypatch.setenv("BROWSER", f'"{launcher}"')
    monkeypatch.setenv("KISS_HEADLESS", "0")
    yield home
    _release_lingering_opener(home)


class _BrowserTab:
    """Recording stand-in for the daemon's Browser-tab opener.

    Registered through :func:`set_browser_tab_opener` exactly as the
    kiss-web daemon registers ``BrowserTabService.open_for_user`` and
    ``waits_for_user``; it records every URL and answers as told
    (``result`` may be an exception instance to raise; ``gone`` holds
    the pages whose tab was closed or taken over by an agent).
    """

    def __init__(self) -> None:
        self.urls: list[str] = []
        self.result: bool | Exception = True
        self.gone: set[str] = set()

    def __call__(self, url: str) -> bool:
        self.urls.append(url)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def waits(self, url: str) -> bool:
        """Whether the tab of *url* still waits for the user."""
        return url not in self.gone


def _forget_recent_pages() -> None:
    """Reset the reopen guard: pages opened by an earlier step count as new again."""
    with _browser_handoff._lock:
        _browser_handoff._recent.clear()


@pytest.fixture(autouse=True)
def fresh_reopen_guard() -> None:
    """Pages a previous test opened (same portal, same QR file) must not be 'recent'."""
    _forget_recent_pages()


@pytest.fixture()
def browser_tab() -> Any:
    """Register a recording Browser-tab opener for the test's duration."""
    tab = _BrowserTab()
    set_browser_tab_opener(tab, tab.waits)
    try:
        yield tab
    finally:
        set_browser_tab_opener(None)


class _UserBrowser:
    """Recording stand-in for the daemon's user-browser opener.

    Registered through :func:`set_user_browser_opener` exactly as the
    kiss-web daemon registers its own; it records every URL and answers
    as told (``result`` may be an exception instance to raise).
    """

    def __init__(self) -> None:
        self.urls: list[str] = []
        self.result: tuple[str, int] | Exception = (MY_CHROME, 41)

    def __call__(self, url: str) -> tuple[str, int]:
        self.urls.append(url)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture()
def my_chrome() -> Any:
    """Register a recording user-browser opener (the user's Chrome, tab 41) for the test."""
    chrome = _UserBrowser()
    set_user_browser_opener(chrome)
    try:
        yield chrome
    finally:
        set_user_browser_opener(None)


def _launches(home: Path, count: int) -> list[list[str]]:
    """Return the launches once *count* are recorded (bounded wait; the log as is after it).

    The launcher returns when its grace period runs out while the opener may
    still be about to write its pid file and log line: always for a
    lingering opener, under load for a slow ordinary one.  Wait for the
    records instead of reading the log at once (the pid file is complete by
    then, so teardown can reap a lingering opener).
    """
    wait_until(lambda: len(_opened(home)) >= count, timeout=10.0)
    return _opened(home)


def _release_lingering_opener(home: Path, patience: float = 10.0) -> None:
    """Let the ``linger`` opener exit and reap it, failing after *patience* seconds.

    ``open_in_default_browser`` deliberately leaves a still-running
    opener alone (it may be the browser itself), so the fixture ends it
    instead of leaving it to the subprocess reaper.  A no-op when no
    opener lingered.  On Windows the pid is the interpreter behind the
    ``.cmd`` shim, not our child, so only the marker is removed there.
    """
    (home / "linger").unlink(missing_ok=True)
    pid_file = home / "linger-pid"
    if IS_WINDOWS or not pid_file.exists():
        return
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + patience
    with contextlib.suppress(ChildProcessError):  # already reaped
        # Bounded: a stopped opener cannot see the marker go; it is left
        # to the session's subprocess reaper instead of blocking here.
        while os.waitpid(pid, os.WNOHANG) == (0, 0):
            assert time.monotonic() < deadline, f"the lingering opener {pid} did not exit"
            time.sleep(0.02)


def _unique_url(path: str = "signin") -> str:
    """A URL not opened earlier in the same test, so the reopen guard cannot interfere.

    (``fresh_reopen_guard`` already forgets what earlier tests opened.)
    """
    return f"https://example.test/{path}/{uuid.uuid4()}"


# --------------------------------------------------------------------------
# open_in_default_browser
# --------------------------------------------------------------------------


def test_opens_url_with_browser_env_and_reports_success(fake_browser: Path) -> None:
    """``$BROWSER`` is run with the URL appended; a clean exit means opened.

    The query string carries the characters an OAuth URL is made of
    (``&``, ``%``, ``^``, ``|``): a ``.cmd`` opener on Windows would
    otherwise receive the URL cut at the first ``&`` by ``cmd.exe``.
    """
    url = _unique_url() + "?redirect_uri=http%3A%2F%2Flocalhost%3A8&scope=a%20b&state=Q^W|E"
    assert open_in_default_browser(url) is True
    assert _launches(fake_browser, 1) == [[url]]


def test_batch_opener_refuses_a_url_with_an_embedded_quote(fake_browser: Path) -> None:
    """A ``"`` in an argument for a ``.cmd`` opener is never handed to ``cmd.exe``.

    ``cmd.exe`` has no escape for a quote inside a quoted argument: the
    quote would end the argument and the remainder would run as commands.
    On Windows the launch is refused before anything is spawned; a POSIX
    opener receives the argument verbatim through ``execv`` and is safe.
    """
    url = _unique_url("quoted") + '?q="&whoami&rem "'
    if IS_WINDOWS:
        assert open_in_default_browser(url) is False
        assert _opened(fake_browser) == []
    else:
        assert open_in_default_browser(url) is True
        assert _launches(fake_browser, 1) == [[url]]


def test_browser_env_placeholder_and_fallback_list_are_honoured(
    fake_browser: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``%s`` receives the URL; ``os.pathsep`` entries are tried in order."""
    launcher = os.environ["BROWSER"]  # the browser's path, quoted (it holds a space)
    monkeypatch.setenv("BROWSER", f"/no/such/browser{os.pathsep}{launcher} --new-tab=%s")
    url = _unique_url("placeholder")
    assert _launch_commands(url) == [
        ["/no/such/browser", url],
        [launcher.strip('"'), f"--new-tab={url}"],
    ]
    assert open_in_default_browser(url) is True
    assert _launches(fake_browser, 1) == [[f"--new-tab={url}"]]


def test_malformed_browser_env_or_url_never_raises(
    fake_browser: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken ``$BROWSER`` or URL counts as not opened instead of failing the tool."""
    assert open_in_default_browser("http://[") is False
    monkeypatch.setenv("BROWSER", '"')
    assert _launch_commands("https://x.test/") == []
    assert open_in_default_browser(_unique_url("malformed")) is False
    monkeypatch.setenv("BROWSER", " ")
    assert _launch_commands("https://x.test/")[0][0] in ("open", "xdg-open")
    monkeypatch.setenv("BROWSER", f"{os.pathsep}/bin/x{os.pathsep}")
    assert _launch_commands("https://x.test/") == [["/bin/x", "https://x.test/"]]
    assert _opened(fake_browser) == []


def test_concurrent_callers_open_one_tab(
    fake_browser: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two threads asking for the same page at once launch the browser once."""
    (fake_browser / "linger").touch()
    # The opener lingers past the grace period either way; a short one
    # keeps the test from waiting out the full 3 s.
    monkeypatch.setattr(_browser_handoff, "_LAUNCH_GRACE", 0.3)
    url = _unique_url("concurrent")
    results: list[bool] = []
    threads = [
        threading.Thread(target=lambda: results.append(open_in_default_browser(url)))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive(), "open_in_default_browser did not return"
    assert results == [True, True]
    assert _launches(fake_browser, 1) == [[url]]


def test_headless_and_disallowed_schemes_never_launch(
    fake_browser: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No launch when headless, and never for schemes that are not a web page."""
    assert open_in_default_browser("sgnl://linkdevice?uuid=1") is False
    assert open_in_default_browser("javascript:alert(1)") is False
    assert open_in_default_browser("not a url") is False
    monkeypatch.setenv("KISS_HEADLESS", "1")
    assert open_in_default_browser(_unique_url("headless")) is False
    assert _opened(fake_browser) == []


def test_missing_or_failing_opener_reports_not_opened(
    fake_browser: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unknown command or an opener that exits non-zero yields False."""
    url = _unique_url("failing")
    (fake_browser / "refuse").touch()
    assert open_in_default_browser(url) is False
    assert _launches(fake_browser, 1) == [[url]]
    # A failed attempt is not remembered: the next attempt launches again.
    (fake_browser / "refuse").unlink()
    assert open_in_default_browser(url) is True
    assert _launches(fake_browser, 2) == [[url], [url]]
    monkeypatch.setenv("BROWSER", f'"{fake_browser / "does-not-exist"}"')
    assert open_in_default_browser(_unique_url("missing")) is False


def test_lingering_opener_counts_as_opened(
    fake_browser: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``$BROWSER`` that is the browser itself outlives the grace period."""
    (fake_browser / "linger").touch()
    monkeypatch.setattr(_browser_handoff, "_LAUNCH_GRACE", 0.3)
    url = _unique_url("linger")
    assert open_in_default_browser(url) is True
    assert _launches(fake_browser, 1) == [[url]]


@pytest.mark.skipif(IS_WINDOWS, reason="the fixture reaps its opener on POSIX only")
def test_the_fixture_gives_up_on_an_opener_that_never_exits(tmp_path: Path) -> None:
    """The fixture's teardown fails at its deadline when the opener stays, and leaves it alone.

    It used to wait for the opener without a bound.  This one ignores
    the marker and exits on its own after 30 s: waited for, it would
    have ended the teardown late and without a failure.
    """
    opener = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (tmp_path / "linger-pid").write_text(str(opener.pid))
        with pytest.raises(AssertionError, match=f"opener {opener.pid} did not exit"):
            _release_lingering_opener(tmp_path, patience=0.2)
        assert opener.poll() is None
    finally:
        opener.kill()
        opener.wait(10)


def test_recently_opened_url_is_not_opened_twice(fake_browser: Path) -> None:
    """Repeated check_*_auth() calls reuse the tab opened moments ago."""
    url = _unique_url("twice")
    assert open_in_default_browser(url) is True
    assert open_in_default_browser(url) is True
    assert _launches(fake_browser, 1) == [[url]]
    # A different URL is a different page and opens.
    other = _unique_url("twice")
    assert open_in_default_browser(other) is True
    assert _launches(fake_browser, 2) == [[url], [other]]


def test_default_command_without_browser_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ``$BROWSER`` the platform opener is used (xdg-open here)."""
    monkeypatch.delenv("BROWSER", raising=False)
    expected = "open" if sys.platform == "darwin" else "xdg-open"
    assert _launch_commands("https://x.test/") == [[expected, "https://x.test/"]]


# --------------------------------------------------------------------------
# open_for_user: the user's own browser first, the Browser tab last
# --------------------------------------------------------------------------


def test_open_for_user_prefers_the_users_chrome(
    fake_browser: Path, browser_tab: Any, my_chrome: Any
) -> None:
    """The daemon's user-browser opener comes first, and its tab id is kept for the agent."""
    url = _unique_url("chrome")
    assert my_chrome_tab(url) == 0  # nothing on record yet
    assert my_chrome_page(url) == (
        "the user's own Chrome (find its tab id with use_my_chrome('list_tabs'))"
    )
    assert open_for_user(url) == MY_CHROME
    assert my_chrome.urls == [url] and my_chrome_tab(url) == 41
    assert my_chrome_page(url) == "the user's own Chrome (tab id 41)"
    assert _opened(fake_browser) == [] and browser_tab.urls == []
    # The reopen guard: a second check reports the same tab, opening nothing.
    assert open_for_user(url) == MY_CHROME
    assert my_chrome.urls == [url] and my_chrome_tab(url) == 41
    # The opener answers the surface: the default browser of the user's
    # machine, or the Browser tab it showed the page in itself.
    for surface in (DEFAULT_BROWSER, BROWSER_TAB):
        my_chrome.result = (surface, 0)
        other = _unique_url(surface)
        assert open_for_user(other) == surface and my_chrome_tab(other) == 0
    assert _opened(fake_browser) == [] and browser_tab.urls == []
    # An opener with no way of its own, or one that crashes, leaves the
    # page to this machine's default browser.
    my_chrome.result = (NOT_OPENED, 0)
    passed_on = _unique_url("passed-on")
    assert open_for_user(passed_on) == DEFAULT_BROWSER
    my_chrome.result = RuntimeError("the extension went away")
    crashed = _unique_url("crashed")
    assert open_for_user(crashed) == DEFAULT_BROWSER
    assert _launches(fake_browser, 2) == [[passed_on], [crashed]]
    assert browser_tab.urls == []


def test_a_tab_id_is_forgotten_when_its_page_passes_the_reopen_guard(my_chrome: Any) -> None:
    """A tab id is good for as long as its page counts as opened.  The record of a page was
    dropped only when some page was opened next: until then an instruction worded later
    still named the tab of a page that would have been opened again."""
    url = _unique_url("expired")
    assert open_for_user(url) == MY_CHROME and my_chrome_tab(url) == 41
    with _browser_handoff._lock:  # the page was opened a whole reopen guard ago
        _browser_handoff._recent[url].opened_at -= _browser_handoff._REOPEN_AFTER
    assert my_chrome_tab(url) == 0
    assert my_chrome_page(url) == (
        "the user's own Chrome (find its tab id with use_my_chrome('list_tabs'))"
    )


def test_open_for_user_prefers_the_default_browser(fake_browser: Path, browser_tab: Any) -> None:
    """A machine with a browser of its own shows the page there, not in the Browser tab."""
    url = _unique_url("default")
    assert open_for_user(url) == DEFAULT_BROWSER
    assert _launches(fake_browser, 1) == [[url]]
    assert browser_tab.urls == []
    # The reopen guard: a second check within the window reports the
    # browser without opening another window, there or in the tab.
    assert open_for_user(url) == DEFAULT_BROWSER
    assert _opened(fake_browser) == [[url]] and browser_tab.urls == []


def test_open_for_user_browser_tab_ignores_headless(
    monkeypatch: pytest.MonkeyPatch, browser_tab: Any
) -> None:
    """The streamed browser is headless by design: KISS_HEADLESS does not stop it."""
    monkeypatch.setenv("KISS_HEADLESS", "1")
    url = _unique_url("tab-headless")
    assert open_for_user(url) == BROWSER_TAB
    assert browser_tab.urls == [url]
    # The reopen guard covers the Browser tab too: a second check within
    # the window reports the tab without opening another one.
    assert open_for_user(url) == BROWSER_TAB
    assert browser_tab.urls == [url]


def test_open_for_user_falls_back_to_the_browser_tab(fake_browser: Path, browser_tab: Any) -> None:
    """A default browser that cannot show the page leaves it to the Browser tab."""
    (fake_browser / "refuse").touch()
    url = _unique_url("browser-refused")
    assert open_for_user(url) == BROWSER_TAB
    assert browser_tab.urls == [url] and _launches(fake_browser, 1) == [[url]]
    # Both fail (a refusing, then a crashing tab opener): nothing is open,
    # and the claim is released so the next attempt for the same page
    # tries again instead of assuming a page that never appeared.
    browser_tab.result = False
    other = _unique_url("tab-refused")
    assert open_for_user(other) == NOT_OPENED
    browser_tab.result = RuntimeError("no browser binary")
    third = _unique_url("tab-crashed")
    assert open_for_user(third) == NOT_OPENED
    browser_tab.result = True
    assert open_for_user(third) == BROWSER_TAB
    assert browser_tab.urls == [url, other, third, third]


def test_open_for_user_without_daemon_or_browser(
    fake_browser: Path, monkeypatch: pytest.MonkeyPatch, browser_tab: Any
) -> None:
    """No opener: default browser; headless too: nothing; bad scheme: nothing."""
    assert open_for_user("sgnl://linkdevice?uuid=1") == NOT_OPENED
    assert browser_tab.urls == []
    set_browser_tab_opener(None)
    url = _unique_url("no-daemon")
    assert open_for_user(url) == DEFAULT_BROWSER
    assert _launches(fake_browser, 1) == [[url]]
    monkeypatch.setenv("KISS_HEADLESS", "1")
    assert open_for_user(_unique_url("nothing")) == NOT_OPENED


class _SlowTab(_BrowserTab):
    """A Browser-tab opener that holds every launch until ``gate`` is set.

    The hold outlasts every wait of the test's controller, so a slow
    controller cannot turn the launch into a failure; a hold that ran out
    anyway is noted in ``timed_out`` for the test to assert.
    """

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.timed_out = False

    def __call__(self, url: str) -> bool:
        self.urls.append(url)  # visible while the launch is in flight
        if not self.gate.wait(60):
            self.timed_out = True
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _open_into(url: str, results: list[str]) -> None:
    """Thread body: one ``open_for_user(url)`` whose answer goes to *results*."""
    results.append(open_for_user(url))


def _two_callers_of_one_launch(slow: _SlowTab, url: str) -> list[str]:
    """Open *url* from two threads, the second arriving while the first's launch is held.

    The second caller must be queued behind the in-flight launch before
    it is released; otherwise it would arrive after the launch settled
    and be answered by the reopen guard.  The launch is released and
    every started caller joined however the controller exits.
    """
    slow.gate.clear()
    results: list[str] = []
    threads = [threading.Thread(target=_open_into, args=(url, results)) for _ in range(2)]
    try:
        threads[0].start()
        assert wait_until(lambda: slow.urls.count(url) == 1, timeout=10.0), "no launch"
        threads[1].start()
        # (``Condition._waiters`` is CPython-private; there is no public way
        # to observe a parked waiter.)
        assert wait_until(
            lambda: len(_browser_handoff._lock._waiters) == 1,  # type: ignore[attr-defined]
            timeout=10.0,
        ), "the second caller did not join the launch"
        assert results == []  # the second caller is waiting, not guessing
    finally:
        slow.gate.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join(15)
    assert not any(thread.is_alive() for thread in threads), "open_for_user() did not return"
    assert not slow.timed_out
    return results


@pytest.mark.usefixtures("browser_tab")
def test_concurrent_callers_share_the_final_outcome(fake_browser: Path) -> None:
    """A caller that finds the same page mid-launch waits for the real outcome.

    The ``browser_tab`` fixture is requested only so its teardown resets the
    opener installed by ``set_browser_tab_opener(slow)`` below.
    """
    slow = _SlowTab()
    set_browser_tab_opener(slow)
    (fake_browser / "refuse").touch()  # the fallback fails too
    slow.result = False
    url = _unique_url("concurrent-fail")
    # Nothing opened anywhere: neither caller claims the user sees the page.
    assert _two_callers_of_one_launch(slow, url) == [NOT_OPENED, NOT_OPENED]
    # The waiter retried the tab itself once the first claim was released.
    assert slow.urls == [url, url]

    # A launch that succeeds is shared: one tab, both callers told about it.
    slow.result = True
    other = _unique_url("concurrent-ok")
    assert _two_callers_of_one_launch(slow, other) == [BROWSER_TAB, BROWSER_TAB]
    assert slow.urls.count(other) == 1


def _open_until_stopped(url: str, stopped: threading.Event) -> None:
    """Thread body: ``open_for_user(url)``; sets *stopped* when a Stop ends the call."""
    try:
        open_for_user(url)
    except KeyboardInterrupt:
        stopped.set()


@pytest.mark.usefixtures("browser_tab")  # its teardown unregisters the held opener
def test_stop_reaches_a_caller_waiting_for_another_callers_launch() -> None:
    """A caller parked behind another task's launch slept in one ``Condition.wait`` of up to
    ``_SETTLE_TIMEOUT``, where an injected Stop is not raised: it stopped only once the
    other task's opener had returned."""
    entered, gate, stopped = threading.Event(), threading.Event(), threading.Event()
    launched: list[str] = []

    def held_launch(url: str) -> bool:
        launched.append(url)
        entered.set()
        return gate.wait(60)

    set_browser_tab_opener(held_launch)
    url = _unique_url("stop-waiter")
    owner = threading.Thread(target=open_for_user, args=(url,))
    waiter = threading.Thread(target=_open_until_stopped, args=(url, stopped))
    try:
        owner.start()
        assert entered.wait(10), "the launch did not start"
        waiter.start()
        assert wait_until(
            lambda: len(_browser_handoff._lock._waiters) == 1,  # type: ignore[attr-defined]
            timeout=10.0,
        ), "the second caller did not join the launch"
        assert waiter.ident is not None
        assert inject_async_exception(waiter.ident, KeyboardInterrupt) == 1
        assert stopped.wait(20), "the Stop did not reach the waiting caller"
        assert owner.is_alive(), "the launch in flight must not be affected"
    finally:
        gate.set()
        for thread in (owner, waiter):
            if thread.ident is not None:
                thread.join(15)
    assert not owner.is_alive() and not waiter.is_alive()
    # The stopped waiter gave up a claim that was not its own: the launch is on record.
    assert open_for_user(url) == BROWSER_TAB and launched == [url]


class _StopOnce:
    """``sys.monitoring`` callback: the runner's Stop, injected once into the arming thread."""

    def __init__(self) -> None:
        self.thread: int | None = threading.get_ident()

    def __call__(self, *event: object) -> None:
        if threading.get_ident() == self.thread:
            self.thread = None
            inject_async_exception(threading.get_ident(), KeyboardInterrupt)


@contextlib.contextmanager
def _monitored(
    function: Callable[..., object], event: int, callback: Callable[..., None]
) -> Iterator[None]:
    """Run *callback* at every *event* of *function*, on the thread the event happens on.

    A ``sys.monitoring`` hook on the real function (nothing is replaced).

    Args:
        function: The function, as Python runs it (no wrapper).
        event: ``sys.monitoring.events.PY_START`` or ``PY_RETURN``.
        callback: Called with the event's arguments.
    """
    monitoring = sys.monitoring
    tool = next(i for i in range(6) if monitoring.get_tool(i) is None)
    monitoring.use_tool_id(tool, "kiss.tests hook into a hand-off")
    monitoring.register_callback(tool, event, callback)
    monitoring.set_local_events(tool, function.__code__, event)
    try:
        yield
    finally:
        monitoring.set_local_events(tool, function.__code__, 0)
        monitoring.register_callback(tool, event, None)
        monitoring.free_tool_id(tool)


def _stop_at(
    function: Callable[..., object], event: int
) -> contextlib.AbstractContextManager[None]:
    """Inject a Stop into the calling thread the next time it starts or returns from *function*."""
    return _monitored(function, event, _StopOnce())


def _stop_as_the_claim_returns() -> contextlib.AbstractContextManager[None]:
    """A Stop as ``_claim`` returns: the page is on record, the caller has no result yet."""
    return _stop_at(_browser_handoff._claim, sys.monitoring.events.PY_RETURN)


@pytest.mark.skipif(
    not (Path.home() / ".cache" / "ms-playwright").is_dir(),
    reason="Playwright browsers not installed",
)
def test_stop_as_the_claim_returns_leaves_no_pending_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Stop landing as the page is claimed releases the claim: the next attempt opens at once.

    The claim was taken outside ``_open_on``'s cleanup, so the Stop left it
    unsettled and the next attempt waited out ``_SETTLE_TIMEOUT`` (two
    minutes) for a launch nobody ran.  A re-check stopped the same way
    keeps the record of the page this thread has already opened.  The
    opener is the daemon's own, registered as the daemon registers it:
    the pages counted are the ones its real browser holds.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    page = tmp_path / "signin.html"
    page.write_text("<title>Sign in</title>")
    url = page.as_uri()
    service = BrowserTabService(MemoryPrinter(), tmp_path / "profile")
    set_browser_tab_opener(service.open_for_user)
    try:
        with _stop_as_the_claim_returns(), pytest.raises(KeyboardInterrupt):
            open_for_user(url)
        assert not service._pages and url not in _browser_handoff._recent
        assert open_for_user(url) == BROWSER_TAB
        with _stop_as_the_claim_returns(), pytest.raises(KeyboardInterrupt):
            open_for_user(url)
        assert open_for_user(url) == BROWSER_TAB
        assert [record.page.url for record in service._pages.values()] == [url]
    finally:
        set_browser_tab_opener(None)
        service.shutdown()
        web_stealth.stop_virtual_display()


@pytest.mark.parametrize("stop", ["settling", "releasing", "set-before"])
def test_a_stop_as_the_outcome_goes_on_record_leaves_no_pending_claim(
    my_chrome: Any, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    """Review 2026-11-29: a Stop landing while ``_open_on`` settled or released its claim
    escaped that cleanup.  The claim stayed pending for good: every later attempt waited out
    ``_SETTLE_TIMEOUT`` for a launch nobody ran and reported nothing opened, with the page
    open.  The outcome goes on record all the same, whether the Stop is injected during that
    step or was set just before it, and the Stop is raised once it is."""
    monkeypatch.setenv("KISS_HEADLESS", "1")
    monkeypatch.setattr(_browser_handoff, "_SETTLE_TIMEOUT", 2.0)  # a pending claim fails fast
    url = _unique_url(f"stop-{stop}")
    opens = stop != "releasing"
    if not opens:
        my_chrome.result = (NOT_OPENED, 0)
    during = {
        "settling": inspect.unwrap(_browser_handoff._settle),
        "releasing": inspect.unwrap(_browser_handoff._release),
        "set-before": call_without_injection,
    }[stop]
    with _stop_at(during, sys.monitoring.events.PY_START), pytest.raises(KeyboardInterrupt):
        open_for_user(url)
    assert my_chrome_tab(url) == (41 if opens else 0)
    my_chrome.result = (MY_CHROME, 41)
    started = time.monotonic()
    assert open_for_user(url) == MY_CHROME
    assert time.monotonic() - started < 1.0, "the attempt waited for a launch nobody runs"
    # A page that opened is not opened again; one that did not is opened by the next attempt.
    assert my_chrome.urls == ([url] if opens else [url, url])


class _ReopenBetweenTheRecords:
    """``sys.monitoring`` PY_START callback on ``call_without_injection``.

    As the arming thread starts its second one (the record of its launch
    taken once more after a Stop), another thread opens *url* again, and
    is waited for until it is held in its launch: the page claimed again,
    the claim not settled until the test releases ``held``.
    """

    def __init__(self, url: str) -> None:
        self.url = url
        self.thread = threading.get_ident()
        self.calls = 0
        self.reopener = threading.Thread(
            target=open_in_default_browser, args=(url,), kwargs={"once": False}
        )
        self.held = Pause(
            inspect.unwrap(_browser_handoff._launch_default).__code__,
            partial(on_thread, self.reopener),
        )

    def __call__(self, code: object, offset: int) -> None:
        if threading.get_ident() != self.thread:
            return
        self.calls += 1
        if self.calls == 2:
            self.reopener.start()
            assert self.held.paused.wait(10.0), "the page was not claimed again"


def test_a_record_taken_again_after_a_stop_leaves_a_newer_launch_alone(
    fake_browser: Path, my_chrome: Any
) -> None:
    """The step that puts a launch on record is taken once more when a Stop is raised over it.

    Between the two, another caller may have asked for the page again.
    Its launch in flight is not put on record as the earlier one's: the
    tab of the earlier launch is no longer handed out as the page's.
    """
    url = _unique_url("stop-reopen")
    reopen = _ReopenBetweenTheRecords(url)
    start = sys.monitoring.events.PY_START
    try:
        # The reopener stays held (its claim unsettled) until the block ends.
        with reopen.held:
            with (
                _stop_at(inspect.unwrap(_browser_handoff._settle), start),
                _monitored(call_without_injection, start, reopen),
                pytest.raises(KeyboardInterrupt),
            ):
                open_for_user(url)
            assert reopen.reopener.is_alive() and not reopen.held.expired
            assert my_chrome_tab(url) == 0, "the newer launch went on record as the earlier one's"
    finally:
        reopen.held.release()
        if reopen.reopener.ident is not None:
            reopen.reopener.join(15)
    assert not reopen.reopener.is_alive()
    assert open_for_user(url) == DEFAULT_BROWSER and my_chrome.urls == [url]


def test_handoff_notes_match_where_the_page_went() -> None:
    """The user's Chrome and the Browser tab: the agent works the page.

    Otherwise the URL goes via ask_user_question().
    """
    url = "https://portal.test/apps"
    chrome = browser_handoff_note(url, MY_CHROME)
    assert chrome.startswith(f"{url} is now open in the user's own Chrome")
    assert "Work the page YOURSELF with use_my_chrome" in chrome
    # The user is asked for a secret only, and types it into the page.
    assert "a password, a passkey, a one-time or 2FA code" in chrome
    assert "enter it in that Chrome tab themselves" in chrome
    assert "Never ask the user to tell you such a secret and never type one" in chrome
    assert "Ask before a step that costs money" in chrome
    assert "close that tab with close_tab (never a tab you did not open)" in chrome
    assert "go_to_url" not in chrome and "show_browser" not in chrome
    # The Browser tab: the same rule, with the agent's browser tools.  Its go_to_url
    # of that URL takes the tab over; show_browser(visible=False) closes it.
    tab = browser_handoff_note(url, BROWSER_TAB)
    assert tab.startswith(
        f"{url} is now open in the Browser tab that every KISS surface has just "
        "switched to, so the user sees it. Work the page YOURSELF with your browser "
        "tools (go_to_url with that exact URL puts you on that tab without loading "
        "the page again"
    )
    assert "then get_page_content, click and type_text)" in tab
    assert "enter it in the Browser tab themselves and to reply when done" in tab
    assert "call show_browser(visible=False), which closes that tab" in tab
    assert "Without browser tools, ask the user to complete the page in the Browser tab" in tab
    # The way out when the tab is gone is the sign-in again, never show_browser().
    assert (
        "start the sign-in again with the tool that gave you the URL; it opens a "
        "fresh page there"
    ) in tab
    assert "show_browser()" not in tab and "use_my_chrome" not in tab
    assert tab.endswith(
        "Never give the user the URL to open unless they say they cannot see the page."
    )
    # What both rules share, word for word: the secret, the money, the remembered device.
    for shared in (
        "pick the account or workspace the user named (ask which one only when the "
        "page offers several and none was named), press Continue / Allow / Authorize",
        "The user is needed only when the page asks for a secret of theirs (a "
        "password, a passkey, a one-time or 2FA code, a CAPTCHA)",
        "Never ask the user to tell you such a secret and never type one, and never "
        "ask them to do on the page what you can do",
        "Ask before a step that costs money or changes their account beyond this "
        "connection.",
        "Decline an offer to trust or remember this browser or device for later "
        "sign-ins unless the user said otherwise, and say in your answer that you "
        'did; a plain "stay signed in" is fine to accept.',
    ):
        assert shared in chrome and shared in tab, shared
    opened = browser_handoff_note(url, DEFAULT_BROWSER)
    assert opened.startswith(url) and "default browser" in opened
    assert "which you cannot operate" in opened and "use_my_chrome" not in opened
    assert "ask_user_question()" in opened and "if no browser window appeared" in opened
    closed = browser_handoff_note(url, NOT_OPENED)
    assert url in closed and "OWN browser" in closed and "ask_user_question()" in closed
    assert "No browser could be opened" in closed
    # Where the user completes the page, nobody is told to work it or to take it over.
    for theirs in (opened, closed):
        assert "YOURSELF" not in theirs and "go_to_url" not in theirs


def test_a_page_whose_browser_tab_is_gone_is_opened_again(
    fake_browser: Path, browser_tab: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reopen guard answers for a page in the Browser tab only while its tab waits.

    The daemon's service is asked: once that tab is closed or an agent
    took it over, a sign-in that is started again opens a fresh page,
    instead of being answered with a tab nobody can take any more.  A
    page on another surface is not the service's to answer for.
    """
    url = _unique_url("default")
    browser_tab.gone.add(url)
    assert open_for_user(url) == DEFAULT_BROWSER
    assert open_for_user(url) == DEFAULT_BROWSER and _launches(fake_browser, 1) == [[url]]

    monkeypatch.setenv("KISS_HEADLESS", "1")  # a machine without a browser of its own
    url = _unique_url("tab")
    assert open_for_user(url) == BROWSER_TAB and open_for_user(url) == BROWSER_TAB
    assert browser_tab.urls == [url]  # the guard: one tab for one page
    browser_tab.gone.add(url)
    assert open_for_user(url) == BROWSER_TAB and browser_tab.urls == [url, url]


def test_portal_handoff_opens_and_describes(
    fake_browser: Path, browser_tab: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """portal_handoff() opens the portal where it can and returns the matching note."""
    url = _unique_url("portal")
    assert portal_handoff(url).startswith(f"{url} has just been opened")
    assert _launches(fake_browser, 1) == [[url]] and browser_tab.urls == []
    monkeypatch.setenv("KISS_HEADLESS", "1")  # a machine without a browser of its own
    url = _unique_url("portal")
    note = portal_handoff(url)
    assert "is now open in the Browser tab" in note
    assert browser_tab.urls == [url] and len(_opened(fake_browser)) == 1
    # There, and in the user's Chrome, the agent creates the credential and reads it back.
    assert "read it back from the page yourself: the user does not copy it for you" in note
    chrome = _UserBrowser()
    set_user_browser_opener(chrome)
    try:
        url = _unique_url("portal")
        note = portal_handoff(url)
    finally:
        set_user_browser_opener(None)
    assert note.startswith(f"{url} is now open in the user's own Chrome (tab id 41)")
    assert "read it back from the page yourself: the user does not copy it for you" in note
    assert chrome.urls == [url] and len(browser_tab.urls) == 1


def test_the_agent_opens_any_sign_in_url_in_the_users_browser(
    fake_browser: Path, my_chrome: Any
) -> None:
    """open_in_user_browser() opens a sign-in URL (a CLI's, a website's) before asking the user."""
    tool = WebUseTool(user_data_dir=None, headless=True)
    try:
        url = _unique_url("gh-device-login")
        note = tool.open_in_user_browser(url)
        assert note.startswith(f"{url} is now open in the user's own Chrome (tab id 41)")
        assert "Work the page YOURSELF with use_my_chrome" in note
        assert my_chrome.urls == [url]
        set_user_browser_opener(None)  # no extension: the machine's default browser
        url = _unique_url("gcloud-login")
        note = tool.open_in_user_browser(url)
        assert note.startswith(f"{url} has just been opened in the user's default browser")
        assert _launches(fake_browser, 1) == [[url]]
        refused = tool.open_in_user_browser("file:///etc/passwd")
        assert refused.startswith("Error: only an http(s) URL can be opened for the user")
        assert len(_opened(fake_browser)) == 1 and len(my_chrome.urls) == 1
    finally:
        tool.close()


# --------------------------------------------------------------------------
# Connect-style consent sessions (device flow / Nextcloud) and Signal
# --------------------------------------------------------------------------


def _session(uri: str, code: str = "", prefilled: bool = False) -> ConsentSession:
    session = ConsentSession("demo", lifetime=600.0, interval=5.0)
    session.verification_uri = uri
    session.user_code = code
    session.code_prefilled = prefilled
    return session


def test_consent_required_in_the_users_chrome_is_completed_by_the_agent(
    fake_browser: Path, browser_tab: Any, my_chrome: Any
) -> None:
    """In the user's Chrome the agent works the page itself; the user gives only a secret."""
    uri = _unique_url("device-chrome")
    answer = consent_required("demo", "Demo", _session(uri, "WDJB-MJHT"))
    assert answer["opened_in"] == "my_chrome" and answer["browser_opened"] is True
    assert my_chrome.urls == [uri] and _opened(fake_browser) == [] and browser_tab.urls == []
    text = answer["instructions"]
    assert text.startswith("Connect Demo yourself; the user is needed only for a secret.")
    assert f"The sign-in page {uri} is open in the user's own Chrome (tab id 41)" in text
    assert "Work the page YOURSELF with use_my_chrome" in text
    assert "Never ask the user to tell you such a secret and never type one" in text
    # The device code is KISS's own, not a secret of the user: the agent enters it,
    # and the text says so (review 2026-11-29: it said "never type a code" beside
    # "enter the code", two orders that cannot both be followed).
    assert "a password or code" not in text
    assert (
        "(when the page asks for a code, enter WDJB-MJHT yourself: Demo issued it to "
        "this program for this sign-in, it is no secret of the user)"
    ) in text
    assert "finish_demo_auth()" in text and "Nothing has to be pasted back." in text
    # Nobody is told to open a URL, and no paste-back is asked of the user.
    assert "OWN browser" not in text and "ask them to paste" not in text
    prefilled = consent_instructions("demo", "Demo", _session(uri, "CODE-1", True), MY_CHROME)
    assert "(the code the page shows must be CODE-1)" in prefilled
    plain = consent_instructions("demo", "Demo", _session(uri), MY_CHROME)
    assert "confirms the access; the page is valid for about 10 minutes" in plain
    # A loopback redirect that did not reach this machine: the agent reads
    # the callback URL off the tab instead of asking the user to paste it.
    session = _session(uri)
    session.loopback = True  # type: ignore[attr-defined]  # as LoopbackPkceSession has it
    looped = consent_instructions("demo", "Demo", session, MY_CHROME)
    assert "read the tab's complete URL with use_my_chrome('list_tabs')" in looped
    assert "curl -s '<that URL>'" in looped and "ask them to paste" not in looped
    assert "ask them to paste that complete URL back" in consent_instructions(
        "demo", "Demo", session, DEFAULT_BROWSER
    )


def test_consent_required_opens_verification_page_in_the_browser_tab(
    fake_browser: Path, browser_tab: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a machine without a browser the page opens in the Browser tab; the agent works it."""
    monkeypatch.setenv("KISS_HEADLESS", "1")
    uri = _unique_url("device-tab")
    answer = consent_required("demo", "Demo", _session(uri, "WDJB-MJHT"))
    assert answer["opened_in"] == "browser_tab" and answer["browser_opened"] is True
    assert browser_tab.urls == [uri] and _opened(fake_browser) == []
    text = answer["instructions"]
    assert text.startswith(
        f"Connect Demo yourself; the user is needed only for a secret. The sign-in page {uri} "
        "is open in the Browser tab that every KISS surface has just switched to, so the "
        "user sees it. Work the page YOURSELF with your browser tools (go_to_url with "
        "that exact URL puts you on that tab"
    )
    # The agent is no longer forbidden its own browser tools, nor told to relay the page.
    assert "built-in browser" not in text and "OWN browser" not in text
    assert "the USER signs in" not in text and "use_my_chrome" not in text
    # The device code is the program's: the agent enters it, as in the user's Chrome.
    assert (
        "(when the page asks for a code, enter WDJB-MJHT yourself: Demo issued it to "
        "this program for this sign-in, it is no secret of the user)"
    ) in text
    assert "call show_browser(visible=False), which closes that tab" in text
    assert "finish_demo_auth()" in text and "Nothing has to be pasted back." in text
    # The URL is for a user who cannot see the tab, and for nobody else.
    assert "Never give the user the URL to open unless they say they cannot see the page." in text
    prefilled = consent_instructions("demo", "Demo", _session(uri, "CODE-1", True), BROWSER_TAB)
    assert "(the code the page shows must be CODE-1)" in prefilled
    # A user who was given the URL and approved elsewhere pastes the callback back.
    session = _session(uri)
    session.loopback = True  # type: ignore[attr-defined]  # as LoopbackPkceSession has it
    looped = consent_instructions("demo", "Demo", session, BROWSER_TAB)
    assert "ask them to paste that complete URL back" in looped and "list_tabs" not in looped


def test_consent_required_opens_verification_page_and_keeps_code(
    fake_browser: Path, browser_tab: Any
) -> None:
    """The page opens in the default browser, daemon or not; URL and code are still returned."""
    uri = _unique_url("device")
    answer = consent_required("demo", "Demo", _session(uri, "WDJB-MJHT"))
    assert answer["opened_in"] == "default_browser" and answer["browser_opened"] is True
    assert browser_tab.urls == []
    assert answer["verification_uri"] == uri and answer["user_code"] == "WDJB-MJHT"
    text = answer["instructions"]
    assert "has just been opened in the user's default browser" in text
    assert "ask_user_question()" in text and uri in text and "OWN browser" in text
    assert "enter the code WDJB-MJHT" in text and "finish_demo_auth()" in text
    assert "built-in browser" in text and "password or 2FA code" in text
    assert _launches(fake_browser, 1) == [[uri]]


def test_consent_required_headless_still_hands_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a browser the answer says so and hands the URL + code to the user."""
    monkeypatch.setenv("KISS_HEADLESS", "1")
    uri = _unique_url("device-headless")
    answer = consent_required("demo", "Demo", _session(uri, "CODE-1", prefilled=True))
    assert answer["opened_in"] == "" and answer["browser_opened"] is False
    text = answer["instructions"]
    assert "No browser could be opened from this machine" in text
    assert uri in text and "confirm the code shown is CODE-1" in text
    # No code at all (Nextcloud Login Flow v2): no code step.
    plain = consent_instructions("demo", "Demo", _session(uri))
    assert "code" not in plain.split("Steps:")[1].split("approve")[0]


def test_signal_link_opens_black_on_white_qr_page(
    isolated_kiss_home: Path,
    fake_browser: Path,
    tmp_path: Path,
    browser_tab: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Signal opens its QR page (a file:// URL it wrote) in the browser, else the Browser tab."""
    cli = tmp_path / "signal-cli"
    install_cli_script(cli, FAKE_SIGNAL_LINK_CLI)
    tools = auth_tools(SignalAgent())
    try:
        started = json.loads(tools["authenticate_signal"](signal_cli_path=str(cli)))
        assert started["status"] == "consent_required"
        assert started["opened_in"] == "default_browser" and started["browser_opened"] is True
        page = Path(started["qr_page"])
        assert _launches(fake_browser, 1) == [[page.as_uri()]] and browser_tab.urls == []
        assert f"The QR page {page} has just been opened" in started["instructions"]
        assert started["qr_text"] in started["instructions"]
        ConsentSession.cancel_active("signal")
        monkeypatch.setenv("KISS_HEADLESS", "1")  # a machine without a browser of its own
        started = json.loads(tools["authenticate_signal"](signal_cli_path=str(cli)))  # a new page
        assert started["opened_in"] == "browser_tab" and started["browser_opened"] is True
        page = Path(started["qr_page"])
        assert browser_tab.urls == [page.as_uri()] and len(_opened(fake_browser)) == 1
        text = started["instructions"]
        assert "scan the QR code shown in the Browser tab" in text
        assert "do NOT ask them to open a URL or a file" in text
        assert started["qr_text"] in text and "finish_signal_auth()" in text
    finally:
        ConsentSession.cancel_active("signal")


def test_whatsapp_qr_handoff_all_outcomes(
    fake_browser: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, browser_tab: Any
) -> None:
    """The WhatsApp QR page goes to the browser, else the Browser tab, else show_browser()."""
    page = tmp_path / "qr.html"
    page.write_text("<html></html>")
    opened = _qr_handoff(page)
    assert opened["opened_in"] == "default_browser" and opened["browser_opened"] is True
    assert opened["qr_page"] == str(page)
    assert "has just been opened" in opened["message"]
    assert "wait_for_whatsapp_pairing()" in opened["message"]
    assert _launches(fake_browser, 1) == [[page.as_uri()]] and browser_tab.urls == []
    monkeypatch.setenv("KISS_HEADLESS", "1")  # a machine without a browser of its own
    page = tmp_path / "qr2.html"
    page.write_text("<html></html>")
    tab = _qr_handoff(page)
    assert tab["opened_in"] == "browser_tab" and tab["browser_opened"] is True
    assert browser_tab.urls == [page.as_uri()] and len(_opened(fake_browser)) == 1
    assert "already open in the Browser tab" in tab["message"]
    assert "do NOT ask them to open a URL or a file" in tab["message"]
    assert "wait_for_whatsapp_pairing()" in tab["message"]
    set_browser_tab_opener(None)
    page = tmp_path / "qr3.html"
    page.write_text("<html></html>")
    closed = _qr_handoff(page)
    assert closed["opened_in"] == "" and closed["browser_opened"] is False
    assert "show_browser()" in closed["message"] and f"file://{page}" in closed["message"]


# --------------------------------------------------------------------------
# Google sign-in (authorization code with PKCE and a loopback redirect)
# --------------------------------------------------------------------------


def test_google_sign_in_in_the_users_chrome_is_completed_by_the_agent(
    isolated_kiss_home: Path, fake_browser: Path, google: Any, browser_tab: Any, my_chrome: Any
) -> None:
    """In the user's Chrome the agent works Google's page; the user gives only a secret."""
    started = json.loads(auth_tools(GoogleCalendarAgent())["authenticate_google_calendar"]())
    assert started["status"] == "consent_required" and started["opened_in"] == "my_chrome"
    uri = started["verification_uri"]
    assert my_chrome.urls == [uri] and _opened(fake_browser) == [] and browser_tab.urls == []
    text = started["instructions"]
    assert text.startswith(
        "Connect Google Calendar yourself; the user is needed only for a secret."
    )
    assert f"The sign-in page {uri} is open in the user's own Chrome (tab id 41)" in text
    assert "Work the page YOURSELF with use_my_chrome" in text
    assert "finish_google_calendar_auth()" in text and "OWN browser" not in text
    # Google redirects to this machine's loopback listener: from a Chrome on
    # another machine the agent reads the callback URL off the tab itself.
    assert "read the tab's complete URL with use_my_chrome('list_tabs')" in text
    assert "ask them to paste" not in text


def test_google_sign_in_opens_in_the_browser_tab(
    isolated_kiss_home: Path,
    fake_browser: Path,
    google: Any,
    browser_tab: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a browser of its own the consent page opens in the Browser tab: the agent's."""
    monkeypatch.setenv("KISS_HEADLESS", "1")
    tools = auth_tools(GoogleCalendarAgent())
    started = json.loads(tools["authenticate_google_calendar"]())
    assert started["status"] == "consent_required"
    assert started["opened_in"] == "browser_tab" and started["browser_opened"] is True
    uri = started["verification_uri"]
    assert browser_tab.urls == [uri] and _opened(fake_browser) == []
    text = started["instructions"]
    assert text.startswith(
        "Connect Google Calendar yourself; the user is needed only for a secret. The "
        f"sign-in page {uri} is open in the Browser tab that every KISS surface has "
        "just switched to, so the user sees it. Work the page YOURSELF with your "
        "browser tools (go_to_url with that exact URL puts you on that tab"
    )
    assert "OWN browser" not in text and "built-in browser" not in text
    assert "call show_browser(visible=False), which closes that tab" in text
    assert "finish_google_calendar_auth()" in text
    # The tool's own description says the same of both surfaces the agent drives.
    doc = tools["authenticate_google_calendar"].__doc__
    assert "in\nthe user's Chrome and in the Browser tab you pick the account" in doc


def test_google_sign_in_opens_in_default_browser(
    isolated_kiss_home: Path, fake_browser: Path, google: Any
) -> None:
    """authenticate_google_calendar() opens Google's consent page and returns at once."""
    tools = auth_tools(GoogleCalendarAgent())
    started = json.loads(tools["authenticate_google_calendar"]())
    assert started["status"] == "consent_required" and started["browser_opened"] is True
    assert started["opened_in"] == "default_browser"
    uri = started["verification_uri"]
    assert uri.startswith(f"{google.base_url}/o/oauth2/v2/auth?")
    assert _launches(fake_browser, 1) == [[uri]]
    text = started["instructions"]
    assert "has just been opened in the user's default browser" in text
    assert uri in text and "OWN browser" in text
    assert "finish_google_calendar_auth()" in text


def test_google_sign_in_headless_is_handed_over(
    isolated_kiss_home: Path, monkeypatch: pytest.MonkeyPatch, google: Any
) -> None:
    """Headless: nothing is launched and the link is handed to the user."""
    monkeypatch.setenv("KISS_HEADLESS", "1")
    started = json.loads(auth_tools(GoogleCalendarAgent())["authenticate_google_calendar"]())
    assert started["status"] == "consent_required" and started["browser_opened"] is False
    assert started["opened_in"] == ""
    text = started["instructions"]
    assert "No browser could be opened from this machine" in text
    assert started["verification_uri"] in text
    # A user who approves on another device ends on a localhost page: the
    # callback URL is pasted back and replayed on this machine.
    assert "ask them to paste that complete URL back" in text and "curl -s" in text


# --------------------------------------------------------------------------
# Token / API-key portals
# --------------------------------------------------------------------------


def test_token_agents_open_their_developer_portals(
    isolated_kiss_home: Path, fake_browser: Path
) -> None:
    """check_*_auth() of the API-key channels opens the portal and keeps the paste-back."""
    slack = SlackAgent()
    slack._backend._client = None
    check = auth_tools(slack)["check_slack_auth"]()
    # Slack signs in through the KISS app now: no portal, no paste-back.
    assert "Not authenticated with Slack" in check and "authenticate_slack()" in check
    assert "api.slack.com/apps" not in check
    # The sign-in tool's own description: the agent presses Allow on both surfaces it drives.
    doc = " ".join(auth_tools(slack)["authenticate_slack"].__doc__.split())
    assert (
        "in the user's Chrome and in the Browser tab you pick the workspace and press Allow "
        "yourself (go_to_url of the returned URL puts you on that Browser tab), elsewhere the "
        "user does"
    ) in doc

    brave = BraveSearchAgent()
    brave._backend._api_key = ""
    check = auth_tools(brave)["check_brave_search_auth"]()
    assert "Not configured for Brave Search" in check
    assert "https://api-dashboard.search.brave.com/ has just been opened" in check

    telegram = TelegramAgent()
    telegram._backend._bot = None
    check = auth_tools(telegram)["check_telegram_auth"]()
    assert "@BotFather" in check and "https://t.me/BotFather has just been opened" in check

    assert [launch[0] for launch in _launches(fake_browser, 2)] == [
        "https://api-dashboard.search.brave.com/",
        "https://t.me/BotFather",
    ]


def test_device_flow_prerequisite_portals_open(
    isolated_kiss_home: Path, fake_browser: Path
) -> None:
    """Without an OAuth app ID, the registration portal opens for the user."""
    from kiss.agents.third_party_agents.twitch.twitch_sea import TwitchAgent

    twitch = auth_tools(TwitchAgent())["authenticate_twitch"]("")
    # Who registers the app and reads its ID is the hand-off's to say, as for every portal.
    assert twitch.startswith(
        "client_id cannot be empty. You need the Client ID of an app registered once at "
        "https://dev.twitch.tv/console/apps (client type Public, any redirect URL). "
    )
    assert "The user registers" not in twitch and "hands you" not in twitch
    assert "https://dev.twitch.tv/console/apps has just been opened" in twitch
    assert len(_launches(fake_browser, 1)) == 1


def test_prompts_describe_the_browser_tab_hand_off() -> None:
    """The channel prompts name the 'opened_in' result key and its 'browser_tab' value."""
    from kiss.agents.third_party_agents.github.github_sea import GitHubAgent

    for agent in (SlackAgent, DiscordAgent, GitHubAgent, SignalAgent, GoogleCalendarAgent):
        prompt = agent.channel_system_prompt
        assert "'opened_in'" in prompt and "'browser_tab'" in prompt, agent.__name__
    # A device flow's short code is the program's and the agent enters it; the codes
    # the user is asked for are their own (review 2026-11-29).
    for agent in (SlackAgent, DiscordAgent, GitHubAgent):
        prompt = agent.channel_system_prompt
        assert "enter the short code when the page asks for one (it is this program's" in prompt
        assert "a password, a passkey or a one-time code of theirs" in prompt
        # The agent completes the page on both surfaces it drives; its own browser is
        # off limits only where the user completes it.
        assert "In the user's Chrome and in the Browser tab YOU complete the sign-in." in prompt
        assert (
            "call go_to_url with the exact verification URL, which puts you on that "
            "tab without loading the page again"
        ) in prompt
        assert (
            "On the other surfaces ('default_browser' or empty) the USER completes the "
            "sign-in"
        ) in prompt
        assert (
            "Do NOT open the URL or any sign-in page in your built-in browser on those "
            "two surfaces"
        ) in prompt
    # What a connector adds about its own approval page gives the page to nobody: the
    # steps beside it say who completes it (final review 2026-11-30).
    from kiss.agents.third_party_agents.msteams.msteams_sea import MSTeamsAgent

    added = {
        DiscordAgent: "so the approval page also asks for the server and the channel KISS may "
        "post into (the user's choice: ask them which ones unless they named them).",
        GitHubAgent: "so no app has to be registered and its page only asks to sign in and "
        "to Authorize;",
        MSTeamsAgent: "so no app has to be registered and its page only asks for a work or "
        "school account and for Accept;",
    }
    for connector, sentence in added.items():
        prompt = connector.channel_system_prompt
        assert sentence in prompt, connector.__name__
        assert "the user only signs in" not in prompt, connector.__name__
        assert "the user also picks" not in prompt, connector.__name__


def test_the_sign_in_tools_name_both_surfaces_the_agent_completes_the_page_on(
    isolated_kiss_home: Path,
) -> None:
    """What an agent reads before it starts or finishes a Connect-style sign-in names the
    two places where it completes the page itself: the user's Chrome and the Browser tab.
    The answer of a connector that is not signed in says so too (it used to say that the
    user signs in and approves, on every surface)."""
    from kiss.agents.third_party_agents.github.github_sea import GitHubAgent
    from kiss.agents.third_party_agents.matrix.matrix_sea import MatrixAgent
    from kiss.agents.third_party_agents.msteams.msteams_sea import MSTeamsAgent
    from kiss.agents.third_party_agents.nextcloud.nextcloud_sea import NextcloudTalkAgent
    from kiss.agents.third_party_agents.twitch.twitch_sea import TwitchAgent

    agents = {
        "discord": DiscordAgent,
        "github": GitHubAgent,
        "matrix": MatrixAgent,
        "msteams": MSTeamsAgent,
        "nextcloud": NextcloudTalkAgent,
        "slack": SlackAgent,
        "twitch": TwitchAgent,
    }
    for service, agent_cls in agents.items():
        tools = auth_tools(agent_cls())
        finish = " ".join(tools[f"finish_{service}_auth"].__doc__.split())
        assert (
            "(by you in the user's Chrome or in the Browser tab, else when the user reports it)"
        ) in finish, service
        check = tools[f"check_{service}_auth"]()
        assert check.startswith(("Not authenticated with ", "Not configured for ")), service
        assert (
            "follow its 'instructions', which say who completes the page: you, when it "
            "opened in the user's own Chrome or in the Browser tab, else the user "
            "(ask_user_question)"
        ) in check, service
        for theirs in ("for the user (", "the user signs", "they enter", "for them"):
            assert theirs not in check, (service, theirs)
        if service == "slack":
            continue  # its start tool has a wording of its own, asserted with its check tool
        start = " ".join(tools[f"authenticate_{service}"].__doc__.split())
        assert (
            "you, when it opened in the user's own Chrome or in the Browser tab, else the "
            "user (ask_user_question)"
        ) in start, service


# --------------------------------------------------------------------------
# The daemon's other answers: a link handed over, a loopback port given up
# --------------------------------------------------------------------------


def test_an_opener_that_hands_the_link_over_ends_the_search(
    fake_browser: Path, browser_tab: Any, my_chrome: Any
) -> None:
    """``HAND_OVER``: the user opens the link themselves; nothing opens here or is recorded."""
    my_chrome.result = (_browser_handoff.HAND_OVER, 0)
    url = _unique_url("hand-over")
    assert open_for_user(url) == NOT_OPENED and my_chrome_tab(url) == 0
    # Nothing is on record: the next check asks the opener again.
    assert open_for_user(url) == NOT_OPENED
    assert my_chrome.urls == [url, url]
    assert _opened(fake_browser) == [] and browser_tab.urls == []


def test_no_page_is_opened_where_nobody_is_there_to_sign_in(
    fake_browser: Path, browser_tab: Any, my_chrome: Any
) -> None:
    """Inside ``no_pages()`` a page is opened on no surface, and is not on record.

    A sync in the background calls a connector's sign-in tool and cancels the sign-in that
    the tool starts instead: the page of that sign-in was opened in the user's browser on
    every round of the sync, for nobody.
    """
    url = _unique_url("nobody")
    with _browser_handoff.no_pages():
        assert open_for_user(url) == NOT_OPENED and my_chrome_tab(url) == 0
        assert "the user must open" in portal_handoff(url)
        with _browser_handoff.no_pages():  # a block inside a block ends alone
            assert open_for_user(url) == NOT_OPENED
        assert open_for_user(url) == NOT_OPENED
    assert my_chrome.urls == [] and browser_tab.urls == [] and _opened(fake_browser) == []
    # Nothing was recorded: the page is opened as ever for whoever signs in next.
    assert open_for_user(url) == MY_CHROME and my_chrome.urls == [url]
    # A block that ends in an error ends all the same.
    with pytest.raises(RuntimeError, match="refused"), _browser_handoff.no_pages():
        raise RuntimeError("refused")
    after = _unique_url("after")
    assert open_for_user(after) == MY_CHROME
    # The block is its caller's alone: a sign-in on another thread of the daemon, with its
    # user in front of it, has its page opened while a sync runs.
    elsewhere = _unique_url("elsewhere")
    with ThreadPoolExecutor(max_workers=1) as signing_in:
        signing_in.submit(time.monotonic).result()  # the thread is there before the block
        with _browser_handoff.no_pages():
            assert signing_in.submit(open_for_user, elsewhere).result() == MY_CHROME
            assert open_for_user(_unique_url("here")) == NOT_OPENED
    assert my_chrome.urls == [url, after, elsewhere]
    assert _opened(fake_browser) == [] and browser_tab.urls == []


def _stuck_releaser(port: int) -> None:
    """A daemon's releaser that fails."""
    raise RuntimeError(f"port {port} is stuck")


def test_a_listener_asks_the_daemon_to_give_up_its_loopback_port(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The registered releaser gets the port; none, or one that fails, is no error."""
    released: list[int] = []
    _browser_handoff.set_loopback_port_releaser(released.append)
    try:
        _browser_handoff.release_loopback_port(8123)
        _browser_handoff.set_loopback_port_releaser(_stuck_releaser)
        _browser_handoff.release_loopback_port(8124)
    finally:
        _browser_handoff.set_loopback_port_releaser(None)
    _browser_handoff.release_loopback_port(8125)  # no daemon: nobody to ask
    assert released == [8123] and "port 8124 is stuck" in caplog.text

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``open_for_user`` reports where the page really is, and opens it once (audit 2026-10-21, D-F1).

Two task threads hand the same sign-in page to the user while a Browser
tab opener is registered.  The first caller's launch fails while the
second waits for it; the second then retries the opener and succeeds.
The first caller looks at the record once more before it answers: the
page is open in the Browser tab, so it must report :data:`BROWSER_TAB`,
never :data:`DEFAULT_BROWSER` (the old F1 bug) and never
:data:`NOT_OPENED` (the headless daemon's bug: it gave up before
looking at the claim at all).

Whether the waiter's retry is on record by the time the first caller
looks again is the scheduler's choice inside ``open_for_user``, so a
``sys.monitoring`` hook on the real ``_claim`` holds that second look
until the retry has started (nothing is replaced).

A launch that is still running is its caller's, however long it takes
(review 2026-11-29).  Until then one that had outlived the reopen guard
(``_REOPEN_AFTER``, lowered here) was taken for a spent record: the
next caller started the opener again and one page opened twice.

Only the public ``open_for_user`` is driven, with real opener objects
whose calls are ordered by events.
"""

from __future__ import annotations

import contextlib
import sys
import threading
import time
import uuid
from collections.abc import Iterator

import pytest

from kiss.core import browser_handoff
from kiss.core.browser_handoff import (
    BROWSER_TAB,
    NOT_OPENED,
    open_for_user,
    set_browser_tab_opener,
)

_STEP_TIMEOUT = 10.0
_REOPEN_AFTER = 1.0


class _RetriedOpener:
    """Opener whose first launch fails on cue; the second succeeds."""

    def __init__(self) -> None:
        self.calls = 0
        self.first_called = threading.Event()
        self.fail_first = threading.Event()
        self.second_called = threading.Event()

    def __call__(self, url: str) -> bool:
        self.calls += 1
        if self.calls == 1:
            self.first_called.set()
            assert self.fail_first.wait(_STEP_TIMEOUT), "the first launch was never ended"
            return False
        self.second_called.set()
        return True


@pytest.fixture()
def opener(monkeypatch: pytest.MonkeyPatch) -> Iterator[_RetriedOpener]:
    """Register the retried opener; no default browser exists."""
    retried = _RetriedOpener()
    set_browser_tab_opener(retried)
    monkeypatch.setenv("BROWSER", "/no/such/browser-fix1021")
    yield retried
    set_browser_tab_opener(None)
    retried.fail_first.set()


def _open(url: str, results: dict[str, str], name: str) -> None:
    results[name] = open_for_user(url)


def _parked(count: int) -> bool:
    """Whether *count* callers are parked behind a launch in flight.

    ``Condition._waiters`` is CPython-private; there is no public way to
    observe a parked waiter.  Read under the lock: a waiter whose wait
    slice ran out stays listed until it gets the lock back.
    """
    with browser_handoff._lock:
        return len(browser_handoff._lock._waiters) >= count  # type: ignore[attr-defined]


def _wait_for_waiters(count: int = 1) -> None:
    """Block until *count* callers are parked behind a launch in flight."""
    deadline = time.monotonic() + _STEP_TIMEOUT
    while not _parked(count):
        assert time.monotonic() < deadline, "the callers never joined the launch in flight"
        time.sleep(0.01)


def _join_started(*threads: threading.Thread) -> None:
    """Join every one of *threads* that was started (bounded)."""
    for thread in threads:
        if thread.ident is not None:
            thread.join(timeout=_STEP_TIMEOUT)


class _HeldLook:
    """``sys.monitoring`` PY_START callback: holds every ``_claim`` of *thread* until *ready*."""

    def __init__(self, thread: threading.Thread, ready: threading.Event) -> None:
        self.thread = thread
        self.ready = ready

    def __call__(self, code: object, offset: int) -> None:
        if threading.current_thread() is self.thread:
            self.ready.wait(_STEP_TIMEOUT)


@contextlib.contextmanager
def _looks_held_until(thread: threading.Thread, ready: threading.Event) -> Iterator[None]:
    """Hold the looks *thread* takes at the record from now on until *ready* is set."""
    monitoring, claim = sys.monitoring, browser_handoff._claim.__code__
    tool = next(i for i in range(6) if monitoring.get_tool(i) is None)
    monitoring.use_tool_id(tool, "kiss.tests hold a hand-off's second look")
    monitoring.register_callback(tool, monitoring.events.PY_START, _HeldLook(thread, ready))
    monitoring.set_local_events(tool, claim, monitoring.events.PY_START)
    try:
        yield
    finally:
        monitoring.set_local_events(tool, claim, 0)
        monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.free_tool_id(tool)


def _wait_until_stale(claimed_before: float) -> None:
    """Block until a claim recorded before *claimed_before* has outlived the reopen guard."""
    while time.monotonic() - claimed_before < browser_handoff._REOPEN_AFTER:
        time.sleep(0.01)


@pytest.mark.parametrize("headless", ["0", "1"])
def test_first_caller_reports_the_browser_tab_its_successor_opened(
    opener: _RetriedOpener, monkeypatch: pytest.MonkeyPatch, headless: str
) -> None:
    """Headless or not, the failed launch's caller reports the retry a waiter made of it."""
    monkeypatch.setenv("KISS_HEADLESS", headless)
    url = f"https://example.test/signin/{uuid.uuid4()}"
    results: dict[str, str] = {}
    first = threading.Thread(target=_open, args=(url, results, "first"), daemon=True)
    second = threading.Thread(target=_open, args=(url, results, "second"), daemon=True)
    started = time.monotonic()
    try:
        first.start()
        assert opener.first_called.wait(_STEP_TIMEOUT)
        second.start()
        _wait_for_waiters()
        # The first launch fails: the waiter retries the opener, and the first
        # caller looks at the record again once that retry has started.
        with _looks_held_until(first, opener.second_called):
            opener.fail_first.set()
            for thread in (first, second):
                thread.join(timeout=_STEP_TIMEOUT)
                assert not thread.is_alive(), "open_for_user() did not return"
    finally:
        opener.fail_first.set()
        _join_started(first, second)
    assert results == {"first": BROWSER_TAB, "second": BROWSER_TAB}
    assert opener.calls == 2
    # The page counts as open and is not opened a third time.
    assert open_for_user(url) == BROWSER_TAB
    assert opener.calls == 2
    assert time.monotonic() - started < browser_handoff._SETTLE_TIMEOUT / 4


class _SlowOpener:
    """Opener whose every launch succeeds once the test lets it finish."""

    def __init__(self) -> None:
        self.calls = 0
        self.called = threading.Event()
        self.finish = threading.Event()

    def __call__(self, url: str) -> bool:
        self.calls += 1
        self.called.set()
        return self.finish.wait(_STEP_TIMEOUT)


def test_a_launch_in_flight_is_never_started_a_second_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch still running is its caller's, however long it takes (review 2026-11-29).

    One that had outlived the reopen guard was taken for a spent record,
    so the next caller started the opener again and one page opened
    twice.  A caller waits for the launch instead: it reports nothing
    opened when its wait runs out and shares the outcome otherwise, and
    the page counts as opened from the moment it opened, not from the
    claim, so a launch slower than the reopen guard is not repeated by
    the callers it wakes either.
    """
    opener = _SlowOpener()
    set_browser_tab_opener(opener)
    monkeypatch.setattr(browser_handoff, "_REOPEN_AFTER", _REOPEN_AFTER)
    monkeypatch.setattr(browser_handoff, "_SETTLE_TIMEOUT", _REOPEN_AFTER / 2)
    monkeypatch.setenv("KISS_HEADLESS", "1")
    url = f"https://example.test/signin/{uuid.uuid4()}"
    results: dict[str, str] = {}
    first = threading.Thread(target=_open, args=(url, results, "first"), daemon=True)
    waiter = threading.Thread(target=_open, args=(url, results, "waiter"), daemon=True)
    try:
        first.start()
        assert opener.called.wait(_STEP_TIMEOUT)
        _wait_until_stale(browser_handoff._recent[url].opened_at)
        assert open_for_user(url) == NOT_OPENED  # the wait ran out; the launch is still running
        assert opener.calls == 1
        monkeypatch.setattr(browser_handoff, "_SETTLE_TIMEOUT", _STEP_TIMEOUT)
        waiter.start()
        _wait_for_waiters()
    finally:
        opener.finish.set()
        _join_started(first, waiter)
        set_browser_tab_opener(None)
    assert results == {"first": BROWSER_TAB, "waiter": BROWSER_TAB}
    assert open_for_user(url) == BROWSER_TAB and opener.calls == 1


class _PendingRetryOpener:
    """Opener whose first launch fails once two waiters are parked on it.

    The launching thread sees both waiters parked under the handoff
    lock and keeps holding it (it is reentrant) through the failed
    launch's release until :meth:`let_go`, so neither waiter can check
    its settle deadline in between, however long the launcher is
    descheduled.  The retry stays pending until released.
    """

    def __init__(self, retry_opens: bool) -> None:
        self.retry_opens = retry_opens
        self.callers: list[str] = []
        self.first_called = threading.Event()
        self.both_parked = False
        self.holder: threading.Thread | None = None
        self.retry_called = threading.Event()
        self.finish_retry = threading.Event()

    def __call__(self, url: str) -> bool:
        self.callers.append(threading.current_thread().name)
        if not self.first_called.is_set():
            self.first_called.set()
            deadline = time.monotonic() + _STEP_TIMEOUT
            while time.monotonic() < deadline:
                browser_handoff._lock.acquire()
                if len(browser_handoff._lock._waiters) >= 2:  # type: ignore[attr-defined]
                    self.both_parked = True
                    self.holder = threading.current_thread()
                    return False  # the lock stays held until let_go
                browser_handoff._lock.release()
                time.sleep(0.001)
            return False
        if self.retry_called.is_set():
            return False  # a third launch: the assertions on ``callers`` report it
        self.retry_called.set()
        self.finish_retry.wait(_STEP_TIMEOUT)
        return self.retry_opens

    def let_go(self) -> None:
        """Release the handoff lock the first launch kept, on the thread that took it."""
        if self.holder is threading.current_thread():
            self.holder = None
            browser_handoff._lock.release()


def _open_holding(
    url: str, results: dict[str, str], name: str, opener: _PendingRetryOpener
) -> None:
    """Open *url* as :func:`_open` does, then let go of a lock the launch kept."""
    try:
        _open(url, results, name)
    finally:
        opener.let_go()


@pytest.mark.parametrize("retry_opens", [False, True])
def test_waiter_outlasted_by_a_pending_retry_reports_nothing_opened(
    monkeypatch: pytest.MonkeyPatch, retry_opens: bool
) -> None:
    """A wait that runs out during a replacement launch reports no page (audit C1-F1).

    Two callers wait for the first launch; it fails, one of them takes
    the page over, and its retry is still pending when the other's wait
    runs out.  That waiter used to report the retry's surface although
    no launch had succeeded, and none might ever.  The pending retry
    stays its launching thread's: the waiter opens no second copy, and
    a retry that succeeds is still settled by its owner.
    """
    # The waiters' bounded settle wait; the reopen guard keeps its ample
    # default, so the settled retry is still on record at the end.
    settle = 3.0
    opener = _PendingRetryOpener(retry_opens)
    set_browser_tab_opener(opener)
    monkeypatch.setattr(browser_handoff, "_SETTLE_TIMEOUT", settle)
    monkeypatch.setenv("KISS_HEADLESS", "1")
    url = f"https://example.test/signin/{uuid.uuid4()}"
    results: dict[str, str] = {}
    threads = {
        name: threading.Thread(target=_open, args=(url, results, name), name=name, daemon=True)
        for name in "BC"
    }
    threads["A"] = threading.Thread(
        target=_open_holding, args=(url, results, "A", opener), name="A", daemon=True
    )
    try:
        threads["A"].start()
        assert opener.first_called.wait(_STEP_TIMEOUT)
        threads["B"].start()
        threads["C"].start()
        # A fails as soon as both waiters are parked on its launch.
        assert opener.retry_called.wait(_STEP_TIMEOUT), "no waiter retried the failed launch"
        assert opener.both_parked, "the waiters never both parked on the first launch"
        retrier = opener.callers[1]
        waiter = "C" if retrier == "B" else "B"
        threads[waiter].join(timeout=_STEP_TIMEOUT)
        # The retry is still pending: the page is open nowhere.
        assert results.get(waiter) == NOT_OPENED
        opener.finish_retry.set()
        for thread in threads.values():
            thread.join(timeout=_STEP_TIMEOUT)
            assert not thread.is_alive(), "open_for_user() did not return"
        if retry_opens:
            assert results[retrier] == BROWSER_TAB
            assert open_for_user(url) == BROWSER_TAB  # settled by its owner: not opened again
        else:
            assert results == dict.fromkeys("ABC", NOT_OPENED)
        assert opener.callers == ["A", retrier]
    finally:
        opener.finish_retry.set()
        _join_started(*threads.values())
        set_browser_tab_opener(None)


def _opens(url: str) -> bool:
    """A Browser-tab opener whose every launch succeeds."""
    return True


def test_settled_claims_past_the_reopen_guard_are_forgotten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A settled hand-off stays on record only until the reopen guard has passed.

    Every sign-in URL carries a fresh state parameter, so a record that
    only ever replaced the one URL being claimed again kept every page
    the daemon had opened in its lifetime.
    """
    set_browser_tab_opener(_opens)
    # No default browser exists: with one (the suite's ``BROWSER=true`` on a
    # machine with a desktop) the page opens there, before the Browser tab.
    monkeypatch.setenv("BROWSER", "/no/such/browser-fix1021")
    monkeypatch.setattr(browser_handoff, "_REOPEN_AFTER", _REOPEN_AFTER / 10)
    browser_handoff._recent.clear()
    urls = [f"https://example.test/signin/{uuid.uuid4()}" for _ in range(3)]
    try:
        assert open_for_user(urls[0]) == BROWSER_TAB
        assert open_for_user(urls[1]) == BROWSER_TAB
        _wait_until_stale(browser_handoff._recent[urls[1]].opened_at)
        assert open_for_user(urls[2]) == BROWSER_TAB
    finally:
        set_browser_tab_opener(None)
    assert set(browser_handoff._recent) == {urls[2]}

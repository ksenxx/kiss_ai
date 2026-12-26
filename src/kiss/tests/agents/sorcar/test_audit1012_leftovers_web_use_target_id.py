# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `service` / `tool` fixtures are imported from
# test_web_use_tool_attach_stop_wave2 and re-exported for pytest's collector)
"""Audit 2026-10-12 (leftovers): reading a Browser-tab page's target id is bounded.

``WebUseTool._target_id`` attaches a CDP session to the page and sends
``Target.getTargetInfo``; Playwright's sync API gives neither call a
timeout, and its driver fails a pending CDP-session request only on
the session's own detach event, never when the browser stops answering
or exits under it.  ``_find_live_page`` (``show_browser``, a tab the
user closed) and ``_live_tab_id`` (the input watchdog, closing the tab)
therefore hung the task for good on a browser that froze or died at
that moment.  Both round trips now go through ``_cdp_call`` with
``_CDP_CALL_TIMEOUT_SECS``.

A REAL daemon ``BrowserTabService`` (its own Chromium) and a REAL
``WebUseTool`` (a second CDP client on it); the browser is frozen with
``SIGSTOP`` and, in the second test, killed under the pending request,
once the driver has it.  Before the fix each test hangs until its own
40 s watchdog resumes the browser (first) or until pytest's timeout
(second).
"""

from __future__ import annotations

import gc
import time
import warnings
from typing import Any

import pytest

from kiss.agents.sorcar import web_use_tool as wut
from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.tests.agents.sorcar.test_web_use_tool_attach_stop_wave2 import (  # noqa: F401
    service,
    tool,
)
from kiss.tests.agents.sorcar.test_web_use_tool_live_browser import (
    _daemon_browser_pid,
    _frozen,
    _killed_under,
)
from kiss.tests.conftest import posix_only

_BOUND = wut._CDP_CALL_TIMEOUT_SECS + 2.0


def _is_target_info_read(message: dict[str, Any]) -> bool:
    """Whether the driver *message* is the read of ``_target_id``, not the attach before it."""
    read: bool = (
        message["method"] == "send" and message["params"]["method"] == "Target.getTargetInfo"
    )
    return read


def _timed_target_id(tool: WebUseTool) -> tuple[Exception | None, float]:
    started = time.monotonic()
    try:
        tool._target_id(tool._page)
    except Exception as exc:  # noqa: BLE001 - the bound, or whatever Playwright raises first
        return exc, time.monotonic() - started
    return None, time.monotonic() - started


@posix_only("the browser is frozen with SIGSTOP")
def test_target_id_of_a_browser_that_does_not_answer_is_bounded(tool, service):
    """Attaching the session and the read both come back on their own while
    the browser is stopped, with and without a session already attached,
    and the session still works once the browser answers again."""
    svc, _printer = service
    tool.show_browser()
    page = tool._page
    # ``show_browser`` attached a session while finding the page; forget it
    # (as ``_detach_live`` does) so the next read has to attach again.
    tool._page_records.clear()
    with _frozen(_daemon_browser_pid(tool), rescue_after=40):
        attach_exc, attach_elapsed = _timed_target_id(tool)
    time.sleep(0.2)
    first = tool._target_id(page)  # attaches for real
    assert tool._page_records[page].session is not None
    with _frozen(_daemon_browser_pid(tool), rescue_after=40):
        send_exc, send_elapsed = _timed_target_id(tool)
    assert isinstance(attach_exc, TimeoutError), attach_exc
    assert attach_elapsed < _BOUND, f"attaching waited {attach_elapsed:.1f}s for the browser"
    assert isinstance(send_exc, TimeoutError), send_exc
    assert send_elapsed < _BOUND, f"the read waited {send_elapsed:.1f}s for the browser"
    # The session survived the abandoned request.
    assert tool._target_id(page) == first
    assert svc.tab_for_target(first) == tool._live_tab


@posix_only("the browser is frozen with SIGSTOP")
def test_target_id_of_a_browser_exiting_under_the_read_is_bounded(tool):
    """The documented hang: the driver never fails the pending request of a
    browser that exits during it.  The bound does, and ``_live_tab_id``
    (which swallows the failure) comes back ``None`` in time."""
    tool.show_browser()
    tool._target_id(tool._page)
    with _killed_under(tool, _is_target_info_read, rescue_after=40) as requested:
        exc, elapsed = _timed_target_id(tool)
    assert requested.is_set(), "the read asked the browser nothing"
    assert isinstance(exc, TimeoutError), exc
    assert elapsed < _BOUND, f"the read waited {elapsed:.1f}s for a dead browser"
    # Forget the adopted tab and its target id, so ``_live_tab_id`` reads the
    # target from the dead page instead of answering from the cache.
    tool._live_tab = tool._live_target = None
    started = time.monotonic()
    assert tool._live_tab_id() is None
    assert time.monotonic() - started < _BOUND


def test_cdp_call_after_playwright_stopped_leaves_no_unawaited_coroutine():
    """Review 2026-10-12 (core): a call on a stopped Playwright is rejected cleanly.

    ``SyncBase._sync`` on a closed loop closes only the ``wait_for``
    wrapper it was handed and raises; the ``CDPSession.send`` coroutine
    inside stayed unawaited and was reported as such when collected.
    ``_cdp_call`` closes it itself.
    """
    from playwright.sync_api import Error, sync_playwright

    pw = sync_playwright().start()
    try:
        try:
            browser = pw.chromium.launch(headless=True)
        except Error as exc:  # a cache holding no headless Chromium; other failures surface
            if "Executable doesn't exist" not in str(exc):
                raise
            pytest.skip(f"Playwright's headless Chromium is not installed: {exc}")
        context = browser.new_context()
        page = context.new_page()
        session = wut._cdp_call(context, context._impl_obj.new_cdp_session(page._impl_obj))
        info = wut._cdp_call(page, session.send("Target.getTargetInfo"))
        assert info["targetInfo"]["type"] == "page"
        browser.close()
    finally:
        pw.stop()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(Error, match="Event loop is closed"):
            wut._cdp_call(page, session.send("Target.getTargetInfo"))
        gc.collect()
    assert [str(w.message) for w in caught] == []

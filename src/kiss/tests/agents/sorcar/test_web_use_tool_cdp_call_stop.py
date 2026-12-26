# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `server` / `service` / `tool` fixtures are imported from
# test_web_use_tool_attach_stop_wave2 and re-exported for pytest's collector)
"""A Stop at the start of a bounded browser call leaves no coroutine never awaited.

``web_use_tool._cdp_call`` was handed a coroutine its caller had built,
and handed its ``asyncio.wait_for`` wrapper to Playwright's sync
dispatcher without keeping it.  A Stop (the ``ToolCallInterrupted`` the
daemon injects into the task thread) that landed between a building and
the ``try`` of ``_cdp_call``, or as the dispatcher was entered, unwound
past a coroutine nothing would ever await or close:
``RuntimeWarning: coroutine '...' was never awaited`` when it was
collected.  The callers now pass what builds the coroutine, and
``_cdp_call`` builds it and its wrapper where no Stop lands and where
its ``finally`` closes what never started.  A Stop inside the dispatcher,
after it made the task of the wrapper and before the loop turned, is the
one case where the wrapper has an owner: its task is cancelled (the
wrapper closed under it left a task that failed with ``cannot reuse
already awaited coroutine``, an exception that nobody retrieved).

The tests drive a real headless Chromium through the real tool; the Stop
is the real injection, aimed with ``sys.monitoring`` at the entry of a
function (``kiss.tests.server.pause``): nothing is replaced.
"""

from __future__ import annotations

import asyncio
import functools
import gc
import logging
import sys
import threading
import warnings
from collections.abc import Callable
from importlib import import_module
from types import CodeType
from typing import Any

import pytest

from kiss.agents.sorcar import web_use_tool as wut
from kiss.agents.sorcar.web_stealth import playwright_package
from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.core.tool_interrupt import ToolCallInterrupted
from kiss.tests.agents.sorcar.test_web_use_tool_attach_stop_wave2 import (  # noqa: F401
    server,
    service,
    tool,
)
from kiss.tests.server.pause import Pause, stop_once


def _stop_as_the_wrapper_is_handed_over(
    fired: threading.Event, frame_locals: dict[str, Any]
) -> bool:
    """Stop the thread that enters the sync dispatcher with ``_cdp_call``'s deadline wrapper.

    A *matching* of :class:`Pause` on ``SyncBase._sync``, bound with
    ``partial``: Playwright's own wrappers enter it with other coroutines,
    which are let through.
    """
    coro = frame_locals.get("coro")
    if getattr(coro, "cr_code", None) is asyncio.wait_for.__code__:
        return stop_once(fired, frame_locals)
    return False


def _stop_once_the_task_is_made(fired: threading.Event, frame_locals: dict[str, Any]) -> bool:
    """Stop the thread whose sync dispatcher has just made the task of ``_cdp_call``'s wrapper.

    A *matching* of :class:`Pause` on the function the dispatcher calls right after
    ``create_task`` (it captures the stack for the task), bound with ``partial``: the
    dispatcher is looked for among the callers, with the wrapper as its ``coro``.
    """
    frame = sys._getframe().f_back
    while frame is not None:
        coro = frame.f_locals.get("coro") if frame.f_code.co_name == "_sync" else None
        if getattr(coro, "cr_code", None) is asyncio.wait_for.__code__:
            return stop_once(fired, frame_locals)
        frame = frame.f_back
    return False


def _never_awaited_after_a_stop(
    tool: WebUseTool, code: CodeType, matching: Callable[[dict[str, Any]], bool]
) -> list[str]:
    """Read the page with a Stop aimed by *matching* at the entry of *code*.

    Returns:
        The "was never awaited" warnings of the coroutines the Stop left behind.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with Pause(code, matching), pytest.raises(ToolCallInterrupted):
            tool.get_page_content(text_only=True)
        gc.collect()
    return [str(w.message) for w in caught if "was never awaited" in str(w.message)]


def test_a_stop_at_the_start_of_a_bounded_call_leaves_no_coroutine_unawaited(
    tool: WebUseTool, server: str
) -> None:
    """The Stop lands as ``_cdp_call`` is entered, then as it enters the sync dispatcher."""
    assert tool.go_to_url(f"{server}/inert").startswith("Page:")
    dispatcher = type(tool._page)._sync.__code__
    for code, matching in (
        (wut._cdp_call.__code__, stop_once),
        (dispatcher, _stop_as_the_wrapper_is_handed_over),
    ):
        fired = threading.Event()
        left = _never_awaited_after_a_stop(tool, code, functools.partial(matching, fired))
        assert fired.is_set()
        assert left == []
        # The call the Stop cut short broke nothing: the next one reads the page.
        assert "a page" in tool.get_page_content(text_only=True)


def test_a_stop_after_the_dispatcher_made_its_task_leaves_no_task_to_fail(
    tool: WebUseTool, server: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The Stop lands inside the sync dispatcher, between ``create_task`` and the first turn
    of the loop.  The task is cancelled: no coroutine is left never awaited, and the loop's
    next turns (the next read) report no task whose exception nobody retrieved."""
    assert tool.go_to_url(f"{server}/inert").startswith("Page:")
    connection = import_module(f"{playwright_package()}._impl._connection")
    fired = threading.Event()
    with caplog.at_level(logging.ERROR, logger="asyncio"):
        left = _never_awaited_after_a_stop(
            tool,
            connection._capture_stack_trace.__code__,
            functools.partial(_stop_once_the_task_is_made, fired),
        )
        assert fired.is_set()
        assert left == []
        assert "a page" in tool.get_page_content(text_only=True)
        gc.collect()
    assert [record.getMessage() for record in caplog.records] == []

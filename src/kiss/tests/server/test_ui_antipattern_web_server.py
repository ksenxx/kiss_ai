# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""UI anti-pattern fixes in the remote webapp server (audit F1-F12).

Every test drives real code: the browser tests run the page that
``_build_html()`` generates, with its real ``main.js`` and
``transport.js``, in headless Chromium (Playwright).  Only the wire
is the test's: every ``WebSocket`` the page opens is routed by
Playwright to the test, which plays the server, and the page's clock
is under the test's control (Playwright's installed clock: no timer
fires and no second passes unless the test advances it).  The
server-side checks open real WS / HTTPS connections to a live
:class:`RemoteAccessServer` like ``test_remote_webapp_password_prompt.py``.

Behaviours locked in:

* F1  a wrong password is reported inside the password dialog
  (``role="alert"``), the typed text is kept and focused, and the
  server's close that follows does not bring back the spinner.
* F2  Cancel is no dead end: the overlay explains that a password is
  needed and offers "Enter password" to re-open the dialog.
* F3  the prompt is idempotent: a repeated ``auth_required`` (the
  server dropping an idle socket while the user types) re-uses the
  open dialog, keeps the typed value and sends ONE ``auth`` frame.
* F8  the password view as the browser exposes it: a region named by
  its title and no modal dialog, a labelled password field described
  by the error line, "Unlock" as the verb.
* F4  the connect overlay escalates after 8 s with the elapsed time,
  a plain hint and a working "Retry now" button.
* F9  the lockout text counts down and does not blame the reader.
* F5  a prompt over the 1 MB cap is refused with the limit spelled
  out (the draft stays); attachments over the cap produce a notice
  naming what was dropped, attachments within it none.
* F11 HTTP 403/404/502 bodies are small plain-language HTML pages.
* F12 the shared chat page is named after the chat title with the
  chat id as suffix; untitled chats keep the old name.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import mimetypes
import re
import tempfile
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple
from unittest import IsolatedAsyncioTestCase
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import BrowserContext, Page, Route, WebSocketRoute, expect
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import InvalidStatus

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import _add_task
from kiss.core.brand import HOME_DIR
from kiss.core.config import kiss_home
from kiss.core.user_config import CONFIG_PATH, save_config
from kiss.core.utils import finish
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.sorcar import TIPS_OPT_OUT_MARKER
from kiss.server.web_server import (
    _MAX_ATTACHMENTS,
    _MAX_PROMPT_BYTES,
    RemoteAccessServer,
    _build_html,
    _read_media_file,
    _share_page_filename,
)
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.bounded_playwright import BoundedPlaywright
from kiss.tests.server.conftest import FORWARDED_VISITOR, lan_ip, no_verify_ssl, recv_until

PAGE_URL = "https://shim-ui.test/"
_PASSWORD = "correct-horse-battery-staple"
_WRONG = "That password is not correct. Try again."
# Longer than the first reconnect backoff of transport.js (0.5-1 s).
_FIRST_BACKOFF_MS = 1000
# The page clock's start; it is paused a minute later, before the page loads.
_PAGE_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
# Every wait on the real page: generous, the suite shares its machine.
_REAL_PAGE_TIMEOUT_MS = 30000
# main.js's mark on the overlay while an app that was on screen reconnects.
_BANNER_CLASS = re.compile(r"(^|\s)kiss-server-loading--banner(\s|$)")


# --------------------------------------------------------------------------
# Browser tests: the generated page, main.js and transport.js
# --------------------------------------------------------------------------


def _record(errors: list[Any], error: Any) -> None:
    """Keep the uncaught page *error* in *errors*."""
    errors.append(error)


def _advance(page: Page, ms: int) -> None:
    """Run the page's clock *ms* milliseconds forward, firing the timers due on the way."""
    page.clock.run_for(ms)


def _stored_password(page: Page) -> Any:
    """The password the transport keeps for its reconnects, or ``None``."""
    return page.evaluate("window.localStorage.getItem('sorcar-remote-pwd')")


def _auth_frame(password: str) -> dict[str, Any]:
    """The ``auth`` frame transport.js sends for *password*: it names what the page can take."""
    return {"type": "auth", "password": password, "parts": True, "bundle": True, "slices": True}


class _RealPage(NamedTuple):
    """The generated page in a browser, with the WebSocket connections it opened."""

    page: Page
    sockets: list[WebSocketRoute]  # in the order the page opened them
    frames: list[list[dict[str, Any]]]  # what the page sent on each of them


def _serve_real_page(route: Route) -> None:
    """Answer a request of the generated page as the daemon does: the page, its media, its id."""
    path = urlsplit(route.request.url).path
    if path == "/":
        route.fulfill(body=_build_html(), content_type="text/html")
    elif path == "/api/daemon":
        route.fulfill(json={"instance": "real-page-test"})
    elif path.startswith("/media/") and (body := _read_media_file(path[7:])) is not None:
        content_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
        route.fulfill(body=body, content_type=content_type)
    else:
        route.fulfill(status=404)


def _note_frame(frames: list[dict[str, Any]], message: str | bytes) -> None:
    """Keep the frame *message* the page sent."""
    frames.append(json.loads(message))


def _hold_socket(real: _RealPage, ws: WebSocketRoute) -> None:
    """Keep the page's socket *ws* open with no server behind it: the test plays the server."""
    sent: list[dict[str, Any]] = []
    ws.on_message(partial(_note_frame, sent))
    real.sockets.append(ws)
    real.frames.append(sent)


def _open_real_page(context: BrowserContext, errors: list[Any]) -> _RealPage:
    """Load the generated page in a new tab of *context*; its uncaught errors go to *errors*.

    Only the wire is the test's: every WebSocket the page opens is
    routed by Playwright to the test, which sends the server's frames
    and closes the socket.  The page loads with its clock paused.
    """
    page = context.new_page()
    page.on("pageerror", partial(_record, errors))
    # Paused at a fixed point well past the start, so no real delay
    # between these calls reaches it; the page loads into the paused
    # clock (Playwright replays both on navigation).
    page.clock.install(time=_PAGE_EPOCH)
    page.clock.pause_at(_PAGE_EPOCH + timedelta(minutes=1))
    real = _RealPage(page, [], [])
    page.route(PAGE_URL + "**", _serve_real_page)
    page.route_web_socket("**/ws*", partial(_hold_socket, real))
    # Loaded and shown before a test acts: the transport takes
    # ``pageshow`` for a wake-up and reconnects at once on it.
    goto_retrying_network_change(page, PAGE_URL)
    return real


@pytest.fixture
def _real_tabs() -> Iterator[Callable[[], _RealPage]]:
    """Open the page ``_build_html()`` generates, with its real scripts, in headless Chromium.

    Each call opens it in one more tab of the same browser profile
    (:func:`_open_real_page`): the tabs share one ``localStorage``.
    An uncaught error of a page's scripts fails the test.

    Function-scoped on purpose: the sync Playwright driver keeps an
    asyncio loop running for as long as it is open, and the
    ``IsolatedAsyncioTestCase`` classes below cannot start their own
    loop while it is.
    """
    errors: list[Any] = []
    with BoundedPlaywright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            context = browser.new_context(service_workers="block")
            yield partial(_open_real_page, context, errors)
            context.close()
        finally:
            browser.close()
    assert errors == [], f"the page raised: {errors}"


@pytest.fixture
def _real_page(_real_tabs: Callable[[], _RealPage]) -> _RealPage:
    """The generated page in the one tab of a browser of its own (:func:`_real_tabs`)."""
    return _real_tabs()


def _pump_until(real: _RealPage, done: Callable[[], Any], what: str) -> Any:
    """Run the browser's events until ``done()`` is truthy and return it; fail at the deadline."""
    deadline = time.monotonic() + _REAL_PAGE_TIMEOUT_MS / 1000
    while not (found := done()):
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        real.page.wait_for_timeout(50)
    return found


def _nth_socket(real: _RealPage, index: int) -> WebSocketRoute | None:
    """The page's socket number *index*, once it has opened it."""
    return real.sockets[index] if len(real.sockets) > index else None


def _sent_frame(real: _RealPage, fields: dict[str, Any]) -> dict[str, Any] | None:
    """The first frame the page sent, on any socket, that has *fields*, if any."""
    frames = (frame for sent in real.frames for frame in sent)
    return next((frame for frame in frames if fields.items() <= frame.items()), None)


def _socket(real: _RealPage, index: int) -> WebSocketRoute:
    """Wait for the page to open its socket number *index* and return it."""
    found: WebSocketRoute = _pump_until(real, partial(_nth_socket, real, index), f"socket {index}")
    return found


def _await_frame(real: _RealPage, **fields: Any) -> None:
    """Wait for the page to send a frame that has *fields*."""
    _pump_until(real, partial(_sent_frame, real, fields), f"a frame with {fields}")


def _caught_up(real: _RealPage) -> _RealPage:
    """*real* once it holds every socket the page has opened and every frame it has sent.

    The page is asked a question: its answer comes behind them all.
    """
    real.page.evaluate("0")
    return real


def _answer(socket: WebSocketRoute, **frame: Any) -> None:
    """Send the page the server's *frame* on *socket*."""
    socket.send(json.dumps(frame))


def _reconnected(real: _RealPage, index: int) -> WebSocketRoute:
    """Let the transport's first backoff pass; return the socket number *index* it opens then."""
    _advance(real.page, _FIRST_BACKOFF_MS)
    return _socket(real, index)


def _require_password(real: _RealPage) -> WebSocketRoute:
    """Fresh page: the empty probe on its first socket is answered with ``auth_required``."""
    socket = _socket(real, 0)
    _await_frame(real, type="auth", password="")
    _answer(socket, type="auth_required")
    expect(real.page.locator("#auth-modal")).to_be_visible(timeout=_REAL_PAGE_TIMEOUT_MS)
    _advance(real.page, 1)  # the dialog focuses its field on a zero-delay timer
    expect(real.page.locator("#auth-modal-input")).to_be_focused()
    return socket


def _expect_screen(page: Page, overlay: str, app: bool) -> None:
    """Wait until main.js shows the overlay as *overlay* and ``#app`` on screen or not (*app*).

    *overlay* is ``"full"`` (it covers the page), ``"banner"`` (the
    slim bar over an app that stays) or ``"hidden"``.
    """
    node = page.locator("#kiss-server-loading")
    if overlay == "hidden":
        expect(node).to_be_hidden(timeout=_REAL_PAGE_TIMEOUT_MS)
    else:
        expect(node).to_be_visible(timeout=_REAL_PAGE_TIMEOUT_MS)
        if overlay == "banner":
            expect(node).to_have_class(_BANNER_CLASS, timeout=_REAL_PAGE_TIMEOUT_MS)
        else:
            expect(node).not_to_have_class(_BANNER_CLASS, timeout=_REAL_PAGE_TIMEOUT_MS)
    if app:
        expect(page.locator("#app")).to_be_visible(timeout=_REAL_PAGE_TIMEOUT_MS)
    else:
        expect(page.locator("#app")).to_be_hidden(timeout=_REAL_PAGE_TIMEOUT_MS)


def test_real_page_keeps_the_app_under_a_banner_while_it_reconnects(
    _real_page: _RealPage,
) -> None:
    """main.js covers the page until the first sign-in and keeps the app on screen after a drop."""
    page = _real_page.page
    first = _socket(_real_page, 0)
    _await_frame(_real_page, type="auth", password="")
    _expect_screen(page, overlay="full", app=False)
    _answer(first, type="auth_ok")
    _expect_screen(page, overlay="hidden", app=True)
    first.close()
    _expect_screen(page, overlay="banner", app=True)
    second = _reconnected(_real_page, 1)
    _answer(second, type="auth_ok")
    _expect_screen(page, overlay="hidden", app=True)


def test_real_page_asks_for_the_password_and_opens_once_it_is_accepted(
    _real_page: _RealPage,
) -> None:
    """The password view of the real page: shown on ``auth_required``, gone on ``auth_ok``."""
    page = _real_page.page
    modal = page.locator("#auth-modal")
    socket = _require_password(_real_page)
    _expect_screen(page, overlay="hidden", app=True)
    page.locator("#auth-modal-input").fill(_PASSWORD)
    page.locator("#auth-modal-ok").click()
    _await_frame(_real_page, type="auth", password=_PASSWORD)
    assert _stored_password(page) is None, "kept out of storage until the server accepts it"
    _answer(socket, type="auth_ok")
    expect(modal).to_be_hidden(timeout=_REAL_PAGE_TIMEOUT_MS)
    _expect_screen(page, overlay="hidden", app=True)
    assert _stored_password(page) == _PASSWORD


def test_wrong_password_is_reported_inside_the_dialog(_real_page: _RealPage) -> None:
    """F1: inline alert, typed text kept and focused, no spinner on close."""
    page = _real_page.page
    modal = page.locator("#auth-modal")
    field = page.locator("#auth-modal-input")
    first = _require_password(_real_page)
    field.fill("wrong-guess")
    field.press("Enter")
    _await_frame(_real_page, type="auth", password="wrong-guess")
    assert [frame["type"] for frame in _caught_up(_real_page).frames[0]] == ["auth", "auth"]
    expect(modal).to_be_visible()
    _answer(first, type="error", code="auth_failed", text=_WRONG)
    expect(page.get_by_role("alert")).to_have_text(_WRONG)
    _advance(page, 1)
    expect(field).to_have_accessible_description(_WRONG)
    expect(modal).to_be_visible()
    expect(field).to_have_value("wrong-guess")
    expect(field).to_be_focused()
    assert _stored_password(page) is None, "the rejected password is not kept"

    # The server closes the socket after the error: the dialog and the
    # app behind it stay, the spinner does not come back, and the shim
    # reconnects underneath.
    first.close()
    expect(modal).to_be_visible()
    _expect_screen(page, overlay="hidden", app=True)
    second = _reconnected(_real_page, 1)
    _await_frame(_real_page, type="auth", password="", parts=True)
    assert _caught_up(_real_page).frames[1] == [_auth_frame("")], (
        "the reconnect probes with the (empty) stored password"
    )
    expect(modal).to_be_visible()
    _expect_screen(page, overlay="hidden", app=True)
    _answer(second, type="auth_required")
    expect(field).to_have_value("wrong-guess")

    field.fill(_PASSWORD)
    page.click("#auth-modal-ok")
    _await_frame(_real_page, type="auth", password=_PASSWORD)
    assert [frame["type"] for frame in _caught_up(_real_page).frames[1]] == ["auth", "auth"]
    _answer(second, type="auth_ok")
    expect(modal).to_be_hidden()
    expect(page.locator("#auth-modal-error")).to_have_text("")
    _expect_screen(page, overlay="hidden", app=True)


def test_cancel_explains_and_offers_enter_password(_real_page: _RealPage) -> None:
    """F2: Cancel re-gates the app behind a message with a way back in."""
    page = _real_page.page
    modal = page.locator("#auth-modal")
    _require_password(_real_page)
    page.click("#auth-modal-cancel")
    expect(modal).to_be_hidden()
    _expect_screen(page, overlay="full", app=False)
    expect(page.locator("#kiss-server-loading-msg")).to_have_text(
        "A password is needed to use this server."
    )
    action = page.get_by_role("button", name="Enter password")
    expect(action).to_be_visible()

    action.click()
    _advance(page, 1)
    expect(modal).to_be_visible()
    expect(page.locator("#kiss-server-loading")).to_be_hidden()
    expect(page.locator("#kiss-server-loading-action")).to_have_count(0)
    page.fill("#auth-modal-input", _PASSWORD)
    page.click("#auth-modal-ok")
    _await_frame(_real_page, type="auth", password=_PASSWORD)
    assert _caught_up(_real_page).frames[0][-1] == _auth_frame(_PASSWORD)


def test_escape_behaves_like_cancel(_real_page: _RealPage) -> None:
    """F2: Escape takes the same non-dead-end path as the Cancel button."""
    page = _real_page.page
    _require_password(_real_page)
    page.press("#auth-modal-input", "Escape")
    expect(page.locator("#auth-modal")).to_be_hidden()
    expect(page.get_by_role("button", name="Enter password")).to_be_visible()


def test_repeated_auth_required_sends_one_auth_frame(_real_page: _RealPage) -> None:
    """F3: the dialog is idempotent — one prompt, one listener set."""
    page = _real_page.page
    field = page.locator("#auth-modal-input")
    first = _require_password(_real_page)
    field.fill("half-ty")
    # The server drops the idle socket (60 s recv timeout) while the
    # user is typing; the shim reconnects and gets a second
    # auth_required for the same open dialog.
    first.close()
    second = _reconnected(_real_page, 1)
    expect(page.locator("#auth-modal")).to_be_visible()
    expect(page.locator("#kiss-server-loading")).to_be_hidden()
    assert len(_caught_up(_real_page).sockets) == 2
    _answer(second, type="auth_required")
    _answer(second, type="auth_required")
    _advance(page, 1)
    expect(field).to_have_value("half-ty")
    field.fill(_PASSWORD)
    field.press("Enter")
    _await_frame(_real_page, type="auth", password=_PASSWORD)
    # A second Enter after submit is inert (listeners detached) until
    # the server answers.
    field.press("Enter")
    assert [frame["type"] for frame in _caught_up(_real_page).frames[1]] == ["auth", "auth"], (
        "probe + exactly one user auth frame expected"
    )


def test_submit_on_a_dead_socket_reconnects_at_once(_real_page: _RealPage) -> None:
    """F3: Unlock with the socket closed stores the password and reconnects.

    The clock stands still, so the socket stays CLOSED with its
    reconnect timer pending when the user presses Unlock.
    """
    page = _real_page.page
    first = _require_password(_real_page)
    first.close()
    assert len(_caught_up(_real_page).sockets) == 1
    page.fill("#auth-modal-input", _PASSWORD)
    page.click("#auth-modal-ok")
    assert _stored_password(page) is None, "a password the server has not accepted is not stored"
    assert len(_caught_up(_real_page).sockets) == 2, (
        "submitting on a dead socket must reconnect immediately"
    )
    second = _real_page.sockets[1]
    _await_frame(_real_page, type="auth", password=_PASSWORD)
    assert _caught_up(_real_page).frames[1] == [_auth_frame(_PASSWORD)]
    _answer(second, type="auth_ok")
    expect(page.locator("#auth-modal")).to_be_hidden()
    assert _stored_password(page) == _PASSWORD, "auth_ok stores the accepted password"
    # Past the dead socket's backoff, short of the 45 s stale check.
    _advance(page, 5000)
    assert len(_caught_up(_real_page).sockets) == 2, (
        "the pending reconnect of the dead socket was dropped"
    )


def test_overlay_escalates_with_elapsed_time_and_retry(_real_page: _RealPage) -> None:
    """F4: after 8 s the overlay says how long, what to check, and offers Retry."""
    page = _real_page.page
    message = page.locator("#kiss-server-loading-msg")
    _socket(_real_page, 0).close()  # server not reachable
    expect(message).to_have_text("KISS Sorcar Server is starting ...")
    expect(page.locator("#kiss-server-loading-action")).to_have_count(0)
    _advance(page, 12_500)
    expect(message).to_have_text(
        "Still trying to reach the KISS Sorcar server (12 s). "
        "Check that it is running on this machine."
    )
    retry = page.get_by_role("button", name="Retry now")
    expect(retry).to_be_visible()
    # A further failed attempt keeps the escalated text (no flip back
    # to the bare label) and the seconds keep counting.  Its backoff
    # is a second at least: half a second on it is still pending.
    _caught_up(_real_page).sockets[-1].close()
    _advance(page, 500)
    expect(message).to_have_text(
        "Still trying to reach the KISS Sorcar server (13 s). "
        "Check that it is running on this machine."
    )
    sockets_before = len(_caught_up(_real_page).sockets)
    assert sockets_before == 2, "the second attempt failed and the third is not due yet"
    retry.click()
    assert len(_caught_up(_real_page).sockets) == sockets_before + 1, (
        "Retry now opens a new socket immediately"
    )
    # Once the server answers, the escalation and its button are gone.
    _answer(_real_page.sockets[-1], type="auth_ok")
    expect(page.locator("#kiss-server-loading")).to_be_hidden()
    expect(page.locator("#kiss-server-loading-action")).to_have_count(0)


def test_lockout_message_counts_down_without_blame(_real_page: _RealPage) -> None:
    """F9: the lockout wording is neutral and the seconds tick down."""
    page = _real_page.page
    message = page.locator("#kiss-server-loading-msg")
    socket = _socket(_real_page, 0)
    _answer(socket, type="auth_locked", retry_after=3)
    expect(message).to_have_text(
        "Too many wrong passwords from this network. You can try again in 3 s."
    )
    socket.close()
    _advance(page, 1000)
    expect(message).to_have_text(
        "Too many wrong passwords from this network. You can try again in 2 s."
    )
    expect(page.locator("#kiss-server-loading")).to_be_visible()


def test_pre_auth_error_replaces_the_spinner_text(_real_page: _RealPage) -> None:
    """F1: a non-password pre-auth error is shown, not hidden behind a spinner."""
    page = _real_page.page
    socket = _socket(_real_page, 0)
    _answer(socket, type="error", code="localhost_only", text="Remote access is turned off.")
    socket.close()
    expect(page.locator("#kiss-server-loading-msg")).to_have_text("Remote access is turned off.")
    expect(page.locator("#kiss-server-loading")).to_be_visible()


def test_auth_view_is_a_labelled_region(_real_page: _RealPage) -> None:
    """F8: a named region and no modal dialog, a labelled field, 'Unlock' as the verb."""
    page = _real_page.page
    socket = _require_password(_real_page)
    region = page.get_by_role("region", name="Remote access")
    expect(region).to_be_visible()
    # One view, named by its own title, and nothing of it claims to be modal.
    expect(page.locator('[id="auth-modal"]')).to_have_count(1)
    expect(region).to_have_id("auth-modal")
    expect(region).to_have_attribute("aria-labelledby", "auth-modal-title")
    expect(page.locator("#auth-modal-title")).to_have_text("Remote access")
    expect(page.get_by_role("dialog")).to_have_count(0)
    expect(page.locator("#auth-modal[aria-modal], #auth-modal [aria-modal]")).to_have_count(0)
    field = region.get_by_label("Password for this KISS Sorcar server")
    expect(field).to_be_visible()
    expect(field).to_have_id("auth-modal-input")
    expect(page.locator('label[for="auth-modal-input"]')).to_have_count(1)
    expect(field).to_have_attribute("type", "password")
    expect(field).to_have_attribute("autocomplete", "current-password")
    expect(field).to_have_accessible_description("")
    expect(region.get_by_role("button", name="Unlock")).to_be_visible()
    expect(region.get_by_role("button", name="OK")).to_have_count(0)
    # The error line describes the field it is about, not the view: the one description there is.
    described = page.locator("#auth-modal[aria-describedby], #auth-modal [aria-describedby]")
    expect(described).to_have_count(1)
    expect(field).to_have_attribute("aria-describedby", "auth-modal-error")
    _answer(socket, type="error", code="auth_failed", text=_WRONG)
    expect(region.get_by_role("alert")).to_have_text(_WRONG)
    expect(region.get_by_role("alert")).to_have_id("auth-modal-error")
    expect(field).to_have_accessible_description(_WRONG)
    expect(region).to_have_accessible_description("")


# --------------------------------------------------------------------------
# Server tests (real WS / HTTPS)
# --------------------------------------------------------------------------


class _ScriptedAgent(ChatSorcarAgent):
    """Real agent subclass whose ``run`` finishes at once with a fixed result.

    Stands in for the model call only: it allocates the ``task_history``
    row and publishes ``_last_task_id`` the way ``ChatSorcarAgent.run``
    does under ``_skip_persistence=True``, and records the keyword
    arguments the runner passed so a test can inspect them.
    """

    run_kwargs: dict[str, Any] = {}

    def run(self, *args: Any, **kwargs: Any) -> str:
        """Allocate a task row, remember *kwargs*, return a finished result."""
        self.run_kwargs = kwargs
        task_id, self._chat_id = _add_task(
            kwargs.get("prompt_template", ""), chat_id=self._chat_id or "",
        )
        with self._task_id_lock:
            self._last_task_id = task_id
        return finish(True, summary_in_html="<p>done</p>")


def _release_tab(tab_id: str) -> None:
    """Join the task threads of every state bound to *tab_id*, then unregister each.

    A state whose thread does not end stays registered, so the
    server's shutdown still finds and stops it.
    """
    with agent_state.STATE_LOCK:
        states = [st for st in agent_state.snapshot() if st.tab_id == tab_id]
    for state in states:
        thread = state.task_thread
        if thread is not None:
            thread.join(timeout=60)
            if thread.is_alive():
                raise AssertionError(f"the task of {tab_id!r} did not end")
        agent_state.unregister(state.task_id, state)


def _restore_config(text: str | None) -> None:
    """Put the config file back as *text*, or remove it when there was none."""
    if text is not None:
        CONFIG_PATH.write_text(text)
    else:
        CONFIG_PATH.unlink(missing_ok=True)


class _LiveServer(IsolatedAsyncioTestCase):
    """A real ``RemoteAccessServer`` with a configurable remote password.

    Bound to an ephemeral port.  Every resource is released by a
    cleanup registered as it is acquired (the work dir, the config,
    the server, each socket), so a failure anywhere in setup or in a
    test leaves nothing behind.
    """

    remote_password = _PASSWORD
    host = "127.0.0.1"

    async def asyncSetUp(self) -> None:
        self._work_dir = self.enterContext(
            tempfile.TemporaryDirectory(prefix="kiss-ui-", ignore_cleanup_errors=True),
        )
        self.addCleanup(_restore_config, CONFIG_PATH.read_text() if CONFIG_PATH.exists() else None)
        save_config({"remote_password": self.remote_password})
        self._server = RemoteAccessServer(
            host=self.host, port=0, work_dir=self._work_dir, use_tunnel=False,
        )
        self.addAsyncCleanup(self._server.stop_async)
        await self._server.start_async()
        self._port = self._server.port

    async def _ws(
        self, host: str = "127.0.0.1", headers: dict[str, str] | None = None,
    ) -> ClientConnection:
        """Open the daemon's WebSocket: plain ``ws://`` on loopback, TLS elsewhere.

        Never through a proxy: the test means to reach this machine
        directly.  The socket is closed by a cleanup.
        """
        if host == "127.0.0.1":
            ws = await connect(f"ws://{host}:{self._port}/ws", proxy=None,
                               additional_headers=headers)
        else:
            ws = await connect(f"wss://{host}:{self._port}/ws", ssl=no_verify_ssl(),
                               proxy=None, additional_headers=headers)
        self.addAsyncCleanup(ws.close)
        return ws

    async def _send(self, ws: ClientConnection, cmd: dict[str, Any]) -> None:
        """Send *cmd* as a password-authenticated client does.

        Every frame after ``auth`` must repeat the password (the daemon
        re-checks it against the stored password and drops the socket with
        ``auth_failed`` otherwise), which the browser's transport adds
        by itself.
        """
        await ws.send(json.dumps({**cmd, "password": _PASSWORD}))

    async def _authenticated_ws(self) -> ClientConnection:
        """Open a socket and authenticate it with the remote password."""
        ws = await self._ws()
        await ws.send(json.dumps({"type": "auth", "password": _PASSWORD}))
        await recv_until(ws.recv, "auth_ok")
        return ws

    async def _frames_until(
        self, ws: ClientConnection, done: Callable[[dict[str, Any]], bool],
        timeout: float = 60.0,
    ) -> list[dict[str, Any]]:
        """Return every frame *ws* receives up to and including the first *done* one.

        One deadline covers the whole wait, so a stream of unrelated
        frames cannot keep it alive.
        """
        frames: list[dict[str, Any]] = []
        async with asyncio.timeout(timeout):
            while not frames or not done(frames[-1]):
                frames.append(json.loads(await ws.recv()))
        return frames

    async def _fence(self, ws: ClientConnection) -> list[dict[str, Any]]:
        """Send a ``ping``; return the frames *ws* receives up to its ``pong``.

        A connection's commands are handled one after another, so the
        ``pong`` arrives only once every command sent before it has
        been acted on.
        """
        await self._send(ws, {"type": "ping"})
        return await self._frames_until(ws, _is_pong)

    async def _http_get(
        self, path: str, host: str = "127.0.0.1",
    ) -> tuple[int, dict[str, str], bytes]:
        """GET *path* over raw HTTP (loopback) or HTTPS; return (status, headers, body)."""
        async with asyncio.timeout(30):
            reader, writer = await asyncio.open_connection(
                host, self._port, limit=16 * 1024 * 1024,
                ssl=None if host == "127.0.0.1" else no_verify_ssl(),
            )
            try:
                writer.write(
                    f"GET {path} HTTP/1.1\r\nHost: {host}:{self._port}\r\n"
                    "Connection: close\r\n\r\n".encode("ascii")
                )
                await writer.drain()
                raw = await reader.read()
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()
        head, _, body = raw.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        headers: dict[str, str] = {}
        for line in lines[1:]:
            key, _, value = line.partition(":")
            headers[key.strip().lower()] = value.strip()
        return int(lines[0].split(" ")[1]), headers, body


def _is_pong(frame: dict[str, Any]) -> bool:
    """Whether *frame* is the daemon's answer to a ``ping``."""
    return frame.get("type") == "pong"


def _is_tab_frame(tab_id: str, frame_type: str, frame: dict[str, Any]) -> bool:
    """Whether *frame* is a *frame_type* frame of *tab_id*."""
    return (frame.get("tabId"), frame.get("type")) == (tab_id, frame_type)


def _is_idle_status(tab_id: str, frame: dict[str, Any]) -> bool:
    """Whether *frame* is *tab_id*'s ``status`` saying its task is not running."""
    return _is_tab_frame(tab_id, "status", frame) and frame.get("running") is False


class TestAuthFailureFrame(_LiveServer):
    """F1: the server's wrong-password frame is typed and in plain words."""

    async def test_second_wrong_password_gets_auth_failed_code(self) -> None:
        ws = await self._ws(headers=FORWARDED_VISITOR)
        await ws.send(json.dumps({"type": "auth", "password": "wrong"}))
        await recv_until(ws.recv, "auth_required")
        await ws.send(json.dumps({"type": "auth", "password": "still wrong"}))
        err = await recv_until(ws.recv, "error")
        self.assertEqual(err["code"], "auth_failed")
        self.assertEqual(err["text"], _WRONG)


class TestSubmitLimits(_LiveServer):
    """F5: no silent truncation of the prompt or the attachments."""

    async def test_oversize_prompt_is_refused_with_the_limit(self) -> None:
        ws = await self._authenticated_ws()
        big = "x" * (_MAX_PROMPT_BYTES + 1)
        await self._send(ws, {
            "type": "submit", "tabId": "tab-big", "prompt": big,
            "workDir": self._work_dir, "useWorktree": False,
        })
        frames = await self._frames_until(ws, partial(_is_tab_frame, "tab-big", "error"))
        seen = [m for m in frames if m.get("tabId") == "tab-big"]
        types = [m["type"] for m in seen]
        self.assertEqual(types, ["status", "error"], seen)
        self.assertFalse(seen[0]["running"], "the composer is re-enabled")
        # R4-2: typed so the chat page can hand the draft back to the
        # composer instead of losing what the user typed.
        self.assertEqual(seen[1]["code"], "prompt_refused")
        self.assertIn("too long to send", seen[1]["text"])
        self.assertIn("limit is 1 MB", seen[1]["text"])
        self.assertIn("1.0 MB", seen[1]["text"])
        # Nothing was started for the tab: no frame of it follows.
        later = [m for m in await self._fence(ws) if m.get("tabId") == "tab-big"]
        self.assertEqual(later, [], "a refused prompt must not start a task")

    def _assert_tab_released(self, tab_id: str) -> None:
        """Fail unless no state of *tab_id* is registered any more.

        A test registers this as a cleanup BEFORE it calls
        ``_submit_attachments``.  Cleanups run last in, first out, so
        it runs after the helper's own cleanup and sees what that one
        left behind, whether the submit worked or failed before the
        handshake.  ``_release_tab`` unregisters a state only once its
        worker thread has ended, so no state means no worker either.
        """
        self.assertEqual(
            [st.task_id for st in agent_state.snapshot() if st.tab_id == tab_id], [],
            "the helper's cleanup leaves no state of the tab registered",
        )

    async def _submit_attachments(
        self, tab_id: str, attachments: list[dict[str, str]],
    ) -> tuple[list[dict[str, Any]], _ScriptedAgent]:
        """Submit *attachments* on *tab_id* and return its frames up to the idle status.

        The whole server path is real (submit → ``_cmd_run`` → worker
        thread); only the model call is replaced by a scripted agent
        pre-registered for the tab, which ``_cmd_run`` carries into the
        new run.  The tab's frames are returned in wire order.
        """
        agent = _ScriptedAgent("Sorcar")
        self.addCleanup(_release_tab, tab_id)
        agent_state.register(
            AgentState(f"pre-{tab_id}", agent=agent, tab_id=tab_id, server_owned=True),
        )
        ws = await self._authenticated_ws()
        await self._send(ws, {
            "type": "submit", "tabId": tab_id, "prompt": "hi",
            "workDir": self._work_dir, "useWorktree": False,
            "attachments": attachments,
        })
        frames = await self._frames_until(ws, partial(_is_idle_status, tab_id))
        return [m for m in frames if m.get("tabId") == tab_id], agent

    async def test_dropped_attachments_notice_survives_the_new_task_clear(
        self,
    ) -> None:
        """R4-3: the notice lands AFTER the run's ``clear``, so it stays."""
        count = _MAX_ATTACHMENTS + 3
        attachments = [{"path": f"f{i}.txt"} for i in range(count)]
        self.addCleanup(self._assert_tab_released, "tab-att")
        seen, agent = await self._submit_attachments("tab-att", attachments)
        types = [m["type"] for m in seen]
        self.assertIn("clear", types, seen)
        self.assertEqual(types.count("notice"), 1, seen)
        notice_at = types.index("notice")
        self.assertLess(
            types.index("clear"), notice_at,
            "the notice must not precede the clear that would erase it",
        )
        self.assertNotIn(
            "clear", types[notice_at:], "no later reset erases the notice from the transcript",
        )
        self.assertEqual(
            seen[notice_at]["text"],
            f"Only the first {_MAX_ATTACHMENTS} attachments were sent (the "
            f"limit per prompt); the last 3 of your {count} were left out.",
        )
        self.assertEqual(
            len(agent.run_kwargs["attachments"]), _MAX_ATTACHMENTS,
            "the agent received exactly the kept attachments",
        )
        self.assertNotEqual(
            [st for st in agent_state.snapshot() if st.tab_id == "tab-att"], [],
            "the run's state is still registered: the cleanup has work to do",
        )

    async def test_attachments_within_the_cap_produce_no_notice(self) -> None:
        self.addCleanup(self._assert_tab_released, "tab-ok")
        seen, agent = await self._submit_attachments("tab-ok", [{"path": "a.txt"}])
        types = [m["type"] for m in seen]
        self.assertIn("clear", types, seen)
        self.assertNotIn("notice", types, seen)
        self.assertEqual(len(agent.run_kwargs["attachments"]), 1)

    async def test_a_failed_handshake_leaves_no_state_of_the_tab(self) -> None:
        """The helper's cleanup covers a submit that never reaches the server."""
        self.addCleanup(self._assert_tab_released, "tab-down")
        await self._server.stop_async()
        with self.assertRaises(OSError):
            await self._submit_attachments("tab-down", [{"path": "a.txt"}])
        self.assertEqual(
            [st.task_id for st in agent_state.snapshot() if st.tab_id == "tab-down"],
            ["pre-tab-down"],
            "the scripted state was registered before the handshake failed",
        )


class TestErrorPages(_LiveServer):
    """F11: HTTP error bodies are readable HTML, not bare log lines."""

    async def test_unknown_path_is_a_plain_language_page(self) -> None:
        status, headers, body = await self._http_get("/definitely/not/here")
        self.assertEqual(status, 404)
        self.assertEqual(headers["content-type"], "text/html; charset=utf-8")
        text = body.decode("utf-8")
        self.assertIn("<!DOCTYPE html>", text)
        self.assertIn("There is nothing at this address", text)
        self.assertIn('<a href="/">', text)
        self.assertIn("<details>", text)
        self.assertIn("/definitely/not/here", text)
        self.assertNotIn("Not Found", text)

    async def test_media_traversal_gets_the_same_page_escaped(self) -> None:
        status, _, body = await self._http_get("/media/..%2F<b>x</b>")
        self.assertEqual(status, 404)
        text = body.decode("utf-8")
        self.assertIn("There is nothing at this address", text)
        self.assertNotIn("<b>x</b>", text, "the echoed path is HTML-escaped")
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", text)


class TestRemoteAccessOffPages(_LiveServer):
    """F11/F1: a LAN visitor with remote access off gets a helpful answer."""

    remote_password = ""
    host = "0.0.0.0"

    def _require_lan_ip(self) -> str:
        """Return this machine's LAN address, skipping the test when it has none."""
        ip = lan_ip()
        if ip is None:
            self.skipTest("machine has no non-loopback interface")
        return ip

    async def test_403_page_names_settings_and_install_sh_not_config_json(self) -> None:
        ip = self._require_lan_ip()
        status, headers, body = await self._http_get("/", host=ip)
        self.assertEqual(status, 403)
        self.assertEqual(headers["content-type"], "text/html; charset=utf-8")
        text = body.decode("utf-8")
        self.assertIn("This device is not allowed yet", text)
        # The password is set in Settings > Remote password on the machine
        # itself (its loopback browser needs no password) or by install.sh;
        # the page must name both ways.
        self.assertIn("set a remote password in Settings", text)
        self.assertIn("install.sh", text)
        # The config path is kept for administrators, folded away.
        details = text[text.index("<details>"):text.index("</details>")]
        self.assertIn(f"remote_password in ~/{HOME_DIR}/config.json", details)
        self.assertNotIn("config.json", text[:text.index("<details>")])

    async def test_ws_from_lan_is_refused_with_the_same_page(self) -> None:
        ip = self._require_lan_ip()
        with self.assertRaises(InvalidStatus) as cm:
            await self._ws(host=ip)
        self.assertEqual(cm.exception.response.status_code, 403)


class TestTipsOptOut(_LiveServer):
    """The remote page's "Don't show tips again" choice is persisted.

    ``tipsOptOut`` writes / removes ``$KISS_HOME/TIPS_DISABLED``, the
    marker ``tips_data`` reads, so the choice holds for every client.
    Each command is fenced by a ``ping`` on the same connection, so the
    marker is checked only once the daemon has acted on it.
    """

    # ``$KISS_HOME`` is the session-wide temporary directory the test
    # conftest installs (config.json lives there too, so it cannot be
    # swapped per test without breaking the server's password check).
    # The conftest also writes this very marker so the Tips window
    # stays out of the browser suites: a cleanup puts it back.
    _marker = kiss_home() / TIPS_OPT_OUT_MARKER

    async def asyncSetUp(self) -> None:
        if self._marker.is_file():
            self.addCleanup(self._marker.write_text, "test session opt-out\n")
        self._marker.unlink(missing_ok=True)
        self.addCleanup(self._marker.unlink, missing_ok=True)
        await super().asyncSetUp()

    async def _opt_out(self, ws: ClientConnection, cmd: dict[str, Any]) -> None:
        """Send the ``tipsOptOut`` *cmd* and wait until the daemon handled it, error-free."""
        await self._send(ws, {"type": "tipsOptOut", **cmd})
        frames = await self._fence(ws)
        self.assertEqual([m for m in frames if m.get("type") == "error"], [], frames)

    async def test_marker_written_then_removed(self) -> None:
        marker = self._marker
        ws = await self._authenticated_ws()
        self.assertFalse(marker.exists())
        await self._opt_out(ws, {})
        self.assertTrue(marker.is_file(), "absent optOut means opt out")
        await self._opt_out(ws, {"optOut": False})
        self.assertFalse(marker.exists())
        await self._opt_out(ws, {"optOut": False})
        self.assertFalse(marker.exists(), "removing twice is fine")
        await self._opt_out(ws, {"optOut": True})
        self.assertTrue(marker.is_file())

    async def test_marker_in_the_way_is_tolerated(self) -> None:
        """A directory where the marker file should be: logged, not raised."""
        self._marker.mkdir()
        self.addCleanup(self._marker.rmdir)
        ws = await self._authenticated_ws()
        await self._opt_out(ws, {"optOut": True})
        await self._opt_out(ws, {"optOut": False})
        self.assertTrue(self._marker.is_dir(), "the directory is left alone")


class TestSharePageFilename(_LiveServer):
    """F12: a shared chat is saved under its title, id as suffix."""

    BODY = '<div class="task-panel">Fix the bug</div>'

    async def _share(self, chat_id: str, title: str) -> dict[str, Any]:
        """Share *chat_id* titled *title* and return the daemon's ``share_done``."""
        ws = await self._authenticated_ws()
        await self._send(ws, {
            "type": "shareChat", "chatId": chat_id, "title": title,
            "html": self.BODY, "tabId": "tab-share",
        })
        return await recv_until(ws.recv, "share_done")

    async def test_title_slug_then_chat_id(self) -> None:
        event = await self._share("0123abcd" * 4, "My Chat: Fix the bug!")
        self.assertTrue(event["ok"], event)
        expected = (
            Path(self._work_dir) / "reports"
            / f"chat-my-chat-fix-the-bug-{'0123abcd' * 4}.html"
        )
        self.assertEqual(event["path"], str(expected))
        self.assertIn(self.BODY, expected.read_text(encoding="utf-8"))
        # Sharing the same chat again overwrites the same file.
        again = await self._share("0123abcd" * 4, "My Chat: Fix the bug!")
        self.assertEqual(again["path"], str(expected))

    async def test_untitled_chat_keeps_the_old_name(self) -> None:
        event = await self._share("plain-id", "")
        self.assertTrue(event["ok"], event)
        self.assertEqual(
            event["path"], str(Path(self._work_dir) / "reports" / "chat-plain-id.html"),
        )


def test_share_page_filename_rules() -> None:
    """F12: the slug of the title, cut and trimmed, then the chat id."""
    assert _share_page_filename("", "abc") == "chat-abc.html"
    assert _share_page_filename("!!!", "abc") == "chat-abc.html"
    assert _share_page_filename("Hello, World  ", "a/b") == "chat-hello-world-a-b.html"
    name = _share_page_filename("word " * 40, "id")
    assert name.startswith("chat-word-word")
    assert name.endswith("-id.html")
    assert len(name) <= len("chat-") + 60 + 1 + 2 + len(".html")
    assert "--id" not in name, "no trailing hyphen from the slug cut"
    assert _share_page_filename("t", "///") == "chat-t-chat.html"

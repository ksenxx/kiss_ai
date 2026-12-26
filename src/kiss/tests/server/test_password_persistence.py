# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for client-side remote password persistence.

The webapp page loads a small JavaScript transport (`media/transport.js`) in
the HTML body delivered to browser clients.  The shim is responsible
for:

1. Reading the cached remote-access password from browser storage on
   every WebSocket reconnect and sending it as the first ``auth``
   message, so that visiting the website does not trigger a password
   prompt as long as the cached password still matches the server's
   ``remote_password`` setting.
2. Asking for the password in the page's own password view (never
   with ``window.prompt()``) when the server replies with
   ``auth_required``, and persisting the accepted value for the next
   visit.
3. Storing the cached password in ``localStorage`` (not
   ``sessionStorage``) so the value survives tab and browser restarts.
4. Clearing the cached password when the server rejects it, so that
   the next reload re-prompts instead of silently retrying a stale
   value.

The shim's side runs in the page that ``_build_html()`` generates, with
its real ``main.js`` and ``transport.js``, in headless Chromium (the
``_real_tabs`` fixture of ``test_ui_antipattern_web_server.py``: only
the wire is the test's, which plays the server): a password the server
accepted is sent by the next tab and the next load, a refused one is
forgotten, the page's own state stays the tab's, and ``prompt()`` is
never called.

The tests also drive a real WebSocket handshake against a live
``RemoteAccessServer`` to confirm that re-supplying a cached password
authenticates without a second prompt, matching the contract the JS
shim relies on.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from collections.abc import Callable
from functools import partial
from typing import Any
from unittest import IsolatedAsyncioTestCase

from playwright.sync_api import Dialog, expect
from websockets.asyncio.client import connect

from kiss.core.user_config import CONFIG_PATH, save_config
from kiss.server.web_server import RemoteAccessServer, _build_html
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.conftest import FORWARDED_VISITOR, find_free_port, no_verify_ssl
from kiss.tests.server.test_ui_antipattern_web_server import (
    _REAL_PAGE_TIMEOUT_MS,
    PAGE_URL,
    _answer,
    _await_frame,
    _caught_up,
    _expect_screen,
    _pump_until,
    _real_tabs,  # noqa: F401  (the fixture)
    _RealPage,
    _require_password,
    _stored_password,
)

_PASSWORD = "correct-horse-battery-staple"
_DRAFT = "a prompt typed in this tab and not sent"


def _note_dialog(dialogs: list[str], dialog: Dialog) -> None:
    """Keep the kind of the browser's own *dialog* (a ``prompt()`` raises one) and close it."""
    dialogs.append(dialog.type)
    dialog.dismiss()


def _open_tab(tabs: Callable[[], _RealPage], dialogs: list[str]) -> _RealPage:
    """Open the page in one more tab of the profile; its browser dialogs are noted in *dialogs*."""
    real = tabs()
    real.page.on("dialog", partial(_note_dialog, dialogs))
    return real


def _load_again(real: _RealPage) -> int:
    """Load the page again in its tab; return the number of the socket that the new load opens."""
    opened = len(_caught_up(real).sockets)
    goto_retrying_network_change(real.page, PAGE_URL)
    return opened


def _first_frame(real: _RealPage, index: int) -> dict[str, Any] | None:
    """The first frame the page sent on its socket number *index*, once it has sent one."""
    sent = real.frames[index] if len(real.frames) > index else []
    return sent[0] if sent else None


def _probe(real: _RealPage, index: int) -> str:
    """The password the page's socket number *index* opened with: that of its first frame."""
    frame: dict[str, Any] = _pump_until(
        real, partial(_first_frame, real, index), f"the first frame of socket {index}"
    )
    assert frame["type"] == "auth", frame
    return str(frame["password"])


def test_an_accepted_password_signs_in_the_next_tab_and_load(
    _real_tabs: Callable[[], _RealPage],  # noqa: F811  (the fixture)
) -> None:
    """Stored in ``localStorage``: shared by the profile's tabs and kept across loads.

    The page's own state (here the prompt typed into its composer) stays
    in ``sessionStorage``: the tab's reload keeps it, another tab starts
    without it.
    """
    dialogs: list[str] = []
    first = _open_tab(_real_tabs, dialogs)
    socket = _require_password(first)  # its probe carried no password
    first.page.fill("#auth-modal-input", _PASSWORD)
    first.page.click("#auth-modal-ok")
    _await_frame(first, type="auth", password=_PASSWORD)
    _answer(socket, type="auth_ok")
    _expect_screen(first.page, overlay="hidden", app=True)
    first.page.fill("#task-input", _DRAFT)

    assert _probe(first, _load_again(first)) == _PASSWORD
    expect(first.page.locator("#task-input")).to_have_value(_DRAFT)
    assert _DRAFT in json.dumps(first.page.evaluate("acquireTransport().getState()"))
    second = _open_tab(_real_tabs, dialogs)
    assert _probe(second, 0) == _PASSWORD
    assert second.page.evaluate("acquireTransport().getState()") is None
    expect(second.page.locator("#task-input")).to_have_value("")
    assert _probe(second, _load_again(second)) == _PASSWORD
    assert dialogs == [], "the shim asked through prompt()"


def test_a_refused_stored_password_is_forgotten(
    _real_tabs: Callable[[], _RealPage],  # noqa: F811  (the fixture)
) -> None:
    """A stored password the server refuses is dropped: the next load probes with none."""
    dialogs: list[str] = []
    real = _open_tab(_real_tabs, dialogs)
    page = real.page
    page.evaluate("localStorage.setItem('sorcar-remote-pwd', 'stale-wrong')")
    stale = _load_again(real)
    assert _probe(real, stale) == "stale-wrong"
    _answer(real.sockets[stale], type="auth_required")
    expect(page.locator("#auth-modal")).to_be_visible(timeout=_REAL_PAGE_TIMEOUT_MS)
    assert _stored_password(page) is None
    fresh = _load_again(real)
    assert _probe(real, fresh) == ""
    # A page without the password view has nowhere to ask, not even
    # prompt(): the overlay says that a password is needed.
    page.evaluate("document.getElementById('auth-modal').remove()")
    _answer(real.sockets[fresh], type="auth_required")
    expect(page.locator("#kiss-server-loading-msg")).to_have_text(
        "A password is needed to use this server.", timeout=_REAL_PAGE_TIMEOUT_MS
    )
    _expect_screen(page, overlay="full", app=False)
    assert dialogs == [], "the shim asked through prompt()"


class TestShimEmbeddedInHtml(unittest.TestCase):
    """The HTML served to browser clients must load the transport script."""

    def test_html_loads_transport_script(self) -> None:
        """_build_html() output references the cache-busted transport.js."""
        html = _build_html()
        self.assertRegex(html, r'<script src="/media/transport\.js\?v=[0-9a-f]+"></script>')


class TestCustomAuthModal(unittest.TestCase):
    """The password is asked in a view of the page, not by native prompt().

    The browser-native ``prompt()`` is a modal window of the browser,
    rendered tall with wasted space below its buttons on Chrome,
    Safari and Firefox.  The auth UI is therefore markup of the page
    (``#auth-modal``), which the shim shows as the page's own content.
    """

    def test_html_carries_auth_modal_container(self) -> None:
        """The HTML body must include the ``#auth-modal`` element."""
        html = _build_html()
        self.assertIn('id="auth-modal"', html)
        self.assertIn('id="auth-modal-input"', html)
        self.assertIn('id="auth-modal-ok"', html)
        self.assertIn('id="auth-modal-cancel"', html)

    def test_auth_modal_input_is_password_type(self) -> None:
        """The password input must be masked (``type="password"``)."""
        html = _build_html()
        self.assertRegex(
            html,
            r'<input\s+type="password"\s+id="auth-modal-input"',
        )


class TestCachedPasswordReauthenticates(IsolatedAsyncioTestCase):
    """End-to-end: replaying the cached password succeeds without prompt."""

    async def asyncSetUp(self) -> None:
        """Start a real ``RemoteAccessServer`` with a known password."""
        self._port = find_free_port()
        self._orig_config: str | None = None
        if CONFIG_PATH.exists():
            self._orig_config = CONFIG_PATH.read_text()
        save_config({"remote_password": _PASSWORD})

        self._server = RemoteAccessServer(
            host="127.0.0.1",
            port=self._port,
            work_dir=self.enterContext(tempfile.TemporaryDirectory()),
            use_tunnel=False,
        )
        await self._server.start_async()

    async def asyncTearDown(self) -> None:
        """Stop the server and restore the user's saved config."""
        await self._server.stop_async()
        if self._orig_config is not None:
            CONFIG_PATH.write_text(self._orig_config)
        elif CONFIG_PATH.exists():
            CONFIG_PATH.unlink()

    async def _ws_connect(self) -> Any:
        """Open a fresh WSS connection to /ws on the test server."""
        return await connect(
            f"wss://127.0.0.1:{self._port}/ws",
            ssl=no_verify_ssl(),
            additional_headers=FORWARDED_VISITOR,
        )

    async def test_cached_password_authenticates_on_revisit(self) -> None:
        """Two separate sessions both auth with the same cached password.

        This simulates the user closing the tab (first session ends)
        and reopening it later (second session) — the browser's
        ``localStorage`` still contains the password, so the on-open
        path sends it and the server responds ``auth_ok`` without any
        ``auth_required`` round trip.
        """
        for visit in range(2):
            async with await self._ws_connect() as ws:
                await ws.send(json.dumps({"type": "auth", "password": _PASSWORD}))
                resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                self.assertEqual(
                    resp["type"],
                    "auth_ok",
                    f"Visit {visit}: cached password should authenticate "
                    "without an auth_required round trip.",
                )

    async def test_stale_cached_password_triggers_auth_required(self) -> None:
        """A wrong cached password elicits auth_required (then a retry works)."""
        async with await self._ws_connect() as ws:
            await ws.send(json.dumps({"type": "auth", "password": "stale-wrong"}))
            resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
            self.assertEqual(
                resp["type"],
                "auth_required",
                "Server must signal the shim to clear/replace the cached "
                "password when it no longer matches.",
            )
            await ws.send(json.dumps({"type": "auth", "password": _PASSWORD}))
            resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
            self.assertEqual(resp["type"], "auth_ok")


if __name__ == "__main__":
    unittest.main()

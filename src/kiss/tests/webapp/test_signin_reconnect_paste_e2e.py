# ruff: noqa: F811  (the `harness`, `browser` and `hook_home` fixtures are imported from
#   other test modules and are intentionally shadowed by test parameters of the same name)
"""Browser E2E: a sign-in window that lost its connection hears the answer to its paste.

The daemon answers a sign-in on the connection of its click
(:mod:`kiss.server.signin`).  A window whose connection dropped after
the sign-in page had come keeps its paste row; what it pastes once it
is connected again reaches the hook by the click's token.  The hook's
refusal of a bad code used to go to the connection that was gone, and
the window said "Finishing the sign-in…" for good.

A REAL Chromium (Playwright) window on a REAL
:class:`RemoteAccessServer` over ``wss://``, with the hook of
:mod:`kiss.tests.server.test_signin_click_again` as its
``$KISS_HOME/signin``: every ``login`` run adds a line to
``$KISS_HOME/logins``, and a pasted line other than ``good`` is a bad
code.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from kiss.server.signin import SIGNIN_HOOK
from kiss.tests.server.test_content_tab_file_links import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.server.test_signin_click_again import HOOK
from kiss.tests.webapp.test_signin_window_e2e import (
    _click_provider,
    _connect_again,
    _lose_connection,
    _open_window,
    _paste,
    hook_home,  # noqa: F401  (fixture used by param name)
)
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)


@pytest.mark.skipif(sys.platform == "win32", reason="the stub hook is a shell script")
def test_a_reconnected_windows_bad_code_is_refused_in_that_window(
    browser, harness, hook_home: Path,
) -> None:
    """A window starts a sign-in, loses its connection and connects again.  The bad code
    it then pastes is read by the hook its click started (no second one is run), and the
    hook's refusal shows in the window."""
    (hook_home / SIGNIN_HOOK).write_text(HOOK)
    context, page, sockets = _open_window(browser, harness)
    try:
        _click_provider(page, "google")
        _lose_connection(context, harness, sockets)
        _connect_again(context, harness)
        _paste(page, "wrong")
        refused = page.locator("#signin-modal-note.signin-modal-error")
        refused.wait_for(state="visible", timeout=30000)
        assert refused.inner_text() == "Sign-in failed: bad code: wrong"
        assert (hook_home / "logins").read_text() == "run\n"
    finally:
        context.close()


@pytest.mark.skipif(sys.platform == "win32", reason="the stub hook is a shell script")
def test_a_paste_answered_after_a_reconnect_is_answered_in_the_window(
    browser, harness, hook_home: Path,
) -> None:
    """The window pastes a code and loses its connection while the hook still checks it.
    Connected again, it is told the hook's verdict (it said "Finishing the sign-in…" for
    good: the verdict went to the connection that died)."""
    (hook_home / SIGNIN_HOOK).write_text(HOOK)
    context, page, sockets = _open_window(browser, harness)
    try:
        _click_provider(page, "google")
        _paste(page, "held")
        page.wait_for_timeout(500)  # the paste is with the daemon, not owed by the transport
        _lose_connection(context, harness, sockets)
        _connect_again(context, harness)
        (hook_home / "go").write_text("")
        refused = page.locator("#signin-modal-note.signin-modal-error")
        refused.wait_for(state="visible", timeout=20000)
        assert refused.inner_text() == "Sign-in failed: bad code: held"
        assert (hook_home / "logins").read_text() == "run\n"
    finally:
        context.close()

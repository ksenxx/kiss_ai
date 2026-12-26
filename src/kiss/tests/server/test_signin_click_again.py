"""A sign-in click made again answers the connection its page has now.

A login answers the connection of its click.  A page that lost that
connection names the click again, by its token, on the one it has now
(``signinLogin`` before its next paste): the running login then answers
there, a login that is over repeats its hook's last answer, and no
second hook is started.  A real :class:`SigninLogin` drives a real hook
under a temporary ``KISS_HOME``; each ``login`` run adds a line to
``$KISS_HOME/logins``.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.server import signin
from kiss.server.signin import ENDED_ELSEWHERE, SIGNIN_HOOK, SigninLogin
from kiss.tests.conftest import posix_only
from kiss.tests.server.test_signin_window import forget_status

pytestmark = posix_only("the stub hook is a script with a shebang")

Event = dict[str, Any]

# ``login gated`` names its page once ``$KISS_HOME/go`` exists (30 s at most); every login
# then reads one pasted line: ``good`` signs in, anything else is a bad code.  ``status``
# offers the window one provider.
HOOK = """#!/bin/sh
case "$1" in
  login)
    echo run >> "$KISS_HOME/logins"
    i=0
    while [ "$2" = gated ] && [ ! -f "$KISS_HOME/go" ] && [ $i -lt 600 ]; do
      sleep 0.05; i=$((i+1))
    done
    echo "{\\"url\\": \\"http://127.0.0.1:1/$2\\"}"
    read -r line || exit 2
    while [ "$line" = held ] && [ ! -f "$KISS_HOME/go" ] && [ $i -lt 600 ]; do
      sleep 0.05; i=$((i+1))
    done
    if [ "$line" = good ]; then echo '{"logged_in": true, "email": "me@example.com"}'; exit 0; fi
    echo "{\\"error\\": \\"bad code: $line\\"}"; exit 1 ;;
esac
echo '{"logged_in": false, "providers": [{"id": "google", "label": "Login with Google"}]}'
"""

DONE = {"type": "signinDone", "email": "me@example.com"}


def _page(provider: str) -> Event:
    """The ``signinUrl`` of a login of *provider*."""
    return {"type": "signinUrl", "provider": provider, "url": f"http://127.0.0.1:1/{provider}"}


def _bad_code(provider: str, pasted: str) -> Event:
    """The ``signinError`` of a login of *provider* that read *pasted*."""
    return {"type": "signinError", "provider": provider, "error": f"bad code: {pasted}"}


def _record(events: list[Event], event: Event, everyone: bool) -> None:
    """A window's reply: what it is sent, in order (a broadcast is every window's)."""
    events.append(event)


def _got(events: list[Event], count: int) -> list[Event]:
    """Return *events* once it holds *count* of them, or after 10 s."""
    deadline = time.monotonic() + 10
    while len(events) < count and time.monotonic() < deadline:
        time.sleep(0.01)
    return events


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A temporary ``KISS_HOME`` holding the hook, with no cached ``status`` answer."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    hook = tmp_path / SIGNIN_HOOK
    hook.write_text(HOOK)
    hook.chmod(0o755)
    forget_status()
    yield tmp_path
    forget_status()


@pytest.fixture
def login() -> Iterator[SigninLogin]:
    """The daemon's login, ended with every hook it ran."""
    running = SigninLogin()
    yield running
    running.shutdown()


def test_the_click_made_again_moves_the_running_logins_answers(
    home: Path, login: SigninLogin
) -> None:
    """The login names its page to the new connection and answers the paste there."""
    first: list[Event] = []
    second: list[Event] = []
    click = str(uuid.uuid4())
    login.start("google", partial(_record, first), "conn-1", click)
    assert _got(first, 1) == [_page("google")]
    login.start("google", partial(_record, second), "conn-2", click)
    assert second == [_page("google")]
    assert login.paste("wrong", "conn-2", click)
    assert _got(second, 2) == [_page("google"), _bad_code("google", "wrong")]
    assert first == [_page("google")]
    assert (home / "logins").read_text() == "run\n"


def test_a_page_named_after_the_click_was_made_again_goes_to_the_new_connection(
    home: Path, login: SigninLogin
) -> None:
    """A click made again before the hook named its page gets the page when it comes."""
    first: list[Event] = []
    second: list[Event] = []
    click = str(uuid.uuid4())
    login.start("gated", partial(_record, first), "conn-1", click)
    login.start("gated", partial(_record, second), "conn-2", click)
    assert second == []
    (home / "go").touch()
    assert _got(second, 1) == [_page("gated")]
    assert first == []
    assert (home / "logins").read_text() == "run\n"


@pytest.mark.parametrize(
    ("pasted", "answer"), [("wrong", _bad_code("google", "wrong")), ("good", DONE)]
)
def test_the_click_of_a_login_that_is_over_gets_the_hooks_last_answer(
    home: Path, login: SigninLogin, pasted: str, answer: Event
) -> None:
    """Its failure, or the sign-in it made, is repeated to the new connection; nothing starts."""
    first: list[Event] = []
    second: list[Event] = []
    click = str(uuid.uuid4())
    login.start("google", partial(_record, first), "conn-1", click)
    assert _got(first, 1) == [_page("google")]
    assert login.paste(pasted, "conn-1", click)
    assert _got(first, 2) == [_page("google"), answer]
    login.start("google", partial(_record, second), "conn-2", click)
    assert second == [answer]
    assert (home / "logins").read_text() == "run\n"


def test_the_click_of_a_login_another_window_ended_leaves_that_windows_login_alone(
    home: Path, login: SigninLogin
) -> None:
    """Made again, it starts nothing and is answered nothing: the other login runs on."""
    first: list[Event] = []
    second: list[Event] = []
    again: list[Event] = []
    click, other = str(uuid.uuid4()), str(uuid.uuid4())
    login.start("google", partial(_record, first), "conn-1", click)
    assert _got(first, 1) == [_page("google")]
    login.start("apple", partial(_record, second), "conn-2", other)
    assert _got(second, 1) == [_page("apple")]
    assert first[1:] == [{"type": "signinError", "provider": "google", "error": ENDED_ELSEWHERE}]
    login.start("google", partial(_record, again), "conn-3", click)
    assert again == []
    assert login.paste("good", "conn-2", other)
    assert _got(second, 2) == [_page("apple"), DONE]
    assert (home / "logins").read_text() == "run\nrun\n"


def test_a_counted_token_is_every_windows_and_starts_a_login_of_its_own(
    home: Path, login: SigninLogin
) -> None:
    """A page of an earlier version counted its clicks: another window's ``signin-1`` is a
    click of its own, which replaces the first window's login as it always did."""
    first: list[Event] = []
    second: list[Event] = []
    login.start("google", partial(_record, first), "conn-1", "signin-1")
    assert _got(first, 1) == [_page("google")]
    login.start("google", partial(_record, second), "conn-2", "signin-1")
    assert _got(second, 1) == [_page("google")]
    assert first[1:] == [{"type": "signinError", "provider": "google", "error": ENDED_ELSEWHERE}]
    assert (home / "logins").read_text() == "run\nrun\n"


def test_a_click_older_than_the_ones_kept_is_a_new_click(
    home: Path, login: SigninLogin, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The daemon keeps :data:`OUTCOMES_KEPT` clicks; one it no longer knows starts a login."""
    monkeypatch.setattr(signin, "OUTCOMES_KEPT", 2)
    windows: list[list[Event]] = [[], [], [], []]
    clicks = [str(uuid.uuid4()) for _ in range(3)]
    for window, click in zip(windows, clicks):
        login.start("google", partial(_record, window), "conn", click)
        assert _got(window, 1) == [_page("google")]
    login.start("google", partial(_record, windows[3]), "conn", clicks[0])
    assert _got(windows[3], 1) == [_page("google")]
    assert (home / "logins").read_text() == "run\n" * 4

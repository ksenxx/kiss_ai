# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the collector of the signed-in channels' recent messages.

:mod:`kiss.agents.third_party_agents.recent_messages` is run as the
daemon runs it, through its real subprocess, and its functions are
called on real channel agents.  The channels are signed in inside the
test's ``KISS_HOME``: Slack with a stored user token, its Web API a
local server (``KISS_SLACK_BASE_URL``, which the subprocess inherits);
WhatsApp with the SQLite databases of a paired bridge; Telegram, which
has no reader, with a bot token.  GitHub has a reader too, but its API
address is fixed in its backend, so it only appears as not signed in.
One test makes seven channels with a reader slow where they look up
their sign-in: the file that holds it is a pipe in which nothing arrives
(Slack's token file, a pipe too, is no regular file: no workspace).
The suite runs with Muse-auth off (``KISS_MUSE_AUTH=0`` in conftest);
one test switches it on, with the real credential daemon.

Not covered in-process: ``recent_messages.main`` and
``auth_status.helper_context`` only run in the subprocess, which ends
in ``os._exit``; the subprocess tests run them for the owner and for
a guest that is not named.  ``read_recent_messages``
answers three failures of its subprocess in one ``except``: it died
(forced, by a ``PYTHONHOME`` no interpreter starts from), it passed
its deadline of 90 seconds (``_run_module`` is shown to keep a shorter
one), or its last output line is no JSON.  That last one, like a line
that is JSON but no list, takes another program in the subprocess's
place: ``main`` prints one JSON array or nothing.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import errno
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest

from kiss.agents.sorcar.agent_dispatch import available_channels
from kiss.agents.third_party_agents import auth_status
from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials
from kiss.agents.third_party_agents.recent_messages import (
    MAX_NAME_CHARS,
    MAX_TEXT_CHARS,
    _channel_sections,
    _has_reader,
    all_channel_messages,
    channel_messages,
    read_recent_messages,
)
from kiss.agents.third_party_agents.slack import slack_sea
from kiss.agents.third_party_agents.telegram import telegram_sea
from kiss.agents.third_party_agents.whatsapp import whatsapp_sea
from kiss.tests.agents.third_party_agents.muse_test_utils import loopback_policy
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
)
from kiss.tests.agents.third_party_agents.whatsapp_bridge import make_messages_db
from kiss.tests.conftest import source_pinned_env, wait_for
from kiss.tests.server.pause import Pause

_MODULE = "kiss.agents.third_party_agents.recent_messages"
_CHAT = "14155550100@s.whatsapp.net"
# For the credential daemon of ``muse_env``: Slack's stand-in is an address of this machine.
MUSE_POLICY = loopback_policy("slack")
# Where seven channels with a reader look up their sign-in, under ``third_party_agents``;
# Slack's ``accounts()`` only asks whether its token file is a regular file.
_SIGN_IN_FILES = (
    "discord/config.json", "email/config.json", "github/config.json", "gmail/oauth.json",
    "googlechat/oauth.json", "matrix/config.json", "mattermost/config.json",
    "slack/default/token.json",
)


class _Slack(RecordingServer):
    """Slack's Web API as the user token of ``U1`` sees it.

    ``search.messages`` answers ``matches``, or ``matches_of`` the
    request's ``Authorization`` header when it holds one; with ``error``
    set Slack refuses every call with it; while ``released`` is cleared
    it answers no call (only those of the ``held`` headers, if any), and
    ``holding`` is set once it keeps one back.
    """

    def __init__(self, address: tuple[str, int], handler: type) -> None:
        super().__init__(address, handler)
        self.matches: list[dict[str, Any]] = []
        self.matches_of: dict[str, list[dict[str, Any]]] = {}
        self.held: set[str] = set()
        self.error = ""
        self.released = threading.Event()
        self.released.set()
        self.holding = threading.Event()


class _SlackHandler(RecordingHandler):
    """Record the call, wait until the server is released, and answer it."""

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        slack = cast(_Slack, self.server)
        self._read_raw()
        request = self.record_request(None)
        if not slack.held or request["authorization"] in slack.held:
            if not slack.released.is_set():
                slack.holding.set()
            slack.released.wait(60)
        if slack.error:
            self._json(200, {"ok": False, "error": slack.error})
        elif request["path"].endswith("/auth.test"):
            self._json(200, {"ok": True, "user_id": "U1"})
        else:
            matches = slack.matches_of.get(request["authorization"], slack.matches)
            self._json(200, {"ok": True, "messages": {"matches": matches}})


@pytest.fixture
def slack(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Slack]:
    """Slack's stand-in, which the Slack channel of this process and of its subprocesses calls.

    The subprocesses (which inherit this environment) import this checkout's ``kiss``.
    """
    with recording_server(_SlackHandler, _Slack) as server:
        monkeypatch.setenv("KISS_SLACK_BASE_URL", server.base_url)
        monkeypatch.setenv("PYTHONPATH", source_pinned_env()["PYTHONPATH"])
        yield server


def _settled(ready: threading.Event, pending: int, futures: list[Any]) -> bool:
    """Whether *ready* is set and at most *pending* of the readers' *futures* are not done."""
    return ready.is_set() and sum(not future.done() for future in futures) <= pending


def _deadline_after(
    thread: threading.Thread, ready: threading.Event, pending: int, frame_locals: dict[str, Any]
) -> bool:
    """Keep *thread*'s wait for the readers from starting until they are :func:`_settled`.

    A *matching* of :class:`Pause` on :func:`concurrent.futures.wait`, bound with
    ``partial``, that lets the call go on (for at most 30 seconds of waiting): the
    deadline of :func:`all_channel_messages` then counts from the state the test set up,
    not from a cold start of the readers.
    """
    if threading.current_thread() is thread:
        wait_for(partial(_settled, ready, pending, frame_locals["fs"]))
    return False


def _read_at_deadline(
    since: float, ready: threading.Event, pending: int, timeout: float
) -> list[dict[str, Any]]:
    """Return ``all_channel_messages(since, 5, timeout)``, its deadline as :func:`_deadline_after`.

    Args:
        since: Epoch seconds; only messages newer than it are read.
        ready: Set once the reader the test keeps back is where it is held.
        pending: How many readers may still be reading when the deadline starts.
        timeout: The deadline, counted from there.
    """
    gate = partial(_deadline_after, threading.current_thread(), ready, pending)
    with Pause(concurrent.futures.wait.__code__, gate):
        return all_channel_messages(since, 5, timeout=timeout)


def _now() -> float:
    """Return the time in whole seconds, which Slack and WhatsApp both keep exactly."""
    return float(int(time.time()))


def _match(seconds: float, text: str, **fields: Any) -> dict[str, Any]:
    """Return a ``search.messages`` match: *text*, sent at *seconds* by Bo (``U2``) in #dev."""
    match = {"ts": f"{seconds:.6f}", "user": "U2", "username": "bo", "channel": {"name": "dev"}}
    return {**match, "text": text, **fields}


def _row(seconds: float, sender: str, text: str, mine: bool = False) -> tuple[Any, ...]:
    """Return a message row of the bridge's database: *text*, sent at *seconds* in the chat."""
    stamp = datetime.fromtimestamp(seconds, UTC).isoformat(sep=" ")
    return (f"id-{seconds}", _CHAT, sender, text, stamp, mine, None)


def _whatsapp(repo: Path, rows: list[tuple[Any, ...]]) -> Path:
    """Sign the current user in to WhatsApp: a bridge at *repo*, paired with a phone.

    Args:
        repo: The bridge's checkout, which the user's WhatsApp settings then name.
        rows: The messages of its one chat, "Family" (see :func:`_row`).

    Returns:
        The bridge's session database.
    """
    make_messages_db(repo, [(_CHAT, "Family", None)], rows)
    session = repo / "whatsapp-bridge" / "store" / "whatsapp.db"
    with contextlib.closing(sqlite3.connect(session)) as database:
        database.execute("CREATE TABLE whatsmeow_device (jid TEXT)")
        database.execute("INSERT INTO whatsmeow_device VALUES (?)", (_CHAT,))
        database.commit()
    whatsapp_sea._config.save({"repo_dir": str(repo)})
    return session


def _message(
    seconds: float, sender: str, where: str, text: str, mine: bool = False
) -> dict[str, Any]:
    """Return a message as the collector reports it."""
    return {"time": seconds, "sender": sender, "where": where, "text": text, "mine": mine}


def test_the_subprocess_reads_the_signed_in_channels(slack: _Slack, tmp_path: Path) -> None:
    now = _now()
    since = now - 3600
    # The owner's WhatsApp bridge is paired, and the owner is signed in to Slack: both
    # channels answer, in the order of their names.
    _whatsapp(tmp_path / "bridge", [
        _row(now - 60, "Zoë", "Dinner at 7? …"), _row(now - 30, "me", "On my way", mine=True),
    ])
    slack_sea._save_token("xoxp-of-the-owner")
    slack.matches = [_match(now - 10, "Can you review the parser fix?")]
    assert read_recent_messages(since, 10) == [
        {"name": "slack", "label": "Slack", "error": "",
         "messages": [_message(now - 10, "bo", "#dev", "Can you review the parser fix?")]},
        {"name": "whatsapp", "label": "WhatsApp", "error": "",
         "messages": [
             _message(now - 30, "me", "Family", "On my way", mine=True),
             _message(now - 60, "Zoë", "Family", "Dinner at 7? …"),
         ]},
    ]
    # Told that it works for a guest, but not for which, the subprocess reads nothing.
    nameless = subprocess.run(
        [sys.executable, "-m", _MODULE, "--guest", str(since), "10"],
        capture_output=True, timeout=300,
    )
    assert (nameless.returncode, nameless.stdout) == (1, b"")


def test_with_muse_auth_the_subprocess_reads_with_the_credential_of_the_vault(
    muse_env: Path, slack: _Slack
) -> None:
    now = _now()
    slack_sea._save_token("xoxp-of-the-owner")
    slack.matches = [_match(now - 10, "ship it")]
    assert read_recent_messages(now - 3600, 5) == [
        {"name": "slack", "label": "Slack", "error": "",
         "messages": [_message(now - 10, "bo", "#dev", "ship it")]},
    ]
    # The subprocess kept Muse-auth on: the stored token went into the vault, and the
    # credential daemon let both calls pass as reads, the token put in at its boundary.
    assert vault_has_credentials("slack")
    assert [(call["path"], call["authorization"]) for call in slack.requests] == [
        ("/api/auth.test", "Bearer xoxp-of-the-owner"),
        ("/api/search.messages", "Bearer xoxp-of-the-owner"),
    ]


def test_a_subprocess_that_fails_answers_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    since = _now() - 3600
    _whatsapp(tmp_path / "bridge", [_row(since + 60, "Zoë", "ping")])
    assert [app["name"] for app in all_channel_messages(since, 5)] == ["whatsapp"]
    # A subprocess that is not done at the deadline it was given is given up.
    with pytest.raises(subprocess.TimeoutExpired):
        auth_status._run_module(str(since), "5", module=_MODULE, timeout=0.01)
    # No interpreter starts from this PYTHONHOME: the subprocess dies before it prints anything.
    monkeypatch.setenv("PYTHONHOME", os.devnull)
    assert read_recent_messages(since, 5) == []


def test_a_channels_messages_are_those_of_the_window_newest_first_cut_and_cleaned(
    slack: _Slack,
) -> None:
    now = _now()
    slack_sea._save_token("xoxp-of-the-owner")
    long_name = "n" * (MAX_NAME_CHARS + 20)
    # What Slack's search returns, which is neither cut at the window nor sorted by the reader.
    slack.matches = [
        _match(now - 300, " Can you review\r\n\nthe\u2028parser\tfix? ", username=4711),
        _match(now - 7200, "sent before the window"),
        _match(now - 100, "x" * MAX_TEXT_CHARS, user="U1", username="me", channel={"is_im": True}),
        _match(now - 200, " \n "),
        _match(now - 400, "review " * 100, username=long_name, channel={"name": long_name}),
        _match(now - 500, "one more than the limit"),
    ]
    sections: list[dict[str, Any]] = []
    channel_messages("slack", now - 3600, 3, sections)
    assert sections == [{
        "name": "slack", "label": "Slack", "error": "",
        "messages": [
            _message(now - 100, "me", "direct message", "x" * MAX_TEXT_CHARS, mine=True),
            _message(now - 300, "4711", "#dev", "Can you review the parser fix?"),
            # Clipped names and text end in an ellipsis, with no space before it.
            _message(
                now - 400, "n" * (MAX_NAME_CHARS - 1) + "…",
                "#" + "n" * (MAX_NAME_CHARS - 2) + "…", "review " * 56 + "review…",
            ),
        ],
    }]
    # A message dated after now, by a clock that is ahead, counts as sent now.
    slack.matches = [_match(now + 86400, "from tomorrow")]
    ahead: list[dict[str, Any]] = []
    channel_messages("slack", now - 3600, 3, ahead)
    [message] = ahead[0]["messages"]
    assert now <= message["time"] <= time.time() and message["text"] == "from tomorrow"


def test_every_signed_in_slack_workspace_is_read_as_a_section_of_its_own(slack: _Slack) -> None:
    now = _now()
    since = now - 3600
    slack.matches_of = {
        "Bearer xoxp-of-the-owner": [_match(now - 10, "ship it")],
        "Bearer xoxp-of-the-lab": [_match(now - 20, "lab meeting moved")],
    }
    # Only a named workspace is signed in: its section carries the workspace's name.
    slack_sea._save_token("xoxp-of-the-lab", workspace="learningsystems")
    lab = {"name": "slack", "label": "Slack (learningsystems)", "error": "",
           "messages": [_message(now - 20, "bo", "#dev", "lab meeting moved")]}
    assert all_channel_messages(since, 5) == [lab]
    # Only a token where Slack kept it before there were workspaces: no workspace is
    # named, and the token is read under the plain label (and moved to ``default``).
    (slack_sea._slack_dir() / "learningsystems" / "token.json").unlink()
    (slack_sea._slack_dir() / "token.json").write_text('{"access_token": "xoxp-of-the-owner"}')
    default = {"name": "slack", "label": "Slack", "error": "",
               "messages": [_message(now - 10, "bo", "#dev", "ship it")]}
    assert all_channel_messages(since, 5) == [default]
    # Both workspaces: the default is read first, under the plain label.
    slack_sea._save_token("xoxp-of-the-lab", workspace="learningsystems")
    assert all_channel_messages(since, 5) == [default, lab]
    # Only the lab answers past the deadline: the default's messages are kept, and the
    # lab is named as timed out.
    slack.held = {"Bearer xoxp-of-the-lab"}
    slack.released.clear()
    try:
        late = _read_at_deadline(since, slack.holding, 1, timeout=1.0)
    finally:
        slack.released.set()
    assert late == [
        default,
        {"name": "slack", "label": "Slack (learningsystems)", "messages": [],
         "error": "timed out"},
    ]
    # One sign-in stored under both names gives the same messages twice: they are listed
    # once, under the first name, and the second account is not taken for one that timed
    # out.  With no message in the window nothing repeats, and both accounts are listed.
    slack_sea._save_token("xoxp-of-the-owner", workspace="learningsystems")
    assert all_channel_messages(since, 5) == [default]
    # A third workspace, read after the repeated one, is listed as before.
    slack_sea._save_token("xoxp-of-the-lab", workspace="zoo")
    zoo = {**lab, "label": "Slack (zoo)"}
    assert all_channel_messages(since, 5) == [default, zoo]
    # While an account is read it stands in the channel's list as timed out, and what was
    # read takes its place or, for a repeated account, nothing does: one look at the list
    # tells what is read by a deadline.  Slack keeps back its answer to the repeated
    # account, here a second token of the owner.
    again = "Bearer xoxp-of-the-owner-again"
    slack.matches_of[again] = slack.matches_of["Bearer xoxp-of-the-owner"]
    slack_sea._save_token("xoxp-of-the-owner-again", workspace="learningsystems")
    slack.held = {again}
    slack.holding.clear()
    slack.released.clear()
    sections: list[dict[str, Any]] = []
    worker = threading.Thread(
        target=_channel_sections, args=("slack", since, 5, sections), daemon=True
    )
    worker.start()
    try:
        assert slack.holding.wait(30)
        being_read = list(sections)
    finally:
        slack.released.set()
        worker.join(30)
    assert not worker.is_alive()
    assert being_read == [
        default,
        {"name": "slack", "label": "Slack (learningsystems)", "messages": [],
         "error": "timed out"},
    ]
    assert sections == [default, zoo]
    slack.held = set()
    (slack_sea._slack_dir() / "zoo" / "token.json").unlink()
    slack.matches_of = {}
    assert [app["label"] for app in all_channel_messages(since, 5)] == [
        "Slack", "Slack (learningsystems)",
    ]


def test_a_reader_that_fails_is_reported_with_its_error_and_no_messages(slack: _Slack) -> None:
    slack_sea._save_token("xoxp-of-the-owner")
    slack.error = "invalid_auth " * 40
    sections: list[dict[str, Any]] = []
    channel_messages("slack", _now() - 3600, 5, sections)
    [answer] = sections
    assert (answer["name"], answer["label"], answer["messages"]) == ("slack", "Slack", [])
    # The exception's type and its text, which holds Slack's 520 characters on two lines,
    # as one line cut at 300: it becomes one line of the listing the model reads.
    assert answer["error"].startswith("SlackApiError: The request to the Slack API failed.")
    assert "invalid_auth invalid_auth" in answer["error"] and "\n" not in answer["error"]
    assert answer["error"].endswith("…") and 290 < len(answer["error"]) <= 300


def test_a_channel_without_a_reader_or_a_sign_in_is_left_out() -> None:
    since = _now() - 3600
    # Telegram is signed in, but its only read takes from the bot's update queue: no reader.
    telegram_sea._config.save({"bot_token": "123456:of-the-owner"})
    assert auth_status.channel_status("telegram")["authenticated"] is True
    sections: list[dict[str, Any]] = []
    channel_messages("telegram", since, 5, sections)
    # GitHub has a reader and no sign-in; a channel that cannot be imported is not connected.
    channel_messages("github", since, 5, sections)
    channel_messages("no_such_channel", since, 5, sections)
    _channel_sections("no_such_channel", since, 5, sections)
    assert sections == [] and all_channel_messages(since, 5) == []


def test_a_reader_is_looked_for_where_it_is_called() -> None:
    # The collector looks for a reader in the channel's module and calls it on the backend of
    # the channel's agent: the two agree for every installed channel.
    for name in available_channels():
        module, agent_cls = auth_status._channel_module(name)
        on_backend = callable(getattr(agent_cls()._backend, "recent_messages", None))
        assert _has_reader(module) == on_backend, name


def test_a_channel_that_answers_too_late_is_reported_as_timed_out(
    slack: _Slack, tmp_path: Path
) -> None:
    now = _now()
    since = now - 3600
    slack_sea._save_token("xoxp-of-the-owner")
    slack.matches = [_match(now - 10, "ship it")]
    session = _whatsapp(tmp_path / "bridge", [_row(now - 20, "Zoë", "ping")])
    in_time = all_channel_messages(since, 5)
    assert in_time == [
        {"name": "slack", "label": "Slack", "error": "",
         "messages": [_message(now - 10, "bo", "#dev", "ship it")]},
        {"name": "whatsapp", "label": "WhatsApp", "error": "",
         "messages": [_message(now - 20, "Zoë", "Family", "ping")]},
    ]
    # Slack keeps its answer back past the deadline: it is named as timed out, and WhatsApp
    # is read as before.
    slack.released.clear()
    try:
        late = _read_at_deadline(since, slack.holding, 1, timeout=1.0)
    finally:
        slack.released.set()
    assert late == [
        {"name": "slack", "label": "Slack", "messages": [], "error": "timed out"}, in_time[1],
    ]
    # A channel that is still being asked whether it is signed in at the deadline is left
    # out: WhatsApp's session database is locked, as by its bridge.
    with contextlib.closing(sqlite3.connect(session)) as bridge:
        bridge.execute("BEGIN EXCLUSIVE")
        locked = all_channel_messages(since, 5, timeout=0.3)
    assert "whatsapp" not in [app["name"] for app in locked]
    assert all_channel_messages(since, 5) == in_time


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs")
def test_channels_slow_to_look_up_their_sign_in_keep_no_other_from_being_read(
    tmp_path: Path, isolated_kiss_home: Path
) -> None:
    now = _now()
    since = now - 3600
    _whatsapp(tmp_path / "bridge", [_row(now - 20, "Zoë", "ping")])
    in_time = all_channel_messages(since, 5)
    assert in_time == [
        {"name": "whatsapp", "label": "WhatsApp", "error": "",
         "messages": [_message(now - 20, "Zoë", "Family", "ping")]},
    ]
    # Seven channels look up their sign-in past the deadline, in a pipe in which nothing
    # arrives: the test holds its writing end.  WhatsApp, the last to start, is read as
    # before: every channel has a worker of its own.
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    reading_end = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
    try:
        writing_end = os.open(pipe, os.O_WRONLY)
    finally:
        os.close(reading_end)
    held = [isolated_kiss_home / "third_party_agents" / file for file in _SIGN_IN_FILES]
    ready = threading.Event()
    ready.set()
    try:
        for file in held:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.symlink_to(pipe)
        # The deadline starts once only the readers held by the pipe are left: the seven
        # and Slack's, whose account with no name reads its token file.
        late = _read_at_deadline(since, ready, len(held), timeout=1.0)
    finally:
        # Renamed, the pipe is out of reach of a lookup that has not opened it yet: it
        # finds no sign-in.  The lookups that have are ended by _drain.
        try:
            pipe = pipe.rename(tmp_path / "unreachable")
        except OSError:
            # Still reachable: a late lookup is let through for as long as the process runs.
            threading.Thread(target=_let_through, args=(pipe,), daemon=True).start()
            raise
        finally:
            _drain(pipe, writing_end)
    assert late == in_time


def _let_through(pipe: Path) -> None:
    """Open and close a writing end of *pipe* for ever: a reader that opens it reads its end."""
    while True:
        with contextlib.suppress(OSError):  # ENXIO: no reader at the moment
            os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
        time.sleep(0.01)


def _drain(pipe: Path, writing_end: int) -> None:
    """Close the test's *writing_end* of *pipe* and wait until no lookup reads it."""
    os.close(writing_end)
    # The held lookups end, each having read nothing.  That close is the end of the
    # file for every reader on Linux.  On macOS it is for the reader that returns first
    # only: its return takes the mark off the pipe again (XNU fifo_read, "Clear EOF
    # indication after first such return"), and the others waited on, in worker threads
    # the interpreter waits for at its exit, so that the test run never ended.  A
    # writing end is therefore opened and closed again for as long as a reader holds
    # the pipe; with none left the open is refused with ENXIO.  Any other refusal, as
    # with no descriptor free for a moment, says nothing about the readers and is tried
    # again; for ten seconds, after which the test fails rather than hang.
    refusal: OSError | None = None
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
            refusal = None
        except OSError as error:
            if error.errno == errno.ENXIO:
                return
            refusal = error
        time.sleep(0.01)
    raise AssertionError("lookups still read the pipe") from refusal

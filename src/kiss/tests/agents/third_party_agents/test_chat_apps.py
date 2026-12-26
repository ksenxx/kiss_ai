# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the chat apps' conversations for the user's own chat page.

:mod:`kiss.agents.third_party_agents.chat_apps` is run as the daemon
runs it, through its real subprocess, and its functions are called on
real channel agents signed in inside the test's ``KISS_HOME``: Slack
with a stored user token, its Web API the stand-in workspace of
``test_slack_channel_backend`` (``KISS_SLACK_BASE_URL``, which the
subprocess inherits); WhatsApp with the SQLite databases of a paired
bridge; Telegram, which has no chat methods, with a bot token.  The
suite runs with Muse-auth off (``KISS_MUSE_AUTH=0`` in conftest); one
test switches it on, with the real credential daemon, whose policy asks
the user before every write.

Not covered: ``run`` answering a subprocess that passed its deadline
(60 seconds, a module constant; ``_run_module`` is shown to raise
``TimeoutExpired`` for a short one in ``test_recent_messages``), and
``main`` in-process, which ends in ``os._exit``; the subprocess runs it,
and its operations (``_answer``) are carried out in-process too.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.agent_dispatch import available_channels
from kiss.agents.sorcar.channel_workspace import use_workspace
from kiss.agents.third_party_agents import auth_status, channel_accounts, chat_apps
from kiss.agents.third_party_agents.muse_auth import client as muse_client
from kiss.agents.third_party_agents.slack import slack_sea
from kiss.agents.third_party_agents.telegram import telegram_sea
from kiss.tests.agents.third_party_agents.muse_test_utils import loopback_policy, set_policy
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingServer,
    recording_server,
)
from kiss.tests.agents.third_party_agents.test_recent_messages import _CHAT, _row, _whatsapp
from kiss.tests.agents.third_party_agents.test_slack_channel_backend import (
    _SINCE,
    _UNREADABLE,
    _WorkspaceHandler,
)
from kiss.tests.conftest import posix_only

_MODULE = "kiss.agents.third_party_agents.chat_apps"
# For the credential daemon of ``muse_env``: Slack's stand-in is an address of this machine.
MUSE_POLICY = loopback_policy("slack")

# The stand-in workspace's conversations, as the overview lists them.
_SLACK_CONVERSATIONS = [
    {"id": "G_TEAM", "name": "mpdm-ann--raj--ksen-1", "kind": "group", "where": "Acme",
     "time": _SINCE + 900},
    {"id": "D_ANN", "name": "Ann Lee", "kind": "direct", "where": "Acme", "time": _SINCE + 600},
    {"id": "C_DEV", "name": "#dev", "kind": "channel", "where": "Acme", "time": 0.0},
]
# Ann's direct messages, as the page gets them.
_ANN = [
    {"id": f"{_SINCE + 300:.6f}", "time": _SINCE + 300, "sender": "Ann Lee",
     "text": "Lunch at noon?", "mine": False},
    {"id": f"{_SINCE + 600:.6f}", "time": _SINCE + 600, "sender": "Koushik Sen",
     "text": "On it", "mine": True},
]


@pytest.fixture
def slack(monkeypatch: pytest.MonkeyPatch) -> Iterator[RecordingServer]:
    """Slack's stand-in workspace, which this process and its subprocesses call."""
    with recording_server(_WorkspaceHandler) as server:
        monkeypatch.setenv("KISS_SLACK_BASE_URL", server.base_url)
        yield server


def _whatsapp_entry(seconds: float) -> dict[str, Any]:
    """Return the overview's entry of the paired WhatsApp; its one chat was active at *seconds*."""
    return {
        "app": "whatsapp", "account": "", "label": "WhatsApp", "error": "",
        "conversations": [
            {"id": _CHAT, "name": "Family", "kind": "direct", "where": "", "time": seconds},
        ],
    }


def _posted(slack: RecordingServer) -> list[tuple[str, str]]:
    """Return the conversation and text of every ``chat.postMessage`` Slack was sent."""
    return [
        (call["body"]["channel"], call["body"]["text"])
        for call in slack.requests
        if call["path"].endswith("/chat.postMessage")
    ]


def test_the_subprocess_lists_reads_and_sends(slack: RecordingServer, tmp_path: Path) -> None:
    now = float(int(time.time()))
    # The owner is signed in to Slack and has paired WhatsApp; Telegram, signed in too, has
    # no chat methods and is left out.  The apps come in the order of their names.
    slack_sea._save_token("xoxp-user")
    _whatsapp(tmp_path / "bridge", [_row(now - 60, "Zoë", "Dinner at 7?")])
    telegram_sea._config.save({"bot_token": "123456:of-the-owner"})
    assert chat_apps.run("overview", "10") == {"apps": [
        {"app": "slack", "account": "default", "label": "Slack", "error": "",
         "conversations": _SLACK_CONVERSATIONS},
        _whatsapp_entry(0.0),
    ]}
    assert chat_apps.run("messages", "slack", "default", "D_ANN", "10") == {
        "messages": _ANN, "error": "",
    }
    # The text goes in the environment of the subprocess, and Slack gets it once.
    text = "Yes, at noon.\nA & B?"
    sent = chat_apps.run("send", "slack", "default", "D_ANN", text=text)
    assert sent["error"] == "" and sent["message"]["text"] == text
    assert sent["message"]["mine"] is True
    assert _posted(slack) == [("D_ANN", text)]
    # What the subprocess cannot carry out it says, and a nameless guest is told nothing.
    assert chat_apps.run("compose", "slack") == {"error": "unknown operation: compose slack"}
    nameless = subprocess.run(
        [sys.executable, "-m", _MODULE, "--guest", "overview", "5"],
        capture_output=True, timeout=300,
    )
    assert (nameless.returncode, nameless.stdout) == (1, b"")


def test_a_subprocess_that_dies_says_the_apps_could_not_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No interpreter starts from this PYTHONHOME: the subprocess prints nothing.
    monkeypatch.setenv("PYTHONHOME", os.devnull)
    assert chat_apps.run("overview", "5") == {"error": "The chat apps could not be read."}


def test_with_muse_auth_the_press_of_send_approves_one_write(
    muse_env: Path, slack: RecordingServer,
) -> None:
    slack_sea._save_token("xoxp-user")
    # Reads pass the Sentinel as they are; a write asks the user, and the send of the page
    # is that approval: one message goes out.
    assert chat_apps.messages("slack", "default", "D_ANN", 10) == {"messages": _ANN, "error": ""}
    sent = chat_apps.send("slack", "default", "D_ANN", "ship it")
    assert (sent["error"], sent["message"]["text"]) == ("", "ship it")
    assert _posted(slack) == [("D_ANN", "ship it")]
    # The approval was for that one request: a write of the agent's own is asked about again.
    with use_workspace("default"):
        backend = slack_sea.SlackAgent()._backend
        with pytest.raises(RuntimeError):
            backend.chat_send("D_ANN", "and this")
    assert _posted(slack) == [("D_ANN", "ship it")]
    # The approval of a send is its own: it leaves the user's grants to the agents they
    # were given for (a session's writes, one write), and the agent's write uses the
    # user's once grant, not the send's.
    service = channel_accounts.service("slack")
    session = muse_client.grant(service, "write", "session")
    assert chat_apps.send("slack", "default", "D_ANN", "again")["error"] == ""
    assert muse_client.revoke(service, "write", session) == 1
    muse_client.grant(service, "write", "once")
    assert chat_apps.send("slack", "default", "D_ANN", "and again")["error"] == ""
    with use_workspace("default"):
        backend = slack_sea.SlackAgent()._backend
        backend.chat_send("D_ANN", "the agent's")
        with pytest.raises(RuntimeError):
            backend.chat_send("D_ANN", "and this")
    # Two sends at once each go out on their own approval.
    with ThreadPoolExecutor(2) as pool:
        both = list(pool.map(partial(chat_apps.send, "slack", "default", "D_ANN"), "AB"))
    assert [b["error"] for b in both] == ["", ""]
    # A pinned approval serves no request that does not name it, and none after it expired.
    pinned = muse_client.grant(service, "write", "once", ttl=0.5, pinned=True)
    with use_workspace("default"):
        backend = slack_sea.SlackAgent()._backend
        with pytest.raises(RuntimeError):
            backend.chat_send("D_ANN", "not named")
        time.sleep(0.6)
        with muse_client.approving(pinned, "write"), pytest.raises(RuntimeError):
            backend.chat_send("D_ANN", "too late")
    # Where reads ask too, the reads of a send go out on the user's read grant: the
    # send's approval is for its write.
    set_policy(service, read="ask")
    muse_client.grant(service, "read", "perpetual")
    assert chat_apps.send("slack", "default", "D_ANN", "read too")["error"] == ""
    assert _posted(slack)[:4] == [
        ("D_ANN", "ship it"), ("D_ANN", "again"), ("D_ANN", "and again"), ("D_ANN", "the agent's"),
    ]
    assert sorted(_posted(slack)[4:6]) == [("D_ANN", "A"), ("D_ANN", "B")]
    assert _posted(slack)[6:] == [("D_ANN", "read too")]


def test_one_sign_in_under_two_names_is_listed_once_and_a_broken_account_says_why(
    slack: RecordingServer, tmp_path: Path,
) -> None:
    # One Slack sign-in under two names (a bot token sees the same conversations).
    slack_sea._save_token("xoxp-user")
    slack_sea._save_token("xoxb-bot", workspace="lab")
    session = _whatsapp(tmp_path / "bridge", [])
    # The message database of the bridge is not one: WhatsApp says so, Slack is unharmed.
    (session.parent / "messages.db").write_bytes(b"not a database" * 100)
    slack_entry = {"app": "slack", "account": "default", "label": "Slack", "error": "",
                   "conversations": _SLACK_CONVERSATIONS}
    assert chat_apps.overview(10) == {"apps": [
        slack_entry,
        {"app": "whatsapp", "account": "", "label": "WhatsApp", "conversations": [],
         "error": "file is not a database"},
    ]}
    # The limit holds for each account: at least one conversation.
    assert chat_apps.overview(0)["apps"][0]["conversations"] == _SLACK_CONVERSATIONS[:1]
    # Only the named workspace is signed in: it is shown under its name.
    (slack_sea._slack_dir() / "default" / "token.json").unlink()
    assert [(e["account"], e["label"]) for e in chat_apps.overview(5)["apps"]] == [
        ("lab", "Slack (lab)"), ("", "WhatsApp"),
    ]
    # A channel that cannot be built is not connected.
    entries: list[dict[str, Any]] = []
    chat_apps._app_overview("no_such_channel", 5, entries)
    chat_apps._account_overview("no_such_channel", "", 5, entries)
    assert entries == []


@posix_only("FIFO-blocked read")
def test_an_account_still_read_at_the_deadline_says_so(tmp_path: Path) -> None:
    # The bridge's message database is a pipe in which nothing arrives: its read waits.
    session = _whatsapp(tmp_path / "bridge", [])
    database = session.parent / "messages.db"
    database.unlink()
    os.mkfifo(database)
    try:
        assert chat_apps.overview(5, timeout=0.5) == {"apps": [
            {"app": "whatsapp", "account": "", "label": "WhatsApp", "conversations": [],
             "error": chat_apps.TIMED_OUT},
        ]}
    finally:
        # The waiting read gets an empty file and ends.
        os.close(os.open(database, os.O_WRONLY))


def test_reads_and_sends_that_cannot_be_carried_out_say_why(
    slack: RecordingServer, tmp_path: Path,
) -> None:
    slack_sea._save_token("xoxp-user")
    telegram_sea._config.save({"bot_token": "123456:of-the-owner"})
    nothing = {"messages": [], "error": chat_apps.UNKNOWN_APP}
    # An app that is not installed, and one without the chat methods.
    assert chat_apps.messages("no_such_channel", "", "C1", 5) == nothing
    assert chat_apps.messages("telegram", "", "C1", 5) == nothing
    # An account that is not one of the app's, and one that is not signed in.
    signed_out = {"messages": [], "error": chat_apps.NOT_SIGNED_IN}
    assert chat_apps.messages("slack", "zoo", "C_DEV", 5) == signed_out
    assert chat_apps.messages("whatsapp", "", _CHAT, 5) == signed_out
    assert chat_apps.overview(5)["apps"][1:] == []
    # The app's refusal, in its words.
    _UNREADABLE["C_GONE"] = "channel_not_found"
    try:
        assert chat_apps.messages("slack", "default", "C_GONE", 5) == {
            "messages": [], "error": "Slack said: channel_not_found",
        }
        refused = chat_apps.send("slack", "default", "C_GONE", "hello")
    finally:
        del _UNREADABLE["C_GONE"]
    assert refused == {"message": None, "error": "Slack said: channel_not_found"}
    # Nothing to send, or too much, is not sent; a message the app keeps no record of is
    # sent and not shown.
    assert chat_apps.send("slack", "default", "D_ANN", " \n ") == {
        "message": None, "error": chat_apps.EMPTY_TEXT,
    }
    too_long = "x" * (chat_apps.MAX_TEXT_CHARS + 1)
    assert chat_apps.send("slack", "default", "D_ANN", too_long) == {
        "message": None, "error": "A message has 4,000 characters at most.",
    }
    assert chat_apps.send("slack", "default", "C_NO_RECEIPT", "hi") == {
        "message": None, "error": "",
    }
    assert _posted(slack) == [("C_GONE", "hello"), ("C_NO_RECEIPT", "hi")]
    # The operations of the command line, carried out here: the text to send is in the
    # environment, and none is there.
    assert chat_apps._answer(["overview", "5"])["apps"][0]["label"] == "Slack"
    assert chat_apps._answer(["messages", "slack", "default", "D_ANN", "5"])["messages"] == _ANN
    assert chat_apps._answer(["send", "slack", "default", "D_ANN"]) == {
        "message": None, "error": chat_apps.EMPTY_TEXT,
    }
    assert chat_apps._answer([]) == {"error": "unknown operation: "}


def test_what_an_app_gives_is_clipped_and_ordered(tmp_path: Path) -> None:
    now = float(int(time.time()))
    # A clock ahead of ours, a long text, and a chat whose address is too long to be one.
    long_text = "word " * 1000
    session = _whatsapp(tmp_path / "bridge", [
        _row(now + 3600, "Zoë", long_text), _row(now - 60, "Bo", "first"),
    ])
    with sqlite3.connect(session.parent / "messages.db") as database:
        database.execute("INSERT INTO chats (jid, name) VALUES (?, ?)", ("9" * 401, "Odd"))
    [entry] = chat_apps.overview(5)["apps"]
    assert [c["id"] for c in entry["conversations"]] == [_CHAT]
    found = chat_apps.messages("whatsapp", "", _CHAT, 5)["messages"]
    assert [m["text"][:5] for m in found] == ["first", "word "]
    assert found[1]["time"] <= time.time() and found[1]["time"] > now - 60
    assert len(found[1]["text"]) == chat_apps.MAX_TEXT_CHARS and found[1]["text"][-1] == "…"
    # The newest only, when fewer are asked for.
    assert [m["text"][:5] for m in chat_apps.messages("whatsapp", "", _CHAT, 1)["messages"]] == [
        "word ",
    ]


def test_the_chat_methods_are_looked_for_where_they_are_called() -> None:
    # The overview looks for the chat methods in the channel's module and calls them on the
    # backend of the channel's agent: the two agree for every installed channel.
    for name in available_channels():
        module, agent_cls = auth_status._channel_module(name)
        backend = agent_cls()._backend
        on_backend = all(callable(getattr(backend, m, None)) for m in chat_apps._METHODS)
        assert chat_apps._has_chat(module) == on_backend, name
    chatty = [
        n for n in available_channels() if chat_apps._has_chat(auth_status._channel_module(n)[0])
    ]
    assert chatty == sorted(
        ["discord", "googlechat", "matrix", "mattermost", "msteams", "slack", "whatsapp"],
        key=available_channels().index,
    )

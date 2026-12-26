# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for whatsapp_sea — no mocks or test doubles.

The agent wraps the lharries/whatsapp-mcp Go bridge (QR-paired personal
WhatsApp).  These tests exercise the real code paths end to end:

- SQLite-backed tools run against a real ``messages.db`` created with the
  bridge's exact schema.
- REST-backed tools (send, download) run against a real local HTTP server
  that speaks the bridge's ``/api/send`` / ``/api/download`` protocol
  (POST-only, 405 on GET — exactly like Go's http mux).
- QR pairing helpers run against real bridge-log text (the half-block
  qrterminal format captured from a live bridge run).

Building and launching the actual Go bridge requires a Go toolchain, the
whatsmeow module from the network (``go get go.mau.fi/whatsmeow@latest``)
and WhatsApp's servers, so the launch, stop and rebuild steps run real
processes that stand in for them: a shell script (or, where the whole
command must be the binary, a copy of ``cat``) in the bridge binary's
place and a ``go`` script first on ``PATH``.  These are POSIX programs:
the tests that use them are skipped elsewhere (``posix_only``).

Not reachable without test doubles, and so not covered: a launch whose
record cannot be written (a full disk), which ends the bridge it has just
started; a stop signal the OS refuses (a bridge of another user) or that
finds the bridge gone between the look and the signal; a bridge another
agent stops or replaces within the first seconds of its start.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import pytest
import requests

from kiss.agents.third_party_agents import auth_status
from kiss.agents.third_party_agents._channel_agent_utils import config_file_lock
from kiss.agents.third_party_agents.whatsapp import whatsapp_sea
from kiss.agents.third_party_agents.whatsapp.whatsapp_sea import (
    WhatsAppAgent,
    WhatsAppChannelBackend,
    _bridge_log_path,
    _bridge_pid_path,
    _config,
    _extract_last_qr,
    _is_qr_line,
    _page_bounds,
    _qr_html_path,
    _record_bridge,
    _rest_recipient,
    _to_jid,
    _write_qr_html,
)
from kiss.core.processes import popen_process_group, process_identity, terminate_process_group
from kiss.tests.agents.third_party_agents.channel_agent_registry import EXPECTED_AUTH_TOOLS
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    auth_tools,
    recorded_sleeps,
    wait_until,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    JsonWebhookHandler,
    JsonWebhookServer,
    recording_server,
)
from kiss.tests.agents.third_party_agents.whatsapp_bridge import bridge_server, make_messages_db
from kiss.tests.conftest import is_root
from kiss.tests.server.pause import Pause, Pauses, on_thread

# ----------------------------------------------------------------------
# Fixtures and helpers
# ----------------------------------------------------------------------

_ALICE = "14155550001@s.whatsapp.net"
_BOB = "14155550002@s.whatsapp.net"
_GROUP = "120363000000000001@g.us"


class _NotTheBridgeHandler(JsonWebhookHandler):
    """Some other service on the bridge port: answers GET with the canned status."""

    def do_GET(self) -> None:  # noqa: N802
        server = cast(JsonWebhookServer, self.server)
        self.record()
        self._json(server.response_status, server.response_body)


def _touch_until(path: Path, stop: threading.Event) -> None:
    """Set the times of *path* over and over until *stop* is set, as another program might."""
    while not stop.is_set():
        os.utime(path)


def _make_db(repo_dir: Path) -> Path:
    """Create a messages.db with the bridge's schema and sample data."""
    chats = [
        (_ALICE, "Alice", "2026-09-10 10:00:03+00:00"),
        (_BOB, "Bob", "2026-09-10 09:00:00+00:00"),
        (_GROUP, "Family Group", "2026-09-10 11:00:00+00:00"),
    ]
    messages = [
        ("m1", _ALICE, _ALICE, "hi there", "2026-09-10 10:00:01+00:00", 0, ""),
        ("m2", _ALICE, "me", "hello alice", "2026-09-10 10:00:02+00:00", 1, ""),
        ("m3", _ALICE, _ALICE, "photo for you", "2026-09-10 10:00:03+00:00", 0, "image"),
        ("m4", _BOB, _BOB, "lunch tomorrow?", "2026-09-10 09:00:00+00:00", 0, ""),
        ("m5", _GROUP, _ALICE, "group ping", "2026-09-10 11:00:00+00:00", 0, ""),
        ("m6", _BOB, _BOB, "", "2026-09-10 09:30:00+00:00", 0, "audio"),
    ]
    return make_messages_db(repo_dir, chats, messages)


def _make_paired_session(repo_dir: Path, paired: bool = True) -> Path:
    """Create a whatsmeow session DB; *paired* adds a device row.

    The bridge creates ``store/whatsapp.db`` before the QR is ever
    scanned, so pairing is a row in ``whatsmeow_device``, not the file.
    """
    store = repo_dir / "whatsapp-bridge" / "store"
    store.mkdir(parents=True, exist_ok=True)
    db = store / "whatsapp.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE IF NOT EXISTS whatsmeow_device (jid TEXT PRIMARY KEY)")
    if paired:
        conn.execute(
            "INSERT OR REPLACE INTO whatsmeow_device (jid) "
            "VALUES ('14155550000.0:1@s.whatsapp.net')"
        )
    conn.commit()
    conn.close()
    return db


# A genuine qrterminal.GenerateHalfBlock-shaped block (charset {█ ▀ ▄ space}).
_QR_BLOCK = "\n".join(
    ["█" * 69] * 2
    + ["████ ▄▄▄▄▄ ██▀ ▄▄█ ▀▄▄ ▄█▄▄▄▄ ▀█▄█▄▄▄▀ █▄ ▀ █▀▀█ █ ▄▄▄▄▄ ████".ljust(69, "█")] * 30
    + ["█" * 69]
    + ["▀" * 69]
)

_BRIDGE_LOG_WITH_QR = (
    "14:59:03.322\x1b[36m [Client INFO] Starting WhatsApp client...\x1b[0m\n"
    "\nScan this QR code with your WhatsApp app:\n" + _QR_BLOCK + "\n"
    "14:59:05.414\x1b[36m [Client INFO] waiting\x1b[0m\n"
)


# Config, bridge log/PID and QR page all live under KISS_HOME, which is
# a fresh directory per test.
pytestmark = pytest.mark.usefixtures("isolated_kiss_home")

# The stand-ins of the bridge and of ``go`` are shell scripts and POSIX programs.
posix_only = pytest.mark.skipif(os.name != "posix", reason="the stand-ins are POSIX programs")


def _fake_bridge(repo: Path, body: str = 'echo "Connected to WhatsApp!"\nsleep 60') -> Path:
    """Put a script in the place of the built bridge of the clone *repo*.

    Each launch appends its PID to the returned file, then runs *body*.
    """
    binary = repo / "whatsapp-bridge" / "kiss-whatsapp-bridge"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text(f'#!/bin/sh\necho $$ >> "$0.launches"\n{body}\n', encoding="utf-8")
    binary.chmod(0o755)
    return binary.with_name(binary.name + ".launches")


# A process of its own ``KISS_HOME`` that rebuilds the clone ``argv[1]``; it makes the file
# ``argv[2]`` when it asks for the lock of the clone's setup.
_REBUILD = (
    "import sys\n"
    "from pathlib import Path\n"
    "from kiss.agents.third_party_agents._channel_agent_utils import config_file_lock\n"
    "from kiss.agents.third_party_agents.whatsapp.whatsapp_sea import WhatsAppAgent\n"
    "from kiss.tests.server.pause import Pause\n"
    "clone = Path(sys.argv[1]).resolve()\n"
    "def asks(frame_locals):\n"
    "    if frame_locals.get('path') == clone:\n"
    "        open(sys.argv[2], 'w').close()\n"
    "    return False\n"
    "tools = {tool.__name__: tool for tool in WhatsAppAgent()._get_auth_tools()}\n"
    "with Pause(config_file_lock.__wrapped__.__code__, asks):\n"
    "    print(tools['authenticate_whatsapp'](repo_dir=sys.argv[1], rebuild=True))\n"
)


def _asks_for_lifecycle_on(
    thread: threading.Thread, asked: threading.Event, frame_locals: dict[str, Any]
) -> bool:
    """Note *thread*'s call for the bridge lifecycle lock: a *matching* of :class:`Pause`."""
    if threading.current_thread() is thread and frame_locals.get("path") == _bridge_pid_path():
        asked.set()
    return False


@contextlib.contextmanager
def _asking_for_the_lifecycle(thread: threading.Thread, pause: Pause) -> Iterator[threading.Event]:
    """Install *pause* and yield an event set once *thread* asks for the lifecycle lock.

    The call is noted as it enters ``config_file_lock``, before it waits:
    the test sees the competitor at the lock *pause*'s thread holds
    instead of timing it.  Leaving the block releases *pause*.
    """
    asked = threading.Event()
    lock_code = config_file_lock.__wrapped__.__code__  # type: ignore[attr-defined]
    noting = Pause(lock_code, functools.partial(_asks_for_lifecycle_on, thread, asked))
    with Pauses(pause, noting):
        yield asked


@pytest.fixture()
def launches(tmp_path: Path) -> Iterator[Path]:
    """The launch list of a stand-in bridge in ``tmp_path``; what still runs of it is killed after.

    A listed PID is killed only while its process still runs the stand-in of this
    test: a launch that has exited leaves a number that may be another program's.
    """
    if os.name != "posix":
        pytest.skip("the stand-in bridge is a shell script")
    path = _fake_bridge(tmp_path)
    yield path
    binary = str(path.with_suffix("").resolve())  # as the agent launches it
    for pid in path.read_text(encoding="utf-8").split() if path.exists() else []:
        if binary in (process_identity(int(pid)) or ""):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(int(pid), signal.SIGKILL)


@pytest.fixture()
def db_backend(tmp_path: Path) -> WhatsAppChannelBackend:
    """Backend with a real populated messages.db under tmp_path."""
    _make_db(tmp_path)
    return WhatsAppChannelBackend(repo_dir=str(tmp_path))


# ----------------------------------------------------------------------
# Recipient normalization
# ----------------------------------------------------------------------


class TestRecipientNormalization:
    def test_to_jid_passes_jids_through(self) -> None:
        assert _to_jid(_GROUP) == _GROUP
        assert _to_jid(" 123@s.whatsapp.net ") == "123@s.whatsapp.net"

    def test_to_jid_normalizes_phone_numbers(self) -> None:
        assert _to_jid("+1 (415) 555-0001") == "14155550001@s.whatsapp.net"

    def test_rest_recipient_strips_symbols(self) -> None:
        assert _rest_recipient("+1 415-555.0001") == "14155550001"
        assert _rest_recipient(_GROUP) == _GROUP


# ----------------------------------------------------------------------
# QR extraction and rendering
# ----------------------------------------------------------------------


class TestQRExtraction:
    def test_is_qr_line(self) -> None:
        assert _is_qr_line("█" * 30)
        assert _is_qr_line("████ ▄▄▄▄▄ █▀▄ ▀▄▄ ▄█▄▄▄▄ ████")
        assert not _is_qr_line("█" * 10)  # too short
        assert not _is_qr_line(" " * 30)  # no block glyph at all
        assert not _is_qr_line("14:59:03 [Client INFO] Starting...")

    def test_extract_last_qr_from_real_log(self) -> None:
        qr = _extract_last_qr(_BRIDGE_LOG_WITH_QR)
        assert qr == _QR_BLOCK

    def test_extract_last_qr_returns_latest_block(self) -> None:
        older = "\n".join(["▄" * 40] * 12)
        log = f"noise\n{older}\nrotating...\n{_QR_BLOCK}\ntail"
        assert _extract_last_qr(log) == _QR_BLOCK

    def test_extract_ignores_short_blocks(self) -> None:
        log = "line\n" + "\n".join(["█" * 40] * 3) + "\nline"
        assert _extract_last_qr(log) == ""

    def test_extract_from_empty_log(self) -> None:
        assert _extract_last_qr("") == ""

    def test_write_qr_html_renders_black_on_white_glyphs(self) -> None:
        page = _write_qr_html(_QR_BLOCK)
        html = page.read_text(encoding="utf-8")
        assert _QR_BLOCK in html
        assert "background:#000" in html and "color:#fff" in html
        assert "Linked devices" in html
        assert "http-equiv='refresh'" in html
        # A rewrite replaces the page whole: a reload that opened it before reads the old page.
        # Windows refuses to replace a file a reader holds open, so it only rewrites.
        if os.name == "posix":
            with page.open(encoding="utf-8") as reload:
                _write_qr_html("another code")
                assert reload.read() == html
        else:
            _write_qr_html("another code")
        assert "another code" in page.read_text(encoding="utf-8")


# ----------------------------------------------------------------------
# SQLite-backed tools (real messages.db, bridge schema)
# ----------------------------------------------------------------------


class TestDatabaseTools:
    def test_search_contacts_excludes_groups(self, db_backend: WhatsAppChannelBackend) -> None:
        data = json.loads(db_backend.search_whatsapp_contacts("alice"))
        assert data["ok"] is True
        assert [c["name"] for c in data["contacts"]] == ["Alice"]
        assert data["contacts"][0]["phone_number"] == "14155550001"
        everyone = json.loads(db_backend.search_whatsapp_contacts(""))
        assert {c["name"] for c in everyone["contacts"]} == {"Alice", "Bob"}

    def test_list_chats_sorted_by_last_active(self, db_backend: WhatsAppChannelBackend) -> None:
        data = json.loads(db_backend.list_whatsapp_chats())
        assert data["ok"] is True
        assert [c["name"] for c in data["chats"]] == ["Family Group", "Alice", "Bob"]
        assert data["chats"][1]["last_message"] == "photo for you"

    def test_list_chats_by_name_without_last_message(
        self, db_backend: WhatsAppChannelBackend
    ) -> None:
        data = json.loads(
            db_backend.list_whatsapp_chats(include_last_message=False, sort_by="name")
        )
        assert [c["name"] for c in data["chats"]] == ["Alice", "Bob", "Family Group"]
        assert "last_message" not in data["chats"][0]

    def test_list_chats_query_filter_and_pagination(
        self, db_backend: WhatsAppChannelBackend
    ) -> None:
        data = json.loads(db_backend.list_whatsapp_chats(query="bob"))
        assert [c["name"] for c in data["chats"]] == ["Bob"]
        page2 = json.loads(db_backend.list_whatsapp_chats(limit=1, page=1))
        assert [c["name"] for c in page2["chats"]] == ["Alice"]

    def test_get_chat(self, db_backend: WhatsAppChannelBackend) -> None:
        data = json.loads(db_backend.get_whatsapp_chat(_GROUP))
        assert data["ok"] is True and data["chat"]["name"] == "Family Group"
        missing = json.loads(db_backend.get_whatsapp_chat("nope@g.us"))
        assert missing["ok"] is False

    def test_get_direct_chat_by_contact(self, db_backend: WhatsAppChannelBackend) -> None:
        data = json.loads(db_backend.get_whatsapp_direct_chat_by_contact("+1-415-555-0002"))
        assert data["ok"] is True and data["chat"]["name"] == "Bob"
        missing = json.loads(db_backend.get_whatsapp_direct_chat_by_contact("99999"))
        assert missing["ok"] is False

    def test_direct_chat_is_found_by_the_whole_number(self, tmp_path: Path) -> None:
        """A number that only contains the digits asked for is another contact's."""
        stamp = "2026-09-10 10:00:00+00:00"
        chats = [("15550@s.whatsapp.net", "Longer", stamp), ("555@s.whatsapp.net", "Exact", stamp)]
        make_messages_db(tmp_path, chats, [])
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path))
        found = json.loads(backend.get_whatsapp_direct_chat_by_contact("555"))
        assert found["ok"] is True and found["chat"]["name"] == "Exact"
        for not_a_number in ("", "abc"):
            answer = json.loads(backend.get_whatsapp_direct_chat_by_contact(not_a_number))
            assert answer["ok"] is False and "Not a phone number" in answer["error"]

    def test_negative_page_sizes_are_refused_and_large_ones_bounded(
        self, db_backend: WhatsAppChannelBackend
    ) -> None:
        """SQLite reads ``LIMIT -1`` as no limit: the whole table would be fetched."""
        for answer in (
            db_backend.list_whatsapp_chats(limit=-1),
            db_backend.list_whatsapp_messages(page=-1),
            db_backend.get_whatsapp_contact_chats(_ALICE, limit=-1),
            db_backend.get_whatsapp_message_context("m2", after=-1),
        ):
            assert json.loads(answer) == {
                "ok": False,
                "error": "A row count or page number must not be negative.",
            }
        # The cap itself: an answer is cut to 8000 characters long before 200 rows show.
        assert _page_bounds(10**6, 2) == (200, 400)

    @pytest.mark.parametrize(
        "name",
        [
            "a#b",
            "a%41b",
            pytest.param(
                "a?b",
                marks=pytest.mark.skipif(
                    os.name == "nt", reason="'?' is illegal in NTFS file names"
                ),
            ),
        ],
    )
    def test_clone_folder_named_with_uri_characters(self, tmp_path: Path, name: str) -> None:
        """The databases of such a clone are read, and no other file is opened or created."""
        repo = tmp_path / "clones" / name
        _make_db(repo)
        _make_paired_session(repo)
        backend = WhatsAppChannelBackend(repo_dir=str(repo))
        assert backend._is_paired() is True
        assert json.loads(backend.search_whatsapp_contacts("Alice"))["ok"] is True
        assert list(repo.parent.iterdir()) == [repo]

    def test_get_contact_chats(self, db_backend: WhatsAppChannelBackend) -> None:
        data = json.loads(db_backend.get_whatsapp_contact_chats(_ALICE))
        names = [c["name"] for c in data["chats"]]
        assert names == ["Family Group", "Alice"]

    def test_get_last_interaction(self, db_backend: WhatsAppChannelBackend) -> None:
        data = json.loads(db_backend.get_whatsapp_last_interaction(_ALICE))
        assert data["ok"] is True
        assert data["message"]["content"] == "group ping"
        missing = json.loads(db_backend.get_whatsapp_last_interaction("0@s.whatsapp.net"))
        assert missing["ok"] is False

    def test_list_messages_filters(self, db_backend: WhatsAppChannelBackend) -> None:
        by_chat = json.loads(db_backend.list_whatsapp_messages(chat_jid=_ALICE))
        assert [m["id"] for m in by_chat["messages"]] == ["m3", "m2", "m1"]
        by_query = json.loads(db_backend.list_whatsapp_messages(query="LUNCH"))
        assert [m["id"] for m in by_query["messages"]] == ["m4"]
        by_sender = json.loads(db_backend.list_whatsapp_messages(sender_phone_number="14155550001"))
        assert {m["id"] for m in by_sender["messages"]} == {"m1", "m3", "m5"}
        windowed = json.loads(
            db_backend.list_whatsapp_messages(
                after="2026-09-10 10:00:01+00:00", before="2026-09-10 10:00:03+00:00"
            )
        )
        assert [m["id"] for m in windowed["messages"]] == ["m2"]
        paged = json.loads(db_backend.list_whatsapp_messages(chat_jid=_ALICE, limit=1, page=1))
        assert [m["id"] for m in paged["messages"]] == ["m2"]
        t_form = json.loads(db_backend.list_whatsapp_messages(after="2026-09-10T10:00:01+00:00"))
        assert {m["id"] for m in t_form["messages"]} == {"m2", "m3", "m5"}
        bad = json.loads(db_backend.list_whatsapp_messages(after="not-a-date"))
        assert bad["ok"] is False and "Invalid date" in bad["error"]

    def test_list_messages_sender_matches_both_stored_forms(
        self, db_backend: WhatsAppChannelBackend
    ) -> None:
        # Live events store bare digits; history sync stores full JIDs.
        conn = sqlite3.connect(db_backend.messages_db)
        conn.execute(
            "INSERT INTO messages (id, chat_jid, sender, content, timestamp,"
            " is_from_me, media_type) VALUES ('m7', ?, '14155550001', 'live form',"
            " '2026-09-10 12:00:00+00:00', 0, '')",
            (_GROUP,),
        )
        conn.commit()
        conn.close()
        data = json.loads(
            db_backend.list_whatsapp_messages(sender_phone_number="+1 (415) 555-0001")
        )
        assert {m["id"] for m in data["messages"]} == {"m1", "m3", "m5", "m7"}
        by_jid = json.loads(db_backend.list_whatsapp_messages(sender_phone_number=_ALICE))
        assert {m["id"] for m in by_jid["messages"]} == {"m1", "m3", "m5", "m7"}

    def test_long_results_stay_valid_json(self, db_backend: WhatsAppChannelBackend) -> None:
        conn = sqlite3.connect(db_backend.messages_db)
        for i in range(40):
            conn.execute(
                "INSERT INTO messages (id, chat_jid, sender, content, timestamp,"
                " is_from_me, media_type) VALUES (?, ?, ?, ?, ?, 0, '')",
                (f"big{i}", _ALICE, _ALICE, "x" * 3000, f"2026-09-11 00:00:{i:02d}+00:00"),
            )
        conn.commit()
        conn.close()
        text = db_backend.list_whatsapp_messages(chat_jid=_ALICE, limit=40)
        data = json.loads(text)  # must never be truncated mid-token
        assert data["ok"] is True and data.get("truncated") is True
        assert all(len(m["content"]) <= 2020 for m in data["messages"])

    def test_get_message_context(self, db_backend: WhatsAppChannelBackend) -> None:
        data = json.loads(db_backend.get_whatsapp_message_context("m2"))
        assert data["ok"] is True
        assert data["message"]["id"] == "m2"
        assert [m["id"] for m in data["before"]] == ["m1"]
        assert [m["id"] for m in data["after"]] == ["m3"]
        missing = json.loads(db_backend.get_whatsapp_message_context("zzz"))
        assert missing["ok"] is False

    def test_reads_order_by_instant_across_utc_offsets(self, tmp_path: Path) -> None:
        """The bridge stores local time with its offset: the tools order by the instant.

        As text every time below sorts the other way round from its instant.
        """
        rows = [
            ("old", _ALICE, _ALICE, "09:50 UTC", "2026-09-10 15:50:00+06:00", 0, ""),
            ("new", _ALICE, _ALICE, "10:15 UTC", "2026-09-10 15:45:00+05:30", 0, ""),
            ("g", _GROUP, _ALICE, "10:40 UTC", "2026-09-10 10:40:00+00:00", 0, ""),
        ]
        chats = [
            (_ALICE, "Alice", "2026-09-10 15:45:00+05:30"),
            (_GROUP, "Family", "2026-09-10 10:40:00+00:00"),
        ]
        make_messages_db(tmp_path, chats, rows)
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path))
        listed = json.loads(backend.list_whatsapp_chats())["chats"]
        assert [(c["name"], c["last_message"]) for c in listed] == [
            ("Family", "10:40 UTC"),
            ("Alice", "10:15 UTC"),
        ]
        contact_chats = json.loads(backend.get_whatsapp_contact_chats(_ALICE))["chats"]
        assert [c["name"] for c in contact_chats] == ["Family", "Alice"]
        last = json.loads(backend.get_whatsapp_last_interaction(_ALICE))["message"]
        assert last["id"] == "g"
        messages = json.loads(backend.list_whatsapp_messages(chat_jid=_ALICE))["messages"]
        assert [m["id"] for m in messages] == ["new", "old"]
        context = json.loads(backend.get_whatsapp_message_context("old"))
        assert [m["id"] for m in context["after"]] == ["new"] and context["before"] == []
        context = json.loads(backend.get_whatsapp_message_context("new"))
        assert [m["id"] for m in context["before"]] == ["old"] and context["after"] == []

    def test_missing_db_reports_pairing_needed(self, tmp_path: Path) -> None:
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path / "empty"))
        data = json.loads(backend.search_whatsapp_contacts("x"))
        assert data["ok"] is False
        assert "Pair WhatsApp" in data["error"]


# ----------------------------------------------------------------------
# Channel protocol: poll, send, is_from_bot, connect
# ----------------------------------------------------------------------


class TestChannelProtocol:
    def test_poll_all_messages_and_cursor(self, db_backend: WhatsAppChannelBackend) -> None:
        messages, cursor = db_backend.poll_messages("", "", limit=10)
        assert [m["id"] for m in messages] == ["m4", "m6", "m1", "m2", "m3", "m5"]
        # The cursor names the newest row by its time, id and rowid (its arrival
        # number), so rows sharing the newest time are told apart on the next poll.
        assert cursor == "2026-09-10 11:00:00+00:00|m5|5"

    def test_poll_filters_by_channel_and_advances_cursor(
        self, db_backend: WhatsAppChannelBackend
    ) -> None:
        messages, cursor = db_backend.poll_messages("+1 415 555 0001", "", limit=10)
        assert [m["id"] for m in messages] == ["m1", "m2", "m3"]
        # ``user`` is each row's sender, not the chat JID (m2 is the bot's own "me" row).
        assert [m["user"] for m in messages] == [_ALICE, "me", _ALICE]
        assert cursor == "2026-09-10 10:00:03+00:00|m3|3"
        newer, cursor2 = db_backend.poll_messages(_ALICE, cursor, limit=10)
        assert newer == [] and cursor2 == cursor
        # Cursors of earlier versions, a bare timestamp or ``<timestamp>|<id>``,
        # still mean "newer than this time" or "than this message".
        for legacy in ("2026-09-10 10:00:01+00:00", "2026-09-10 10:00:01+00:00|m1"):
            some, _ = db_backend.poll_messages(_ALICE, legacy, limit=10)
            assert [m["id"] for m in some] == ["m2", "m3"]

    def test_poll_respects_limit_and_media_placeholder(
        self, db_backend: WhatsAppChannelBackend
    ) -> None:
        messages, _ = db_backend.poll_messages(_ALICE, "", limit=1)
        assert len(messages) == 1
        assert messages[0]["id"] == "m3"
        assert messages[0]["text"] == "photo for you"
        media_only, _ = db_backend.poll_messages(_BOB, "", limit=1)
        assert media_only[0]["id"] == "m6"
        assert media_only[0]["text"] == "[audio message]"

    def test_poll_burst_larger_than_limit_is_lossless(self, tmp_path: Path) -> None:
        # 4 unseen messages, two of them sharing one timestamp, polled 1 at
        # a time: each tick must deliver the OLDEST unseen message, and a
        # page that ends inside a timestamp resumes after the delivered id
        # instead of skipping its siblings.
        rows = [
            ("m1", _ALICE, _ALICE, "one", "2026-09-10 10:00:01+00:00", 0, ""),
            ("m2a", _ALICE, _ALICE, "two-a", "2026-09-10 10:00:02+00:00", 0, ""),
            ("m2b", _ALICE, _ALICE, "two-b", "2026-09-10 10:00:02+00:00", 0, ""),
            ("m3", _ALICE, _ALICE, "three", "2026-09-10 10:00:03+00:00", 0, ""),
        ]
        make_messages_db(tmp_path, [(_ALICE, "Alice", "2026-09-10 10:00:03+00:00")], rows)
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path))
        cursor = "2026-09-10 09:59:59+00:00"
        seen = []
        for _ in range(4):
            messages, cursor = backend.poll_messages(_ALICE, cursor, limit=1)
            seen += [m["id"] for m in messages]
        assert seen == ["m1", "m2a", "m2b", "m3"]
        rest, same = backend.poll_messages(_ALICE, cursor, limit=1)
        assert rest == [] and same == cursor

    def test_first_poll_leaves_the_cursor_past_every_delivered_tie(self, tmp_path: Path) -> None:
        """Messages of one timestamp, more than a poll takes: each is delivered once."""
        stamp = "2026-09-10 10:00:00+00:00"
        rows = [(name, _ALICE, _ALICE, name, stamp, 0, "") for name in "abcde"]
        make_messages_db(tmp_path, [(_ALICE, "Alice", stamp)], rows)
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path))
        first, cursor = backend.poll_messages("", "0", limit=3)
        second, cursor = backend.poll_messages("", cursor, limit=3)
        assert [m["id"] for m in first + second] == list("abcde")
        assert cursor == f"{stamp}|e|5"

    def test_poll_delivers_what_is_stored_after_it_by_instant_and_arrival(
        self, tmp_path: Path
    ) -> None:
        """A message stored after a poll is delivered by the next, whatever its text or id.

        The bridge stores local time with its offset, so a later message can
        sort below the cursor as text; and WhatsApp ids are random, so a
        later message of the cursor's second can have the smaller id.
        """
        db = make_messages_db(
            tmp_path,
            [(_ALICE, "Alice", None)],
            [("F0AAA", _ALICE, _ALICE, "09:50 UTC", "2026-09-10 15:50:00+06:00", 0, "")],
        )
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path))
        _, cursor = backend.poll_messages(_ALICE, "", limit=10)
        later = [
            ("3EBBB", "09:50 UTC, stored second", "2026-09-10 09:50:00+00:00"),
            ("0NEW", "10:15 UTC", "2026-09-10 10:15:00+00:00"),
        ]
        with contextlib.closing(sqlite3.connect(db)) as conn, conn:
            conn.executemany(
                "INSERT INTO messages (id, chat_jid, sender, content, timestamp, is_from_me,"
                " media_type) VALUES (?, ?, ?, ?, ?, 0, '')",
                [(msg_id, _ALICE, _ALICE, text, stamp) for msg_id, text, stamp in later],
            )
        first, cursor = backend.poll_messages(_ALICE, cursor, limit=1)
        second, cursor = backend.poll_messages(_ALICE, cursor, limit=1)
        assert [m["id"] for m in first + second] == ["3EBBB", "0NEW"]
        assert backend.poll_messages(_ALICE, cursor, limit=10) == ([], cursor)
        # The first poll of a monitor takes the newest messages by their instant.
        newest, _ = backend.poll_messages(_ALICE, "0", limit=1)
        assert [m["id"] for m in newest] == ["0NEW"]
        # A bare-timestamp cursor compares instants too.
        since, _ = backend.poll_messages(_ALICE, "2026-09-10 16:00:00+06:00", limit=10)
        assert [m["id"] for m in since] == ["0NEW"]

    def test_poll_without_db_returns_empty(self, tmp_path: Path) -> None:
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path / "none"))
        assert backend.poll_messages("x", "1", limit=5) == ([], "1")

    def test_is_from_bot_uses_is_from_me(self, db_backend: WhatsAppChannelBackend) -> None:
        messages, _ = db_backend.poll_messages(_ALICE, "", limit=10)
        flags = {m["id"]: db_backend.is_from_bot(m) for m in messages}
        assert flags == {"m1": False, "m2": True, "m3": False}

    def test_send_message_posts_to_bridge(self, tmp_path: Path) -> None:
        with bridge_server({"success": True, "message": "sent"}) as server:
            port = server.server_address[1]
            backend = WhatsAppChannelBackend(repo_dir=str(tmp_path), bridge_port=port)
            backend.send_message("+1 (415) 555-0001", "hello")
            assert len(server.requests) == 1
            request = server.requests[0]
            assert (request["method"], request["path"]) == ("POST", "/api/send")
            assert request["json"] == {"recipient": "14155550001", "message": "hello"}

    def test_send_message_raises_on_bridge_error(self, tmp_path: Path) -> None:
        with bridge_server({"success": False, "message": "not on WhatsApp"}) as server:
            port = server.server_address[1]
            backend = WhatsAppChannelBackend(repo_dir=str(tmp_path), bridge_port=port)
            with pytest.raises(RuntimeError, match="not on WhatsApp"):
                backend.send_message("14155550001", "hello")

    def test_send_message_raises_when_bridge_down(self, tmp_path: Path, refusing_port: int) -> None:
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path), bridge_port=refusing_port)
        with pytest.raises(RuntimeError, match="start_whatsapp_bridge"):
            backend.send_message("14155550001", "hello")

    def test_connect_unpaired(self, tmp_path: Path, refusing_port: int) -> None:
        _config.save({"repo_dir": str(tmp_path / "nowhere"), "bridge_port": str(refusing_port)})
        backend = WhatsAppChannelBackend()
        assert backend.connect() is False
        assert "not paired" in backend.connection_info

    def test_connect_paired_but_bridge_down(self, tmp_path: Path, refusing_port: int) -> None:
        _make_db(tmp_path)
        _make_paired_session(tmp_path)
        _config.save({"repo_dir": str(tmp_path), "bridge_port": str(refusing_port)})
        backend = WhatsAppChannelBackend()
        assert backend.connect() is False
        assert "not running" in backend.connection_info

    def test_connect_paired_and_running(self, tmp_path: Path) -> None:
        _make_db(tmp_path)
        _make_paired_session(tmp_path)
        with bridge_server({"success": True, "message": ""}) as server:
            _config.save({"repo_dir": str(tmp_path), "bridge_port": str(server.server_address[1])})
            backend = WhatsAppChannelBackend()
            assert backend.connect() is True
            assert "connected" in backend.connection_info

    def test_connect_ignores_invalid_port_config(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path / "nowhere"), "bridge_port": "abc"})
        backend = WhatsAppChannelBackend()
        assert backend.connect() is False  # unpaired; invalid port only logs


# ----------------------------------------------------------------------
# recent_messages: the read-only reader of /recommendations
# ----------------------------------------------------------------------


def _epoch(stamp: str) -> float:
    """Return the epoch seconds of *stamp*, an ISO time with a UTC offset."""
    return datetime.fromisoformat(stamp).timestamp()


def _message(stamp: str, sender: str, where: str, text: str, mine: bool = False) -> dict[str, Any]:
    """Return the dict ``recent_messages`` gives for a message sent at *stamp*."""
    return {"time": _epoch(stamp), "sender": sender, "where": where, "text": text, "mine": mine}


class TestRecentMessages:
    def test_window_mapping_order_and_limit(self, db_backend: WhatsAppChannelBackend) -> None:
        database = db_backend.messages_db
        before = database.read_bytes()
        # Half a second after m1: the two older rows are outside the window.  The query cuts at
        # the whole second the window starts in, so m1 comes too, for the caller's exact cut.
        since = _epoch("2026-09-10 10:00:01+00:00") + 0.5
        newest_first = [
            _message("2026-09-10 11:00:00+00:00", _ALICE, "Family Group", "group ping"),
            _message("2026-09-10 10:00:03+00:00", _ALICE, "Alice", "photo for you"),
            _message("2026-09-10 10:00:02+00:00", "me", "Alice", "hello alice", mine=True),
            _message("2026-09-10 10:00:01+00:00", _ALICE, "Alice", "hi there"),
        ]
        assert db_backend.recent_messages(since, 10) == newest_first
        assert db_backend.recent_messages(since, 2) == newest_first[:2]
        # A window that starts just before a message's second holds the message.
        just_before = _epoch("2026-09-10 11:00:00+00:00") - 0.0001
        assert db_backend.recent_messages(just_before, 10) == newest_first[:1]
        # The reads changed nothing: same bytes, no journal or lock file beside them.
        assert database.read_bytes() == before
        assert [path.name for path in database.parent.iterdir()] == ["messages.db"]

    def test_window_and_order_follow_the_stored_utc_offset(self, tmp_path: Path) -> None:
        # The bridge stores local time with its offset, so text order is not time order.  A
        # fraction of a second is part of the time: it orders the messages of one second.
        rows = [
            ("old", _ALICE, _ALICE, "09:30 UTC", "2026-09-10 15:00:00+05:30", 0, ""),
            ("a", _ALICE, _ALICE, "10:10 UTC", "2026-09-10 10:10:00+00:00", 0, ""),
            ("e", _ALICE, _ALICE, "10:20:00.75 UTC", "2026-09-10 15:50:00.75+05:30", 0, ""),
            ("b", _ALICE, _ALICE, "10:15 UTC", "2026-09-10 15:45:00+05:30", 0, ""),
            ("c", _ALICE, _ALICE, "10:20 UTC", "2026-09-10 03:20:00-07:00", 0, ""),
            ("d", _ALICE, _ALICE, "10:20:00.25 UTC", "2026-09-10 10:20:00.25+00:00", 0, ""),
        ]
        make_messages_db(tmp_path, [(_ALICE, "Alice", None)], rows)
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path))
        newest_first = [
            _message("2026-09-10 10:20:00.750+00:00", _ALICE, "Alice", "10:20:00.75 UTC"),
            _message("2026-09-10 10:20:00.250+00:00", _ALICE, "Alice", "10:20:00.25 UTC"),
            _message("2026-09-10 10:20:00+00:00", _ALICE, "Alice", "10:20 UTC"),
            _message("2026-09-10 10:15:00+00:00", _ALICE, "Alice", "10:15 UTC"),
            _message("2026-09-10 10:10:00+00:00", _ALICE, "Alice", "10:10 UTC"),
        ]
        since = _epoch("2026-09-10 10:00:00+00:00")
        assert backend.recent_messages(since, 10) == newest_first
        assert backend.recent_messages(since, 1) == newest_first[:1]

    def test_nameless_chat_media_without_text_and_empty_row(self, tmp_path: Path) -> None:
        rows = [
            ("n1", _BOB, _BOB, "", "2026-09-10 10:00:01+00:00", 0, "image"),
            ("n2", _BOB, None, None, "2026-09-10 10:00:00+00:00", 0, None),
        ]
        make_messages_db(tmp_path, [(_BOB, None, None)], rows)
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path))
        assert backend.recent_messages(0.0, 10) == [
            _message("2026-09-10 10:00:01+00:00", _BOB, "", "[image]"),
            _message("2026-09-10 10:00:00+00:00", "", "", ""),
        ]

    def test_status_posts_are_left_out(self, tmp_path: Path) -> None:
        # The bridge stores a contact's status post as a message of the chat status@broadcast.
        status = "status@broadcast"
        rows = [
            ("s1", status, "14155550002", "", "2026-09-10 10:00:02+00:00", 0, "video"),
            ("d1", _ALICE, _ALICE, "hi there", "2026-09-10 10:00:01+00:00", 0, ""),
        ]
        make_messages_db(tmp_path, [(status, "14155550001", None), (_ALICE, "Alice", None)], rows)
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path))
        # The status post is the newer row, yet it takes no place of the limit.
        assert backend.recent_messages(0.0, 1) == [
            _message("2026-09-10 10:00:01+00:00", _ALICE, "Alice", "hi there"),
        ]

    def test_unreadable_database_raises(self, tmp_path: Path) -> None:
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path))
        with pytest.raises(FileNotFoundError, match="Pair WhatsApp"):
            backend.recent_messages(0.0, 10)
        backend.messages_db.parent.mkdir(parents=True)
        backend.messages_db.write_bytes(b"not a database")
        with pytest.raises(sqlite3.DatabaseError, match="not a database"):
            backend.recent_messages(0.0, 10)


class TestChat:
    """The Meetings chat reads the mirror offline and sends through the paired bridge."""

    def test_conversations_by_activity_without_status(self, tmp_path: Path) -> None:
        channel = "123@newsletter"
        first = "2026-09-10 03:20:00.75-07:00"
        second = "2026-09-10 15:50:00.25+05:30"
        chats = [
            ("status@broadcast", "Status", "2026-09-11 00:00:00+00:00"),
            (_ALICE, "Alice", second),
            (_GROUP, "Family", first),
            (channel, "News", "2026-09-10 10:19:00+00:00"),
            (_BOB, None, None),
        ]
        post = ("s", "status@broadcast", _ALICE, "my status", first, 0, "")
        database = make_messages_db(tmp_path, chats, [post])
        before = database.read_bytes()
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path))
        expected = [
            {"id": _GROUP, "name": "Family", "kind": "group", "where": "", "time": _epoch(first)},
            {"id": _ALICE, "name": "Alice", "kind": "direct", "where": "", "time": _epoch(second)},
            {
                "id": channel,
                "name": "News",
                "kind": "channel",
                "where": "",
                "time": _epoch("2026-09-10 10:19:00+00:00"),
            },
            {"id": _BOB, "name": "14155550002", "kind": "direct", "where": "", "time": 0.0},
        ]
        assert backend.chat_conversations(10) == expected
        assert backend.chat_conversations(2) == expected[:2]
        assert backend.chat_messages("status@broadcast", 1) == []
        assert database.read_bytes() == before

    def test_messages_newest_page_oldest_first_with_contact_names(self, tmp_path: Path) -> None:
        early = "2026-09-10 15:50:00.25+05:30"
        late = "2026-09-10 03:20:00.75-07:00"
        chats = [(_ALICE, "Alice", late), (_GROUP, "Family", late)]
        rows = [
            ("old", _GROUP, "555", "no date", None, 0, ""),
            ("0", _GROUP, None, "no sender", early, 0, ""),
            ("a", _GROUP, _ALICE, "hello", early, 0, ""),
            ("c", _GROUP, "me", "thanks", late, 1, ""),
            ("b", _GROUP, "14155550001", "", late, 0, "image"),
            ("d", _GROUP, None, None, late, 0, None),
            ("c", _ALICE, _ALICE, "another chat", late, 0, ""),
        ]
        database = make_messages_db(tmp_path, chats, rows)
        before = database.read_bytes()
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path))
        expected = [
            {"id": "old", "time": 0.0, "sender": "555", "text": "no date", "mine": False},
            {"id": "0", "time": _epoch(early), "sender": "", "text": "no sender", "mine": False},
            {"id": "a", "time": _epoch(early), "sender": "Alice", "text": "hello", "mine": False},
            {"id": "b", "time": _epoch(late), "sender": "Alice", "text": "[image]", "mine": False},
            {"id": "c", "time": _epoch(late), "sender": "You", "text": "thanks", "mine": True},
        ]
        assert backend.chat_messages(_GROUP, 10) == expected
        assert backend.chat_messages(_GROUP, 2) == expected[-2:]
        assert database.read_bytes() == before

    def test_missing_history_raises(self, tmp_path: Path) -> None:
        backend = WhatsAppChannelBackend(repo_dir=str(tmp_path))
        with pytest.raises(FileNotFoundError, match="Pair WhatsApp"):
            backend.chat_conversations(10)
        with pytest.raises(FileNotFoundError, match="Pair WhatsApp"):
            backend.chat_messages(_ALICE, 10)

    def test_send_once_with_no_message_in_acknowledgement(self, tmp_path: Path) -> None:
        with bridge_server({"success": True, "message": "sent"}) as server:
            backend = WhatsAppChannelBackend(str(tmp_path), server.server_address[1])
            assert backend.chat_send(_GROUP, "hello\nfamily") is None
            [request] = server.requests
            assert (request["method"], request["path"]) == ("POST", "/api/send")
            assert request["json"] == {"recipient": _GROUP, "message": "hello\nfamily"}

    def test_send_refused(self, tmp_path: Path) -> None:
        with bridge_server({"success": False, "message": "not on WhatsApp"}) as server:
            backend = WhatsAppChannelBackend(str(tmp_path), server.server_address[1])
            with pytest.raises(RuntimeError, match="not on WhatsApp"):
                backend.chat_send(_BOB, "hello")
            assert len(server.requests) == 1


# ----------------------------------------------------------------------
# REST tools: send / download via a real local bridge-shaped server
# ----------------------------------------------------------------------


class TestRestTools:
    server: JsonWebhookServer
    backend: WhatsAppChannelBackend

    @pytest.fixture(autouse=True)
    def _bridge(self) -> Iterator[None]:
        """A fresh bridge stand-in answering ``ok`` and a backend pointed at it."""
        with bridge_server({"success": True, "message": "ok"}) as server:
            self.server = server
            self.backend = WhatsAppChannelBackend(
                repo_dir="/nonexistent", bridge_port=server.server_address[1]
            )
            yield

    def test_send_whatsapp_message(self) -> None:
        data = json.loads(self.backend.send_whatsapp_message("+14155550001", "yo"))
        assert data == {"ok": True, "message": "ok"}
        request = self.server.requests[0]
        assert (request["method"], request["path"]) == ("POST", "/api/send")
        assert request["json"] == {"recipient": "14155550001", "message": "yo"}

    def test_send_whatsapp_message_requires_recipient(self) -> None:
        data = json.loads(self.backend.send_whatsapp_message("  ", "yo"))
        assert data["ok"] is False and "recipient" in data["error"]

    def test_send_whatsapp_file(self, tmp_path: Path) -> None:
        f = tmp_path / "pic.png"
        f.write_bytes(b"png")
        data = json.loads(self.backend.send_whatsapp_file(_GROUP, str(f)))
        assert data["ok"] is True
        assert self.server.requests[0]["json"] == {"recipient": _GROUP, "media_path": str(f)}

    def test_send_whatsapp_file_missing(self) -> None:
        data = json.loads(self.backend.send_whatsapp_file(_GROUP, "/no/such/file"))
        assert data["ok"] is False and "not found" in data["error"].lower()

    def test_send_whatsapp_file_requires_recipient(self, tmp_path: Path) -> None:
        f = tmp_path / "pic.png"
        f.write_bytes(b"png")
        data = json.loads(self.backend.send_whatsapp_file("", str(f)))
        assert data["ok"] is False

    def test_send_whatsapp_audio_ogg_passthrough(self, tmp_path: Path) -> None:
        f = tmp_path / "note.ogg"
        f.write_bytes(b"OggS")
        data = json.loads(self.backend.send_whatsapp_audio_message("14155550001", str(f)))
        assert data["ok"] is True
        assert self.server.requests[0]["json"]["media_path"] == str(f)

    def test_send_whatsapp_audio_missing_file(self) -> None:
        data = json.loads(self.backend.send_whatsapp_audio_message("1", "/no/file.mp3"))
        assert data["ok"] is False and "not found" in data["error"].lower()

    def test_send_whatsapp_audio_requires_recipient(self) -> None:
        data = json.loads(self.backend.send_whatsapp_audio_message(" ", "/no/file.mp3"))
        assert data["ok"] is False

    def test_send_whatsapp_audio_bad_conversion(self, tmp_path: Path) -> None:
        # Real ffmpeg (when installed) fails on a non-audio file; without
        # ffmpeg the OSError branch reports the same guidance.
        f = tmp_path / "not_audio.mp3"
        f.write_bytes(b"garbage")
        data = json.loads(self.backend.send_whatsapp_audio_message("1", str(f)))
        assert data["ok"] is False
        assert "send_whatsapp_file" in data["error"]

    def test_download_whatsapp_media(self) -> None:
        self.server.response_body = {
            "success": True,
            "message": "Successfully downloaded image media",
            "filename": "photo.jpg",
            "path": "/abs/photo.jpg",
        }
        data = json.loads(self.backend.download_whatsapp_media("m3", _ALICE))
        assert data["ok"] is True and data["file_path"] == "/abs/photo.jpg"
        request = self.server.requests[0]
        assert (request["method"], request["path"]) == ("POST", "/api/download")
        assert request["json"] == {"message_id": "m3", "chat_jid": _ALICE}

    def test_download_whatsapp_media_bridge_down(self, refusing_port: int) -> None:
        backend = WhatsAppChannelBackend(repo_dir="/nonexistent", bridge_port=refusing_port)
        data = json.loads(backend.download_whatsapp_media("m3", _ALICE))
        assert data["ok"] is False

    def test_bridge_running_requires_405(self, refusing_port: int) -> None:
        """Only a 405 to GET is the bridge: a closed port or any other status is not."""
        assert self.backend._bridge_running() is True
        down = WhatsAppChannelBackend(repo_dir="/nonexistent", bridge_port=refusing_port)
        assert down._bridge_running() is False
        with recording_server(_NotTheBridgeHandler, JsonWebhookServer) as other:
            stranger = WhatsAppChannelBackend(
                repo_dir="/nonexistent", bridge_port=other.server_address[1]
            )
            for status in (200, 404, 500, 501):
                other.response_status = status
                assert stranger._bridge_running() is False, status
            assert [r["method"] for r in other.requests] == ["GET"] * 4

    def test_bridge_stand_in_accepts_only_post(self) -> None:
        """The stand-in refuses every other verb, so the method assertions above bite."""
        body = {"message_id": "m3", "chat_jid": _ALICE}
        for verb in ("put", "patch", "delete", "get"):
            response = getattr(requests, verb)(
                f"{self.server.base_url}/api/download", json=body, timeout=10
            )
            assert response.status_code == 405, verb
        assert self.server.requests == []


# ----------------------------------------------------------------------
# Agent and auth tools
# ----------------------------------------------------------------------


class TestAgentAndAuthTools:
    dead_port: str

    @pytest.fixture(autouse=True)
    def _dead_bridge_port(self, refusing_port: int) -> None:
        """A bridge port on which every connect is refused (no bridge runs there)."""
        self.dead_port = str(refusing_port)

    def test_unauthenticated_agent_exposes_only_auth_tools(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path / "nowhere")})
        agent = WhatsAppAgent()
        assert agent._is_authenticated() is False
        assert [t.__name__ for t in agent._get_tools()] == [
            *EXPECTED_AUTH_TOOLS["WhatsAppAgent"],
            "use_my_chrome",
        ]

    def test_paired_agent_exposes_backend_tools(self, tmp_path: Path) -> None:
        _make_db(tmp_path)
        _make_paired_session(tmp_path)
        _config.save({"repo_dir": str(tmp_path), "bridge_port": "18099"})
        agent = WhatsAppAgent()
        assert agent._is_authenticated() is True
        assert agent._backend._bridge_port == 18099
        names = [t.__name__ for t in agent._get_tools()]
        assert "send_whatsapp_message" in names
        assert "list_whatsapp_chats" in names
        assert "download_whatsapp_media" in names

    def test_check_auth_reports_setup_needed(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path / "nowhere"), "bridge_port": self.dead_port})
        status = json.loads(auth_tools(WhatsAppAgent())["check_whatsapp_auth"]())
        assert status["repo_cloned"] is False
        assert status["paired"] is False
        assert "authenticate_whatsapp" in status["next_step"]

    def test_check_auth_reports_start_needed(self, tmp_path: Path) -> None:
        (tmp_path / "whatsapp-bridge").mkdir(parents=True)
        (tmp_path / "whatsapp-bridge" / "main.go").write_text("package main")
        (tmp_path / "whatsapp-bridge" / "kiss-whatsapp-bridge").write_text("bin")
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        status = json.loads(auth_tools(WhatsAppAgent())["check_whatsapp_auth"]())
        assert status["repo_cloned"] is True and status["bridge_built"] is True
        assert status["next_step"] == "Call start_whatsapp_bridge()."

    def test_check_auth_reports_ready(self, tmp_path: Path) -> None:
        _make_db(tmp_path)
        bridge = tmp_path / "whatsapp-bridge"
        (bridge / "main.go").write_text("package main")
        (bridge / "kiss-whatsapp-bridge").write_text("bin")
        _make_paired_session(tmp_path)
        with bridge_server({"success": True, "message": ""}) as server:
            _config.save({"repo_dir": str(tmp_path), "bridge_port": str(server.server_address[1])})
            status = json.loads(auth_tools(WhatsAppAgent())["check_whatsapp_auth"]())
            assert status["bridge_running"] is True and status["paired"] is True
            assert status["next_step"].startswith("Ready")

    def test_check_auth_reports_pairing_needed(self, tmp_path: Path) -> None:
        bridge = tmp_path / "whatsapp-bridge"
        bridge.mkdir(parents=True)
        (bridge / "main.go").write_text("package main")
        (bridge / "kiss-whatsapp-bridge").write_text("bin")
        with bridge_server({"success": True, "message": ""}) as server:
            _config.save({"repo_dir": str(tmp_path), "bridge_port": str(server.server_address[1])})
            status = json.loads(auth_tools(WhatsAppAgent())["check_whatsapp_auth"]())
            assert status["bridge_running"] is True and status["paired"] is False
            assert "get_whatsapp_qr_code" in status["next_step"]

    def test_authenticate_rejects_bad_port(self, tmp_path: Path) -> None:
        result = json.loads(
            auth_tools(WhatsAppAgent())["authenticate_whatsapp"](
                repo_dir=str(tmp_path), bridge_port="not-a-port"
            )
        )
        assert result["ok"] is False and "bridge_port" in result["error"]

    def test_authenticate_without_go_reports_install_steps(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Pre-cloned repo (main.go present) but no binary and no `go` on
        # an emptied PATH: the tool must explain how to install Go.
        bridge = tmp_path / "whatsapp-bridge"
        bridge.mkdir(parents=True)
        (bridge / "main.go").write_text("package main")
        monkeypatch.setenv("PATH", str(tmp_path / "no-tools"))
        result = json.loads(
            auth_tools(WhatsAppAgent())["authenticate_whatsapp"](repo_dir=str(tmp_path))
        )
        assert result["ok"] is False
        assert "go.dev" in result["error"]

    def test_authenticate_skips_build_when_binary_exists(self, tmp_path: Path) -> None:
        bridge = tmp_path / "whatsapp-bridge"
        bridge.mkdir(parents=True)
        (bridge / "main.go").write_text("package main")
        (bridge / "kiss-whatsapp-bridge").write_text("bin")
        result = json.loads(
            auth_tools(WhatsAppAgent())["authenticate_whatsapp"](
                repo_dir=str(tmp_path), bridge_port="18042"
            )
        )
        assert result["ok"] is True
        cfg = _config.load()
        assert cfg is not None
        assert cfg["repo_dir"] == str(tmp_path)
        assert cfg["bridge_port"] == "18042"

    @posix_only
    def test_authenticate_reports_a_go_that_cannot_start(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A setup command that cannot be started is the tool's JSON error, not an exception.

        A command that outruns its timeout (600 s and more) is the same
        ``except`` branch; ``run_process_group`` kills its whole group.
        """
        bridge = tmp_path / "whatsapp-bridge"
        bridge.mkdir()
        (bridge / "main.go").write_text("package main")
        go = tmp_path / "tools" / "go"
        go.parent.mkdir()
        go.write_text(f"#!{tmp_path / 'no-such-interpreter'}\n")
        go.chmod(0o755)
        # The only ``go`` of the PATH: a start that fails goes on to the next one there.
        monkeypatch.setenv("PATH", str(go.parent))
        result = json.loads(
            auth_tools(WhatsAppAgent())["authenticate_whatsapp"](repo_dir=str(tmp_path))
        )
        assert result["ok"] is False
        assert result["error"].startswith("Setting up the bridge failed:")
        assert _config.load() is None

    def test_authenticate_clone_failure_reported(self, tmp_path: Path) -> None:
        # A repo path whose parent is an existing *file* makes the
        # `repo.parent.mkdir(...)` before the clone fail; the OSError must
        # be surfaced as an error (and no `git clone` is spawned).
        parent = tmp_path / "blocker"
        parent.write_text("i am a file")
        result = json.loads(
            auth_tools(WhatsAppAgent())["authenticate_whatsapp"](repo_dir=str(parent / "repo"))
        )
        assert result["ok"] is False
        assert "Cannot create" in result["error"]

    def test_start_bridge_requires_build(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path / "nowhere"), "bridge_port": self.dead_port})
        result = json.loads(auth_tools(WhatsAppAgent())["start_whatsapp_bridge"]())
        assert result["ok"] is False and "authenticate_whatsapp" in result["error"]

    def test_start_bridge_short_circuits_when_running(self, tmp_path: Path) -> None:
        with bridge_server({"success": True, "message": ""}) as server:
            _config.save({"repo_dir": str(tmp_path), "bridge_port": str(server.server_address[1])})
            result = json.loads(auth_tools(WhatsAppAgent())["start_whatsapp_bridge"]())
            assert result == {"ok": True, "message": "Bridge already running."}

    def test_qr_code_without_log(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        result = json.loads(auth_tools(WhatsAppAgent())["get_whatsapp_qr_code"]())
        assert result["ok"] is False and "start_whatsapp_bridge" in result["error"]

    def test_qr_code_from_bridge_log(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        _bridge_log_path().parent.mkdir(parents=True, exist_ok=True)
        _bridge_log_path().write_text(_BRIDGE_LOG_WITH_QR, encoding="utf-8")
        # The QR code of a bridge that is gone (a log kept past an unpairing) is no page.
        result = json.loads(auth_tools(WhatsAppAgent())["get_whatsapp_qr_code"]())
        assert result["ok"] is False and "no longer running" in result["error"]
        assert not _qr_html_path().exists()
        _record_bridge(os.getpid())  # this process stands for the running bridge
        result = json.loads(auth_tools(WhatsAppAgent())["get_whatsapp_qr_code"]())
        assert result["ok"] is True
        page = Path(result["qr_page"])
        assert page.exists() and _QR_BLOCK in page.read_text(encoding="utf-8")

    def test_qr_code_when_no_qr_yet(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        _bridge_log_path().parent.mkdir(parents=True, exist_ok=True)
        _bridge_log_path().write_text("starting up...", encoding="utf-8")
        _record_bridge(os.getpid())
        result = json.loads(auth_tools(WhatsAppAgent())["get_whatsapp_qr_code"]())
        assert result["ok"] is False and "No QR code" in result["error"]

    def test_qr_code_when_already_paired(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        _bridge_log_path().parent.mkdir(parents=True, exist_ok=True)
        _bridge_log_path().write_text(
            "\u2713 Connected to WhatsApp! Type 'help' for commands.", encoding="utf-8"
        )
        # The log of a bridge that is gone says nothing of the present one.
        result = json.loads(auth_tools(WhatsAppAgent())["get_whatsapp_qr_code"]())
        assert result["ok"] is False and "no longer running" in result["error"]
        _record_bridge(os.getpid())  # this process stands for the running bridge
        result = json.loads(auth_tools(WhatsAppAgent())["get_whatsapp_qr_code"]())
        assert result["ok"] is True and "Already paired" in result["message"]

    def test_wait_for_pairing_success_rewrites_page(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        _bridge_log_path().parent.mkdir(parents=True, exist_ok=True)
        _write_qr_html(_QR_BLOCK)
        _bridge_log_path().write_text(
            _BRIDGE_LOG_WITH_QR + "\nSuccessfully connected and authenticated!\n",
            encoding="utf-8",
        )
        _record_bridge(os.getpid())
        wait = auth_tools(WhatsAppAgent())["wait_for_whatsapp_pairing"]
        if os.name == "posix":  # Windows refuses to replace a file a reader holds open
            with _qr_html_path().open(encoding="utf-8") as reload:
                result = json.loads(wait(timeout=3))
                assert _QR_BLOCK in reload.read()  # the page it opened stays whole
        else:
            result = json.loads(wait(timeout=3))
        assert result["ok"] is True and "paired" in result["message"]
        assert "linked successfully" in _qr_html_path().read_text(encoding="utf-8")

    def test_wait_for_pairing_bridge_timeout(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        _bridge_log_path().parent.mkdir(parents=True, exist_ok=True)
        _bridge_log_path().write_text("Timeout waiting for QR code scan", encoding="utf-8")
        result = json.loads(auth_tools(WhatsAppAgent())["wait_for_whatsapp_pairing"](timeout=3))
        assert result["ok"] is False and "fresh QR" in result["error"]

    def test_wait_for_pairing_still_waiting_refreshes_qr(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        _bridge_log_path().parent.mkdir(parents=True, exist_ok=True)
        _bridge_log_path().write_text(_BRIDGE_LOG_WITH_QR, encoding="utf-8")
        _record_bridge(os.getpid())
        with recorded_sleeps() as sleeps:
            result = json.loads(auth_tools(WhatsAppAgent())["wait_for_whatsapp_pairing"](timeout=1))
        # Each poll sleep is capped at the time left before the deadline,
        # never the full 2 s poll interval, so with a 1 s timeout no sleep
        # exceeds 1 s and together they cannot exceed the timeout (each one
        # uses up its own share of the time left).  How many there are is a
        # matter of scheduling (a stall past the deadline before the first
        # check means none), so the count is not pinned, nor is a lower
        # bound; the requested sleeps are the deadline arithmetic itself,
        # which a wall-clock bound on the call would only restate with the
        # slack of a loaded machine added.
        assert all(0.0 <= s <= 1.0 + 0.05 for s in sleeps), sleeps
        assert sum(sleeps) <= 1.0 + 0.05, sleeps
        assert result["ok"] is False and "Still waiting" in result["error"]
        assert _QR_BLOCK in _qr_html_path().read_text(encoding="utf-8")

    def test_wait_for_pairing_without_log(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        result = json.loads(auth_tools(WhatsAppAgent())["wait_for_whatsapp_pairing"](timeout=1))
        assert result["ok"] is False and "start_whatsapp_bridge" in result["error"]

    def test_stop_bridge_without_pid(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        result = json.loads(auth_tools(WhatsAppAgent())["stop_whatsapp_bridge"]())
        assert result["ok"] is False and "PID" in result["error"]
        _bridge_pid_path().write_text("{}", encoding="utf-8")  # a record that names no process
        result = json.loads(auth_tools(WhatsAppAgent())["stop_whatsapp_bridge"]())
        assert result["ok"] is False and "PID" in result["error"]

    def test_stop_bridge_with_stale_pid(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        _bridge_pid_path().parent.mkdir(parents=True, exist_ok=True)
        _bridge_pid_path().write_text("999999999", encoding="utf-8")
        result = json.loads(auth_tools(WhatsAppAgent())["stop_whatsapp_bridge"]())
        assert result["ok"] is True and "not running" in result["message"]

    def test_clear_auth_removes_session(self, tmp_path: Path) -> None:
        _make_db(tmp_path)
        store = tmp_path / "whatsapp-bridge" / "store"
        _make_paired_session(tmp_path)
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        _write_qr_html(_QR_BLOCK)
        agent = WhatsAppAgent()
        assert agent._is_authenticated() is True
        message = auth_tools(agent)["clear_whatsapp_auth"]()
        assert "Linked devices" in message
        assert not store.exists()
        assert not _qr_html_path().exists()
        assert _config.load() is None
        assert agent._is_authenticated() is False

    def test_unpaired_session_file_is_not_authenticated(self, tmp_path: Path) -> None:
        # The bridge creates whatsapp.db before the QR scan; a device table
        # without rows (or an empty file) must NOT count as paired.
        _make_paired_session(tmp_path, paired=False)
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        agent = WhatsAppAgent()
        assert agent._is_authenticated() is False
        (tmp_path / "whatsapp-bridge" / "store" / "whatsapp.db").unlink()
        (tmp_path / "whatsapp-bridge" / "store" / "whatsapp.db").touch()
        assert WhatsAppAgent()._is_authenticated() is False

    def test_clear_refuses_unowned_running_bridge(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _make_db(tmp_path)
        _make_paired_session(tmp_path)
        with bridge_server({"success": True, "message": ""}) as server:
            _config.save({"repo_dir": str(tmp_path), "bridge_port": str(server.server_address[1])})
            message = auth_tools(WhatsAppAgent())["clear_whatsapp_auth"]()
            # The disconnect of the Connectors panel and of the command line answer
            # with the refusal: the account is still connected.
            assert auth_status.disconnect_channel("whatsapp") == message
            monkeypatch.setattr(sys, "argv", ["kiss-whatsapp", "--delete-workspace", "default"])
            with pytest.raises(SystemExit) as ended:
                whatsapp_sea.main()
            assert (ended.value.code, capsys.readouterr().out) == (1, f"Error: {message}\n")
            assert auth_status.connected_accounts("whatsapp") == ["default"]
            # So they do while another program touches the configuration the tool leaves.
            stop = threading.Event()
            toucher = threading.Thread(target=_touch_until, args=(_config.path, stop))
            toucher.start()
            try:
                assert auth_status.disconnect_channel("whatsapp") == message
            finally:
                stop.set()
                toucher.join()
            # An unpaired session is not connected, and the refusal is still the answer:
            # the tool says that it left the sign-in, whatever the probe finds.
            session_db = tmp_path / "whatsapp-bridge" / "store" / "whatsapp.db"
            session_db.unlink()
            session_db.touch()
            assert auth_status.connected_accounts("whatsapp") == []
            assert auth_status.disconnect_channel("whatsapp") == message
            with pytest.raises(SystemExit) as ended:
                whatsapp_sea.main()
            assert (ended.value.code, capsys.readouterr().out) == (1, f"Error: {message}\n")
            assert _config.load_metadata() is not None
        assert "Refusing to clear" in message
        assert (tmp_path / "whatsapp-bridge" / "store" / "whatsapp.db").exists()

    @posix_only
    @pytest.mark.skipif(is_root(), reason="root can delete from a folder closed to it")
    def test_unpairing_without_configuration_answers_what_it_could_not_delete(self) -> None:
        """A session paired with nothing saved has no configuration at all.

        It is the bridge of the default clone, on the default port, which
        the test holds refusing (a bridge of the developer's own would
        answer instead): what the tool could not delete is the answer.
        """
        with (
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) as anchor,
            socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder,
        ):
            anchor.bind(("127.0.0.1", 0))
            anchor.listen(1)
            try:
                holder.bind(("127.0.0.1", whatsapp_sea._DEFAULT_BRIDGE_PORT))
            except OSError:
                pytest.skip("the default bridge port is in use on this machine")
            holder.connect(anchor.getsockname())  # every other connect to it is refused
            store = _make_paired_session(WhatsAppChannelBackend().repo_dir).parent
            store.chmod(0o500)
            try:
                kept = auth_status.disconnect_channel("whatsapp")
            finally:
                store.chmod(0o700)
            assert kept.startswith(f"Could not fully delete {store}: ")
            assert auth_status.connected_accounts("whatsapp") == ["default"]
            assert auth_status.disconnect_channel("whatsapp") == ""
            assert auth_status.connected_accounts("whatsapp") == [] and not store.exists()

    def test_start_bridge_guards_against_double_start(self, tmp_path: Path) -> None:
        # A live PID without a REST answer means the first bridge is still
        # pairing; a second start must not launch a duplicate.
        bridge = tmp_path / "whatsapp-bridge"
        bridge.mkdir(parents=True)
        (bridge / "main.go").write_text("package main")
        (bridge / "kiss-whatsapp-bridge").write_text("bin")
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        _bridge_pid_path().parent.mkdir(parents=True, exist_ok=True)
        _record_bridge(os.getpid())
        result = json.loads(auth_tools(WhatsAppAgent())["start_whatsapp_bridge"]())
        assert result["ok"] is True
        assert "already starting or waiting" in result["message"]

    def test_started_bridge_is_found_stopped_and_its_log_no_longer_trusted(
        self, tmp_path: Path, launches: Path
    ) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        tools = auth_tools(WhatsAppAgent())
        started = json.loads(tools["start_whatsapp_bridge"]())
        assert started == {"ok": True, "message": "Bridge started and connected to WhatsApp."}
        pid = int(launches.read_text(encoding="utf-8"))
        assert "Already paired" in json.loads(tools["get_whatsapp_qr_code"]())["message"]
        again = json.loads(tools["start_whatsapp_bridge"]())
        assert f"Bridge (pid {pid}) is already starting" in again["message"]
        stopped = json.loads(tools["stop_whatsapp_bridge"]())
        assert stopped == {"ok": True, "message": f"Bridge (pid {pid}) stopped."}
        assert not _bridge_pid_path().exists()
        # The log still says "Connected", of a bridge that is gone.
        for answer in (tools["get_whatsapp_qr_code"](), tools["wait_for_whatsapp_pairing"](1)):
            result = json.loads(answer)
            assert result["ok"] is False and "no longer running" in result["error"]
        # A bare PID, the record of an earlier version, is the bridge while the whole command
        # of its process is the bridge binary.  The script runs as ``sh <binary>``, a command
        # that only ends in that path: it is left alone.
        binary = tmp_path.resolve() / "whatsapp-bridge" / "kiss-whatsapp-bridge"
        script = popen_process_group([str(binary)])
        try:
            _bridge_pid_path().write_text(str(script.pid), encoding="utf-8")
            assert "Bridge was not running." in tools["stop_whatsapp_bridge"]()
            with pytest.raises(subprocess.TimeoutExpired):
                script.wait(timeout=0.5)
        finally:
            terminate_process_group(script)
        cat = shutil.which("cat")
        assert cat is not None
        # A program that runs under the binary's own name, as the bridge: ``cat`` started with
        # that name.  (macOS kills a copy of a system program put at that path as it starts.)
        bridge = popen_process_group([str(binary)], executable=cat, stdin=subprocess.PIPE)
        _bridge_pid_path().write_text(str(bridge.pid), encoding="utf-8")
        stopped = json.loads(tools["stop_whatsapp_bridge"]())
        assert stopped == {"ok": True, "message": f"Bridge (pid {bridge.pid}) stopped."}
        assert bridge.wait(timeout=10) == -signal.SIGTERM

    def test_two_starts_at_once_launch_one_bridge(self, tmp_path: Path, launches: Path) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        answers: list[str] = []

        def start() -> None:
            answer = auth_tools(WhatsAppAgent())["start_whatsapp_bridge"]()
            answers.append(json.loads(answer)["message"])

        threads = [threading.Thread(target=start, daemon=True) for _ in range(2)]
        pause = Pause(popen_process_group.__code__, functools.partial(on_thread, threads[0]))
        with _asking_for_the_lifecycle(threads[1], pause) as asked:
            threads[0].start()
            assert pause.paused.wait(10.0)  # the first is about to launch its bridge
            threads[1].start()
            assert asked.wait(10.0)  # the second waits for the lock the first has
            assert threads[1].is_alive()
            pause.release()
            for thread in threads:
                thread.join(30.0)
        assert not any(thread.is_alive() for thread in threads)
        pid = int(launches.read_text(encoding="utf-8"))  # one launch
        assert sorted(answers) == [
            f"Bridge (pid {pid}) is already starting or waiting for its QR scan. Call "
            "get_whatsapp_qr_code() and wait_for_whatsapp_pairing() instead of starting it again.",
            "Bridge started and connected to WhatsApp.",
        ]

    @pytest.mark.parametrize(
        ("body", "error"),
        [
            ("echo gone\nexit 3", "Bridge exited (code 3). Log tail: gone\n"),
            # What the log says of a connection counts only while the bridge runs.
            ('echo "Connected to WhatsApp!"', "Bridge exited (code 0). Log tail: Connected"),
            ('echo "Client outdated"\nsleep 60', "WhatsApp rejected the bridge as outdated."),
        ],
    )
    def test_failed_launch_leaves_no_record(
        self, tmp_path: Path, launches: Path, body: str, error: str
    ) -> None:
        _fake_bridge(tmp_path, body)
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        result = json.loads(auth_tools(WhatsAppAgent())["start_whatsapp_bridge"]())
        assert result["ok"] is False and result["error"].startswith(error)
        assert not _bridge_pid_path().exists()
        with pytest.raises(ProcessLookupError):  # the outdated bridge was ended and reaped
            os.killpg(int(launches.read_text(encoding="utf-8")), 0)

    def test_bridge_that_cannot_be_inspected_is_not_taken_for_gone(
        self, tmp_path: Path, launches: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without ``ps`` nothing is known of the recorded process: it and its session are kept."""
        store = _make_paired_session(tmp_path).parent
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        tools = auth_tools(WhatsAppAgent())
        assert json.loads(tools["start_whatsapp_bridge"]())["ok"] is True
        record = _bridge_pid_path().read_text(encoding="utf-8")
        path = os.environ["PATH"]
        monkeypatch.setenv("PATH", str(tmp_path / "no-tools"))
        for tool in ("start_whatsapp_bridge", "stop_whatsapp_bridge", "get_whatsapp_qr_code"):
            answer = json.loads(tools[tool]())
            assert answer["ok"] is False and "could not be inspected" in answer["error"], tool
        kept = tools["clear_whatsapp_auth"]()
        assert "could not be inspected" in kept and kept.endswith("The WhatsApp session was kept.")
        assert "Still waiting" in json.loads(tools["wait_for_whatsapp_pairing"](1))["error"]
        assert _bridge_pid_path().read_text(encoding="utf-8") == record
        assert store.exists() and _config.load() is not None
        assert len(launches.read_text(encoding="utf-8").split()) == 1  # no second bridge
        monkeypatch.setenv("PATH", path)  # with ``ps`` back the same bridge is found and stopped
        assert json.loads(tools["stop_whatsapp_bridge"]())["ok"] is True

    def test_stop_waits_for_a_pairing_look_that_is_under_way(
        self, tmp_path: Path, launches: Path
    ) -> None:
        """The log and the bridge are looked at as one step: a stop cannot fall between the two."""
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        tools = auth_tools(WhatsAppAgent())
        assert json.loads(tools["start_whatsapp_bridge"]())["ok"] is True
        answers: dict[str, bool] = {}

        def ask(tool: str) -> None:
            answers[tool] = json.loads(tools[tool]())["ok"]

        waiter = threading.Thread(target=ask, args=("wait_for_whatsapp_pairing",), daemon=True)
        stopper = threading.Thread(target=ask, args=("stop_whatsapp_bridge",), daemon=True)
        pause = Pause(whatsapp_sea._owned_bridge_pid.__code__, functools.partial(on_thread, waiter))
        with _asking_for_the_lifecycle(stopper, pause) as asked:
            waiter.start()
            assert pause.paused.wait(10.0)  # it has read "Connected" and now looks at the bridge
            stopper.start()
            assert asked.wait(10.0)  # the stop waits for the lock the look has
            assert stopper.is_alive()
            pause.release()
            for thread in (waiter, stopper):
                thread.join(30.0)
        assert not waiter.is_alive() and not stopper.is_alive()
        # The bridge whose log was read was the one that ran; then it was stopped.
        assert answers == {"wait_for_whatsapp_pairing": True, "stop_whatsapp_bridge": True}

    @posix_only
    @pytest.mark.parametrize("record", ['{{"pid": {}, "identity": "another start, bridge"}}', "{}"])
    def test_recorded_pid_of_another_program_is_not_the_bridge(
        self, tmp_path: Path, record: str
    ) -> None:
        """The bridge exited and its PID went to another program: that one is left alone."""
        _make_paired_session(tmp_path)
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        tools = auth_tools(WhatsAppAgent())
        stranger = popen_process_group(["sleep", "60"])
        try:
            for tool, answer in (
                ("start_whatsapp_bridge", "Bridge not built."),
                ("stop_whatsapp_bridge", "Bridge was not running."),
                ("clear_whatsapp_auth", "WhatsApp session cleared."),
            ):
                _bridge_pid_path().write_text(record.format(stranger.pid), encoding="utf-8")
                assert answer in tools[tool]()
            with pytest.raises(subprocess.TimeoutExpired):
                stranger.wait(timeout=0.5)
        finally:
            stranger.kill()
            stranger.wait()

    def test_bridge_that_does_not_stop_keeps_its_record_and_session(
        self, tmp_path: Path, launches: Path
    ) -> None:
        _fake_bridge(tmp_path, "trap '' TERM\necho \"Connected to WhatsApp!\"\nsleep 60")
        store = _make_paired_session(tmp_path).parent
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        agent = WhatsAppAgent()
        agent.stop_grace = 0.3
        tools = auth_tools(agent)
        assert json.loads(tools["start_whatsapp_bridge"]())["ok"] is True
        record = _bridge_pid_path().read_text(encoding="utf-8")
        stopped = json.loads(tools["stop_whatsapp_bridge"]())
        assert stopped["ok"] is False and "is still running 0.3s after" in stopped["error"]
        kept = tools["clear_whatsapp_auth"]()
        assert "is still running" in kept and kept.endswith("The WhatsApp session was kept.")
        assert _bridge_pid_path().read_text(encoding="utf-8") == record
        assert store.exists() and _config.load() is not None

    def test_failed_setup_leaves_the_agent_on_its_configured_clone(self, tmp_path: Path) -> None:
        """A setup of another clone that fails: the unpairing still deletes the configured one."""
        configured, other = tmp_path / "a", tmp_path / "b"
        stores = [_make_paired_session(repo).parent for repo in (configured, other)]
        _config.save({"repo_dir": str(configured), "bridge_port": self.dead_port})
        agent = WhatsAppAgent()
        tools = auth_tools(agent)
        failed = json.loads(tools["authenticate_whatsapp"](repo_dir=str(other), bridge_port="x"))
        assert failed["ok"] is False and agent._backend.repo_dir == configured.resolve()
        assert "WhatsApp session cleared." in tools["clear_whatsapp_auth"]()
        assert [store.exists() for store in stores] == [False, True]

    def test_unpairing_removes_the_setup_that_is_stored_now(self, tmp_path: Path) -> None:
        """An agent built before another one set up a second clone unpairs that second clone."""
        first, second = tmp_path / "a", tmp_path / "b"
        stores = [_make_paired_session(repo).parent for repo in (first, second)]
        _config.save({"repo_dir": str(first), "bridge_port": self.dead_port})
        agent = WhatsAppAgent()
        _config.save({"repo_dir": str(second), "bridge_port": self.dead_port})
        assert "WhatsApp session cleared." in auth_tools(agent)["clear_whatsapp_auth"]()
        assert [store.exists() for store in stores] == [True, False]
        assert _config.load() is None

    def test_setup_of_another_clone_waits_until_the_running_bridge_is_stopped(
        self, tmp_path: Path, launches: Path
    ) -> None:
        """The recorded bridge, its log and its session are those of the stored setup.

        A setup of another clone was saved beside the running bridge of the
        first: a start then took that bridge for the new clone's, and an
        unpairing stopped it and deleted the session of the other clone.
        """
        other = tmp_path / "other"
        (other / "whatsapp-bridge").mkdir(parents=True)
        (other / "whatsapp-bridge" / "main.go").write_text("package main")
        (other / "whatsapp-bridge" / "kiss-whatsapp-bridge").write_text("bin")
        first = {"repo_dir": str(tmp_path), "bridge_port": self.dead_port}
        _config.save(first)
        tools = auth_tools(WhatsAppAgent())
        assert json.loads(tools["start_whatsapp_bridge"]())["ok"] is True
        refused = json.loads(tools["authenticate_whatsapp"](repo_dir=str(other)))
        assert refused["ok"] is False and "stop_whatsapp_bridge()" in refused["error"]
        assert _config.load() == first
        assert json.loads(tools["stop_whatsapp_bridge"]())["ok"] is True
        assert json.loads(tools["authenticate_whatsapp"](repo_dir=str(other)))["ok"] is True
        assert _config.load() == {"repo_dir": str(other), "bridge_port": self.dead_port}

    @posix_only
    def test_wait_for_pairing_ends_when_the_bridge_is_restarted(self, tmp_path: Path) -> None:
        """A pairing wait is for the bridge it began with, not for one that was started since."""
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        _bridge_log_path().parent.mkdir(parents=True, exist_ok=True)
        _bridge_log_path().write_text(_BRIDGE_LOG_WITH_QR, encoding="utf-8")
        _record_bridge(os.getpid())
        wait = auth_tools(WhatsAppAgent())["wait_for_whatsapp_pairing"]
        answers: list[dict[str, Any]] = []

        def wait_for_pairing() -> None:
            answers.append(json.loads(wait(timeout=30)))

        waiter = threading.Thread(target=wait_for_pairing, daemon=True)
        restarted = popen_process_group(["sleep", "60"])
        try:
            waiter.start()
            assert wait_until(_qr_html_path().exists, 10.0)  # its first look: the first bridge
            _record_bridge(restarted.pid)
            _bridge_log_path().write_text("Connected to WhatsApp!", encoding="utf-8")
            waiter.join(30.0)
        finally:
            terminate_process_group(restarted)
        assert answers[0]["ok"] is False and "restarted" in answers[0]["error"]

    def test_setup_does_not_bring_back_a_setup_cleared_while_it_was_built(
        self, tmp_path: Path
    ) -> None:
        """A clear during the build is a change made elsewhere, also for a setup of the defaults.

        The cleared config counted as the default clone and port, so a
        setup of just those took it for its own and saved it again.
        """
        default = whatsapp_sea._default_repo_dir()
        (default / "whatsapp-bridge").mkdir(parents=True)
        (default / "whatsapp-bridge" / "main.go").write_text("package main")
        (default / "whatsapp-bridge" / "kiss-whatsapp-bridge").write_text("bin")
        _config.save({"repo_dir": str(tmp_path / "custom"), "bridge_port": self.dead_port})
        tools = auth_tools(WhatsAppAgent())
        answers: list[dict[str, Any]] = []

        def set_up() -> None:
            setup = tools["authenticate_whatsapp"]
            answers.append(json.loads(setup(repo_dir=str(default), bridge_port="8080")))

        thread = threading.Thread(target=set_up, daemon=True)
        build = whatsapp_sea._clone_and_build.__code__
        with Pause(build, functools.partial(on_thread, thread)) as pause:
            thread.start()
            assert pause.paused.wait(10.0)
            assert "WhatsApp session cleared." in tools["clear_whatsapp_auth"]()
            pause.release()
            thread.join(30.0)
        assert answers[0]["ok"] is False and "changed elsewhere" in answers[0]["error"]
        assert _config.load() is None

    def test_setup_keeps_what_another_agent_saved_while_it_was_built(self, tmp_path: Path) -> None:
        mine, other = tmp_path / "a", tmp_path / "b"
        for repo in (mine, other):
            (repo / "whatsapp-bridge").mkdir(parents=True)
            (repo / "whatsapp-bridge" / "main.go").write_text("package main")
            (repo / "whatsapp-bridge" / "kiss-whatsapp-bridge").write_text("bin")
        setup = auth_tools(WhatsAppAgent())["authenticate_whatsapp"]
        answers: list[dict[str, Any]] = []

        def set_up() -> None:
            answers.append(json.loads(setup(repo_dir=str(mine))))

        thread = threading.Thread(target=set_up, daemon=True)
        clone_of = vars(WhatsAppChannelBackend)["repo_dir"].fget.__code__
        with Pause(clone_of, functools.partial(on_thread, thread)) as pause:
            thread.start()
            assert pause.paused.wait(10.0)  # the setup is about to look at its clone
            _config.save({"repo_dir": str(other), "bridge_port": self.dead_port})
            pause.release()
            thread.join(30.0)
        assert answers[0]["ok"] is False and "changed elsewhere" in answers[0]["error"]
        assert _config.load() == {"repo_dir": str(other), "bridge_port": self.dead_port}

    @posix_only
    def test_two_rebuilds_of_one_clone_run_one_after_the_other(self, tmp_path: Path) -> None:
        """Rebuilds of one clone exclude each other, also when asked from two ``KISS_HOME``s.

        The setup lock was a file of the home, so the rebuilds of two homes
        that name one clone ran ``go`` on the same sources at the same time.
        """
        bridge = tmp_path / "whatsapp-bridge"
        bridge.mkdir()
        (bridge / "main.go").write_text("package main")
        hold, builds = tmp_path / "hold", tmp_path / "builds"
        # A `go` whose build notes its begin and its end, and lasts while `hold` exists:
        # some 5 minutes at most, longer than the test waits for both rebuilds to reach
        # the lock, so a failed test leaves no build waiting.
        go = tmp_path / "tools" / "go"
        go.parent.mkdir()
        go.write_text(
            '#!/bin/sh\n[ "$1" = build ] || exit 0\n'
            f'echo begin >> "{builds}"\nrounds=0\n'
            f'while [ -e "{hold}" ] && [ $rounds -lt 6000 ]; do\n'
            "sleep 0.05\nrounds=$((rounds + 1))\ndone\n"
            f'echo built > "$3"\necho end >> "{builds}"\n'
        )
        go.chmod(0o755)
        env = {
            **os.environ,
            "PATH": f"{go.parent}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry),
        }

        def second_build_began() -> bool:
            return builds.read_text().count("begin") > 1

        hold.touch()
        rebuilds: list[subprocess.Popen[str]] = []
        try:
            for home in ("one", "two"):
                asked = tmp_path / f"{home}.asked"
                rebuilds.append(
                    subprocess.Popen(
                        [sys.executable, "-c", _REBUILD, str(tmp_path), str(asked)],
                        env={**env, "KISS_HOME": str(tmp_path / home)},
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )
                assert wait_until(asked.exists, 60.0)
                if home == "one":
                    assert wait_until(builds.exists, 60.0)
            # The second asks for the clone's lock while the first builds under it: without
            # the lock its build begins beside the first.
            assert builds.read_text().split() == ["begin"]
            assert not wait_until(second_build_began, 2.0)
        finally:
            hold.unlink(missing_ok=True)
            for rebuild in rebuilds:
                try:
                    rebuild.wait(60.0)
                except subprocess.TimeoutExpired:
                    rebuild.kill()
                    rebuild.wait()
        answers = [json.loads(cast(Any, rebuild.stdout).read())["ok"] for rebuild in rebuilds]
        assert answers == [True, True]
        assert builds.read_text().split() == ["begin", "end", "begin", "end"]
        assert sorted(path.name for path in bridge.iterdir()) == ["kiss-whatsapp-bridge", "main.go"]

    @posix_only
    def test_failed_rebuild_keeps_the_built_bridge(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bridge = tmp_path / "whatsapp-bridge"
        bridge.mkdir()
        (bridge / "main.go").write_text("package main")
        binary = bridge / "kiss-whatsapp-bridge"
        binary.write_text("works")
        # A `go` whose build writes its output file ($3 of `go build -o <file> .`) and fails.
        go = tmp_path / "tools" / "go"
        go.parent.mkdir()
        go.write_text('#!/bin/sh\n[ "$1" = build ] || exit 0\necho $WORD > "$3"\nexit $CODE\n')
        go.chmod(0o755)
        monkeypatch.setenv("PATH", f"{go.parent}{os.pathsep}{os.environ['PATH']}")
        setup = auth_tools(WhatsAppAgent())["authenticate_whatsapp"]
        rebuild = functools.partial(setup, repo_dir=str(tmp_path), rebuild=True)
        for word, code, ok, built in (("half", "1", False, "works"), ("new", "0", True, "new\n")):
            monkeypatch.setenv("WORD", word)
            monkeypatch.setenv("CODE", code)
            assert json.loads(rebuild())["ok"] is ok
            assert binary.read_text() == built
            assert sorted(path.name for path in bridge.iterdir()) == [binary.name, "main.go"]

    def test_wait_for_pairing_detects_dead_bridge(self, tmp_path: Path) -> None:
        _config.save({"repo_dir": str(tmp_path), "bridge_port": self.dead_port})
        _bridge_log_path().parent.mkdir(parents=True, exist_ok=True)
        _bridge_log_path().write_text(_BRIDGE_LOG_WITH_QR, encoding="utf-8")
        _bridge_pid_path().write_text("999999999", encoding="utf-8")
        result = json.loads(auth_tools(WhatsAppAgent())["wait_for_whatsapp_pairing"](timeout=5))
        assert result["ok"] is False and "no longer running" in result["error"]

    def test_channel_system_prompt_mentions_pairing_flow(self) -> None:
        prompt = WhatsAppAgent.channel_system_prompt
        assert "start_whatsapp_bridge()" in prompt and "wait_for_whatsapp_pairing()" in prompt

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the generic IMAP/SMTP Email channel agent.

Exercises real code paths on real ``email.message`` objects — no
mocks, no test doubles, and no network calls beyond the loopback
IMAP-over-TLS stand-in that ``recent_messages`` reads.  Config state is
isolated by pointing ``KISS_HOME`` at a per-test temporary directory
(the same isolation pattern the other channel tests rely on).
"""

from __future__ import annotations

import base64
import email
import imaplib
import json
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import formatdate
from pathlib import Path

import pytest

import kiss.agents.third_party_agents.email.email_sea as email_agent_mod
from kiss.agents.third_party_agents.email.email_sea import (
    _HEAD_BYTES,
    EmailAgent,
    EmailChannelBackend,
    _build_outbound,
    _config,
    _is_automated_mail,
    _normalize_mail,
)
from kiss.tests.agents.third_party_agents.email_test_utils import (
    _ImapLiteServer,
    _make_ssl_context,
    raw_plain,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import tools_by_name

_AUTH_TRIO = {"check_email_auth", "authenticate_email", "clear_email_auth"}
_BACKEND_TOOLS = {"send_email", "list_unread_emails", "read_email", "mark_email_read"}


pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


def _authenticate(agent: EmailAgent) -> None:
    """Configure the agent with valid test credentials."""
    result = tools_by_name(agent)["authenticate_email"](
        imap_host="imap.example.com",
        smtp_host="smtp.example.com",
        email_address="bot@example.com",
        password="app-password",
    )
    assert json.loads(result)["ok"] is True


_RAW_MULTIPART = b"""\
From: Bob <bob@example.com>\r
To: bot@example.com\r
Subject: =?utf-8?b?SMOpbGxv?=\r
Date: Tue, 02 Jan 2024 08:30:00 +0000\r
Message-ID: <multi42@example.com>\r
MIME-Version: 1.0\r
Content-Type: multipart/alternative; boundary="XYZ"\r
\r
--XYZ\r
Content-Type: text/plain; charset="utf-8"\r
\r
plain body wins\r
--XYZ\r
Content-Type: text/html; charset="utf-8"\r
\r
<p>html body loses</p>\r
--XYZ--\r
"""


class TestAuthFlow:
    """Agent instantiation and the authentication tool trio."""

    def test_authenticate_persists_config(self, isolated_kiss_home: Path) -> None:
        """authenticate_email persists a 0600 config with port/security defaults."""
        agent = EmailAgent()
        _authenticate(agent)
        path = _config.path
        assert path.exists()
        assert path.is_relative_to(isolated_kiss_home)
        if sys.platform != "win32":
            assert path.stat().st_mode & 0o777 == 0o600
        cfg = json.loads(path.read_text(encoding="utf-8"))
        assert cfg["imap_host"] == "imap.example.com"
        assert cfg["smtp_host"] == "smtp.example.com"
        assert cfg["email_address"] == "bot@example.com"
        assert cfg["password"] == "app-password"
        assert cfg["imap_port"] == "993"
        assert cfg["smtp_port"] == "465"
        assert cfg["smtp_security"] == "ssl"

    def test_check_and_clear_auth(self) -> None:
        """check_email_auth reports the config; clear_email_auth removes it."""
        agent = EmailAgent()
        assert "Not configured" in tools_by_name(agent)["check_email_auth"]()
        _authenticate(agent)
        status = json.loads(tools_by_name(agent)["check_email_auth"]())
        assert status["ok"] is True
        assert status["email_address"] == "bot@example.com"
        assert status["smtp_security"] == "ssl"
        assert "cleared" in tools_by_name(agent)["clear_email_auth"]()
        assert not _config.path.exists()
        assert agent._is_authenticated() is False

    def test_authenticated_agent_exposes_backend_tools(self) -> None:
        """After authentication a fresh agent exposes the backend tool methods."""
        _authenticate(EmailAgent())
        agent = EmailAgent()
        assert agent._is_authenticated() is True
        names = {t.__name__ for t in agent._get_tools()}
        assert _AUTH_TRIO <= names
        assert _BACKEND_TOOLS <= names

    def test_authenticate_rejects_bad_input(self) -> None:
        """Empty fields, bad security modes, and bad ports are rejected unsaved."""
        agent = EmailAgent()
        auth = tools_by_name(agent)["authenticate_email"]
        assert auth("", "s", "e@x.com", "p") == "imap_host cannot be empty."
        assert auth("i", "s", "e@x.com", "p", smtp_security="tls") == (
            "smtp_security must be 'ssl' or 'starttls'."
        )
        assert auth("i", "s", "e@x.com", "p", imap_port="abc") == "imap_port must be a port number."
        assert auth("i", "s", "e@x.com", "p", smtp_port="") == "smtp_port must be a port number."
        assert not _config.path.exists()
        assert agent._is_authenticated() is False

    def test_authenticate_accepts_starttls(self) -> None:
        """Custom ports and starttls security are persisted verbatim."""
        agent = EmailAgent()
        result = tools_by_name(agent)["authenticate_email"](
            imap_host="imap.example.com",
            smtp_host="smtp.example.com",
            email_address="bot@example.com",
            password="pw",
            imap_port="1993",
            smtp_port="587",
            smtp_security="starttls",
        )
        assert json.loads(result)["ok"] is True
        cfg = json.loads(_config.path.read_text(encoding="utf-8"))
        assert (cfg["imap_port"], cfg["smtp_port"], cfg["smtp_security"]) == (
            "1993",
            "587",
            "starttls",
        )


class TestMailNormalization:
    """RFC822 parsing and normalization on real email.message objects."""

    def test_plain_message(self) -> None:
        """A plain-text mail normalizes to the channel message shape."""
        msg = email.message_from_bytes(raw_plain())
        normalized = _normalize_mail(msg, "INBOX")
        assert normalized["user"] == "alice@example.com"
        assert normalized["username"] == "Alice Example"
        assert normalized["subject"] == "Hello there"
        assert normalized["text"] == "Subject: Hello there\n\nHi bot, please help."
        assert normalized["channel_id"] == "INBOX"
        assert normalized["thread_ts"] == "<abc123@example.com>"
        assert normalized["ts"] == "1704110400.0"
        assert normalized["reply_to"] == ""

    def test_multipart_prefers_plain_and_decodes_subject(self) -> None:
        """Multipart mail yields the text/plain body and RFC 2047 subjects decode."""
        msg = email.message_from_bytes(_RAW_MULTIPART)
        normalized = _normalize_mail(msg, "Work")
        assert normalized["subject"] == "H\u00e9llo"
        assert normalized["text"] == "Subject: H\u00e9llo\n\nplain body wins"
        assert normalized["channel_id"] == "Work"
        assert normalized["thread_ts"] == "<multi42@example.com>"

    def test_missing_headers_are_tolerated(self) -> None:
        """Mail without Date/Message-ID/Subject still normalizes."""
        msg = email.message_from_bytes(raw_plain(Date="", Subject="", **{"Message-ID": ""}))
        normalized = _normalize_mail(msg, "INBOX")
        assert normalized["ts"] == ""
        assert normalized["thread_ts"] == ""
        assert normalized["text"] == "Subject: \n\nHi bot, please help."


class TestAutomatedMailFiltering:
    """Each Hermes-style automated-mail drop rule, plus the pass case."""

    def test_human_mail_is_not_automated(self) -> None:
        """Ordinary human mail passes the filter."""
        assert _is_automated_mail(email.message_from_bytes(raw_plain())) is False

    @pytest.mark.parametrize(
        "sender",
        [
            "noreply@example.com",
            "no-reply@example.com",
            "donotreply@example.com",
            "MAILER-DAEMON@example.com",
            "Bank <alerts.noreply@bank.example>",
        ],
    )
    def test_noreply_senders(self, sender: str) -> None:
        """No-reply style From addresses are automated."""
        assert _is_automated_mail(email.message_from_bytes(raw_plain(From=sender))) is True

    def test_auto_submitted(self) -> None:
        """Auto-Submitted != 'no' is automated; 'no' is not."""
        auto = email.message_from_bytes(raw_plain(**{"Auto-Submitted": "auto-generated"}))
        assert _is_automated_mail(auto) is True
        manual = email.message_from_bytes(raw_plain(**{"Auto-Submitted": "No"}))
        assert _is_automated_mail(manual) is False

    @pytest.mark.parametrize("precedence", ["bulk", "junk", "list", "Bulk"])
    def test_precedence(self, precedence: str) -> None:
        """Precedence bulk/junk/list is automated."""
        msg = email.message_from_bytes(raw_plain(Precedence=precedence))
        assert _is_automated_mail(msg) is True

    def test_precedence_first_class_is_fine(self) -> None:
        """Other Precedence values are not automated."""
        msg = email.message_from_bytes(raw_plain(Precedence="first-class"))
        assert _is_automated_mail(msg) is False

    def test_list_id(self) -> None:
        """A List-Id header marks mailing-list mail as automated."""
        msg = email.message_from_bytes(raw_plain(**{"List-Id": "<dev.lists.example.com>"}))
        assert _is_automated_mail(msg) is True


class TestOutboundConstruction:
    """Reply-header construction for outbound MIME messages."""

    def test_reply_sets_threading_headers(self) -> None:
        """Replies carry In-Reply-To/References and a 'Re: ' subject."""
        msg = _build_outbound(
            "bot@example.com",
            "alice@example.com",
            "Hello there",
            "On it!",
            in_reply_to="<abc123@example.com>",
        )
        assert msg["In-Reply-To"] == "<abc123@example.com>"
        assert msg["References"] == "<abc123@example.com>"
        assert msg["Subject"] == "Re: Hello there"
        assert msg["From"] == "bot@example.com"
        assert msg["To"] == "alice@example.com"
        assert msg.get_content().strip() == "On it!"

    def test_reply_adds_angle_brackets_and_keeps_re(self) -> None:
        """Bare Message-IDs get angle brackets; 'Re:' subjects are not doubled."""
        msg = _build_outbound(
            "bot@example.com", "a@x.com", "RE: Hello", "body", in_reply_to="abc123@example.com"
        )
        assert msg["In-Reply-To"] == "<abc123@example.com>"
        assert msg["Subject"] == "RE: Hello"

    def test_fresh_mail_has_no_threading_headers(self) -> None:
        """Non-replies have no threading headers and an unmodified subject."""
        msg = _build_outbound("bot@example.com", "a@x.com", "Weekly report", "body")
        assert msg["In-Reply-To"] is None
        assert msg["References"] is None
        assert msg["Subject"] == "Weekly report"


class TestBackendBehavior:
    """Backend logic that needs no network."""

    def test_is_from_bot(self) -> None:
        """is_from_bot matches the configured address against From, case-insensitively."""
        backend = EmailChannelBackend()
        assert backend.is_from_bot({"user": "bot@example.com"}) is False
        backend._cfg = {"email_address": "Bot@Example.com"}
        assert backend.is_from_bot({"user": "bot@example.com"}) is True
        assert backend.is_from_bot({"user": "alice@example.com"}) is False
        # Reply-To routes replies; it never decides who sent the mail.
        assert backend.is_from_bot({"user": "bot@example.com", "reply_to": "h@x.com"}) is True
        assert backend.is_from_bot({"user": "h@x.com", "reply_to": "bot@example.com"}) is False

    def test_connect_without_config(self) -> None:
        """connect() fails cleanly when no config is stored."""
        backend = EmailChannelBackend()
        assert backend.connect() is False
        assert backend.connection_info == "No email config found."

    def test_connect_with_config(self) -> None:
        """connect() loads the persisted config."""
        _authenticate(EmailAgent())
        backend = EmailChannelBackend()
        assert backend.connect() is True
        assert backend.connection_info == "Email configured for bot@example.com"
        assert backend._cfg["imap_host"] == "imap.example.com"

    def test_resolve_outbound_finds_the_route_by_mailbox_and_identity(self) -> None:
        """A polled mail's route is kept per mailbox ("" is INBOX); an address is its own route."""
        backend = EmailChannelBackend()
        backend._threads["INBOX", "1.7"] = {
            "subject": "Hello there",
            "from": "alice@example.com",
            "message_id": "<abc123@example.com>",
        }
        answered = ("alice@example.com", "Hello there", "<abc123@example.com>")
        assert backend._resolve_outbound("", "1.7") == answered
        assert backend._resolve_outbound("INBOX", "1.7") == answered
        assert backend._resolve_outbound("Archive", "1.7") == ("Archive", "your message", "")
        assert backend._resolve_outbound("carol@example.com", "1.7") == (
            "carol@example.com",
            "your message",
            "",
        )

    def test_resolve_outbound_uncached_and_fresh(self) -> None:
        """Uncached replies get a fallback subject; fresh mail gets the default."""
        backend = EmailChannelBackend()
        assert backend._resolve_outbound("INBOX", "<gone@example.com>") == (
            "INBOX",
            "your message",
            "<gone@example.com>",
        )
        assert backend._resolve_outbound("bob@example.com", "") == (
            "bob@example.com",
            "Message from KISS Email Agent",
            "",
        )

    def test_tool_method_discovery(self) -> None:
        """Channel protocol methods are hidden; email tools are exposed."""
        backend = EmailChannelBackend()
        names = {t.__name__ for t in backend.get_tool_methods()}
        assert names == _BACKEND_TOOLS

    def test_send_email_reports_errors_as_json(self) -> None:
        """Tool methods never raise: an unconfigured send returns an error JSON."""
        backend = EmailChannelBackend()
        result = json.loads(backend.send_email("a@x.com", "hi", "body"))
        assert result["ok"] is False
        assert result["error"]

    def test_make_backend_exits_without_config(self, capsys: pytest.CaptureFixture) -> None:
        """_make_backend prints a hint and exits when unconfigured."""
        with pytest.raises(SystemExit):
            email_agent_mod._make_backend()
        assert "Not configured" in capsys.readouterr().out

    def test_make_backend_with_config(self) -> None:
        """_make_backend returns a configured backend."""
        _authenticate(EmailAgent())
        backend = email_agent_mod._make_backend()
        assert backend._cfg["email_address"] == "bot@example.com"


_SINCE = 1796702400.0  # 2026-12-08 04:00:00 UTC
_Inbox = tuple[EmailChannelBackend, _ImapLiteServer]


@pytest.fixture()
def inbox(tmp_path: Path) -> Iterator[_Inbox]:
    """The backend of ``bot@example.com`` and the IMAP stand-in that holds its INBOX."""
    imap = _ImapLiteServer(_make_ssl_context(tmp_path))
    try:
        _config.save(
            {
                "imap_host": "127.0.0.1",
                "imap_port": str(imap.port),
                "smtp_host": "127.0.0.1",
                "email_address": "bot@example.com",
                "password": "app-password",
            }
        )
        backend = EmailChannelBackend()
        assert backend.connect() is True
        yield backend, imap
    finally:
        imap.close()


@pytest.fixture()
def zone_behind_utc() -> Iterator[None]:
    """Put the process 8 hours behind UTC, where a date read as local time would show.

    Windows cannot (it has no ``time.tzset``): there the test runs in the machine's own zone.
    """
    if not hasattr(time, "tzset"):
        yield
        return
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TZ", "PST8")
        time.tzset()
        yield
    time.tzset()


def _deliver(imap: _ImapLiteServer, when: float, zone_hours: int = 0, /, **headers: str) -> None:
    """Deliver a mail sent at *when* (epoch seconds) to a server *zone_hours* east of UTC."""
    received = datetime.fromtimestamp(when, timezone(timedelta(hours=zone_hours)))
    imap.add_message(raw_plain(Date=formatdate(when, usegmt=True), **headers), "", received)


def _fetched(imap: _ImapLiteServer) -> list[str]:
    """The sequence numbers the stand-in was asked to fetch, in order."""
    return [command.split()[1] for command in imap.commands if command.startswith("FETCH ")]


class TestRecentMessages:
    """``recent_messages`` of the real backend, read from the IMAP stand-in."""

    def test_reads_from_the_day_before_and_changes_nothing(self, inbox: _Inbox) -> None:
        """One EXAMINE session: SEARCH from the day before *since*, peeked heads, no flag set."""
        backend, imap = inbox
        _deliver(imap, _SINCE - 30 * 3600, Subject="Two days ago")
        # 05:00 UTC on 8 Dec is 21:00 on 7 Dec in UTC-8, the day that server files the mail under.
        _deliver(imap, _SINCE + 3600, -8, Subject="Late evening")
        _deliver(imap, _SINCE + 7200, Subject="Today")
        messages = backend.recent_messages(_SINCE, 10)
        # Each with the time it arrived, which the server names in its own time zone.
        assert [(m["text"].split(":")[0], m["time"]) for m in messages] == [
            ("Today", _SINCE + 7200), ("Late evening", _SINCE + 3600),
        ]
        assert imap.commands[2:] == [
            "EXAMINE INBOX",
            "SEARCH SINCE 7-Dec-2026",
            "FETCH 3 (INTERNALDATE BODY.PEEK[]<0.16384>)",
            "FETCH 2 (INTERNALDATE BODY.PEEK[]<0.16384>)",
            "LOGOUT",
        ]
        assert imap.unseen() == [1, 2, 3]

    def test_maps_time_sender_place_text_and_own_mail(self, inbox: _Inbox) -> None:
        """Time of arrival, display name else address, ``subject: body``, own mail marked."""
        backend, imap = inbox
        _deliver(imap, _SINCE + 60, From="BOT@example.com", Subject="Re: Review")
        # Written before the window and delivered in it: the time is the server's, not the Date.
        sent = formatdate(_SINCE - 1, usegmt=True)
        raw = raw_plain(From="Ann Lee <ann@example.com>", Subject="Review", Date=sent)
        imap.add_message(raw, "", datetime.fromtimestamp(_SINCE + 120, UTC))
        ann, own = backend.recent_messages(_SINCE, 10)
        assert ann == {
            "time": _SINCE + 120,
            "sender": "Ann Lee",
            "where": "inbox",
            "text": "Review: Hi bot, please help.",
            "mine": False,
        }
        assert (own["sender"], own["mine"]) == ("BOT@example.com", True)

    def test_text_is_the_subject_and_the_body_that_the_mail_has(self, inbox: _Inbox) -> None:
        """The one of subject and body a mail has stands alone; a mail with neither has no text."""
        backend, imap = inbox
        body = b"Hi bot, please help.\r\n"
        _deliver(imap, _SINCE + 60, Subject="")
        imap.add_message(raw_plain(Subject="Ping").replace(body, b""), "")
        imap.add_message(raw_plain(Subject="").replace(body, b""), "")
        texts = [m["text"] for m in backend.recent_messages(_SINCE, 10)]
        assert texts == ["", "Ping", "Hi bot, please help."]

    def test_date_ending_in_minus_zero_is_utc_in_any_zone(
        self, inbox: _Inbox, zone_behind_utc: None
    ) -> None:
        """Where the server names no arrival time, the ``Date`` header gives the time.

        A ``-0000`` date (``formatdate`` writes it) is a UTC time, not the machine's; an
        arrival time is exact in any zone too.
        """
        backend, imap = inbox
        imap.add_message(raw_plain(Date=formatdate(_SINCE + 60)), "")
        _deliver(imap, _SINCE + 120, 5)
        times = [m["time"] for m in backend.recent_messages(_SINCE, 10)]
        assert times == [_SINCE + 120, _SINCE + 60]

    def test_newest_first_up_to_the_limit_past_an_unreadable_mail(self, inbox: _Inbox) -> None:
        """The newest *limit* mails, newest first; one whose FETCH has no body is passed over."""
        backend, imap = inbox
        for minute in range(1, 5):
            _deliver(imap, _SINCE + 60 * minute, Subject=f"Mail {minute}")
        imap.add_message(None, "")  # expunged by another session
        messages = backend.recent_messages(_SINCE, 2)
        assert [m["text"].split(":")[0] for m in messages] == ["Mail 4", "Mail 3"]
        assert _fetched(imap) == ["5", "4", "3"]
        # A mail that arrived before the window and was filed last (moved back into the
        # inbox) takes no place of the limit either.
        _deliver(imap, _SINCE - 1, Subject="Filed again")
        assert backend.recent_messages(_SINCE, 2) == messages

    def test_bulk_mail_is_skipped_within_three_times_the_limit(self, inbox: _Inbox) -> None:
        """List and bulk mail is passed over, an auto-reply kept; 3 x limit mails are looked at."""
        backend, imap = inbox
        _deliver(imap, _SINCE + 60, Subject="Out of office", **{"Auto-Submitted": "auto-replied"})
        _deliver(imap, _SINCE + 120, Precedence="bulk")
        _deliver(imap, _SINCE + 180, **{"List-Id": "<dev.lists.example.com>"})
        _deliver(imap, _SINCE + 240, Precedence="list")
        assert backend.recent_messages(_SINCE, 1) == []
        assert _fetched(imap) == ["4", "3", "2"]
        kept = backend.recent_messages(_SINCE, 2)
        assert [m["text"] for m in kept] == ["Out of office: Hi bot, please help."]

    def test_empty_inbox_is_empty_and_a_refused_search_raises(self, inbox: _Inbox) -> None:
        """No mail is an empty list; a SEARCH answered ``NO`` is an error, not no mail."""
        backend, imap = inbox
        assert backend.recent_messages(_SINCE, 10) == []
        imap.refuse_search = True
        with pytest.raises(imaplib.IMAP4.error, match="SERVERBUG"):
            backend.recent_messages(_SINCE, 10)
        assert imap.commands[-1] == "LOGOUT"

    def test_a_fetch_refused_for_every_mail_found_raises(self, inbox: _Inbox) -> None:
        """Mail that was found and cannot be fetched is an error, not an empty inbox."""
        backend, imap = inbox
        _deliver(imap, _SINCE + 60)
        _deliver(imap, _SINCE + 120)
        imap.refuse_fetch = True
        assert backend.recent_messages(_SINCE, 0) == []  # none asked for, none fetched
        with pytest.raises(imaplib.IMAP4.error, match="FETCH failed for all 2 messages tried"):
            backend.recent_messages(_SINCE, 10)
        assert _fetched(imap) == ["2", "1"] and imap.commands[-1] == "LOGOUT"

    def test_large_mail_is_read_from_its_head(self, inbox: _Inbox) -> None:
        """A mail with a 60 KB attachment yields its subject and text from the first 16 KB."""
        backend, imap = inbox
        mail = EmailMessage()
        mail["Subject"] = "Quarterly numbers"
        mail.set_content("Please check page 3.")
        mail.add_attachment(bytes(60000), maintype="application", subtype="octet-stream")
        assert len(mail.as_bytes()) > _HEAD_BYTES
        imap.add_message(mail.as_bytes(), "")
        [message] = backend.recent_messages(_SINCE, 10)
        assert message["text"] == "Quarterly numbers: Please check page 3."

    def test_long_base64_text_decodes_wherever_the_head_is_cut(self, inbox: _Inbox) -> None:
        """The start of a base64 text longer than the head is readable at every cut position.

        Each subject is one character longer, so the cut moves through six positions of a
        base64 line; one of any six leaves a single character over, which does not decode.
        """
        backend, imap = inbox
        text = base64.encodebytes(b"Please review the parser fix. " * 800).replace(b"\n", b"\r\n")
        for shift in range(6):
            headers = {"Subject": "Review" + "!" * shift, "Content-Transfer-Encoding": "base64"}
            imap.add_message(raw_plain(**headers).replace(b"Hi bot, please help.\r\n", text), "")
        messages = backend.recent_messages(_SINCE, 10)
        assert [m["text"].split(". ")[0] for m in messages] == [
            f"Review{'!' * shift}: Please review the parser fix" for shift in reversed(range(6))
        ]

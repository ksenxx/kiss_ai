# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end reproduction and fix test for email redelivery (G-RC3).

Email poll mode searches ``UNSEEN`` with a peek fetch and never
advances a cursor, so before the fix every still-unread email spawned a
fresh task and a fresh SMTP reply on EVERY tick.  The fix: the channel
runner now calls an optional ``ack_message`` backend hook after
handling a message, and the email backend implements it by marking the
mail ``\\Seen``.

These tests drive the REAL ``EmailChannelBackend`` — stdlib
``imaplib.IMAP4_SSL`` and ``smtplib.SMTP_SSL`` clients — against a
minimal in-test IMAP and SMTP server pair speaking real TLS with a
loopback certificate issued by the product's ``tls_certs``.  The
servers are real socket servers, not mocks of any KISS code.

The runner is the real ``ChannelRunner``: its ``_launch_task`` goes over
the wire (``run_agent_via_kiss_web`` → ``sorcar.run``) to a
:class:`RecordingDaemon` that records every ``run`` command and answers
with a scripted result text, so the prompts asserted below are the ones
the daemon actually received.
"""

from __future__ import annotations

import email
import json
import logging
import ssl
from collections.abc import Iterator
from contextlib import ExitStack, closing
from pathlib import Path

import pytest

from kiss.agents.third_party_agents import _kiss_web_launcher
from kiss.agents.third_party_agents._channel_agent_utils import ChannelRunner
from kiss.agents.third_party_agents.email.email_sea import EmailChannelBackend, _config
from kiss.agents.third_party_agents.irc import irc_sea
from kiss.tests.agents.third_party_agents.email_test_utils import (
    _ImapLiteServer,
    _make_ssl_context,
    _TlsLiteServer,
    raw_plain,
)
from kiss.tests.agents.third_party_agents.irc_test_utils import IRCServer, read_lines
from kiss.tests.agents.third_party_agents.muse_test_utils import wait_until
from kiss.tests.agents.third_party_agents.recording_daemon import (
    RecordingDaemon,
    serve_recording_daemon,
)

_REPLY_TEXT = "handled your request"

_RAW_MAIL = raw_plain(**{"Subject": "Need help", "Message-ID": "<need-help-1@example.com>"})


class _SmtpLiteServer(_TlsLiteServer):
    """Threaded SMTP-subset server over implicit TLS recording deliveries.

    While ``refuse`` is set every recipient is refused, so nothing is delivered.
    """

    def __init__(self, ssl_context: ssl.SSLContext) -> None:
        self.deliveries: list[bytes] = []
        self.refuse = False
        super().__init__(ssl_context)

    def _serve(self, tls: ssl.SSLSocket) -> None:
        """Serve one SMTP connection."""
        fp = tls.makefile("rwb")
        fp.write(b"220 rr-test SMTP\r\n")
        fp.flush()
        while True:
            line = fp.readline()
            if not line:
                return
            verb = line.decode("utf-8", errors="replace").strip().upper()
            if verb.startswith("EHLO") or verb.startswith("HELO"):
                fp.write(b"250-rr-test\r\n250 AUTH PLAIN LOGIN\r\n")
            elif verb.startswith("AUTH"):
                fp.write(b"235 2.7.0 accepted\r\n")
            elif verb.startswith("RCPT") and self.refuse:
                fp.write(b"550 mailbox unavailable\r\n")
            elif verb.startswith("MAIL") or verb.startswith("RCPT"):
                fp.write(b"250 OK\r\n")
            elif verb.startswith("DATA"):
                fp.write(b"354 go ahead\r\n")
                fp.flush()
                body = b""
                while not body.endswith(b"\r\n.\r\n"):
                    chunk = fp.readline()
                    if not chunk:
                        return
                    body += chunk
                self.deliveries.append(body)
                fp.write(b"250 OK delivered\r\n")
            elif verb.startswith("QUIT"):
                fp.write(b"221 bye\r\n")
                fp.flush()
                return
            else:
                fp.write(b"250 OK\r\n")
            fp.flush()


@pytest.fixture()
def daemon() -> Iterator[RecordingDaemon]:
    """A recording daemon every real ``ChannelRunner._launch_task`` reaches.

    ``run_agent_via_kiss_web`` resolves its endpoint file from the
    module-level ``_ENDPOINT_FILE_OVERRIDE`` when the caller passes
    none, so the runner's launch travels the real wire to this stand-in,
    which answers every task with ``_REPLY_TEXT``.
    """
    with serve_recording_daemon(
        _kiss_web_launcher, "_ENDPOINT_FILE_OVERRIDE", text=_REPLY_TEXT, chat_id="chat-email"
    ) as stand_in:
        yield stand_in


@pytest.fixture()
def mail_stack(
    tmp_path: Path,
) -> Iterator[tuple[EmailChannelBackend, _ImapLiteServer, _SmtpLiteServer]]:
    """A configured email backend wired to live IMAP/SMTP-lite servers.

    Each server registers its own ``close`` as soon as it exists, so a
    failure while starting the second one still stops the first.
    """
    with ExitStack() as stack:
        context = _make_ssl_context(tmp_path)
        imap = _ImapLiteServer(context)
        stack.callback(imap.close)
        smtp = _SmtpLiteServer(context)
        stack.callback(smtp.close)
        _config.save(
            {
                "imap_host": "127.0.0.1",
                "imap_port": str(imap.port),
                "smtp_host": "127.0.0.1",
                "smtp_port": str(smtp.port),
                "smtp_security": "ssl",
                "email_address": "bot@example.com",
                "password": "app-password",
            }
        )
        yield EmailChannelBackend(), imap, smtp


class TestEmailRedeliveryStops:
    """The G-RC3 reproduction: one mail, two ticks, exactly one task+reply."""

    def test_two_ticks_process_one_mail_once(
        self,
        mail_stack: tuple[EmailChannelBackend, _ImapLiteServer, _SmtpLiteServer],
        daemon: RecordingDaemon,
    ) -> None:
        """Tick 1 handles, replies, and acks; tick 2 redelivers nothing."""
        backend, imap, smtp = mail_stack
        imap.add_message(_RAW_MAIL, "<need-help-1@example.com>")
        runner = ChannelRunner(backend=backend, channel_name="", agent_name="RR Email Test")

        assert runner.run_once() == 1
        assert len(daemon.launched_prompts) == 1
        assert "please help" in daemon.launched_prompts[0]
        assert len(smtp.deliveries) == 1
        reply = smtp.deliveries[0].decode("utf-8", errors="replace")
        assert _REPLY_TEXT in reply
        assert "In-Reply-To: <need-help-1@example.com>" in reply
        # The ack marked the mail read on the server.
        assert imap.unseen() == []
        assert any("\\Seen" in flags for flags in imap.stored_flags)

        # Pre-fix, the still-unread mail was handled again every tick.
        assert runner.run_once() == 0
        assert len(daemon.launched_prompts) == 1
        assert len(smtp.deliveries) == 1

    def test_new_mail_after_ack_is_still_picked_up(
        self,
        mail_stack: tuple[EmailChannelBackend, _ImapLiteServer, _SmtpLiteServer],
        daemon: RecordingDaemon,
    ) -> None:
        """Acking one mail must not suppress genuinely new mail."""
        backend, imap, smtp = mail_stack
        imap.add_message(_RAW_MAIL, "<need-help-1@example.com>")
        runner = ChannelRunner(backend=backend, channel_name="", agent_name="RR Email Test")
        assert runner.run_once() == 1
        second = _RAW_MAIL.replace(b"need-help-1", b"need-help-2")
        imap.add_message(second, "<need-help-2@example.com>")
        assert runner.run_once() == 1
        assert len(daemon.launched_prompts) == 2
        assert len(smtp.deliveries) == 2
        assert imap.unseen() == []


def _replies(smtp: _SmtpLiteServer) -> list[tuple[str, str, str]]:
    """Return ``(To, Subject, In-Reply-To)`` of every delivery, ``""`` for a header it lacks."""
    mails = [email.message_from_bytes(delivery) for delivery in smtp.deliveries]
    return [(str(m["To"]), str(m["Subject"]), str(m["In-Reply-To"] or "")) for m in mails]


class TestEmailIdentity:
    """A polled mail is named by its UID, not by a header it may lack or share."""

    def test_mails_without_an_id_or_with_a_shared_one_are_answered_one_each(
        self,
        mail_stack: tuple[EmailChannelBackend, _ImapLiteServer, _SmtpLiteServer],
        daemon: RecordingDaemon,
    ) -> None:
        """Each mail gets its own reply, to its own sender, and is read after one tick."""
        backend, imap, smtp = mail_stack
        no_id = _RAW_MAIL.replace(b"Message-ID: <need-help-1@example.com>\r\n", b"")
        imap.add_message(no_id, "")
        imap.add_message(no_id.replace(b"alice@", b"bob@").replace(b"Need help", b"Other"), "")
        imap.add_message(_RAW_MAIL.replace(b"alice@", b"carol@"), "<need-help-1@example.com>")
        imap.add_message(_RAW_MAIL.replace(b"alice@", b"dave@"), "<need-help-1@example.com>")
        runner = ChannelRunner(backend=backend, channel_name="", agent_name="RR Email Test")
        assert runner.run_once() == 4
        assert _replies(smtp) == [
            ("alice@example.com", "Need help", ""),  # no Message-ID: nothing made up to answer
            ("bob@example.com", "Other", ""),
            ("carol@example.com", "Re: Need help", "<need-help-1@example.com>"),
            ("dave@example.com", "Re: Need help", "<need-help-1@example.com>"),
        ]
        assert imap.unseen() == []
        assert runner.run_once() == 0 and len(smtp.deliveries) == 4

    def test_unread_mail_of_strangers_does_not_keep_later_mail_out(
        self,
        mail_stack: tuple[EmailChannelBackend, _ImapLiteServer, _SmtpLiteServer],
        daemon: RecordingDaemon,
        tmp_path: Path,
    ) -> None:
        """A full poll of mail nobody approved is followed by the mail after it."""
        backend, imap, smtp = mail_stack
        for n in range(50):
            stranger = _RAW_MAIL.replace(b"alice@", f"stranger{n}@".encode())
            imap.add_message(stranger, f"<stranger-{n}@example.com>")
        imap.add_message(_RAW_MAIL, "<need-help-1@example.com>")
        runner = ChannelRunner(
            backend=backend,
            channel_name="",
            agent_name="RR Email Test",
            allow_users=["alice@example.com"],
            state_path=tmp_path / "state.json",
        )
        assert [runner.run_once() for _ in range(3)] == [0, 1, 0]
        assert _replies(smtp) == [
            ("alice@example.com", "Re: Need help", "<need-help-1@example.com>")
        ]
        assert imap.unseen() == list(range(1, 51))  # the strangers' mail stays unread

    def test_pending_reply_is_delivered_by_a_later_process(
        self,
        mail_stack: tuple[EmailChannelBackend, _ImapLiteServer, _SmtpLiteServer],
        daemon: RecordingDaemon,
        tmp_path: Path,
    ) -> None:
        """A reply SMTP refused is sent by the next process, by the route kept with the reply."""
        _, imap, smtp = mail_stack
        state = tmp_path / "state.json"
        imap.add_message(_RAW_MAIL, "<need-help-1@example.com>")
        imap.add_message(_RAW_MAIL.replace(b"alice@", b"bob@"), "<need-help-2@example.com>")
        smtp.refuse = True
        assert self._tick(state) == 2
        assert smtp.deliveries == [] and imap.unseen() == []
        smtp.refuse = False
        imap.expunge(2)  # bob's mail is gone: the reply still knows whom it is for
        assert self._tick(state) == 0
        assert len(daemon.launched_prompts) == 2
        assert _replies(smtp) == [
            ("alice@example.com", "Re: Need help", "<need-help-1@example.com>"),
            ("bob@example.com", "Re: Need help", "<need-help-1@example.com>"),
        ]
        assert all(f"(recovered reply) {_REPLY_TEXT}" in d.decode() for d in smtp.deliveries)
        assert json.loads(state.read_text())["ledger"] == []
        # The unnamed mailbox is INBOX in every process (the server here takes any name).
        selected = {c.split(" ", 1)[1].strip('"') for c in imap.commands if c.startswith("SELECT")}
        assert selected == {"INBOX"}

    def test_pending_reply_is_not_sent_by_another_account(
        self,
        mail_stack: tuple[EmailChannelBackend, _ImapLiteServer, _SmtpLiteServer],
        daemon: RecordingDaemon,
        tmp_path: Path,
    ) -> None:
        """A reply kept for one account's mail waits while another account is configured.

        The next process read the mail again by its UID, in the mailbox
        of whatever account was configured by then, and sent the reply
        to the sender of the mail it found there.  A mail of the other
        account under the same UIDVALIDITY and UID continued the chat of
        the first account's mail.
        """
        _, imap, smtp = mail_stack
        state = tmp_path / "state.json"
        imap.add_message(_RAW_MAIL, "<need-help-1@example.com>")
        smtp.refuse = True
        assert self._tick(state) == 1
        smtp.refuse = False
        first = _config.load()
        assert first is not None
        _config.save({**first, "email_address": "other@example.com"})
        assert self._tick(state) == 0 and smtp.deliveries == []
        # The server plays the other account's mailbox: an unread mail, the same UID.
        imap.messages[0].update(raw=_RAW_MAIL.replace(b"alice@", b"bob@"), seen=False)
        assert self._tick(state) == 1
        assert [command["chatId"] for command in daemon.run_commands] == ["", ""]
        bob = ("bob@example.com", "Re: Need help", "<need-help-1@example.com>")
        assert _replies(smtp) == [bob]
        _config.save(first)
        assert self._tick(state) == 0
        assert _replies(smtp) == [
            bob,
            ("alice@example.com", "Re: Need help", "<need-help-1@example.com>"),
        ]
        assert json.loads(state.read_text())["ledger"] == []

    def test_mailbox_named_like_an_address_is_not_the_recipient(
        self,
        mail_stack: tuple[EmailChannelBackend, _ImapLiteServer, _SmtpLiteServer],
        daemon: RecordingDaemon,
        tmp_path: Path,
    ) -> None:
        """A reply to a polled mail goes to its sender, whatever the mailbox is called.

        A mailbox name with an ``@`` in it was taken for the recipient of
        the reply, sent at once or by a later process.
        """
        _, imap, smtp = mail_stack
        state = tmp_path / "state.json"
        imap.add_message(_RAW_MAIL, "<need-help-1@example.com>")
        smtp.refuse = True
        assert self._tick(state, "team@example.com") == 1 and smtp.deliveries == []
        smtp.refuse = False
        imap.add_message(_RAW_MAIL.replace(b"alice@", b"bob@"), "<need-help-2@example.com>")
        assert self._tick(state, "team@example.com") == 1
        assert [to for to, _, _ in _replies(smtp)] == ["alice@example.com", "bob@example.com"]

    def test_one_identity_in_two_mailboxes_names_two_mails(
        self, mail_stack: tuple[EmailChannelBackend, _ImapLiteServer, _SmtpLiteServer]
    ) -> None:
        """A polled identity names a mail of one mailbox; another mailbox reuses it."""
        backend, imap, smtp = mail_stack
        assert backend.connect() is True
        imap.add_message(_RAW_MAIL, "<need-help-1@example.com>")
        polled = backend.poll_messages("", "", 10)[0]
        imap.messages[0]["raw"] = _RAW_MAIL.replace(b"alice@", b"bob@")  # the server plays Archive
        polled += backend.poll_messages("Archive", "", 10)[0]
        identity = polled[0]["thread_ts"]
        assert identity.startswith("1.1.") and polled[1]["thread_ts"] == identity
        backend.send_message("", "for the INBOX mail", identity)
        backend.send_message("Archive", "for the Archive mail", identity)
        assert [to for to, _, _ in _replies(smtp)] == ["alice@example.com", "bob@example.com"]

    @staticmethod
    def _tick(state: Path, mailbox: str = "") -> int:
        """Run one tick of a new backend and runner over the state file *state*."""
        runner = ChannelRunner(
            backend=EmailChannelBackend(),
            channel_name=mailbox,
            agent_name="RR Email Test",
            state_path=state,
        )
        return runner.run_once()


class TestFoldedHeaders:
    """A header its sender folded over two lines is read as one line."""

    def test_mail_with_folded_headers_is_answered_to_its_sender(
        self,
        mail_stack: tuple[EmailChannelBackend, _ImapLiteServer, _SmtpLiteServer],
        daemon: RecordingDaemon,
    ) -> None:
        """The reply to such a mail is sent, to the address the folded ``From`` names.

        The parser leaves a folded header folded.  The line break of a
        folded ``Subject`` went into the reply's subject, which
        ``EmailMessage`` refuses: the reply was never sent.  A display
        name folded inside its quotes had its first word taken for the
        sender's address, so the reply had no recipient, and a no-reply
        sender written that way was answered.
        """
        backend, imap, smtp = mail_stack
        folded = _RAW_MAIL.replace(b"Need help", b"Need help\r\n with a folded subject")
        imap.add_message(folded, "<need-help-1@example.com>")
        quoted = _RAW_MAIL.replace(b"Alice Example", b'"Alice\r\n Example"')
        imap.add_message(
            quoted.replace(b"need-help-1", b"need-help-2"), "<need-help-2@example.com>"
        )
        robot = quoted.replace(b"alice@", b"noreply@")
        imap.add_message(robot.replace(b"need-help-1", b"need-help-3"), "<need-help-3@example.com>")
        runner = ChannelRunner(backend=backend, channel_name="", agent_name="RR Email Test")
        assert runner.run_once() == 2
        assert len(daemon.launched_prompts) == 2
        answered = [
            (
                "alice@example.com",
                "Re: Need help with a folded subject",
                "<need-help-1@example.com>",
            ),
            ("alice@example.com", "Re: Need help", "<need-help-2@example.com>"),
        ]
        assert _replies(smtp) == answered
        # A reply that an earlier process kept with the folded subject it had read is sent too.
        kept = {
            "from": "bob@example.com",
            "subject": "Need help\r\n again",
            "message_id": "<need-help-4@example.com>",
            "account": "bot@example.com",
        }
        backend.reply_route("", "1.4.000000000000", kept)
        backend.send_message("", _REPLY_TEXT, "1.4.000000000000")
        late = ("bob@example.com", "Re: Need help again", "<need-help-4@example.com>")
        assert _replies(smtp) == [*answered, late]


class TestEmailAckMessage:
    """Direct branches of the email ack hook."""

    def test_ack_of_a_message_no_poll_named_is_a_noop(
        self, mail_stack: tuple[EmailChannelBackend, _ImapLiteServer, _SmtpLiteServer]
    ) -> None:
        """A message without the identity a poll gives cannot be acked; nothing happens."""
        backend, imap, _ = mail_stack
        assert backend.connect() is True
        backend.ack_message("INBOX", {"ts": "1", "thread_ts": ""})
        assert imap.commands == []

    def test_ack_after_the_uids_changed_logs_warning(
        self,
        mail_stack: tuple[EmailChannelBackend, _ImapLiteServer, _SmtpLiteServer],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """An ack under another UIDVALIDITY marks nothing and warns instead of raising."""
        backend, imap, _ = mail_stack
        imap.add_message(_RAW_MAIL, "<need-help-1@example.com>")
        assert backend.connect() is True
        (polled,), _ = backend.poll_messages("INBOX", "0")
        imap.uidvalidity = 2  # the server gave the mailbox's mail new UIDs
        with caplog.at_level(logging.WARNING):
            backend.ack_message("INBOX", polled)
        assert "Could not mark email 1.1" in caplog.text
        assert imap.unseen() == [1] and imap.stored_flags == []
        imap.uidvalidity = 1
        imap.expunge(1)  # a mail that is gone is nobody's to mark: no error, no warning
        caplog.clear()
        backend.ack_message("INBOX", polled)
        assert caplog.text == "" and imap.stored_flags == []


class TestRunnerAckDispatch:
    """ChannelRunner._ack_message with a backend that has no ack hook.

    ``IRCChannelBackend`` is a real cursor-free backend without
    ``ack_message``; it is driven against a loopback IRC listener.

    The runner's other branch — an ``ack_message`` that raises, logged
    as ``ack_message failed`` — is unreachable without a test double:
    the only product ``ack_message`` (email) routes every IMAP failure
    through ``mark_email_read``, which converts any exception into an
    ``ok:false`` result that ``ack_message`` logs as ``Could not mark
    email`` (covered by ``test_ack_unknown_message_logs_warning``).
    """

    def test_backend_without_hook_is_untouched(self, daemon: RecordingDaemon) -> None:
        """A backend without ``ack_message`` processes and replies normally."""
        with closing(IRCServer()) as server:
            irc_sea._config.save({"server": "127.0.0.1", "port": str(server.port), "nick": "bot"})
            backend = irc_sea.IRCChannelBackend()
            try:
                # Deliver one PRIVMSG on a first connection; the reader
                # thread queues it for the next poll.
                assert backend.connect() is True, backend.connection_info
                with server.accept() as first:
                    first.sendall(b":alice!a@example.com PRIVMSG #general :hi\r\n")
                    assert wait_until(lambda: not backend._message_queue.empty())
                    runner = ChannelRunner(backend=backend, channel_name="#general", agent_name="t")
                    # run_once() reconnects, joins, polls the queued message,
                    # launches the task and replies on the new connection.
                    assert runner.run_once() == 1
                assert len(daemon.launched_prompts) == 1
                assert "hi" in daemon.launched_prompts[0]
                with server.accept() as second:
                    lines = read_lines(second, "PRIVMSG")
                assert lines[0] == "NICK bot"
                assert lines[2] == "JOIN #general"
                assert lines[3].startswith("PRIVMSG #general :")
                assert _REPLY_TEXT in lines[3]
            finally:
                backend.disconnect()

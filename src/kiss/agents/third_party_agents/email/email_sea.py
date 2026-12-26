# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Email Agent — channel agent for any IMAP/SMTP mailbox (pure stdlib).

Provides access to a generic email account: unread mail is polled over
IMAP4_SSL and replies are sent over SMTP (implicit SSL or STARTTLS),
Hermes-style.  Automated mail (no-reply senders, ``Auto-Submitted``,
``Precedence: bulk/junk/list``, mailing lists) is dropped from the
channel loop so the agent only answers real people.  Stores config in
``$KISS_HOME/third_party_agents/email/config.json``; the password is
typically an app password.

Usage::

    agent = EmailAgent()
    agent.run(prompt_template="List my unread emails")
"""

from __future__ import annotations

import email
import hashlib
import html
import imaplib
import json
import logging
import re
import smtplib
import sys
import threading
import time
from datetime import UTC
from email.header import decode_header, make_header
from email.message import EmailMessage, Message
from email.utils import formatdate, make_msgid, parseaddr, parsedate_to_datetime
from typing import Any

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
)
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

_EMAIL_DIR = kiss_home() / "third_party_agents" / "email"
_config = ChannelConfig(_EMAIL_DIR, ("imap_host", "smtp_host", "email_address", "password"))

_AUTOMATED_FROM_MARKERS = ("noreply", "no-reply", "donotreply", "mailer-daemon")
_AUTOMATED_PRECEDENCE = ("bulk", "junk", "list")

# How much of a message ``recent_messages`` fetches: the headers and the start of the text.
_HEAD_BYTES = 16384
# The identity ``poll_messages`` gives a mail as its ``thread_ts``: ``<UIDVALIDITY>.<UID>`` of
# the mailbox it was polled from and the account that polled it (``_account_scope``).  It
# names one mail; the ``Message-ID`` header may be missing or shared, and the mailbox of
# another account has the same UIDs.
_POLLED_ID = re.compile(r"(\d+)\.(\d+)\.([0-9a-f]{12})")


def _account_scope(address: str) -> str:
    """Return the part of a polled mail's identity that names the account *address*."""
    return hashlib.sha256(address.lower().encode()).hexdigest()[:12]


class EmailSea(ChannelSea):
    """The ``/email`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/email help``."""
        return (
            "Reads, lists, marks and sends mail in any IMAP/SMTP mailbox (unread mail over "
            "IMAP4_SSL, replies over SMTP, automated senders skipped); use it with "
            '`run_agent(agent="email", task="...")` or the `kiss-email -t \'...\'` CLI, '
            "starting with `kiss-email -t 'authenticate'` to store the mailbox credentials."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Email channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + EmailAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + EmailAgent.channel_system_prompt


def _one_line(value: str) -> str:
    """Return *value* as one line: each line break, with the blanks around it, is one space.

    A line break is any character ``str.splitlines`` splits at, which
    are the ones ``EmailMessage`` refuses in a header value.
    """
    return " ".join(line.strip() for line in value.splitlines()).strip()


def _header(msg: Message, name: str) -> str:
    """Return the header *name* of *msg* unfolded, ``""`` when the mail has none.

    The parser leaves a header that its sender folded over several
    lines (RFC 5322, 2.2.3) folded: ``parseaddr`` then takes the first
    word of a folded display name for the address, and the line break
    cannot go into a header of the reply.
    """
    return _one_line(str(msg.get(name, "")))


def _decode_header_value(value: str) -> str:
    """Decode an RFC 2047 encoded header value to a readable string."""
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return value


def _decode_payload(part: Message) -> str:
    """Decode one non-multipart MIME part's payload to text."""
    payload = part.get_payload(decode=True)
    if not isinstance(payload, bytes):
        return str(part.get_payload())
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def _html_to_text(html_text: str) -> str:
    """Strip HTML tags from markup, returning readable plain text."""
    text = re.sub(r"(?is)<(script|style)\b.*?</\1\s*>", " ", html_text)
    text = re.sub(r"(?i)<br\s*/?>|</p\s*>|</div\s*>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ([,.;:!?])", r"\1", text)
    return re.sub(r" ?\n ?", "\n", text).strip()


def _message_body_text(msg: Message) -> str:
    """Extract the plain-text body from a parsed email message.

    Prefers the ``text/plain`` part; when the mail is HTML-only, the
    ``text/html`` part is stripped of tags as a fallback.
    """
    if msg.is_multipart():
        html_body = ""
        for part in msg.walk():
            if "attachment" in str(part.get("Content-Disposition", "")).lower():
                continue
            content_type = part.get_content_type()
            if content_type == "text/plain":
                return _decode_payload(part).strip()
            if content_type == "text/html" and not html_body:
                html_body = _decode_payload(part)
        return _html_to_text(html_body) if html_body else ""
    if msg.get_content_type() == "text/html":
        return _html_to_text(_decode_payload(msg))
    return _decode_payload(msg).strip()


def _is_automated_mail(msg: Message) -> bool:
    """Return True for automated mail the channel loop must drop.

    A message is automated when its From address contains a no-reply
    marker, it carries ``Auto-Submitted`` other than ``no``, its
    ``Precedence`` is bulk/junk/list, or it has a ``List-Id`` header.
    """
    from_addr = parseaddr(_header(msg, "From"))[1].lower()
    if any(marker in from_addr for marker in _AUTOMATED_FROM_MARKERS):
        return True
    auto_submitted = _header(msg, "Auto-Submitted").lower()
    if auto_submitted and auto_submitted != "no":
        return True
    return _is_bulk_mail(msg)


def _is_bulk_mail(msg: Message) -> bool:
    """Return True for mailing-list and bulk mail.

    Its ``Precedence`` is bulk/junk/list, or it has a ``List-Id`` header.
    """
    if _header(msg, "Precedence").lower() in _AUTOMATED_PRECEDENCE:
        return True
    return msg.get("List-Id") is not None


def _imap_date(timestamp: float) -> str:
    """Format an epoch time as the UTC day IMAP searches by, e.g. ``7-Dec-2026``."""
    _weekday, day, month, year = formatdate(timestamp).split()[:4]
    return f"{int(day)}-{month}-{year}"


def _arrival_time(fetched: list[Any]) -> float:
    """Return the ``INTERNALDATE`` of a FETCH answer in epoch seconds, 0.0 when it names none."""
    for part in fetched:
        arrived = imaplib.Internaldate2tuple(part[0] if isinstance(part, tuple) else part)
        if arrived:
            return time.mktime(arrived)
    return 0.0


def _normalize_mail(msg: Message, mailbox: str) -> dict[str, str]:
    """Normalize a parsed email message to the channel message shape.

    Args:
        msg: Parsed ``email.message.Message``.
        mailbox: IMAP mailbox the message came from.

    Returns:
        Dict with ``ts``, ``user`` (from address), ``username`` (from
        display name), ``text`` (subject + plain-text body),
        ``channel_id`` (mailbox), ``thread_ts`` (Message-ID),
        ``subject``, and ``reply_to`` (Reply-To address, may be empty).
    """
    username, from_addr = parseaddr(_header(msg, "From"))
    reply_to = parseaddr(_header(msg, "Reply-To"))[1]
    subject = _decode_header_value(_header(msg, "Subject")).strip()
    ts = ""
    try:
        date = parsedate_to_datetime(_header(msg, "Date"))
        if date is not None:
            if date.tzinfo is None:  # a ``-0000`` date is UTC, not the machine's zone
                date = date.replace(tzinfo=UTC)
            ts = str(date.timestamp())
    except Exception:
        ts = ""
    return {
        "ts": ts,
        "user": from_addr,
        "username": _decode_header_value(username),
        "text": f"Subject: {subject}\n\n{_message_body_text(msg)}",
        "channel_id": mailbox,
        "thread_ts": _header(msg, "Message-ID"),
        "subject": subject,
        "reply_to": reply_to,
    }


def _reply_route(mail: dict[str, str]) -> dict[str, str]:
    """Return where the reply to a normalized *mail* goes and what it answers.

    ``from`` is the ``Reply-To`` address, else the sender's (standard
    email semantics); ``message_id`` is the real header, ``""`` when
    the mail has none.
    """
    return {
        "from": mail["reply_to"] or mail["user"],
        "subject": mail["subject"],
        "message_id": mail["thread_ts"],
    }


def _quote_mailbox(mailbox: str) -> str:
    """Quote a mailbox name for IMAP commands when it contains a space."""
    if " " in mailbox and not (mailbox.startswith('"') and mailbox.endswith('"')):
        return f'"{mailbox}"'
    return mailbox


def _truncate_text(text: str, limit: int) -> str:
    """Truncate text to *limit* characters, marking the cut."""
    if len(text) <= limit:
        return text
    return text[:limit] + "... [truncated]"


def _store_result(status: str) -> str:
    """JSON result for an IMAP STORE command status."""
    if status != "OK":
        return json.dumps({"ok": False, "error": f"STORE failed with status {status!r}."})
    return json.dumps({"ok": True})


def _angle(message_id: str) -> str:
    """Wrap a Message-ID in angle brackets if missing."""
    message_id = _one_line(message_id)
    if message_id and not message_id.startswith("<"):
        return f"<{message_id}>"
    return message_id


def _build_outbound(
    from_addr: str, to_addr: str, subject: str, body: str, in_reply_to: str = ""
) -> EmailMessage:
    """Build an outbound MIME message, threading it when replying.

    Args:
        from_addr: Sender address.
        to_addr: Recipient address.
        subject: Subject line; prefixed with ``Re: `` when replying
            (unless already present).  A line break in it (an encoded
            word decodes to one, a route kept before headers were read
            unfolded holds one) is sent as a space.
        body: Plain-text body.
        in_reply_to: Message-ID being replied to; sets ``In-Reply-To``
            and ``References``.

    Returns:
        A ready-to-send ``EmailMessage`` with ``Date`` (RFC 5322
        requires it) and a fresh ``Message-ID`` always set.
    """
    msg = EmailMessage()
    if in_reply_to:
        message_id = _angle(in_reply_to)
        msg["In-Reply-To"] = message_id
        msg["References"] = message_id
        if not subject.lower().startswith("re:"):
            subject = f"Re: {subject}"
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg["Subject"] = _one_line(subject)
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid()
    msg.set_content(body)
    return msg


class EmailChannelBackend(ToolMethodBackend):
    """Channel backend for a generic IMAP/SMTP email account.

    Polls UNSEEN mail over IMAP4_SSL and sends threaded replies over
    SMTP (implicit SSL or STARTTLS).  Pure stdlib.
    """

    def __init__(self) -> None:
        self._cfg: dict[str, str] = {}
        # The reply route of each polled mail, by (mailbox, ``thread_ts``).
        self._threads: dict[tuple[str, str], dict[str, str]] = {}
        self._lock = threading.Lock()
        self._connection_info: str = ""

    def connect(self) -> bool:
        """Load the stored email config."""
        cfg = _config.load()
        if not cfg:  # pragma: no branch
            self._connection_info = "No email config found."
            return False
        self._cfg = cfg
        self._connection_info = f"Email configured for {cfg['email_address']}"
        return True

    def _imap_login(self) -> imaplib.IMAP4_SSL:
        """Open and authenticate an IMAP4_SSL connection."""
        port = int(self._cfg.get("imap_port") or "993")
        imap = imaplib.IMAP4_SSL(self._cfg["imap_host"], port, timeout=30)
        imap.login(self._cfg["email_address"], self._cfg["password"])
        return imap

    def _imap_logout(self, imap: imaplib.IMAP4_SSL) -> None:
        """Best-effort IMAP logout."""
        try:
            imap.logout()
        except Exception:
            logger.debug("IMAP logout failed", exc_info=True)

    def _smtp_send(self, msg: EmailMessage) -> None:
        """Send a MIME message over SMTP per the configured security mode."""
        host = self._cfg["smtp_host"]
        port = int(self._cfg.get("smtp_port") or "465")
        security = (self._cfg.get("smtp_security") or "ssl").lower()
        if security == "starttls":
            with smtplib.SMTP(host, port, timeout=30) as smtp:
                smtp.starttls()
                smtp.login(self._cfg["email_address"], self._cfg["password"])
                smtp.send_message(msg)
        else:
            with smtplib.SMTP_SSL(host, port, timeout=30) as smtp:
                smtp.login(self._cfg["email_address"], self._cfg["password"])
                smtp.send_message(msg)

    def _select(self, imap: imaplib.IMAP4_SSL, mailbox: str) -> str:
        """Select *mailbox* and return its ``UIDVALIDITY`` (``"0"`` when the server names none)."""
        status, _ = imap.select(_quote_mailbox(mailbox))
        if status != "OK":
            raise RuntimeError(f"Cannot select the mailbox {mailbox!r}")
        validity = imap.response("UIDVALIDITY")[1][0]
        return validity.decode("ascii") if validity else "0"

    def _search(self, imap: imaplib.IMAP4_SSL, criteria: str) -> list[str]:
        """Return the UIDs of the selected mailbox's mail that matches *criteria*, oldest first.

        A UID names one mail for as long as the mailbox keeps its
        ``UIDVALIDITY``; ``[]`` when the server refuses the search.
        """
        status, data = imap.uid("SEARCH", criteria)
        if status != "OK" or not data or not isinstance(data[0], bytes):
            return []
        return sorted(data[0].decode("ascii").split(), key=int)

    def _find_by_message_id(self, imap: imaplib.IMAP4_SSL, message_id: str) -> list[str]:
        """Search the selected mailbox for a Message-ID, returning UIDs."""
        return self._search(imap, f'HEADER Message-ID "{_angle(message_id)}"')

    def _fetch_message(self, imap: imaplib.IMAP4_SSL, uid: str) -> Message | None:
        """Fetch one message by UID without marking it read; ``None`` when it is gone."""
        status, fetched = imap.uid("FETCH", uid, "(BODY.PEEK[])")
        if status != "OK" or not fetched or not isinstance(fetched[0], tuple):
            return None
        return email.message_from_bytes(fetched[0][1])

    def _fetch_head(self, imap: imaplib.IMAP4_SSL, num: str) -> tuple[float, Message] | None:
        """Fetch the start of one message and the time it arrived, without marking it read.

        The first :data:`_HEAD_BYTES` bytes are fetched: the headers and
        the start of the text.  Base64 text decodes in groups of four
        characters and stays encoded when a single character is left
        over, so the cut is moved back to the last whole group of its
        line.

        Returns:
            ``(arrival, message)``: the server's ``INTERNALDATE`` in
            epoch seconds (0.0 when the server names none) and the
            parsed start of the message; ``None`` when the server sent
            no message.
        """
        status, fetched = imap.fetch(num, f"(INTERNALDATE BODY.PEEK[]<0.{_HEAD_BYTES}>)")
        if status != "OK" or not fetched or not isinstance(fetched[0], tuple):
            return None
        raw = fetched[0][1]
        if len(raw) == _HEAD_BYTES:
            line_start = raw.rfind(b"\n") + 1
            raw = raw[: _HEAD_BYTES - (_HEAD_BYTES - line_start) % 4]
        return _arrival_time(fetched), email.message_from_bytes(raw)

    def recent_messages(self, since: float, limit: int) -> list[dict[str, Any]]:
        """List the INBOX mail that arrived since *since*, without the bulk mail.

        Reads only: the mailbox is opened read-only (``EXAMINE``) and
        each message is fetched with ``BODY.PEEK``, its first
        :data:`_HEAD_BYTES` alone (the headers and the start of the
        body).  The text is ``subject: body``, or the one of them the
        mail has, the body as :func:`_message_body_text` finds it there:
        without the files attached to a multipart mail, but with the
        text of a mail that is one attached file.  A mail's time is when
        the server received it (``INTERNALDATE``, which ``SINCE``
        searches by), its ``Date`` header only where the server names
        none.  IMAP's ``SINCE`` compares days without a time, so the
        search starts a day early: a mail the server received before
        *since* is passed over and takes no place of *limit*; where the
        time is the ``Date`` header, the caller drops what is older
        (:func:`kiss.agents.third_party_agents.recent_messages.channel_messages`).
        Mailing-list and bulk mail is skipped; at most three times
        *limit* messages are looked at, and one the server does not
        send is passed over.

        Args:
            since: Epoch seconds from which mail is wanted.
            limit: Most messages to return.

        Returns:
            ``{"time", "sender", "where", "text", "mine"}`` dicts, newest
            first.

        Raises:
            imaplib.IMAP4.error, OSError: The mailbox could not be read,
                or the server sent none of the messages it was asked for.
        """
        own_address = self._cfg["email_address"].lower()
        with self._lock:
            imap = self._imap_login()
            try:
                imap.select("INBOX", readonly=True)
                status, data = imap.search(None, "SINCE", _imap_date(since - 86400))
                if status != "OK":
                    raise imaplib.IMAP4.error(f"SEARCH command error: {status} {data}")
                nums = data[0].decode("ascii").split() if data[0] else []
                messages: list[dict[str, Any]] = []
                failed = fetched = 0
                for num in reversed(nums[-3 * limit :]):
                    if len(messages) == limit:
                        break
                    head = self._fetch_head(imap, num)
                    if head is None:
                        failed += 1
                        continue
                    fetched += 1
                    arrival, msg = head
                    if 0.0 < arrival < since or _is_bulk_mail(msg):
                        continue
                    mail = _normalize_mail(msg, "INBOX")
                    body = mail["text"].removeprefix(f"Subject: {mail['subject']}\n\n")
                    messages.append(
                        {
                            "time": arrival or float(mail["ts"] or 0.0),
                            "sender": mail["username"] or mail["user"],
                            "where": "inbox",
                            "text": ": ".join(part for part in (mail["subject"], body) if part),
                            "mine": mail["user"].lower() == own_address,
                        }
                    )
                if failed and not fetched:
                    raise imaplib.IMAP4.error(f"FETCH failed for all {failed} messages tried")
                return messages
            finally:
                self._imap_logout(imap)

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll UNSEEN mail in a mailbox (default INBOX), dropping automated mail.

        Fetches with ``BODY.PEEK[]`` so polling does NOT mark mail
        ``\\Seen``; the channel runner marks a message read via
        :meth:`ack_message` only after its task has been handled, so no
        mail is lost if the process dies mid-task.

        A polled mail's ``thread_ts`` is ``<UIDVALIDITY>.<UID>.<account>``
        (:data:`_POLLED_ID`), which names that mail alone: its reply is
        routed, it is acknowledged and its chat is continued by that,
        and its ``Message-ID`` header (missing in some mail, shared by
        other) is in ``message_id``.  The cursor is
        the identity of the last mail returned: the next poll starts
        after it and goes round to the oldest unread mail, so unread
        mail the runner never acknowledges (an unapproved sender's)
        cannot keep later mail out of *limit* forever.
        """
        mailbox = channel_id or "INBOX"
        try:
            with self._lock:
                imap = self._imap_login()
                try:
                    validity = self._select(imap, mailbox)
                    account = _account_scope(self._cfg["email_address"])
                    uids = self._search(imap, "UNSEEN")
                    cursor = _POLLED_ID.fullmatch(oldest)
                    after = (
                        int(cursor[2])
                        if cursor and cursor.group(1, 3) == (validity, account)
                        else 0
                    )
                    first = next((i for i, uid in enumerate(uids) if int(uid) > after), 0)
                    messages: list[dict[str, Any]] = []
                    for uid in uids[first:] + uids[:first]:
                        if len(messages) >= limit:
                            break
                        msg = self._fetch_message(imap, uid)
                        if msg is None or _is_automated_mail(msg):
                            continue
                        normalized = _normalize_mail(msg, mailbox)
                        route = _reply_route(normalized)
                        route["account"] = self._cfg["email_address"]
                        normalized["message_id"] = route["message_id"]
                        normalized["thread_ts"] = f"{validity}.{uid}.{account}"
                        self._threads[mailbox, normalized["thread_ts"]] = route
                        messages.append(normalized)
                    return messages, messages[-1]["thread_ts"] if messages else oldest
                finally:
                    self._imap_logout(imap)
        except Exception:
            logger.warning("Email poll failed", exc_info=True)
            return [], oldest

    def ack_message(self, channel_id: str, msg: dict[str, Any]) -> None:
        """Mark a handled inbound email ``\\Seen`` so it is not redelivered.

        Called by the channel runner after the message's task has been
        handled.  :meth:`poll_messages` searches ``UNSEEN`` with a peek
        fetch, so without this ack every still-unread email would spawn
        a fresh task and a fresh SMTP reply on every tick.  The
        message's ``thread_ts`` is the
        identity :meth:`poll_messages` gave it: that UID alone is
        flagged, and only while the mailbox has the ``UIDVALIDITY`` it
        was polled under.

        Args:
            channel_id: Mailbox the message came from (fallback when the
                message dict lacks ``channel_id``).
            msg: The handled message dict from :meth:`poll_messages`.
        """
        identity = _POLLED_ID.fullmatch(str(msg.get("thread_ts", "")))
        if identity is None:
            return
        mailbox = str(msg.get("channel_id", "")) or channel_id or "INBOX"
        try:
            with self._lock:
                imap = self._imap_login()
                try:
                    if self._select(imap, mailbox) != identity[1]:
                        raise RuntimeError("the mailbox no longer has that UIDVALIDITY")
                    status, _ = imap.uid("STORE", identity[2], "+FLAGS", "\\Seen")
                    if status != "OK":
                        raise RuntimeError(f"STORE failed with status {status!r}")
                finally:
                    self._imap_logout(imap)
        except Exception as e:
            logger.warning("Could not mark email %s in %s as read: %s", identity[0], mailbox, e)

    def reply_route(
        self, channel_id: str, thread_ts: str, stored: dict[str, str]
    ) -> dict[str, str]:
        """Return the reply route of the mail a poll named *thread_ts*, for the runner to keep.

        The runner stores the route with a reply it could not send and
        hands it back as *stored* to the process that sends the reply
        again.  The mailbox is not read a second time: the mail may be
        gone by then, and its UID names another mail in another mailbox
        or account.

        Args:
            channel_id: The polled mailbox (``""`` is ``INBOX``).
            thread_ts: The identity the poll gave the mail.
            stored: A route this method returned to an earlier process, or ``{}``.

        Returns:
            The route: the sender, the subject, the Message-ID and the
            account that polled the mail; ``{}`` when no poll named it.
        """
        key = (channel_id or "INBOX", thread_ts)
        if stored:
            self._threads[key] = stored
        return self._threads.get(key, {})

    def _resolve_outbound(self, channel_id: str, thread_ts: str) -> tuple[str, str, str]:
        """Resolve the recipient, the subject and the Message-ID answered for :meth:`send_message`.

        ``ChannelRunner`` passes the polled mailbox as ``channel_id``
        and the polled mail's identity as ``thread_ts``: the reply goes
        to that mail's sender (a mailbox may be named like an address),
        under its subject, and answers its real ``Message-ID``.  Any
        other ``thread_ts`` is the Message-ID being answered, in a mail
        to the address ``channel_id``.

        Returns:
            ``(recipient, subject, in_reply_to)`` tuple.

        Raises:
            RuntimeError: When the mail was polled by another account
                than the configured one.
        """
        if not thread_ts:
            return channel_id, "Message from KISS Email Agent", ""
        route = self.reply_route(channel_id, thread_ts, {})
        if route and route.get("account") != self._cfg.get("email_address"):
            raise RuntimeError("The mail being answered was polled by another email account.")
        recipient = route.get("from", "") if route else channel_id
        in_reply_to = thread_ts if "@" in thread_ts else route.get("message_id", "")
        return recipient, route.get("subject", "") or "your message", in_reply_to

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send an email to *channel_id* (a recipient address).

        When ``thread_ts`` (the polled mail, or the Message-ID, being
        replied to) is given, the mail is threaded via
        ``In-Reply-To``/``References`` and the subject becomes
        ``Re: <original subject>``; if ``thread_ts`` names a mail polled
        from the mailbox ``channel_id`` (as in channel poll mode), the
        reply goes to the original sender.

        Raises:
            RuntimeError: If no valid recipient email address can be
                resolved (prevents sending to a bogus recipient such
                as a mailbox name), or the mail being answered was
                polled by another account.
        """
        recipient, subject, in_reply_to = self._resolve_outbound(channel_id, thread_ts)
        if "@" not in recipient:
            raise RuntimeError(
                f"Cannot send email: no valid recipient address resolved for "
                f"channel {channel_id!r}, thread {thread_ts!r} (got {recipient!r})."
            )
        msg = _build_outbound(
            self._cfg["email_address"], recipient, subject, text, in_reply_to=in_reply_to
        )
        with self._lock:
            self._smtp_send(msg)

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Return True if a polled message was sent from the agent's own address."""
        own = self._cfg.get("email_address", "").lower()
        return bool(own) and str(msg.get("user", "")).lower() == own

    def send_email(self, to: str, subject: str, body: str, in_reply_to: str = "") -> str:
        """Send an email over SMTP.

        Args:
            to: Recipient email address.
            subject: Subject line.
            body: Plain-text message body.
            in_reply_to: Optional Message-ID being replied to; threads
                the mail and prefixes the subject with "Re: ".

        Returns:
            JSON string with ok status.
        """
        try:
            msg = _build_outbound(
                self._cfg["email_address"], to, subject, body, in_reply_to=in_reply_to
            )
            with self._lock:
                self._smtp_send(msg)
            return json.dumps({"ok": True, "to": to, "subject": str(msg["Subject"])})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_unread_emails(self, mailbox: str = "INBOX", limit: int = 10) -> str:
        """List unread emails in a mailbox without marking them read.

        Args:
            mailbox: IMAP mailbox name. Default: "INBOX".
            limit: Maximum number of emails to return.

        Returns:
            JSON string with a list of emails (ts, user, username,
            subject, text, thread_ts = Message-ID, automated flag).
        """
        try:
            with self._lock:
                imap = self._imap_login()
                try:
                    imap.select(_quote_mailbox(mailbox))
                    emails: list[dict[str, Any]] = []
                    for uid in self._search(imap, "UNSEEN")[:limit]:
                        msg = self._fetch_message(imap, uid)
                        if msg is None:
                            continue
                        normalized: dict[str, Any] = _normalize_mail(msg, mailbox)
                        normalized["text"] = _truncate_text(normalized["text"], 500)
                        normalized["automated"] = _is_automated_mail(msg)
                        emails.append(normalized)
                    return json.dumps({"ok": True, "emails": emails}, indent=2)
                finally:
                    self._imap_logout(imap)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def read_email(self, message_id: str, mailbox: str = "INBOX") -> str:
        """Read one email by Message-ID without marking it read.

        Args:
            message_id: The email's Message-ID (with or without angle brackets).
            mailbox: IMAP mailbox to search. Default: "INBOX".

        Returns:
            JSON string with the normalized email, or an error.
        """
        try:
            with self._lock:
                imap = self._imap_login()
                try:
                    imap.select(_quote_mailbox(mailbox))
                    uids = self._find_by_message_id(imap, message_id)
                    if not uids:
                        return json.dumps({"ok": False, "error": "Message not found."})
                    msg = self._fetch_message(imap, uids[0])
                    if msg is None:
                        return json.dumps({"ok": False, "error": "Fetch failed."})
                    normalized = _normalize_mail(msg, mailbox)
                    normalized["text"] = _truncate_text(normalized["text"], 8000)
                    return json.dumps({"ok": True, "email": normalized}, indent=2)
                finally:
                    self._imap_logout(imap)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def mark_email_read(self, message_id: str, mailbox: str = "INBOX") -> str:
        """Mark an email as read (``\\Seen``) by Message-ID.

        Args:
            message_id: The email's Message-ID (with or without angle brackets).
            mailbox: IMAP mailbox to search. Default: "INBOX".

        Returns:
            JSON string with ok status.
        """
        try:
            with self._lock:
                imap = self._imap_login()
                try:
                    imap.select(_quote_mailbox(mailbox))
                    uids = self._find_by_message_id(imap, message_id)
                    if not uids:
                        return json.dumps({"ok": False, "error": "Message not found."})
                    status, _ = imap.uid("STORE", uids[0], "+FLAGS", "\\Seen")
                    return _store_result(status)
                finally:
                    self._imap_logout(imap)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class EmailAgent(BaseChannelAgent):
    """Channel agent with generic IMAP/SMTP email tools."""

    channel_system_prompt = (
        "You are chatting with users over email. Inbound messages are "
        "unread emails; the message text starts with 'Subject: ...'. "
        "Reply with send_email, passing the sender's address as 'to' "
        "and the email's Message-ID as 'in_reply_to' so replies stay "
        "threaded. Write plain text (no HTML or Markdown) and never "
        "answer automated mail."
    )

    def __init__(self) -> None:
        super().__init__("Email Agent")
        self._backend = EmailChannelBackend()
        cfg = _config.load()
        if cfg:  # pragma: no branch
            self._backend._cfg = cfg

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        return bool(self._backend._cfg)

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_email_auth() -> str:
            """Check if the email account is configured.

            Returns:
                Configuration status or instructions.
            """
            if not agent._backend._cfg:  # pragma: no branch
                return (
                    "Not configured for email. Use authenticate_email() with your "
                    "IMAP host, SMTP host, email address, and password (usually an "
                    "app password, e.g. from Google Account > Security > App passwords)."
                )
            cfg = agent._backend._cfg
            return json.dumps(
                {
                    "ok": True,
                    "email_address": cfg["email_address"],
                    "imap_host": cfg["imap_host"],
                    "smtp_host": cfg["smtp_host"],
                    "smtp_security": cfg.get("smtp_security", "ssl"),
                }
            )

        def authenticate_email(
            imap_host: str,
            smtp_host: str,
            email_address: str,
            password: str,
            imap_port: str = "993",
            smtp_port: str = "465",
            smtp_security: str = "ssl",
        ) -> str:
            """Configure a generic email account (IMAP for reading, SMTP for sending).

            Args:
                imap_host: IMAP server hostname (e.g. "imap.gmail.com").
                smtp_host: SMTP server hostname (e.g. "smtp.gmail.com").
                email_address: The account's email address.
                password: Account password or app password.
                imap_port: IMAP SSL port. Default: "993".
                smtp_port: SMTP port. Default: "465".
                smtp_security: "ssl" (implicit TLS) or "starttls". Default: "ssl".

            Returns:
                Configuration result or error message.
            """
            fields = {
                "imap_host": imap_host.strip(),
                "smtp_host": smtp_host.strip(),
                "email_address": email_address.strip(),
                "password": password,
            }
            for key, value in fields.items():
                if not value:
                    return f"{key} cannot be empty."
            smtp_security = smtp_security.strip().lower()
            if smtp_security not in ("ssl", "starttls"):
                return "smtp_security must be 'ssl' or 'starttls'."
            for key, port in (("imap_port", imap_port), ("smtp_port", smtp_port)):
                if not str(port).strip().isdigit():
                    return f"{key} must be a port number."
            cfg = {
                **fields,
                "imap_port": str(imap_port).strip(),
                "smtp_port": str(smtp_port).strip(),
                "smtp_security": smtp_security,
            }
            _config.save(cfg)
            agent._backend._cfg = cfg
            return json.dumps({"ok": True, "message": "Email account configured."})

        def clear_email_auth() -> str:
            """Clear the stored email configuration.

            Returns:
                Status message.
            """
            _config.clear()
            agent._backend._cfg = {}
            return "Email configuration cleared."

        return [check_email_auth, authenticate_email, clear_email_auth]


def _make_backend() -> EmailChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = EmailChannelBackend()
    cfg = _config.load()
    if not cfg:  # pragma: no branch
        print("Not configured. Run: kiss-email -t 'authenticate'")
        sys.exit(1)
    backend._cfg = cfg
    return backend


def main() -> None:
    """Run the EmailAgent from the command line with chat persistence."""
    channel_main(
        EmailAgent,
        "kiss-email",
        channel_name="Email",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

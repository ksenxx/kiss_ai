# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""RFC822 message builders and the IMAP-over-TLS stand-in of the Email channel agent tests."""

from __future__ import annotations

import itertools
import re
import socket
import ssl
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from kiss.agents.third_party_agents.email.email_sea import EmailChannelBackend, _config
from kiss.core import tls_certs


def raw_plain(**overrides: str) -> bytes:
    """Build a plain-text RFC822 message, allowing header overrides.

    Args:
        overrides: Header values replacing the defaults; an empty value drops the header.

    Returns:
        The raw message bytes.
    """
    headers = {
        "From": "Alice Example <alice@example.com>",
        "To": "bot@example.com",
        "Subject": "Hello there",
        "Date": "Mon, 01 Jan 2024 12:00:00 +0000",
        "Message-ID": "<abc123@example.com>",
        "Content-Type": 'text/plain; charset="utf-8"',
    }
    headers.update(overrides)
    lines = [f"{k}: {v}" for k, v in headers.items() if v]
    return ("\r\n".join(lines) + "\r\n\r\nHi bot, please help.\r\n").encode("utf-8")


# Idle limit on every accepted connection: a peer that connects and then
# goes silent (mid TLS handshake or mid command) cannot park a handler
# thread forever.  Far above any in-test exchange, and ``close()`` does
# not wait it out: it shuts the connections down and joins the handlers.
_CONNECTION_TIMEOUT = 30.0


def _make_ssl_context(tmp_path: Path) -> ssl.SSLContext:
    """Issue a loopback certificate in *tmp_path* and return a server context for it.

    The email clients use the stdlib's unverified default context, so
    the daemon's own local-CA certificate (it covers ``127.0.0.1``) works.
    """
    cert_path, key_path = tls_certs.ensure_local_tls_pair(tmp_path)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_path, key_path)
    return context


class _TlsLiteServer:
    """Loopback TLS listener that serves each connection on its own thread.

    Subclasses implement ``_serve(tls)`` for a handshaken TLS socket.
    Every accepted connection gets ``_CONNECTION_TIMEOUT`` before it is
    wrapped, and the wrapped socket plus its handler thread are tracked
    from the accept loop (the handshake itself runs on the handler, so
    a silent peer parks only that thread, on a tracked socket).
    ``close()`` wakes the accept thread with a throw-away connection
    (closing the fd alone does not interrupt a blocked ``accept()``),
    shuts down every accepted connection with ``shutdown(SHUT_RDWR)``, and
    joins the accept thread and every handler with a bound, so no test
    leaves a thread parked on a dead or silent socket.
    """

    def __init__(self, ssl_context: ssl.SSLContext) -> None:
        self._ssl_context = ssl_context
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self.port = self._sock.getsockname()[1]
        self._stopping = threading.Event()
        self._handlers: list[tuple[ssl.SSLSocket, threading.Thread]] = []
        self._handlers_lock = threading.Lock()
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self._sock.close()
            raise

    def close(self) -> None:
        """Stop accepting, shut down every connection and join all threads."""
        self._stopping.set()
        # A throw-away connection wakes ``accept()`` everywhere; the
        # ``shutdown`` below does so on Linux only (macOS/BSD answer
        # ENOTCONN and keep the accept thread parked for the join bound).
        with suppress(OSError):
            socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
        with suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        self._sock.close()
        self._thread.join(timeout=5)
        assert not self._thread.is_alive(), "accept thread did not stop"
        with self._handlers_lock:
            handlers = list(self._handlers)
        for tls, thread in handlers:
            with suppress(OSError):
                tls.shutdown(socket.SHUT_RDWR)
            thread.join(timeout=5)
            assert not thread.is_alive(), "connection handler did not stop"

    def _accept_loop(self) -> None:
        """Accept and serve connections until closed."""
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            if self._stopping.is_set():
                conn.close()  # the wake-up connection from close()
                return
            try:
                conn.settimeout(_CONNECTION_TIMEOUT)
                tls = self._ssl_context.wrap_socket(
                    conn, server_side=True, do_handshake_on_connect=False
                )
            except OSError:
                # A peer that resets right after connecting must not
                # take the accept thread down with it.
                conn.close()
                continue
            thread = threading.Thread(target=self._handle, args=(tls,), daemon=True)
            try:
                thread.start()
            except RuntimeError:
                tls.close()  # no thread to serve it: refuse this peer, keep accepting
                continue
            # Tracked once started (``close`` joins this loop before it reads the list).
            with self._handlers_lock:
                self._handlers.append((tls, thread))

    def _handle(self, tls: ssl.SSLSocket) -> None:
        """Handshake, serve the protocol, and always close the socket."""
        try:
            tls.do_handshake()
            self._serve(tls)
        except (OSError, ssl.SSLError, ValueError, IndexError):
            pass
        finally:
            tls.close()

    def _serve(self, tls: ssl.SSLSocket) -> None:
        """Serve one handshaken connection (protocol-specific)."""
        raise NotImplementedError


class _ImapLiteServer(_TlsLiteServer):
    """Threaded IMAP4rev1-subset server over TLS with one mailbox.

    Supports exactly what ``EmailChannelBackend`` uses: CAPABILITY,
    LOGIN, SELECT, EXAMINE, SEARCH UNSEEN, SEARCH HEADER Message-ID,
    SEARCH SINCE, FETCH (BODY.PEEK[], its partial form
    BODY.PEEK[]<0.N>, RFC822, and INTERNALDATE with them), STORE
    +FLAGS \\Seen, and LOGOUT.  As on a real server, a FETCH that does
    not peek marks the message ``\\Seen`` unless the mailbox was opened
    with EXAMINE.  SEARCH, FETCH and STORE also come as UID commands:
    each message keeps the UID it was added with (``expunge`` removes
    one, which renumbers the sequence), the mailbox names
    ``uidvalidity`` when it is selected, and a UID that is gone is
    ignored without an error.

    ``commands`` lists every command received, without its tag;
    ``refuse_search`` and ``refuse_fetch`` make the server answer each
    SEARCH and each FETCH with ``NO``.
    """

    def __init__(self, ssl_context: ssl.SSLContext) -> None:
        self.messages: list[dict[str, Any]] = []
        self.stored_flags: list[str] = []
        self.commands: list[str] = []
        self.refuse_search = False
        self.refuse_fetch = False
        self.uidvalidity = 1
        self._uids = itertools.count(1)
        # Held while ``messages`` is changed or a UID is resolved to its message, so
        # an ``expunge`` from the test thread cannot shift a FETCH or STORE in
        # flight onto another message.
        self._mailbox_lock = threading.Lock()
        super().__init__(ssl_context)

    def add_message(
        self, raw: bytes | None, message_id: str, received: datetime | None = None
    ) -> None:
        """Add an unread message, received at *received* (in the server's time zone).

        Without *received* it is newer than any day a SEARCH SINCE names.
        A FETCH that asks for INTERNALDATE gets it for a *received* that
        names its time zone; for any other the server names no arrival time.
        A *raw* of ``None`` is a message another session expunged: SEARCH
        still lists it and its FETCH returns ``NIL`` for the body, as Dovecot does.
        """
        with self._mailbox_lock:
            self.messages.append(
                {
                    "raw": raw,
                    "id": message_id,
                    "seen": False,
                    "received": received or datetime.max,
                    "uid": next(self._uids),
                }
            )

    def expunge(self, uid: int) -> None:
        """Remove the message *uid*, as another client's EXPUNGE does."""
        with self._mailbox_lock:
            self.messages = [m for m in self.messages if m["uid"] != uid]

    def _message(self, num: str, by_uid: bool) -> tuple[int, dict[str, Any]] | None:
        """Return the sequence number and message *num* names; ``None`` for one that is gone.

        Call it holding ``_mailbox_lock``.
        """
        for seq, message in enumerate(self.messages, 1):
            if (message["uid"] if by_uid else seq) == int(num):
                return seq, message
        return None

    def unseen(self) -> list[int]:
        """Return 1-based sequence numbers of unread messages."""
        return [i + 1 for i, m in enumerate(self.messages) if not m["seen"]]

    def _serve(self, tls: ssl.SSLSocket) -> None:
        """Serve one IMAP connection."""
        tls.sendall(b"* OK IMAP4rev1 Service Ready\r\n")
        fp = tls.makefile("rwb")
        read_only = False
        while True:
            line = fp.readline()
            if not line:
                return
            parts = line.decode("utf-8", errors="replace").strip().split(" ", 2)
            tag = parts[0]
            cmd = parts[1].upper() if len(parts) > 1 else ""
            args = parts[2] if len(parts) > 2 else ""
            self.commands.append(f"{cmd} {args}".rstrip())
            by_uid = cmd == "UID"
            if by_uid:
                cmd, _, args = args.partition(" ")
            if cmd == "CAPABILITY":
                fp.write(b"* CAPABILITY IMAP4rev1\r\n")
                fp.write(f"{tag} OK CAPABILITY completed\r\n".encode())
            elif cmd == "LOGIN":
                # Named again with the answer, as Gmail does: ``imaplib`` asks a server
                # that does not with a second CAPABILITY command (Python 3.15).
                fp.write(b"* CAPABILITY IMAP4rev1\r\n")
                fp.write(f"{tag} OK LOGIN completed\r\n".encode())
            elif cmd in ("SELECT", "EXAMINE"):
                read_only = cmd == "EXAMINE"
                access = "READ-ONLY" if read_only else "READ-WRITE"
                fp.write(f"* {len(self.messages)} EXISTS\r\n".encode())
                fp.write(b"* FLAGS (\\Seen)\r\n")
                fp.write(f"* OK [UIDVALIDITY {self.uidvalidity}] UIDs valid\r\n".encode())
                fp.write(f"{tag} OK [{access}] {cmd} completed\r\n".encode())
            elif cmd == "SEARCH" and self.refuse_search:
                fp.write(f"{tag} NO [SERVERBUG] SEARCH Server error\r\n".encode())
            elif cmd == "SEARCH":
                with self._mailbox_lock:
                    listing = self._search(args, by_uid)
                fp.write(listing)
                fp.write(f"{tag} OK SEARCH completed\r\n".encode())
            elif cmd == "FETCH" and self.refuse_fetch:
                fp.write(f"{tag} NO [UNAVAILABLE] FETCH Server error\r\n".encode())
            elif cmd == "FETCH":
                num, items = args.split(" ", 1)
                with self._mailbox_lock:
                    found = self._message(num, by_uid)
                    if found and found[1]["raw"] is not None:
                        found[1]["seen"] |= not read_only and ".PEEK" not in items.upper()
                if found is None:
                    fp.write(f"{tag} OK FETCH completed\r\n".encode())
                    fp.flush()
                    continue
                seq, message = found
                partial = re.search(r"<0\.(\d+)>", items)
                origin = "<0>" if partial else ""
                arrival = f"UID {num} " if by_uid else ""
                num = str(seq)
                if "INTERNALDATE" in items.upper() and message["received"].tzinfo:
                    arrival += f'INTERNALDATE "{message["received"]:%d-%b-%Y %H:%M:%S %z}" '
                if message["raw"] is None:
                    fp.write(f"* {num} FETCH ({arrival}BODY[]{origin} NIL)\r\n".encode())
                else:
                    raw = message["raw"][: int(partial[1])] if partial else message["raw"]
                    fp.write(f"* {num} FETCH ({arrival}BODY[]{origin} {{{len(raw)}}}\r\n".encode())
                    fp.write(raw)
                    fp.write(b")\r\n")
                fp.write(f"{tag} OK FETCH completed\r\n".encode())
            elif cmd == "STORE":
                num_str, rest = args.split(" ", 1)
                with self._mailbox_lock:
                    found = self._message(num_str, by_uid)
                    if found is not None:
                        self.stored_flags.append(rest)
                        found[1]["seen"] |= "\\Seen" in rest
                fp.write(f"{tag} OK STORE completed\r\n".encode())
            elif cmd == "LOGOUT":
                fp.write(b"* BYE\r\n")
                fp.write(f"{tag} OK LOGOUT completed\r\n".encode())
                fp.flush()
                return
            else:
                fp.write(f"{tag} OK {cmd} ignored\r\n".encode())
            fp.flush()

    def _search(self, args: str, by_uid: bool) -> bytes:
        """Answer SEARCH UNSEEN, HEADER Message-ID and SINCE (a day in the server's time zone)."""
        upper = args.upper()
        if "UNSEEN" in upper:
            hits = self.unseen()
        elif upper.startswith("SINCE "):
            day = datetime.strptime(args.split()[1], "%d-%b-%Y").date()
            hits = [i + 1 for i, m in enumerate(self.messages) if m["received"].date() >= day]
        elif "HEADER MESSAGE-ID" in upper:
            wanted = args.split('"')[1]
            hits = [
                i + 1
                for i, m in enumerate(self.messages)
                if m["id"].strip("<>") == wanted.strip("<>")
            ]
        else:
            hits = []
        if by_uid:
            hits = [self.messages[n - 1]["uid"] for n in hits]
        listing = (" " + " ".join(str(n) for n in hits)) if hits else ""
        return f"* SEARCH{listing}\r\n".encode()


@contextmanager
def connected_inbox(tmp_path: Path) -> Iterator[tuple[EmailChannelBackend, _ImapLiteServer]]:
    """Yield the connected backend of ``bot@example.com`` and the IMAP stand-in of its INBOX.

    The config is saved in the current ``KISS_HOME``; the server is closed on exit.
    """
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

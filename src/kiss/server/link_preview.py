# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Link previews: the title, description and site of the pages a chat message links to.

After a message of the user chat (:mod:`kiss.server.user_chat`) is sent, the
daemon looks its links up and stores what it found with the message.  The
links come from a user, so a lookup must not become a way to reach what only
this machine can: :class:`LinkPreviews` asks ``http`` and ``https`` pages
only, at the scheme's own port, at an address that is public.  It resolves
the name once, checks the address and connects to that very address, so a
name that answers differently the second time gains nothing, and it checks
every redirect the same way.  A lookup has :data:`SECONDS` in all and reads
:data:`PAGE_BYTES` of a page at most.  Whatever goes wrong, the link has no
preview; nothing is logged and nothing is raised.
"""

from __future__ import annotations

import html.parser
import http.client
import ipaddress
import json
import re
import socket
import ssl
import string
import threading
import urllib.parse
from collections.abc import Callable

from kiss.server.http_deadline import Deadline, HTTPConnection, HTTPSConnection

MAX_LINKS = 5
"""A text with more links than this gets no preview at all."""
MAX_REDIRECTS = 3
SECONDS = 5.0
"""What the lookup of one link may take in all, its redirects included."""
PAGE_BYTES = 512 * 1024
"""What is read of a page; its title and description are in its head."""
FIELD_CHARS = 300
PREVIEWS_BYTES = 8 * 1024
"""What the tunnel server stores of a message's previews, as compact JSON."""
DEFAULT_PORTS = {"http": 80, "https": 443}
USER_AGENT = "Mozilla/5.0 (compatible; KISS Sorcar link preview)"

Address = ipaddress.IPv4Address | ipaddress.IPv6Address
Rule = Callable[[str, Address, int], bool]
"""Whether a page may be asked: its scheme, the address its name resolved to and its port."""

_FENCED = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_SPAN = re.compile(r"`[^`\n]+`")
_LINK = re.compile(r"(?<!\w)https?://[^\s<>\"]+", re.IGNORECASE)
_TRAILING = ".,;:!?'\""
_REDIRECTS = (301, 302, 303, 307, 308)
_WANTED = ("og:title", "og:description", "og:site_name", "description")
_NAT64 = ipaddress.IPv6Network("64:ff9b::/96")
"""The IPv6 addresses that stand for an IPv4 address behind a NAT64 gateway (RFC 6052)."""
_FAILURES = (OSError, ValueError, LookupError, RuntimeError, http.client.HTTPException)
"""What a lookup can fail with: the network and TLS, a URL or an address that
is none, a character set nobody knows, no thread for the deadline's timer, an
answer that is no HTTP."""


def links(text: str) -> list[str]:
    """Return the ``http(s)`` links of *text*, in order and each once.

    A link is what the chat view shows as one: it ends before white
    space, ``<``, ``>`` and ``"``, and the punctuation of the sentence
    around it (a final full stop, a closing parenthesis it does not open
    itself) is not part of it.  What stands in a code span or a code
    block is no link.
    """
    prose = _SPAN.sub(" ", _FENCED.sub(" ", text))
    found: list[str] = []
    for match in _LINK.finditer(prose):
        url = _trimmed(match.group())
        if url not in found:
            found.append(url)
    return found


def _trimmed(url: str) -> str:
    """Return *url* without the punctuation of the sentence around it."""
    while True:
        trimmed = url.rstrip(_TRAILING)
        if trimmed.endswith(")") and trimmed.count(")") > trimmed.count("("):
            trimmed = trimmed[:-1]
        if trimmed == url:
            return url
        url = trimmed


def public_default_port(scheme: str, address: Address, port: int) -> bool:
    """The rule of a fetcher that is given none: a public address at the scheme's own port.

    Loopback, private, link-local, multicast, reserved and unspecified
    addresses are refused, and so is every other address that is not
    globally reachable (carrier-grade NAT, documentation ranges).  An
    IPv4 address written as an IPv6 one (mapped, or as a NAT64 gateway
    is asked for it) is judged as the IPv4 address it is.
    """
    judged = address
    if isinstance(address, ipaddress.IPv6Address):
        if address in _NAT64:
            judged = ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
        else:
            judged = address.ipv4_mapped or address
    return (
        port == DEFAULT_PORTS[scheme]
        and judged.is_global
        and not (
            judged.is_loopback or judged.is_private or judged.is_link_local
            or judged.is_multicast or judged.is_reserved or judged.is_unspecified
        )
    )


class _Head(html.parser.HTMLParser):
    """Collects what a preview shows from the tags of a page.

    Attributes:
        found: The first ``content`` of each ``<meta>`` of :data:`_WANTED`,
            by its ``property`` or ``name``, and the text of the first
            ``<title>`` as ``title``.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found: dict[str, str] = {}
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Note a ``<meta>`` that is wanted, and that a ``<title>`` begins."""
        if tag == "title":
            self._in_title = "title" not in self.found
        elif tag == "meta":
            named = dict(attrs)
            key = (named.get("property") or named.get("name") or "").lower()
            content = named.get("content")
            if key in _WANTED and content:
                self.found.setdefault(key, content)

    def handle_endtag(self, tag: str) -> None:
        """Note that the ``<title>`` ended."""
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        """Collect the text of the ``<title>``."""
        if self._in_title:
            self.found["title"] = self.found.get("title", "") + data


def _plain(text: str) -> str:
    """Return *text* as one line of plain text, cut to :data:`FIELD_CHARS` characters."""
    return " ".join(text.split())[:FIELD_CHARS]


class _Checked:
    """Makes the connections of one lookup: each to the address that was checked for it.

    ``http.client`` would connect to the host of the URL, which it
    resolves itself; here it connects to :attr:`address` instead,
    whatever host it names, under the lookup's deadline.

    Attributes:
        address: The address the next connection goes to.
    """

    def __init__(self, deadline: Deadline) -> None:
        self._deadline = deadline
        self.address = ""

    def connect(
        self,
        address: tuple[str, int],
        timeout: float | None,
        source_address: tuple[str, int] | None,
    ) -> socket.socket:
        """Connect to :attr:`address` at the port of *address*, as ``Deadline.connect`` does."""
        return self._deadline.connect((self.address, address[1]), timeout, source_address)


class LinkPreviews:
    """Looks up the pages that links name, at addresses a rule allows."""

    def __init__(self, allowed: Rule = public_default_port) -> None:
        """Create the fetcher.

        Args:
            allowed: Which pages may be asked; every page and every
                redirect is put to it with the address its name
                resolved to.  Only a public address at the scheme's
                own port when not given.
        """
        self._allowed = allowed
        self._lock = threading.Lock()
        self._deadlines: set[Deadline] = set()
        self._closed = False

    def previews(self, text: str) -> list[dict[str, str]]:
        """Return the previews of the links of *text*, for the tunnel server to store.

        None when the text has more than :data:`MAX_LINKS` links; a link
        whose page cannot be shown has none, and neither has one that
        would take the list over :data:`PREVIEWS_BYTES`.

        Returns:
            ``{"url", "title", "description", "site"}`` per preview, in
            the order of the links.
        """
        found = links(text)
        if len(found) > MAX_LINKS:
            return []
        previews: list[dict[str, str]] = []
        for url in found:
            preview = self.preview(url)
            if preview is not None and _stored_bytes([*previews, preview]) <= PREVIEWS_BYTES:
                previews.append(preview)
        return previews

    def preview(self, url: str) -> dict[str, str] | None:
        """Return the preview of the page at *url*; ``None`` when there is none to show.

        The page is asked for within :data:`SECONDS`, through at most
        :data:`MAX_REDIRECTS` redirects.  It has a preview when it is
        ``text/html`` and has a title.  The title is its ``og:title``
        or ``<title>``, the description its ``og:description`` or
        ``<meta name="description">`` and the site its ``og:site_name``
        or the host that answered, each as plain text of at most
        :data:`FIELD_CHARS` characters.
        """
        try:
            return self._looked_up(url)
        except _FAILURES:
            return None

    def close(self) -> None:
        """End the lookups under way; one that starts later finds nothing.  Thread-safe."""
        with self._lock:
            self._closed = True
            for deadline in self._deadlines:
                deadline.expire()

    def _looked_up(self, url: str) -> dict[str, str] | None:
        """Ask for the page at *url* under a deadline of its own; its preview, if it has one."""
        deadline = Deadline(SECONDS)
        with self._lock:
            self._deadlines.add(deadline)
            if self._closed:
                deadline.expire()
        try:
            return self._followed(url, deadline)
        finally:
            with self._lock:
                self._deadlines.discard(deadline)
            deadline.close()

    def _followed(self, url: str, deadline: Deadline) -> dict[str, str] | None:
        """Ask for the page at *url*, and the pages it redirects to, under *deadline*."""
        checked = _Checked(deadline)
        page = url
        for _ in range(MAX_REDIRECTS + 1):
            parts = urllib.parse.urlsplit(page)
            status, headers, body = self._asked(parts, checked)
            if status in _REDIRECTS:
                page = urllib.parse.urljoin(page, headers.get("Location", ""))
                continue
            if status != 200 or headers.get_content_type() != "text/html" or deadline.expired:
                return None
            head = _Head()
            head.feed(body.decode(headers.get_content_charset() or "utf-8", "replace"))
            title = _plain(head.found.get("og:title") or head.found.get("title", ""))
            if not title:
                return None
            description = head.found.get("og:description") or head.found.get("description", "")
            return {
                "url": url,
                "title": title,
                "description": _plain(description),
                "site": _plain(head.found.get("og:site_name") or str(parts.hostname)),
            }
        return None

    def _asked(
        self, parts: urllib.parse.SplitResult, checked: _Checked,
    ) -> tuple[int, http.client.HTTPMessage, bytes]:
        """GET the page of *parts* at the address its name resolves to, if the rule allows it.

        Returns:
            The status, the headers and the first :data:`PAGE_BYTES` of the body.

        Raises:
            ValueError: The URL is not one to ask: another scheme, no
                host, a port that is none, an address the rule refuses.
            OSError: The name does not resolve, or the page did not
                answer (in time).
            http.client.HTTPException: The answer was no HTTP.
        """
        scheme, host = parts.scheme.lower(), parts.hostname
        if scheme not in DEFAULT_PORTS or not host:
            raise ValueError("not a page to look up")
        port = parts.port or DEFAULT_PORTS[scheme]
        resolved = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0][4][0]
        if not self._allowed(scheme, ipaddress.ip_address(resolved), port):
            raise ValueError("not an address to ask")
        checked.address = str(resolved)
        connection: http.client.HTTPConnection
        if scheme == "https":
            connection = HTTPSConnection(
                host, port=port, connect=checked.connect, timeout=SECONDS,
                context=ssl.create_default_context(),
            )
        else:
            connection = HTTPConnection(host, port=port, connect=checked.connect, timeout=SECONDS)
        try:
            target = urllib.parse.quote(parts.path or "/", safe=string.punctuation)
            if parts.query:
                target += "?" + urllib.parse.quote(parts.query, safe=string.punctuation)
            connection.request("GET", target, headers={
                "Accept": "text/html", "Accept-Encoding": "identity", "User-Agent": USER_AGENT,
            })
            response = connection.getresponse()
            return response.status, response.headers, response.read(PAGE_BYTES)
        finally:
            connection.close()


def _stored_bytes(previews: list[dict[str, str]]) -> int:
    """Return how many bytes the tunnel server counts for *previews*: their compact JSON."""
    compact = json.dumps(previews, ensure_ascii=False, separators=(",", ":"))
    return len(compact.encode("utf-8", "surrogatepass"))

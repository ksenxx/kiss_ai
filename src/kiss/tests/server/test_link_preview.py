# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the previews of the links of a chat message, looked up at real web servers.

The pages are served by :class:`Pages`, an HTTP (or HTTPS) server on
loopback that answers what the test wrote.  The fetcher
(``kiss.server.link_preview.LinkPreviews``) asks them over real sockets;
because its default rule refuses this machine's own addresses, the tests give
it the rule :func:`loopback`, and one test proves that the default refuses.
``test_user_chat`` covers the lookup after a message is sent.

Not covered, because nothing but a test double reaches it: nothing.  A lookup
that gets no deadline because the process cannot start one more thread
(``RuntimeError``) fails as every lookup that fails does, through the same
``except``.
"""

from __future__ import annotations

import functools
import http.server
import ipaddress
import socket
import ssl
import struct
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from kiss.server import link_preview
from kiss.tests.local_ws import make_test_tls

Page = tuple[int, dict[str, str], bytes]
"""What a path of :class:`Pages` answers: the status, the headers and the body."""
HTML = {"Content-Type": "text/html"}


def html(head: str, charset: str = "utf-8") -> Page:
    """Return an HTML page, answered with 200, whose ``<head>`` holds *head*."""
    body = f"<!doctype html><html><head>{head}</head><body>hello</body></html>"
    return 200, {"Content-Type": f"text/html; charset={charset}"}, body.encode(charset)


def loopback(scheme: str, address: link_preview.Address, port: int) -> bool:
    """The rule of these tests: a page of this machine may be asked, at any port."""
    return address.is_loopback


def only_port(allowed: int, scheme: str, address: link_preview.Address, port: int) -> bool:
    """A rule that lets the port *allowed* of this machine be asked, and no other."""
    return address.is_loopback and port == allowed


def default_at_any_port(scheme: str, address: link_preview.Address, port: int) -> bool:
    """What the default rule says of *address* alone, as if the page were at the scheme's port."""
    return link_preview.public_default_port(scheme, address, link_preview.DEFAULT_PORTS[scheme])


class _PageHandler(http.server.BaseHTTPRequestHandler):
    """Answer a GET with the page the test wrote for its path."""

    def do_GET(self) -> None:  # noqa: N802
        """Record the request, then send the page of its path; 404 for a path without one."""
        pages = cast(Pages, self.server)
        pages.asked.append((self.path, dict(self.headers.items())))
        missing: Page = (404, HTML, b"<title>Not here</title>")
        status, headers, body = pages.pages.get(self.path.partition("?")[0], missing)
        promised = int(headers.get("Content-Length", len(body)))
        if self.path in pages.resets:  # closed without lingering, a connection is reset
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        try:
            self.send_response(status)
            for name, value in {"Content-Length": str(promised), **headers}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            # A page that promised more than its body drips until the test lets go.
            while promised > len(body) and not pages.release.wait(0.1):
                self.wfile.write(b" ")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError):
            pass  # the fetcher hung up: it read enough, or its time was up
        self.close_connection = True

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test output free of the request log."""


class Pages(http.server.ThreadingHTTPServer):
    """A web server on loopback that answers what a test wrote, in a thread of its own.

    Attributes:
        port: The port it listens at.
        url: Its origin, ``http://127.0.0.1:<port>`` (``https://`` with *tls*).
        pages: Per path (without the query) the page to answer.
        asked: The ``(path with its query, headers)`` of every request, in order.
        resets: The paths whose connection is reset once the page is sent.
        release: Set to end the dripping of a page whose ``Content-Length``
            promises more than its body.
    """

    daemon_threads = True

    def __init__(self, tls: tuple[Path, Path] | None = None) -> None:
        """Start the server.

        Args:
            tls: The certificate and the key to serve HTTPS with; plain HTTP without.
        """
        super().__init__(("127.0.0.1", 0), _PageHandler)
        if tls is not None:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(*map(str, tls))
            self.socket = context.wrap_socket(self.socket, server_side=True)
        self.port = int(self.server_address[1])
        self.url = f"{'https' if tls else 'http'}://127.0.0.1:{self.port}"
        self.pages: dict[str, Page] = {}
        self.asked: list[tuple[str, dict[str, str]]] = []
        self.resets: set[str] = set()
        self.release = threading.Event()
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def close(self) -> None:
        """Stop the server and let every dripping page go."""
        self.release.set()
        self.shutdown()
        self.server_close()

    def paths(self) -> list[str]:
        """Return the path of every request, in order."""
        return [path for path, _ in self.asked]


@pytest.fixture
def pages() -> Iterator[Pages]:
    """A web server on loopback for the pages of one test."""
    server = Pages()
    yield server
    server.close()


@pytest.fixture
def elsewhere() -> Iterator[Pages]:
    """A second web server, at another port: where a redirect may lead."""
    server = Pages()
    yield server
    server.close()


def test_links_are_what_the_chat_view_shows_as_links() -> None:
    """Each link once, in order, without the sentence's punctuation, and none from code."""
    cases = {
        "see https://example.com/a.": ["https://example.com/a"],
        "(https://example.com/a_(b))": ["https://example.com/a_(b)"],
        "is it (https://example.com/x)?!": ["https://example.com/x"],
        "so: https://example.com/y.), then": ["https://example.com/y"],
        "HTTP://EXAMPLE.COM/A, http://b.test/?q=1&r=2; again http://b.test/?q=1&r=2": [
            "HTTP://EXAMPLE.COM/A", "http://b.test/?q=1&r=2",
        ],
        '<https://a.test/x> "https://b.test/y" https://c.test/z\nnext line': [
            "https://a.test/x", "https://b.test/y", "https://c.test/z",
        ],
        "xhttps://a.test ftp://b.test mailto:c@d.test https://": [],
        "`https://a.test/span` and ```\nhttps://b.test/block\n``` then https://c.test": [
            "https://c.test",
        ],
        "```python\nhttps://b.test/never-closed": [],
    }
    for text, found in cases.items():
        assert link_preview.links(text) == found, text


def test_the_default_rule_asks_public_addresses_at_the_schemes_own_port() -> None:
    """What only this machine or its network reaches is refused, however it is written."""
    public = ["8.8.8.8", "2606:4700::1111", "::ffff:8.8.8.8", "64:ff9b::808:808"]
    for text in public:
        address = ipaddress.ip_address(text)
        assert link_preview.public_default_port("http", address, 80), text
        assert link_preview.public_default_port("https", address, 443), text
        assert not link_preview.public_default_port("http", address, 8080), text
        assert not link_preview.public_default_port("https", address, 80), text
    refused = [
        "127.0.0.1", "::1", "10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254",
        "fe80::1", "fc00::1", "224.0.0.1", "ff02::1", "240.0.0.1", "0.0.0.0", "::",
        "100.64.0.1", "192.0.2.1", "::ffff:127.0.0.1", "::ffff:10.0.0.1", "64:ff9b::a00:1",
        "64:ff9b::7f00:1", "2002:a00:1::1",
    ]
    for text in refused:
        assert not link_preview.public_default_port("http", ipaddress.ip_address(text), 80), text


def test_a_page_is_shown_by_its_title_description_and_site(pages: Pages) -> None:
    """Open Graph tags first, then ``<title>``, ``<meta name=description>`` and the host."""
    previews = link_preview.LinkPreviews(allowed=loopback)
    pages.pages["/og"] = html(
        "<title>Plain title</title>"
        '<meta property="og:title" content="  The &amp; title\n of it ">'
        '<meta property="og:title" content="A second one">'
        '<meta name="description" content="plain description">'
        '<meta property="og:description" content="What it is about">'
        '<meta property="OG:Site_Name" content="Example Site">'
        '<meta property="og:image" content="https://example.com/i.png">'
        '<meta name="twitter:card">',
    )
    url = f"{pages.url}/og"
    assert previews.preview(url) == {
        "url": url, "title": "The & title of it", "description": "What it is about",
        "site": "Example Site",
    }

    pages.pages["/plain"] = html(
        '<meta charset="utf-8"><meta name="description" content="">'
        '<meta name="description" content="Second description">'
        "<title>First\n   title</title><title>Second title</title>",
    )
    url = f"{pages.url}/plain?q=a b&r=\u00e9#part"
    assert previews.preview(url) == {
        "url": url, "title": "First title", "description": "Second description",
        "site": "127.0.0.1",
    }
    path, headers = pages.asked[-1]
    assert path == "/plain?q=a%20b&r=%C3%A9"
    assert headers["Host"] == f"127.0.0.1:{pages.port}"
    assert headers["Accept"] == "text/html"
    assert headers["Accept-Encoding"] == "identity"
    assert headers["User-Agent"] == link_preview.USER_AGENT

    # Each field is one line of at most 300 characters.
    pages.pages["/long"] = html(
        f'<title>{"t" * 500}</title><meta name="description" content="{"d" * 400}">'
        f'<meta property="og:site_name" content="{"s" * 301}">',
    )
    assert previews.preview(f"{pages.url}/long") == {
        "url": f"{pages.url}/long", "title": "t" * 300, "description": "d" * 300,
        "site": "s" * 300,
    }
    # The character set is the one the page names; bytes that are none of it are replaced.
    pages.pages["/latin"] = html("<title>caf\u00e9</title>", "iso-8859-1")
    assert cast(dict[str, str], previews.preview(f"{pages.url}/latin"))["title"] == "caf\u00e9"
    pages.pages["/bytes"] = (200, HTML, b"<title>caf\xc3\xa9 \xff</title>")
    shown = cast(dict[str, str], previews.preview(f"{pages.url}/bytes"))
    assert shown["title"] == "caf\u00e9 \ufffd"
    # Of a long page the first 512 KiB are read: the head is in them.
    filler = b" " * link_preview.PAGE_BYTES
    pages.pages["/early"] = (200, HTML, b"<title>Early</title>" + filler * 2)
    assert cast(dict[str, str], previews.preview(f"{pages.url}/early"))["title"] == "Early"
    pages.pages["/late"] = (200, HTML, filler + b"<title>Late</title>")
    assert previews.preview(f"{pages.url}/late") is None


def test_what_is_no_page_with_a_title_has_no_preview(pages: Pages) -> None:
    """Another media type, another status, no title, an unknown character set: nothing."""
    previews = link_preview.LinkPreviews(allowed=loopback)
    pages.pages.update({
        "/json": (200, {"Content-Type": "application/json"}, b'{"title": "x"}'),
        "/untyped": (200, {}, b"<title>t</title>"),
        "/untitled": html('<meta name="description" content="d">'),
        "/blank": html("<title>  \n </title>"),
        "/moved": (300, HTML, b"<title>Choose</title>"),
        "/charset": (200, {"Content-Type": "text/html; charset=x-none"}, b"<title>t</title>"),
    })
    for path in (*pages.pages, "/missing"):
        assert previews.preview(f"{pages.url}{path}") is None, path
    assert pages.paths() == [*pages.pages, "/missing"]

    # What is no address of a page is not asked at all.
    asked = len(pages.asked)
    for url in (
        f"ftp://127.0.0.1:{pages.port}/json", "https://", f"http://127.0.0.1:{pages.port}0/",
        "http://[::1/", "file:///etc/hostname", "http://no-such-host.invalid/",
    ):
        assert previews.preview(url) is None, url
    assert len(pages.asked) == asked


def test_the_default_rule_refuses_this_machine(pages: Pages) -> None:
    """A fetcher that is given no rule does not ask a page on loopback."""
    pages.pages["/"] = html("<title>Only for this machine</title>")
    url = f"{pages.url}/"
    assert link_preview.LinkPreviews().preview(url) is None  # neither the port nor the address
    assert link_preview.LinkPreviews(allowed=default_at_any_port).preview(url) is None
    text = f"look at {url} and http://127.0.0.1/ and http://[::1]/ and http://[::ffff:127.0.0.1]/"
    assert link_preview.LinkPreviews().previews(text) == []
    assert pages.asked == []
    found = link_preview.LinkPreviews(allowed=loopback).preview(url)
    assert found == {
        "url": url, "title": "Only for this machine", "description": "", "site": "127.0.0.1",
    }


def test_a_redirect_is_followed_three_times_and_checked_each_time(
    pages: Pages, elsewhere: Pages,
) -> None:
    """Each redirect is put to the rule as the first page is; the fourth is not followed."""
    previews = link_preview.LinkPreviews(allowed=loopback)
    pages.pages.update({
        "/final": html("<title>Final</title>"),
        "/c": (303, {"Location": "/final"}, b""),
        "/b": (302, {"Location": f"{pages.url}/c"}, b""),
        "/a": (301, {"Location": "b"}, b""),
        "/z": (308, {"Location": "/a"}, b""),
        "/d": (307, {"Location": "final?from=d"}, b""),
        "/nowhere": (302, {}, b""),
        "/other-scheme": (302, {"Location": f"ftp://127.0.0.1:{pages.port}/final"}, b""),
        "/out": (302, {"Location": f"{elsewhere.url}/secret"}, b""),
    })
    final = {"title": "Final", "description": "", "site": "127.0.0.1"}
    assert previews.preview(f"{pages.url}/a") == {"url": f"{pages.url}/a", **final}
    assert pages.paths() == ["/a", "/b", "/c", "/final"]
    assert previews.preview(f"{pages.url}/d") == {"url": f"{pages.url}/d", **final}
    assert pages.paths()[-2:] == ["/d", "/final?from=d"]
    del pages.asked[:]
    assert previews.preview(f"{pages.url}/z") is None  # the fourth redirect
    assert pages.paths() == ["/z", "/a", "/b", "/c"]
    del pages.asked[:]
    assert previews.preview(f"{pages.url}/nowhere") is None  # it names no other page
    assert pages.paths() == ["/nowhere"] * 4
    assert previews.preview(f"{pages.url}/other-scheme") is None

    # A redirect to where the rule lets nobody go is not followed.
    elsewhere.pages["/secret"] = html("<title>Secret</title>")
    here_only = link_preview.LinkPreviews(allowed=functools.partial(only_port, pages.port))
    assert here_only.preview(f"{pages.url}/out") is None
    assert elsewhere.asked == []
    assert previews.preview(f"{pages.url}/out") == {
        "url": f"{pages.url}/out", "title": "Secret", "description": "", "site": "127.0.0.1",
    }


def test_a_lookup_ends_after_its_seconds(pages: Pages, monkeypatch: pytest.MonkeyPatch) -> None:
    """A page that never finishes has no preview, and costs no more than the time of one."""
    monkeypatch.setattr(link_preview, "SECONDS", 1.0)
    dripping = {**HTML, "Content-Length": "100000"}
    pages.pages["/drip"] = (200, dripping, b"<title>Never whole</title>")
    started = time.monotonic()
    assert link_preview.LinkPreviews(allowed=loopback).preview(f"{pages.url}/drip") is None
    assert 0.9 <= time.monotonic() - started < 4

    # A connection of the lookup that its server has reset meanwhile is ended like the others.
    pages.pages["/reset"] = (302, {"Location": "/drip"}, b"")
    pages.resets.add("/reset")
    started = time.monotonic()
    assert link_preview.LinkPreviews(allowed=loopback).preview(f"{pages.url}/reset") is None
    assert 0.9 <= time.monotonic() - started < 4
    assert pages.paths() == ["/drip", "/reset", "/drip"]


def _look_up(previews: link_preview.LinkPreviews, url: str, found: list[object]) -> None:
    """Look *url* up and append its preview to *found* (the body of a thread)."""
    found.append(previews.preview(url))


def test_a_closed_fetcher_ends_its_lookups_and_starts_none(pages: Pages) -> None:
    """``close`` ends a lookup that waits for its page; after it nothing is asked."""
    pages.pages["/drip"] = (200, {**HTML, "Content-Length": "100000"}, b"<title>Slow</title>")
    pages.pages["/"] = html("<title>Quick</title>")
    previews = link_preview.LinkPreviews(allowed=loopback)
    found: list[object] = []
    lookup = threading.Thread(target=_look_up, args=(previews, f"{pages.url}/drip", found))
    lookup.start()
    while not pages.asked:
        time.sleep(0.01)
    started = time.monotonic()
    previews.close()
    lookup.join(10)
    assert found == [None]
    assert time.monotonic() - started < 3  # ended by the close, not by its five seconds
    assert previews.preview(f"{pages.url}/") is None
    assert pages.paths() == ["/drip"]
    previews.close()  # a second close is harmless


def test_the_previews_of_a_text(pages: Pages) -> None:
    """In the order of the links; none for more than five links, and none beyond 8 KiB."""
    previews = link_preview.LinkPreviews(allowed=loopback)
    pages.pages["/a"] = html("<title>A</title>")
    pages.pages["/b"] = (200, {"Content-Type": "text/plain"}, b"<title>no page</title>")
    pages.pages["/c"] = html('<title>C</title><meta name="description" content="third">')
    text = f"{pages.url}/a then {pages.url}/b, `{pages.url}/code` and {pages.url}/c. {pages.url}/a"
    assert previews.previews(text) == [
        {"url": f"{pages.url}/a", "title": "A", "description": "", "site": "127.0.0.1"},
        {"url": f"{pages.url}/c", "title": "C", "description": "third", "site": "127.0.0.1"},
    ]
    assert pages.paths() == ["/a", "/b", "/c"]

    five = " ".join(f"{pages.url}/a?n={number}" for number in range(5))
    assert [found["url"][-3:] for found in previews.previews(five)] == [
        "n=0", "n=1", "n=2", "n=3", "n=4",
    ]
    asked = len(pages.asked)
    assert previews.previews(f"{five} {pages.url}/c") == []
    assert len(pages.asked) == asked

    # Three previews of 2.7 KiB each are more than the tunnel server stores of a message.
    wide = "\u6f22" * 300
    pages.pages["/wide"] = html(
        f'<title>{wide}</title><meta name="description" content="{wide}">'
        f'<meta property="og:site_name" content="{wide}">',
    )
    text = f"{pages.url}/wide?1 {pages.url}/wide?2 {pages.url}/wide?3 {pages.url}/a"
    assert [found["url"].rpartition("/")[2] for found in previews.previews(text)] == [
        "wide?1", "wide?2", "a",
    ]


def test_an_https_page_is_asked_with_its_certificate_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page whose certificate nobody vouches for has no preview; a trusted one has."""
    certificate, key, authority = make_test_tls(tmp_path)
    secure = Pages(tls=(certificate, key))
    try:
        secure.pages["/"] = html("<title>Secure</title>")
        previews = link_preview.LinkPreviews(allowed=loopback)
        assert previews.preview(f"{secure.url}/") is None
        assert secure.asked == []
        monkeypatch.setenv("SSL_CERT_FILE", str(authority))
        assert previews.preview(f"{secure.url}/") == {
            "url": f"{secure.url}/", "title": "Secure", "description": "", "site": "127.0.0.1",
        }
    finally:
        secure.close()

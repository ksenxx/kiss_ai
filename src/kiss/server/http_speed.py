# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Smaller and cacheable HTTP answers for the web app: gzip, and immutable media.

Every plain HTTP answer of the daemon passes through :func:`speed_up_response`,
the ``process_response`` hook of its websockets listeners
(``RemoteAccessServer._serve_wss``):

* A text body (HTML, JavaScript, CSS, JSON, SVG, WebAssembly) of at least
  :data:`MIN_BYTES` goes out gzip-compressed to a browser that accepts it
  (with ``Vary: Accept-Encoding`` either way).
  The web app's page and assets shrink to about 40 % (7.6 MB of assets become
  about 3 MB), which is what a browser far from the daemon waits for: behind
  a tunnel, or the s10s hub's relay from a phone.  Compressed bodies are kept
  by the sha256 of their bytes (:class:`GzipCache`), so a media file is
  compressed once, not on every page load.  An answer that offers byte
  ranges (``Accept-Ranges``: a ``/file/`` link's, a user's file of tens of
  megabytes) goes out as it is: its ranges count the file's own bytes, and
  compressing it would take seconds and push the app's assets out of the
  cache.  A daemon compresses its page and the files the page loads when it
  starts (:func:`warm`, ``web_server.warm_page``), so that the first
  browser does not wait for it: 0.19 s of a processor, 0.11 s of it for
  ``main.js``.
* A ``/media/<file>?v=<hash>`` asset, whose URL changes whenever its bytes do
  (``web_server._media_url``), may be kept by the browser for a year.  The
  page and every other answer stay ``no-store``.  The service worker's
  precache then reuses what the page itself has just downloaded instead of
  fetching every asset a second time.
* The answer to such a request is kept whole (:class:`StoredAnswers`) when
  the hash in the URL is the hash of the bytes answered.  The next request
  for the same URL is then answered from memory by the connection itself,
  before any parser, thread or hash, and the connection stays open for the
  browser's next file (``web_server._HeadAwareServerConnection``): a first
  page load asks for some forty files, and each cost the event loop a new
  connection (behind TLS, a handshake), two worker threads and a sha256 of
  the file.  A changed file has another URL, so an answer kept under a URL
  is the answer to that URL for good; nothing is kept by time.
"""

from __future__ import annotations

import asyncio
import dataclasses
import gzip
import hashlib
import re
import threading
from collections import OrderedDict
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import ServerConnection
from websockets.datastructures import Headers
from websockets.http11 import MAX_LINE_LENGTH, MAX_NUM_HEADERS, Request, Response

MIN_BYTES = 1024
"""Bodies smaller than this are sent as they are (gzip would save next to nothing)."""
CACHE_BYTES = 64 * 1024 * 1024
"""The most compressed bytes :class:`GzipCache` keeps."""
COMPRESSIBLE_TYPES = (
    "text/",
    "application/javascript",
    "application/json",
    "application/manifest+json",
    "image/svg+xml",
    "application/wasm",
)
IMMUTABLE = "public, max-age=31536000, immutable"
_NO_STORE_FIELDS = frozenset({"cache-control", "pragma", "expires"})
STORED_BYTES = 32 * 1024 * 1024
"""The most bytes of answers :class:`StoredAnswers` keeps (the app's files: 11 MB in both forms)."""
_CONTENT_NAMED = re.compile(r"/media/[A-Za-z0-9_.-]+\?v=([0-9a-f]{16})")
"""A request target as ``web_server._media_url`` writes it: a file and the hash of its bytes."""


class GzipCache:
    """gzip that remembers its recent results, keyed by the sha256 of the input."""

    def __init__(self) -> None:
        self.size = 0
        self.entries: OrderedDict[bytes, bytes] = OrderedDict()
        self.under_way: dict[bytes, threading.Event] = {}
        self.lock = threading.Lock()

    def compress(self, body: bytes) -> bytes:
        """Return *body* gzip-compressed, from memory when the same bytes were compressed before.

        Bytes another thread is compressing at this moment are waited
        for, not compressed a second time: a browser that asks for a
        file while the daemon's start is still warming it gets that
        result, which is ready before its own would be, and two pages
        that load at once share one compression.
        """
        key = hashlib.sha256(body).digest()
        while True:
            with self.lock:
                packed = self.entries.get(key)
                if packed is not None:
                    self.entries.move_to_end(key)
                    return packed
                done = self.under_way.get(key)
                if done is None:
                    done = self.under_way[key] = threading.Event()
                    break
            done.wait()
        try:
            packed = gzip.compress(body, compresslevel=6, mtime=0)
            with self.lock:
                self.entries[key] = packed
                self.size += len(packed)
                while self.size > CACHE_BYTES:
                    _, dropped = self.entries.popitem(last=False)
                    self.size -= len(dropped)
        finally:
            with self.lock:
                del self.under_way[key]
            done.set()
        return packed


_GZIP = GzipCache()


def compressible(content_type: str, body: bytes) -> bool:
    """Whether *body*, an answer of *content_type*, is a text long enough to be worth gzip."""
    return len(body) >= MIN_BYTES and content_type.startswith(COMPRESSIBLE_TYPES)


def warm(content_type: str, body: bytes) -> None:
    """Compress *body* ahead of its first request, when an answer with it would go out compressed.

    Args:
        content_type: The ``Content-Type`` the body is answered with.
        body: The bytes of the answer.
    """
    if compressible(content_type, body):
        _GZIP.compress(body)


class StoredAnswers:
    """Whole answers to requests for media files that are named with the hash of their bytes.

    An answer is kept under its request target and under whether the
    client accepts gzip (nothing else in a request changes the answer
    to a media file), as the bytes of its head and its body, least
    recently used first; a gzip body is the object the
    :class:`GzipCache` holds, not a copy.  The head says nothing about
    the connection, so it leaves an HTTP/1.1 connection open.  Past
    :data:`STORED_BYTES` the answers used longest ago are dropped: a
    file's former URL costs memory up to that bound and no more.
    """

    def __init__(self) -> None:
        self.size = 0
        self.entries: OrderedDict[tuple[str, bool], tuple[bytes, bytes]] = OrderedDict()
        self.lock = threading.Lock()

    def keep(self, target: str, gzip_ok: bool, response: Response) -> None:
        """Keep *response* as the answer to every later GET of *target* by such a client.

        Args:
            target: The request target, a URL that names the body's bytes
                (:func:`names_its_content`).
            gzip_ok: Whether the client that was answered accepts gzip.
            response: The complete ``200`` answer as it goes out.
        """
        fields = [(k, v) for k, v in response.headers.raw_items() if k.lower() != "connection"]
        head = dataclasses.replace(response, headers=Headers(fields), body=b"").serialize()
        with self.lock:
            if (target, gzip_ok) in self.entries:
                return
            self.entries[target, gzip_ok] = (head, response.body)
            self.size += len(head) + len(response.body)
            while self.size > STORED_BYTES:
                _, (old_head, old_body) = self.entries.popitem(last=False)
                self.size -= len(old_head) + len(old_body)

    def find(self, target: str, gzip_ok: bool) -> tuple[bytes, bytes] | None:
        """Return the head and the body kept for *target* and such a client, or ``None``."""
        with self.lock:
            answer = self.entries.get((target, gzip_ok))
            if answer is not None:
                self.entries.move_to_end((target, gzip_ok))
            return answer


STORED_ANSWERS = StoredAnswers()


def names_its_content(target: str, body: bytes) -> bool:
    """Whether *target* is ``/media/<file>?v=<hash>`` and the hash is that of *body*.

    The hash is what ``web_server._media_url`` puts into the page: the
    first 16 hex digits of the sha256.  Only the exact spelling counts,
    so a file has one such target and a client cannot have the same
    bytes kept under names of its own making.
    """
    named = _CONTENT_NAMED.fullmatch(target)
    return named is not None and named.group(1) == hashlib.sha256(body).hexdigest()[:16]


def replayable(request: bytes) -> tuple[str, bool] | None:
    """Return the target of a request a stored answer may answer, and whether it accepts gzip.

    *request* is everything a connection has received and not yet
    answered.  It qualifies when it is one whole HTTP/1.1 ``GET`` of a
    ``/media/`` target and nothing else: no body, no second request
    behind it, no wish to close or upgrade the connection (a browser
    sends ``Connection: keep-alive`` or nothing), and no line or
    number of fields beyond what the parser reads, which hangs up on
    those.  No other field of a request changes what the daemon
    answers for a media file.  Whatever does not qualify is the
    parser's.

    Args:
        request: The bytes received, from the first of a request line on.

    Returns:
        ``(target, accepts gzip)``, or ``None`` when the request is not
        one to answer from :data:`STORED_ANSWERS`.
    """
    if not request.startswith(b"GET /media/") or not request.endswith(b"\r\n\r\n"):
        return None
    start, *fields = request[:-4].split(b"\r\n")
    words = start.split(b" ")
    if len(words) != 3 or words[2] != b"HTTP/1.1" or len(fields) > MAX_NUM_HEADERS:
        return None
    if any(len(line) + 2 > MAX_LINE_LENGTH for line in (start, *fields)):  # with its CRLF
        return None
    codings = []
    for field in fields:
        name, colon, value = field.partition(b":")
        name = name.lower()
        if (
            not colon  # an empty line: a body or another request follows
            or name in (b"content-length", b"transfer-encoding", b"upgrade")
            or (name == b"connection" and value.strip().lower() != b"keep-alive")
        ):
            return None
        if name == b"accept-encoding":
            codings.append(value)
    return words[1].decode("latin-1"), accepts_gzip(b", ".join(codings).decode("latin-1"))


def accepts_gzip(accept_encoding: str) -> bool:
    """Whether an ``Accept-Encoding`` value admits gzip (``gzip;q=0`` refuses it).

    ``*`` stands for every coding not listed (RFC 9110 12.5.3), so
    ``*`` admits gzip unless a ``gzip`` member of its own refuses it.
    """
    wildcard = False
    for part in accept_encoding.lower().split(","):
        coding, _, params = part.partition(";")
        coding = coding.strip()
        if coding not in ("gzip", "*"):
            continue
        weight = params.replace(" ", "").replace("\t", "").removeprefix("q=")
        try:
            admits = float(weight or "1") > 0
        except ValueError:
            admits = True
        if coding == "gzip":
            return admits
        wildcard = admits
    return wildcard


def is_versioned_media(target: str) -> bool:
    """Whether a request target is a ``/media/`` asset named with its content hash (``?v=``)."""
    url = urlsplit(target)
    return url.path.startswith("/media/") and bool(parse_qs(url.query).get("v"))


async def speed_up_response(
    connection: ServerConnection, request: Request, response: Response
) -> Response:
    """The ``process_response`` hook: compress and cache-mark a ``200`` answer when that helps.

    Args:
        connection: The connection the answer goes out on (unused).
        request: The request being answered.
        response: The answer :meth:`~RemoteAccessServer._process_request`
            (or the WebSocket handshake) produced.

    Returns:
        The answer to send: *response* itself, or a copy with a gzip body
        and/or long-lived caching.
    """
    if response.status_code != 200:
        return response
    drop: set[str] = set()
    add: list[tuple[str, str]] = []
    body = response.body
    gzip_ok = accepts_gzip(", ".join(request.headers.get_all("Accept-Encoding")))
    if is_versioned_media(request.path):
        drop |= _NO_STORE_FIELDS
        add.append(("Cache-Control", IMMUTABLE))
    content_type = ", ".join(response.headers.get_all("Content-Type"))
    if (
        compressible(content_type, body)
        and "Content-Encoding" not in response.headers
        and "Accept-Ranges" not in response.headers
    ):
        add.append(("Vary", "Accept-Encoding"))  # on both forms, so no cache mixes them up
        if gzip_ok:
            body = await asyncio.to_thread(_GZIP.compress, body)
            drop.add("content-length")
            add += [("Content-Length", str(len(body))), ("Content-Encoding", "gzip")]
    if not add:
        return response
    kept = [(k, v) for k, v in response.headers.raw_items() if k.lower() not in drop]
    answer = dataclasses.replace(response, headers=Headers(kept + add), body=body)
    if _CONTENT_NAMED.fullmatch(request.path) is not None and await asyncio.to_thread(
        names_its_content, request.path, response.body,
    ):
        STORED_ANSWERS.keep(request.path, gzip_ok, answer)
    return answer

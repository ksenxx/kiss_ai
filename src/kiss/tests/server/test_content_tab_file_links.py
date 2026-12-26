# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here


"""Server-only tests extracted from ``kiss.tests.webapp.test_content_tab_file_links``.

Moved here because their full dependency closure touches only
kiss.core, kiss.agents.sorcar and kiss.server (task: relocate
core+sorcar+server-only test methods to tests/server).
"""


from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio.client import ClientConnection, connect
from websockets.datastructures import Headers
from websockets.http11 import Request, Response

import kiss.core.user_config as vc
from kiss.server import file_links, web_server
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.server.conftest import (
    EntryGate,
    no_verify_ssl,
    redirect_persistence,
    restore_persistence,
)

_PY_SOURCE = 'def greet(name):\n    return "hello " + name\n'


_HTML_SOURCE = (
    "<!DOCTYPE html><html><body>"
    "<h1 id='marker'>KISS-HTML-MARKER</h1>"
    "</body></html>"
)


_MD_SOURCE = "# KISS-MD-TITLE\n\nSome **bold** words.\n"


def _restore_config_paths(saved: tuple[Path, Path]) -> None:
    """Point ``user_config`` back at the config dir and file of *saved*."""
    vc.CONFIG_DIR, vc.CONFIG_PATH = saved


class _ServerHarness:
    """A real RemoteAccessServer running on a background event loop.

    Every acquisition (temp dir, persistence and config redirects, loop
    thread, executor, server) registers its undo on ``_cleanup`` as soon
    as it is made, so a construction that fails half-way, and a
    :meth:`stop` whose first step fails, still undo all of it.
    """

    def __init__(self) -> None:
        self._cleanup = contextlib.ExitStack()
        try:
            self._start()
        except BaseException:
            self._cleanup.close()
            raise

    def _start(self) -> None:
        """Acquire everything, each undo registered on ``_cleanup`` right after it."""
        # Canonical (symlink-free): the daemon reports paths it has
        # resolved (fileContent/fileSaved, git worktree roots), so a
        # symlinked temp dir (macOS /var -> /private/var) would make
        # the paths tests compare differ from the ones they created.
        self.tmpdir = os.path.realpath(tempfile.mkdtemp(prefix="kiss-content-tab-"))
        self._cleanup.callback(shutil.rmtree, self.tmpdir, ignore_errors=True)
        tmp = Path(self.tmpdir)
        self._cleanup.callback(restore_persistence, redirect_persistence(tmp))
        self._cleanup.callback(_restore_config_paths, (vc.CONFIG_DIR, vc.CONFIG_PATH))
        vc.CONFIG_DIR = tmp / "config"
        vc.CONFIG_PATH = vc.CONFIG_DIR / "config.json"

        self.work_dir = tmp / "repo"
        self.work_dir.mkdir()
        # newline="\n": openFile echoes the bytes on disk, so the fixtures
        # must not let Windows text mode rewrite "\n" as "\r\n".
        (self.work_dir / "sample.py").write_text(_PY_SOURCE, newline="\n")
        (self.work_dir / "page.html").write_text(_HTML_SOURCE, newline="\n")
        (self.work_dir / "notes.md").write_text(_MD_SOURCE, newline="\n")
        (self.work_dir / "binary.bin").write_bytes(b"\x00\x01\x02\x03")

        certfile = tmp / "cert.pem"
        keyfile = tmp / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        # Port 0: the server binds an ephemeral port and records it.
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=tmp / "remote-url.json",
            local_endpoint_file=tmp / "sorcar-local.json",
            work_dir=str(self.work_dir),
        )
        self._thread = threading.Thread(target=self._loop_forever, daemon=True)
        self.loop = asyncio.new_event_loop()
        self._cleanup.callback(self._stop_loop)  # at once: a failed start closes the loop
        self._thread.start()
        # The worker threads are joined before the loop closes, as
        # ``asyncio.run`` joins them for the real daemon: work a
        # connection started in the loop's default executor
        # (``asyncio.to_thread``, e.g. the Connectors status probe a
        # page asks for) would otherwise outlive the harness.
        self._cleanup.callback(self._run_factory, self.loop.shutdown_default_executor)
        self._cleanup.callback(self._stop_server)
        self.run(self.server.start_async())
        self.port = self.server.port
        self.base_url = f"https://127.0.0.1:{self.port}"
        self.ws_url = f"wss://127.0.0.1:{self.port}/ws"

    def run[T](self, coro: Coroutine[Any, Any, T]) -> T:
        """Run *coro* on the server loop and return its result; cancel it after 60 s."""
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(60)
        finally:
            future.cancel()  # a no-op once it finished

    def _run_factory(self, factory: Callable[[], Coroutine[Any, Any, Any]]) -> None:
        """Run the coroutine *factory* makes on the server loop."""
        self.run(factory())

    def _stop_server(self) -> None:
        """Stop the daemon ``server`` is now: a test may have replaced the first one."""
        self.run(self.server.stop_async())

    def _loop_forever(self) -> None:
        """The loop thread's body: run the server loop until it is stopped."""
        self.loop.run_forever()

    def _stop_loop(self) -> None:
        """Stop the loop and join its thread, when it started, then close the loop.

        A thread that outlives the join raises instead: closing a
        running loop would raise anyway.
        """
        if self._thread.ident is not None:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._thread.join(timeout=30)
            if self._thread.is_alive():
                raise AssertionError("the harness loop thread did not stop within 30 s")
        self.loop.close()

    def stop(self) -> None:
        """Stop the server, join its loop's worker threads, stop the loop, restore the globals.

        Every step runs even when an earlier one fails; the failure is
        raised afterwards.
        """
        self._cleanup.close()


@pytest.fixture(scope="module")
def harness():
    """One shared real server for every browser test in this module."""
    h = _ServerHarness()
    yield h
    h.stop()


async def _refuses_executor_work() -> bool:
    """Whether the running loop takes no more work for its default executor: it is joining it."""
    try:
        await asyncio.get_running_loop().run_in_executor(None, int)
    except RuntimeError:
        return True
    return False


def _work_until_joined(
    loop: asyncio.AbstractEventLoop, working: threading.Event, joined: threading.Event,
) -> None:
    """Executor work of *loop* that lasts until the loop joins its executor, told by *joined*."""
    working.set()
    try:
        while not asyncio.run_coroutine_threadsafe(_refuses_executor_work(), loop).result(30):
            time.sleep(0.01)
    except (RuntimeError, TimeoutError):
        return  # the loop was stopped or closed over this work: nothing joined it
    joined.set()


def test_harness_stop_joins_the_work_its_loop_started_in_threads() -> None:
    """``_ServerHarness.stop`` returns once the work in its loop's executor is over, not before.

    The work here ends when the loop refuses more work for its
    executor, which is how joining the executor begins: a ``stop`` that
    closed the loop without joining returned over work still running
    (a real page's status probe was left to the session's reaper).
    """
    own = _ServerHarness()
    working, joined = threading.Event(), threading.Event()
    own.loop.call_soon_threadsafe(
        own.loop.run_in_executor, None, _work_until_joined, own.loop, working, joined,
    )
    try:
        assert working.wait(30), "the loop never started the work"
    finally:
        own.stop()
    assert joined.is_set(), "the harness closed its loop over work running in its executor"


async def _recv_type(ws: ClientConnection, reply_type: str) -> dict:
    """Return the next *reply_type* frame of *ws*, skipping the others, within 30 s."""
    async with asyncio.timeout(30):
        while True:
            msg: dict = json.loads(await ws.recv())
            if msg.get("type") == reply_type:
                return msg


async def _authed(ws: ClientConnection) -> None:
    """Authenticate *ws* with the harness's empty password."""
    await ws.send(json.dumps({"type": "auth", "password": ""}))
    await _recv_type(ws, "auth_ok")


async def _ws_requests(
    harness: _ServerHarness, payloads: list[dict], reply_type: str,
) -> list[dict]:
    """Authenticate over wss://, send every payload on ONE connection,
    return the *reply_type* replies in order (one per payload)."""
    async with connect(harness.ws_url, ssl=no_verify_ssl()) as ws:
        await _authed(ws)
        replies: list[dict] = []
        for payload in payloads:
            await ws.send(json.dumps(payload))
            replies.append(await _recv_type(ws, reply_type))
        return replies


async def _ws_request(
    harness: _ServerHarness, payload: dict, reply_type: str = "fileContent",
) -> dict:
    """Authenticate over wss://, send *payload*, return its *reply_type* reply."""
    return (await _ws_requests(harness, [payload], reply_type))[0]


def _http_get(
    harness: _ServerHarness, url: str, headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """GET *url* (a path) from the harness daemon: status, headers, body."""
    request = urllib.request.Request(harness.base_url + url, headers=headers or {})
    try:
        with urllib.request.urlopen(request, context=no_verify_ssl(), timeout=30) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def _answer_file_link_gated(
    server: RemoteAccessServer, url: str, gate: EntryGate, answers: list[Response],
) -> None:
    """Answer a no-Range GET of the /file/ link *url* on this thread, held by *gate*.

    The gate is this thread's profile hook alone, so no other thread's
    hook is touched; the answer is appended to *answers*.
    """
    sys.setprofile(gate)
    try:
        answers.append(server._file_link_response(url, Request(url, Headers())))
    finally:
        sys.setprofile(None)


class TestOpenFileBackend:
    """Protocol-level tests for the ``openFile`` → ``fileContent``
    request/reply over a real ``wss://`` connection (no browser).

    Each request coroutine runs on the harness's own background event
    loop so these tests coexist with the sync-Playwright tests above
    (which forbid a running event loop in the pytest thread).
    """

    def _request(self, harness: _ServerHarness, payload: dict) -> dict:
        return harness.run(_ws_request(harness, payload))

    def test_absolute_path_returns_content(self, harness) -> None:
        path = str(harness.work_dir / "sample.py")
        reply = self._request(
            harness, {"type": "openFile", "path": path, "tabId": "t-1"},
        )
        assert reply["name"] == "sample.py"
        assert reply["content"] == _PY_SOURCE
        assert reply["tabId"] == "t-1"
        assert "error" not in reply

    def test_relative_path_uses_work_dir_field(self, harness) -> None:
        reply = self._request(harness, {
            "type": "openFile",
            "path": "page.html",
            "workDir": str(harness.work_dir),
        })
        assert reply["name"] == "page.html"
        assert reply["content"] == _HTML_SOURCE

    def test_missing_file_returns_error(self, harness) -> None:
        reply = self._request(
            harness, {"type": "openFile", "path": "/no/such/file.py"},
        )
        assert "File not found" in reply["error"]
        assert "content" not in reply
        assert "unsupported" not in reply

    def test_binary_file_returns_error(self, harness) -> None:
        """A binary file no tab can show: its error, flagged, naming the resolved file."""
        path = str(harness.work_dir / "binary.bin")
        reply = self._request(harness, {
            "type": "openFile", "path": "binary.bin", "workDir": str(harness.work_dir),
        })
        assert reply["error"] == "Cannot display binary file: binary.bin"
        assert (reply["unsupported"], reply["path"], reply["name"]) == (True, path, "binary.bin")
        assert (reply["size"], reply["mime"]) == (4, "application/octet-stream")
        assert not {"content", "tooLarge", "noDownload"} & set(reply)
        # Its link downloads the file's bytes.
        status, headers, body = _http_get(harness, reply["url"] + "?download=1")
        assert (status, body) == (200, b"\x00\x01\x02\x03")
        assert headers["Content-Disposition"] == "attachment; filename*=UTF-8''binary.bin"
        # Past the text cap it keeps the sentence it had, and is flagged too.
        big = harness.work_dir / "big.bin"
        big.write_bytes(b"\0" * (web_server._OPEN_FILE_MAX_BYTES + 1))
        try:
            reply = self._request(harness, {"type": "openFile", "path": str(big)})
            # Past what its link answers whole (sparse), it says so:
            # the page then offers no download that could only fail.
            with big.open("wb") as f:
                f.truncate(web_server._FILE_LINK_WHOLE_MAX_BYTES + 1)
            huge = self._request(harness, {"type": "openFile", "path": str(big)})
            assert _http_get(harness, huge["url"] + "?download=1")[0] == 413
        finally:
            big.unlink()
        assert reply["error"] == f"File too large to display: {big}"
        assert (reply["unsupported"], reply["path"], reply["name"]) == (True, str(big), "big.bin")
        assert (reply["size"], reply["tooLarge"]) == (web_server._OPEN_FILE_MAX_BYTES + 1, True)
        assert "noDownload" not in reply
        assert (huge["unsupported"], huge["tooLarge"], huge["noDownload"]) == (True, True, True)

    def test_download_serves_the_bytes_of_any_file(self, harness) -> None:
        """``download`` answers with the file's bytes, typed by its name, for the client to save.

        A type a browser would run as a page, and a name that tells
        none, are plain bytes.
        """
        docx = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        plain = "application/octet-stream"
        cases = {
            "report.docx": docx, "clip.mp4": "video/mp4", "blob.kissdata": plain,
            "page.html": plain, "data.xml": plain, "drawing.svg": plain,
        }
        folder = harness.work_dir / "downloads"
        folder.mkdir()
        try:
            for name, mime in cases.items():
                data = b"PK\x03\x04\x00" + name.encode()
                (folder / name).write_bytes(data)
                reply = self._request(harness, {
                    "type": "openFile", "path": name, "workDir": str(folder),
                    "tabId": "t-1", "token": "open:3", "download": True,
                })
                assert reply == {
                    "type": "fileContent", "path": str(folder / name), "name": name,
                    "tabId": "t-1", "token": "open:3", "binary": True, "download": True,
                    "mime": mime, "size": len(data),
                    "base64": base64.b64encode(data).decode("ascii"),
                }, name
            # Only ``true`` asks for the bytes, and a picture a tab
            # shows is not turned into a download by being opened.
            (folder / "dot.png").write_bytes(b"\x89PNG\r\n\x1a\n\0")
            for name, download in (("report.docx", "yes"), ("dot.png", False)):
                reply = self._request(harness, {
                    "type": "openFile", "path": str(folder / name), "download": download,
                })
                assert "download" not in reply, name
                assert reply.get("unsupported", False) is (name == "report.docx"), name
            # The size cap is the one of the files a viewer tab shows.
            big = folder / "big.bin"
            with open(big, "wb") as f:
                f.truncate(web_server._OPEN_BINARY_MAX_BYTES + 1)
            reply = self._request(harness, {
                "type": "openFile", "path": str(big), "download": True,
            })
            assert reply["error"] == f"File too large to display: {big}"
            assert "unsupported" not in reply and "base64" not in reply
        finally:
            shutil.rmtree(folder)

    def test_line_number_echoed_in_reply(self, harness) -> None:
        """A ``path:NN`` link's line arrives as ``line``; the reply
        echoes it so the client can jump the content tab there."""
        path = str(harness.work_dir / "sample.py")
        reply = self._request(
            harness,
            {"type": "openFile", "path": path, "line": 2, "tabId": "t-9"},
        )
        assert reply["line"] == 2
        assert reply["content"] == _PY_SOURCE
        assert "error" not in reply

    def test_invalid_line_values_not_echoed(self, harness) -> None:
        """Non-positive, non-int, and bool ``line`` values are dropped:
        the reply carries no ``line`` field at all."""
        path = str(harness.work_dir / "sample.py")
        for bad in (0, -3, True, False, "7", 2.5, None):
            reply = self._request(
                harness, {"type": "openFile", "path": path, "line": bad},
            )
            assert "line" not in reply, f"line={bad!r} leaked into reply"
            assert reply["content"] == _PY_SOURCE

    def test_line_echoed_even_on_error_reply(self, harness) -> None:
        """The echo does not depend on the read succeeding — a missing
        file's error reply still carries the validated line."""
        reply = self._request(
            harness,
            {"type": "openFile", "path": "/no/such/file.py", "line": 5},
        )
        assert reply["line"] == 5
        assert "File not found" in reply["error"]

    def test_oversized_file_returns_error(self, harness) -> None:
        big = harness.work_dir / "big.txt"
        big.write_text("x" * 2_500_000)
        try:
            reply = self._request(
                harness, {"type": "openFile", "path": str(big)},
            )
            assert "too large" in reply["error"]
            assert "content" not in reply
            # Its tab says what it is: a text file too large to show.
            assert (reply["unsupported"], reply["tooLarge"]) == (True, True)
            assert (reply["size"], reply["mime"]) == (2_500_000, "text/plain")
            # Its download is the file's own bytes: a /file/ answer is
            # not compressed, whatever its type and whatever is accepted.
            status, headers, body = _http_get(
                harness, reply["url"] + "?download=1", {"Accept-Encoding": "gzip"},
            )
            assert (status, headers.get("Content-Encoding"), len(body)) == (200, None, 2_500_000)
            # An HTML page has a far higher cap (it opens read-only in
            # the preview frame), but one: past it, it is too large too.
            page = harness.work_dir / "big.html"
            with page.open("wb") as f:  # text head, then a hole of zeros
                f.write(b"<p>" * 4096)
                f.truncate(web_server._OPEN_PREVIEW_MAX_BYTES + 1)
            reply = self._request(harness, {"type": "openFile", "path": str(page)})
            assert (reply["error"], reply["tooLarge"]) == (
                f"File too large to display: {page}", True,
            )
            assert "content" not in reply
        finally:
            big.unlink()
            (harness.work_dir / "big.html").unlink(missing_ok=True)

    def test_video_streams_from_its_file_link(self, harness) -> None:
        """A video's reply carries no bytes but a /file/ link that answers
        ranges (206), the whole file, a download, and refuses the rest."""
        clip = harness.work_dir / "clip.mp4"
        data = bytes(range(256)) * 40
        clip.write_bytes(data)
        try:
            reply = self._request(harness, {
                "type": "openFile", "path": "clip.mp4", "workDir": str(harness.work_dir),
                "tabId": "t-1",
            })
            url = reply.pop("url")
            assert reply == {
                "type": "fileContent", "path": str(clip), "name": "clip.mp4",
                "tabId": "t-1", "binary": True, "mime": "video/mp4", "size": len(data),
            }
            assert url.startswith("/file/") and url.endswith("/clip.mp4")
            status, headers, body = _http_get(harness, url, {"Range": "bytes=100-199"})
            assert (status, body) == (206, data[100:200])
            assert headers["Content-Range"] == f"bytes 100-199/{len(data)}"
            assert headers["Content-Type"] == "video/mp4"
            assert headers["Accept-Ranges"] == "bytes"
            assert headers["X-Content-Type-Options"] == "nosniff"
            assert headers["Content-Security-Policy"] == "sandbox"
            # An open range runs to the end; a suffix range is the last bytes.
            assert _http_get(harness, url, {"Range": "bytes=10000-"})[2] == data[10000:]
            assert _http_get(harness, url, {"Range": "bytes=-5"})[2] == data[-5:]
            assert _http_get(harness, url)[:3:2] == (200, data)
            # The unit in any case, and an end past the file's is cut to it.
            assert _http_get(harness, url, {"Range": "Bytes=0-" + "9" * 30})[2] == data
            for bad in (
                f"bytes={len(data)}-", "bytes=9-3", "bytes=0-1,4-5", "bytes=0-" + "9" * 5000,
            ):
                status, headers, _ = _http_get(harness, url, {"Range": bad})
                assert (status, headers["Content-Range"]) == (416, f"bytes */{len(data)}"), bad[:20]
            # A range unit the daemon does not know is ignored (RFC 9110, 14.2).
            assert _http_get(harness, url, {"Range": "items=0-1"})[:3:2] == (200, data)
            assert _http_get(harness, "/file/no-such-token/clip.mp4")[0] == 404
            # A file gone since its link was issued is not found either.
            clip.unlink()
            assert _http_get(harness, url)[0] == 404
            # A long film (sparse) is fetched in parts of at most 8 MiB,
            # and never whole.
            with clip.open("wb") as f:
                f.truncate(web_server._FILE_LINK_WHOLE_MAX_BYTES + 1)
            reply = self._request(harness, {"type": "openFile", "path": str(clip)})
            url = reply["url"]
            status, headers, body = _http_get(harness, url, {"Range": "bytes=0-"})
            assert (status, len(body)) == (206, web_server._FILE_LINK_CHUNK_BYTES)
            assert (_http_get(harness, url)[0], reply["noDownload"]) == (413, True)
            # A file that outgrows the cap between the answer's fstat and
            # its read is refused too, not read whole: the answer is held
            # at its first call after the fstat while the file grows.
            clip.write_bytes(data)
            url = self._request(harness, {"type": "openFile", "path": str(clip)})["url"]
            gate = EntryGate(file_links.counts_bytes.__code__)
            answers: list[Response] = []
            worker = threading.Thread(
                target=_answer_file_link_gated, args=(harness.server, url, gate, answers),
            )
            worker.start()
            try:
                assert gate.reached.wait(30)
                with clip.open("r+b") as f:
                    f.truncate(web_server._FILE_LINK_WHOLE_MAX_BYTES + 1)
            finally:
                gate.release.set()
                worker.join(60)
            assert [answer.status_code for answer in answers] == [413]
            # Only the most recent links are kept.
            for _ in range(file_links.MAX_LINKS):
                self._request(harness, {"type": "openFile", "path": str(clip)})
            assert _http_get(harness, url, {"Range": "bytes=0-0"})[0] == 404
            # A playlist or lyrics named like a sound file is text, and
            # opens as text: only a binary file is played.
            playlist = "#EXTM3U\nclip.mp4\n"
            for name in ("list.m3u", "words.mp3"):
                text = clip.with_name(name)
                # newline="\n": as in _ServerHarness, openFile echoes the
                # bytes on disk.
                text.write_text(playlist, newline="\n")
                reply = self._request(harness, {"type": "openFile", "path": str(text)})
                text.unlink()
                assert (reply.get("content"), "url" in reply) == (playlist, False), name
                assert "version" in reply
        finally:
            clip.unlink(missing_ok=True)

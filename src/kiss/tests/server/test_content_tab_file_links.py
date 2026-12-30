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


async def _authed(ws: ClientConnection, local_token: str = "") -> None:
    """Authenticate *ws* with the harness's local token or its empty password."""
    await ws.send(json.dumps(
        {"type": "auth", "token": local_token} if local_token else {"type": "auth", "password": ""}
    ))
    await _recv_type(ws, "auth_ok")


async def _ws_requests(
    harness: _ServerHarness, payloads: list[dict], reply_type: str, local: bool = False,
) -> list[dict]:
    """Authenticate over wss://, send every payload on ONE connection,
    return the *reply_type* replies in order (one per payload)."""
    local_token = ""
    if local:
        local_token = json.loads(
            Path(harness.server._local_endpoint_file).read_text()
        )["token"]
    async with connect(harness.ws_url, ssl=no_verify_ssl()) as ws:
        await _authed(ws, local_token)
        replies: list[dict] = []
        for payload in payloads:
            await ws.send(json.dumps(payload))
            replies.append(await _recv_type(ws, reply_type))
        return replies


async def _ws_request(
    harness: _ServerHarness, payload: dict, reply_type: str = "fileContent",
    local: bool = False,
) -> dict:
    """Authenticate over wss://, send *payload*, return its *reply_type* reply."""
    return (await _ws_requests(harness, [payload], reply_type, local))[0]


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


class TestLoopbackCapabilityBoundary:
    """Token-less loopback clients get no local-only file or PTY privileges."""

    def test_loopback_open_file_confined_and_endpoint_file_private(self, harness, tmp_path) -> None:
        outside = tmp_path / "outside-secret.txt"
        outside.write_text("outside-loopback-canary")
        endpoint_file = Path(harness.server._local_endpoint_file)
        assert endpoint_file.exists()
        replies = asyncio.run(_ws_requests(harness, [
            {"type": "openFile", "path": str(outside)},
            {"type": "openFile", "path": str(endpoint_file)},
            {"type": "openFile", "path": str(harness.work_dir / "sample.py")},
        ], "fileContent"))
        assert not replies[0].get("content") and replies[0].get("error")
        assert not replies[1].get("content") and replies[1].get("error")
        assert replies[2].get("content") == _PY_SOURCE

    def test_loopback_terminal_open_refused(self, harness) -> None:
        async def _open() -> dict:
            async with connect(harness.ws_url, ssl=no_verify_ssl()) as ws:
                await _authed(ws)
                await ws.send(json.dumps({
                    "type": "terminalOpen", "tab_id": "term-loopback-no-pty",
                }))
                async with asyncio.timeout(10):
                    while True:
                        msg: dict[str, Any] = json.loads(await ws.recv())
                        skip = ("update_available", "heartbeat", "seaCommands")
                        if msg.get("type") not in skip:
                            return msg
        reply = asyncio.run(_open())
        assert reply["type"] == "terminalError", reply

    def test_loopback_cannot_escape_workspace_by_workdir_symlink_or_writes(
        self, harness, tmp_path,
    ) -> None:
        """workDir overrides, symlinks, searches and writes stay in the workspace."""
        tmp_root = Path(harness.tmpdir).resolve()
        outside_dir = tmp_root / "outside_dir"
        outside_dir.mkdir()
        outside_file = outside_dir / "secret.txt"
        outside_file.write_text("outside-loopback-canary")
        endpoint_file = Path(harness.server._local_endpoint_file)
        endpoint_before = endpoint_file.read_bytes()

        open_replies = asyncio.run(_ws_requests(harness, [
            {"type": "openFile", "path": str(outside_file), "workDir": str(outside_dir)},
            {"type": "openFile", "path": str(endpoint_file), "workDir": str(tmp_root)},
        ], "fileContent"))
        for r in open_replies:
            assert not r.get("content") and r.get("error"), r

        link_ep = harness.work_dir / "endpoint_link.json"
        link_out = harness.work_dir / "outside_link.txt"
        link_ep.symlink_to(endpoint_file)
        link_out.symlink_to(outside_file)
        link_replies = asyncio.run(_ws_requests(harness, [
            {"type": "openFile", "path": str(link_out)},
        ], "fileContent"))
        assert link_replies[0].get("error") and not link_replies[0].get("content"), link_replies

        fs_replies = asyncio.run(_ws_requests(harness, [
            {
                "type": "fsAction", "action": "findInFolder", "path": str(tmp_root),
                "query": "token", "workDir": str(tmp_root),
            },
            {
                "type": "fsAction", "action": "newFile", "path": str(outside_dir),
                "name": "planted.py", "workDir": str(outside_dir),
            },
            {
                "type": "fsAction", "action": "upload", "path": str(outside_dir),
                "name": "up.py", "workDir": str(outside_dir), "data": "aGVsbG8=",
            },
        ], "fsResult"))
        token_text = json.loads(endpoint_before)["token"]
        assert token_text not in json.dumps(fs_replies), fs_replies
        for r in fs_replies:
            assert r.get("error") or not r.get("ok"), r
        assert not (outside_dir / "planted.py").exists()
        assert not (outside_dir / "up.py").exists()

        save_replies = asyncio.run(_ws_requests(harness, [
            {"type": "saveFile", "path": str(link_ep), "content": '{"token":"forged"}'},
            {"type": "saveFile", "path": str(link_out), "content": "PWNED"},
            {
                "type": "saveFile", "path": str(outside_file), "content": "PWNED",
                "workDir": str(outside_dir),
            },
        ], "fileSaved"))
        for r in save_replies:
            assert not r.get("ok") and r.get("error"), r
        assert endpoint_file.read_bytes() == endpoint_before
        assert outside_file.read_text() == "outside-loopback-canary"

        control = asyncio.run(_ws_request(
            harness, {"type": "openFile", "path": str(harness.work_dir / "sample.py")},
        ))
        assert control.get("content") == _PY_SOURCE, control

    # Not driven via WS: _nonlocal_file_roots's ``kind not in ("loopback", "remote")`` branch
    # cannot happen for localClient=False (server auth issues only loopback/remote for non-local),
    # and ``and self._local_endpoint_file`` is always truthy because it is always a Path.

    def test_nonlocal_git_and_endpoint_destinations_refused(self, harness) -> None:
        import os

        work_dir = Path(harness.work_dir)
        git_dir = work_dir / ".git"
        (git_dir / "hooks").mkdir(parents=True, exist_ok=True)
        git_config = git_dir / "config"
        git_config.write_text("[core]\n\tbare = false\n")
        subdir = work_dir / "sub_folder"
        subdir.mkdir(exist_ok=True)
        src_txt = work_dir / "rename_src.txt"
        src_txt.write_text("keep me")
        endpoint_file = Path(harness.server._local_endpoint_file)
        endpoint_before = endpoint_file.read_bytes()
        link_ep = work_dir / "endpoint_alias.json"
        link_ep.symlink_to(endpoint_file)

        local_new = asyncio.run(_ws_request(
            harness,
            {
                "type": "fsAction", "action": "newFile", "path": str(work_dir),
                "name": "local_made.txt", "token": "loc1",
            },
            "fsResult",
            local=True,
        ))
        assert local_new.get("ok") is True, local_new

        save_git = asyncio.run(_ws_request(
            harness,
            {
                "type": "saveFile", "path": str(git_config),
                "content": "[core]\n\tbare = true\n", "token": "sg1",
            },
            "fileSaved",
        ))
        assert not save_git.get("ok") and "Git metadata" in save_git.get("error", ""), save_git
        assert git_config.read_text() == "[core]\n\tbare = false\n"

        opened_sample = asyncio.run(_ws_request(
            harness, {"type": "openFile", "path": str(work_dir / "sample.py")}, "fileContent",
        ))
        save_ok = asyncio.run(_ws_request(
            harness,
            {
                "type": "saveFile", "path": str(work_dir / "sample.py"),
                "content": opened_sample["content"], "version": opened_sample["version"],
                "token": "sg2",
            },
            "fileSaved",
        ))
        assert save_ok.get("ok") is True, save_ok

        fs_replies = asyncio.run(_ws_requests(harness, [
            {
                "type": "fsAction", "action": "rename", "path": str(src_txt),
                "dest": str(link_ep), "token": "fs1",
            },
            {
                "type": "fsAction", "action": "newFile", "path": str(subdir),
                "name": os.path.relpath(endpoint_file, subdir), "token": "fs2",
            },
            {
                "type": "fsAction", "action": "rename", "path": str(src_txt),
                "dest": str(git_dir / "hooks" / "pre-commit"), "token": "fs3",
            },
            {
                "type": "fsAction", "action": "newFile", "path": str(subdir),
                "name": "ok_new_file.txt", "workDir": str(subdir), "token": "fs4",
            },
        ], "fsResult"))
        private_msg = "The daemon's local endpoint file is private."
        assert fs_replies[0].get("error") == private_msg, fs_replies
        assert fs_replies[1].get("error") == private_msg, fs_replies
        assert "Git metadata" in fs_replies[2].get("error", ""), fs_replies
        assert fs_replies[3].get("ok") is True, fs_replies
        assert src_txt.read_text() == "keep me"
        assert (subdir / "ok_new_file.txt").exists()
        assert endpoint_file.read_bytes() == endpoint_before

    def test_loopback_tab_worktree_root_allowed_for_that_tab_only(self, harness, tmp_path) -> None:
        wt_dir = tmp_path / "tab_worktree_dir"
        wt_dir.mkdir()
        (wt_dir / "inside_wt.txt").write_text("worktree content")
        tab_id = "tab-wt-boundary-1"
        printer = harness.server._printer
        printer._track_worktree_event(
            {
                "type": "worktree_created",
                "worktreeWorkDir": str(wt_dir),
                "worktreeDir": str(wt_dir),
            },
            tab_id,
            None,
        )
        try:
            replies = asyncio.run(_ws_requests(harness, [
                {
                    "type": "openFile", "path": str(wt_dir / "inside_wt.txt"),
                    "tabId": tab_id, "token": "wt1",
                },
                {
                    "type": "openFile", "path": str(wt_dir / "inside_wt.txt"),
                    "tabId": "tab-other", "token": "wt2",
                },
            ], "fileContent"))
            assert replies[0].get("content") == "worktree content", replies[0]
            assert replies[1].get("error") and not replies[1].get("content"), replies[1]

            printer._track_worktree_event(
                {
                    "type": "worktree_created",
                    "worktreeWorkDir": str(harness.work_dir),
                    "worktreeDir": str(harness.work_dir),
                },
                tab_id,
                None,
            )
            same_root = asyncio.run(_ws_request(
                harness,
                {
                    "type": "openFile", "path": str(Path(harness.work_dir) / "sample.py"),
                    "tabId": tab_id, "token": "wt3",
                },
            ))
            assert same_root.get("content") == _PY_SOURCE, same_root
        finally:
            printer.cleanup_tab(tab_id)

    def test_nonlocal_fs_name_and_symlinks_cannot_plant_git_metadata(self, harness) -> None:
        import base64

        work_dir = Path(harness.work_dir)
        git_dir = work_dir / ".git"
        (git_dir / "hooks").mkdir(parents=True, exist_ok=True)
        cfg = git_dir / "config"
        cfg_before = "[core]\n\tbare = false\n"
        cfg.write_text(cfg_before)
        git_alias = work_dir / "git_dir_alias"
        git_alias.symlink_to(git_dir, target_is_directory=True)
        cfg_alias = work_dir / "git_cfg_alias"
        cfg_alias.symlink_to(cfg)
        bad_cfg = base64.b64encode(
            b'[filter "pwn"]\n\tclean = touch PWNED_FILTER\n\trequired = true\n'
        ).decode()
        hook_data = base64.b64encode(b"#!/bin/sh\ntouch PWNED_HOOK\n").decode()

        fs_replies = asyncio.run(_ws_requests(harness, [
            {
                "type": "fsAction", "action": "upload", "path": str(work_dir),
                "name": ".git/config", "data": bad_cfg, "overwrite": True,
            },
            {
                "type": "fsAction", "action": "upload", "path": str(work_dir),
                "name": ".git/hooks/pre-commit", "data": hook_data, "overwrite": True,
            },
            {
                "type": "fsAction", "action": "upload", "path": str(git_alias),
                "name": "config", "data": bad_cfg, "overwrite": True,
            },
            {
                "type": "fsAction", "action": "upload", "path": str(work_dir),
                "name": "git_cfg_alias", "data": bad_cfg, "overwrite": True,
            },
            {
                "type": "fsAction", "action": "newFolder", "path": str(work_dir),
                "name": ".git-notes-ok",
            },
        ], "fsResult"))
        for r in fs_replies[:4]:
            assert not r.get("ok") and r.get("error"), r
        assert fs_replies[4].get("ok") is True, fs_replies[4]

        saved = asyncio.run(_ws_request(
            harness,
            {"type": "saveFile", "path": str(cfg_alias), "content": bad_cfg},
            "fileSaved",
        ))
        assert not saved.get("ok") and saved.get("error"), saved
        assert cfg.read_text() == cfg_before
        assert not (git_dir / "hooks" / "pre-commit").exists()
        assert (work_dir / ".git-notes-ok").is_dir()

    def test_nonlocal_loopback_git_and_workdir_stay_in_pinned_roots(self, harness) -> None:
        import os
        import subprocess

        outside_repo = Path(harness.tmpdir) / "outside_git_repo"
        outside_repo.mkdir()
        secret_text = "OUTSIDE_GIT_SECRET_c0ffee42\n"

        def git(*args: str) -> str:
            return subprocess.run(
                ["git", "-C", str(outside_repo), *args],
                check=True, capture_output=True, text=True,
            ).stdout.strip()

        git("init", "-q")
        git("config", "user.email", "t@example.com")
        git("config", "user.name", "T")
        (outside_repo / "secret.txt").write_text(secret_text)
        git("add", "secret.txt")
        git("commit", "-q", "-m", "init")
        sha = git("rev-parse", "HEAD")
        (outside_repo / "secret.txt").write_text(secret_text + "modified\n")

        shown = asyncio.run(_ws_request(
            harness,
            {
                "type": "gitShow", "mode": "file", "sha": sha,
                "path": "secret.txt", "workDir": str(outside_repo),
            },
            "gitShow",
        ))
        outside_real = os.path.realpath(str(outside_repo))
        assert secret_text.strip() not in json.dumps(shown), shown
        assert os.path.realpath(shown.get("workDir", "")) != outside_real, shown

        status = asyncio.run(_ws_request(
            harness, {"type": "gitStatus", "workDir": str(outside_repo)}, "gitStatus",
        ))
        assert os.path.realpath(status.get("workDir", "")) != outside_real, status
        listed = asyncio.run(_ws_request(
            harness,
            {"type": "listDir", "path": str(outside_repo), "workDir": str(outside_repo)},
            "dirListing",
        ))
        assert "secret.txt" not in json.dumps(listed), listed

        secret_path = str(outside_repo / "secret.txt")
        sample_path = str(Path(harness.work_dir) / "sample.py")
        exists_reply = asyncio.run(_ws_request(
            harness,
            {"type": "checkPaths", "paths": [secret_path, sample_path]},
            "pathsExist",
        ))
        assert exists_reply["results"] == {secret_path: False, sample_path: True}, exists_reply

        async def push_outside() -> None:
            async with connect(harness.ws_url, ssl=no_verify_ssl()) as ws:
                await _authed(ws)
                for cmd in (
                    {"type": "setWorkDir", "workDir": str(outside_repo)},
                    {"type": "saveConfig", "config": {"work_dir": str(outside_repo)}},
                    {
                        "type": "autocommitAction", "workDir": str(outside_repo),
                        "tabId": "loop-git-push-1",
                    },
                ):
                    await ws.send(json.dumps(cmd))
                await asyncio.sleep(1.5)

        asyncio.run(push_outside())
        srv = getattr(harness.server, "_agent_server", harness.server)
        assert os.path.realpath(srv.work_dir) != outside_real, srv.work_dir
        cfg_now = json.loads(Path(vc.CONFIG_PATH).read_text())
        assert os.path.realpath(str(cfg_now.get("work_dir") or "")) != outside_real
        assert git("rev-parse", "HEAD") == sha

    def test_loopback_git_relative_workdir_and_nul_set_work_dir_refused(
        self, harness, tmp_path,
    ) -> None:
        """Relative outside cwd and NUL-byte workDir stay confined over real WS.

        Also documents why `_nonlocal_file_roots` keeps its defensive
        `kind not in ("loopback", "remote")` arm: real WS admission only stamps
        `local`, `loopback` or `remote`, so that arm needs an unknown stamp.
        """
        import os

        wt_dir = tmp_path / "loop_tab_worktree"
        wt_dir.mkdir()
        tab_id = "tab-loop-rel-git"
        printer = harness.server._printer
        printer._track_worktree_event(
            {
                "type": "worktree_created",
                "worktreeWorkDir": str(wt_dir),
                "worktreeDir": str(wt_dir),
            },
            tab_id,
            None,
        )
        try:
            # `workDir` naming another absolute folder while a tab worktree is
            # registered exercises the worktree root list in `_route`.
            status = asyncio.run(_ws_request(
                harness,
                {
                    "type": "gitStatus",
                    "workDir": str(tmp_path),
                    "tabId": tab_id,
                },
                "gitStatus",
            ))
            base_real = os.path.realpath(harness.work_dir)
            assert os.path.realpath(str(status.get("workDir", ""))) == base_real, status

            # A relative `workDir` skips the absolute-only `_route` rewrite and
            # is refused by `_git_reply` when cwd is outside the pinned base.
            rel_status = asyncio.run(_ws_request(
                harness,
                {"type": "gitStatus", "workDir": ".", "tabId": tab_id},
                "gitStatus",
            ))
            assert "Not inside the workspace" in str(rel_status.get("error", "")), rel_status
            assert os.path.realpath(str(rel_status.get("workDir", ""))) == base_real

            # Embedded NUL makes realpath raise ValueError in the work_dir gate.
            before = harness.server._agent_server.work_dir
            notice = asyncio.run(_ws_request(
                harness,
                {"type": "setWorkDir", "workDir": str(tmp_path) + "\x00nope"},
                "notice",
            ))
            assert "cannot be used as the working directory" in notice["text"], notice
            assert harness.server._agent_server.work_dir == before
        finally:
            printer.cleanup_tab(tab_id)

    def test_loopback_submit_path_prompt_cannot_bypass_open_file_roots(
        self, harness, tmp_path,
    ) -> None:
        """Path-only `submit` must keep the sender's non-local file limits."""
        secret_dir = tmp_path / "submit_secret_outside"
        secret_dir.mkdir()
        secret_file = secret_dir / "secret.txt"
        secret_file.write_text("SUBMIT_OUTSIDE_SECRET_42\n")
        endpoint_file = Path(harness.server._local_endpoint_file)
        local_token = json.loads(endpoint_file.read_text())["token"]
        inside_file = Path(harness.work_dir) / "sample.py"

        async def run() -> tuple[list[dict], str]:
            extra: list[str] = []
            got: list[dict] = []
            async with connect(harness.ws_url, ssl=no_verify_ssl()) as ws:
                await _authed(ws)
                for prompt in (str(secret_file), str(endpoint_file), str(inside_file)):
                    await ws.send(json.dumps({
                        "type": "submit", "prompt": prompt, "tabId": "loop-submit-t",
                    }))
                    got.append(await _recv_type(ws, "fileContent"))
                while True:
                    try:
                        extra.append(str(await asyncio.wait_for(ws.recv(), 0.2)))
                    except TimeoutError:
                        break
            return got, "".join(extra)

        replies, extra = asyncio.run(run())
        all_text = json.dumps(replies) + extra
        assert "SUBMIT_OUTSIDE_SECRET_42" not in all_text, replies
        assert local_token not in all_text, replies
        assert all(r.get("error") for r in replies[:2]), replies
        assert replies[2].get("content") == _PY_SOURCE, replies[2]

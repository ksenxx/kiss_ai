# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Characterization (lockdown) tests for ``web_server.py`` simplifications.

Pins the CURRENT externally-observable behavior of
:mod:`kiss.server.web_server` so planned simplifications (see
``tmp/findings-5.md``, sections A2/A3/A6, B3/B5, F1-F3 and the listed
coverage gaps) cannot silently change it:

* HTTP endpoint matrix served by ``_process_request``: the substituted
  chat page (no leftover ``{{...}}`` placeholders, auth modal, main.js
  script tag), rejection of path-traversal attempts, 404 for unknown
  paths, and the raw ``HEAD`` 200/empty-body health-check reply from
  ``_HeadAwareServerConnection``.  (The exact ``/media/`` static
  file-bytes/MIME check reads the real media asset, so it lives in
  ``kiss.tests.webapp.test_simplification_lockdown_web_server``.)
* A local ``openFile`` of a missing file answers with a
  ``fileContent`` carrying ``error`` and never an ``error`` event,
  contrasted with
  the ``Unknown command`` error broadcast for genuinely unknown
  commands.
* ``translate_client_command``: pass-through of normal commands and
  the legacy ``resumeSession`` ``id`` -> ``chatId`` rename.
* ``_version_tuple`` / ``_compare_versions`` ordering semantics (guards
  the planned collapse into a single ``_is_newer`` helper).
* ``_get_local_ips`` returning only plain routable IPv4 strings.
* The ``remote-url.json`` write/read/remove lifecycle helpers.

All tests are hermetic: no cloudflared, no tunnels, no external network.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from kiss.server.sorcar import translate_client_command
from kiss.server.web_server import (
    RemoteAccessServer,
    _compare_versions,
    _get_local_ips,
    _read_url_from_file,
    _remove_url_file,
    _save_url_file,
    _version_tuple,
)
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.server.conftest import no_verify_ssl

_IPV4_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def _parse_http_response(raw: bytes) -> tuple[int, dict[str, str], bytes]:
    """Split a raw HTTP/1.1 response into (status, headers, body).

    Args:
        raw: The complete response bytes as read until EOF.

    Returns:
        Tuple of status code, lower-cased header dict, and body bytes.
    """
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split(" ")[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        key, _, value = line.partition(":")
        headers[key.strip().lower()] = value.strip()
    return status, headers, body


class _ServerTestBase(IsolatedAsyncioTestCase):
    """Start a real RemoteAccessServer on an OS-assigned port for each test."""

    #: False runs the daemon on its default (auto-generated) certificate.
    explicit_cert = True

    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss_lockdown_")
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        certfile: str | None = None
        keyfile: str | None = None
        if self.explicit_cert:
            certfile = str(Path(self.tmpdir) / "cert.pem")
            keyfile = str(Path(self.tmpdir) / "key.pem")
            _generate_self_signed_cert(Path(certfile), Path(keyfile))
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            work_dir=self.tmpdir,
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
            certfile=certfile,
            keyfile=keyfile,
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.port = self.server.port

    async def _raw_request(self, payload: bytes) -> bytes:
        """Send raw HTTPS bytes to the server and read until EOF, all within 10 s."""
        async with asyncio.timeout(10):
            reader, writer = await asyncio.open_connection(
                "127.0.0.1", self.port, ssl=no_verify_ssl(),
                limit=16 * 1024 * 1024,
            )
            try:
                writer.write(payload)
                await writer.drain()
                return await reader.read()
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

    async def _http_get(self, path: str) -> tuple[int, dict[str, str], bytes]:
        """GET *path* over raw HTTPS (no client-side path normalization)."""
        payload = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        return _parse_http_response(await self._raw_request(payload))


_PLACEHOLDER_RE = re.compile(r"\{\{[A-Z_]+\}\}")


class TestHttpEndpointMatrix(_ServerTestBase):
    """Lock down the HTTP responses produced by ``_process_request``."""


    async def test_media_path_traversal_rejected(self) -> None:
        """GET /media/../web_server.py must not escape the media dir."""
        status, headers, body = await self._http_get("/media/../web_server.py")
        self.assertEqual(status, 404)
        self.assertIn(b"There is nothing at this address", body)

    async def test_media_percent_encoded_traversal_rejected(self) -> None:
        """A percent-encoded traversal (%2e%2e) is also rejected."""
        status, _, body = await self._http_get("/media/%2e%2e/web_server.py")
        self.assertEqual(status, 404)
        self.assertIn(b"There is nothing at this address", body)

    async def test_unknown_path_returns_404(self) -> None:
        """An unknown path returns a 404 plain-language HTML page."""
        status, headers, body = await self._http_get("/definitely/not/here")
        self.assertEqual(status, 404)
        self.assertEqual(headers["content-type"], "text/html; charset=utf-8")
        self.assertIn(b"There is nothing at this address", body)

    async def test_head_request_returns_200_empty_body(self) -> None:
        """HEAD / gets the raw 200 empty-body health-check reply."""
        payload = (
            f"HEAD / HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        status, headers, body = _parse_http_response(
            await self._raw_request(payload),
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-length"], "0")
        self.assertEqual(body, b"")

    async def test_chat_page_html_fully_substituted(self) -> None:
        """GET / serves chat.html with every {{...}} placeholder substituted."""
        status, headers, body = await self._http_get("/")
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "text/html; charset=utf-8")
        html = body.decode("utf-8")
        self.assertIsNone(
            _PLACEHOLDER_RE.search(html),
            "served chat page contains unsubstituted template placeholders",
        )
        self.assertIn('id="auth-modal"', html)
        self.assertRegex(
            html,
            r'"/media/main\.js\?v=[0-9a-f]+"',
            "served chat page is missing a cache-busted main.js script tag",
        )
        self.assertIn('class="remote-chat light-theme"', html)


class TestHttpWireDefaultCert(_ServerTestBase):
    """The same wire protocol on the daemon's own certificate and other headers."""

    explicit_cert = False

    async def test_get_root_with_localhost_host_serves_html(self) -> None:
        """GET / with ``Host: localhost`` serves the chat page."""
        payload = b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        status, headers, body = _parse_http_response(await self._raw_request(payload))
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "text/html; charset=utf-8")
        self.assertIn(b"<html", body[:4096].lower())

    async def test_head_without_connection_close_ends_the_reply(self) -> None:
        """HEAD / without ``Connection: close`` still gets the 200 reply and EOF."""
        payload = b"HEAD / HTTP/1.1\r\nHost: x\r\n\r\n"
        status, headers, body = _parse_http_response(await self._raw_request(payload))
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-length"], "0")
        self.assertEqual(body, b"")


class TestClientOnlyCommandsDropped(_ServerTestBase):
    """Client-only commands (such as ``openFile``) must be silently dropped."""

    async def test_local_open_file_no_error_unknown_command_errors(
        self,
    ) -> None:
        """A local ``openFile`` produces no ``error`` event; an unknown
        command produces exactly the ``Unknown command`` error broadcast.

        Commands on one connection are dispatched strictly in order, so
        any (erroneous) broadcast caused by ``openFile`` would arrive
        before the unknown-command error sentinel.  The daemon answers
        with a ``fileContent`` carrying its own ``error`` field for a
        missing file; it must never surface as an ``error`` event.
        """
        missing = str(Path(self.tmpdir) / "never-created.txt")
        reader, writer = await open_local_connection(
            self.server, limit=16 * 1024 * 1024,
        )
        try:
            for cmd in (
                {"type": "openFile", "path": missing},
                {"type": "unknownCmdLockdownXyz"},
            ):
                writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
            await writer.drain()
            seen: list[dict[str, object]] = []
            async with asyncio.timeout(10):
                while not (
                    any(m.get("type") == "error" for m in seen)
                    and any(m.get("type") == "fileContent" for m in seen)
                ):
                    line = await reader.readline()
                    self.assertTrue(line, f"local channel closed early: {seen}")
                    seen.append(json.loads(line.decode("utf-8")))
            contents = [m for m in seen if m.get("type") == "fileContent"]
            self.assertEqual(len(contents), 1, seen)
            self.assertEqual(contents[0].get("path"), missing)
            self.assertTrue(contents[0].get("error"), contents[0])
            errors = [m for m in seen if m.get("type") == "error"]
            self.assertEqual(
                len(errors), 1, f"expected exactly one error event, got {seen}",
            )
            self.assertEqual(
                errors[0].get("text"), "Unknown command: unknownCmdLockdownXyz",
            )
            for msg in seen:
                text = str(msg.get("text", ""))
                self.assertNotIn("openFile", text)
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()


class TestClientCommandTranslation(unittest.TestCase):
    """Lock down ``translate_client_command`` translations."""

    def test_normal_command_passes_through_unchanged(self) -> None:
        """A regular client command is returned unchanged."""
        cmd = {"type": "userAnswer", "answer": "yes", "tabId": "t1"}
        self.assertEqual(
            translate_client_command(dict(cmd)),
            cmd,
        )

    def test_resume_session_id_renamed_to_chat_id(self) -> None:
        """Legacy ``resumeSession`` ``id`` is renamed to ``chatId``."""
        out = translate_client_command(
            {"type": "resumeSession", "id": "abc123", "tabId": "t2"},
        )
        self.assertEqual(
            out,
            {"type": "resumeSession", "chatId": "abc123", "tabId": "t2"},
        )
        self.assertNotIn("id", out)

    def test_resume_session_with_chat_id_untouched(self) -> None:
        """``resumeSession`` already carrying ``chatId`` is not modified."""
        cmd = {"type": "resumeSession", "id": "old", "chatId": "new"}
        self.assertEqual(translate_client_command(dict(cmd)), cmd)


class TestVersionComparison(unittest.TestCase):
    """Lock down ``_version_tuple`` / ``_compare_versions`` semantics."""

    def test_newer_version_compares_greater(self) -> None:
        """a > b returns a positive result."""
        self.assertGreater(_compare_versions("2026.6.14", "2026.6.13"), 0)
        self.assertGreater(_compare_versions("2027.1.0", "2026.12.31"), 0)

    def test_older_version_compares_less(self) -> None:
        """a < b returns a negative result."""
        self.assertLess(_compare_versions("2026.6.12", "2026.6.13"), 0)

    def test_equal_versions_compare_zero(self) -> None:
        """Identical versions compare equal."""
        self.assertEqual(_compare_versions("2026.6.13", "2026.6.13"), 0)

    def test_different_segment_counts_zero_padded(self) -> None:
        """Shorter tuples are right-padded with zeros before comparing."""
        self.assertEqual(_compare_versions("2026.6", "2026.6.0"), 0)
        self.assertGreater(_compare_versions("2026.6.1", "2026.6"), 0)
        self.assertLess(_compare_versions("2026.6", "2026.6.1"), 0)
        self.assertGreater(_compare_versions("2026.10", "2026.9.5"), 0)

    def test_unparseable_versions_compare_zero(self) -> None:
        """Unparseable input on either side compares equal (no update)."""
        self.assertEqual(_compare_versions("garbage", "2026.6.13"), 0)
        self.assertEqual(_compare_versions("2026.6.13", ""), 0)
        self.assertEqual(_compare_versions("", ""), 0)

    def test_version_tuple_parsing(self) -> None:
        """``_version_tuple`` parses CalVer strings and rejects garbage."""
        self.assertEqual(_version_tuple("2026.6.13"), (2026, 6, 13))
        self.assertEqual(_version_tuple(" 2026.6 "), (2026, 6))
        self.assertEqual(_version_tuple("2026..6"), (2026, 6))
        self.assertIsNone(_version_tuple("1.2.x"))
        self.assertIsNone(_version_tuple(""))
        self.assertIsNone(_version_tuple("."))


class TestGetLocalIps(unittest.TestCase):
    """Lock down the ``_get_local_ips`` output contract."""

    def test_returns_only_routable_ipv4_strings(self) -> None:
        """Every returned address is a plain dotted-quad IPv4 string,
        never an IPv6-mapped (``::ffff:``), loopback, or link-local one.
        """
        ips = _get_local_ips()
        self.assertIsInstance(ips, frozenset)
        for addr in ips:
            self.assertIsInstance(addr, str)
            self.assertRegex(addr, _IPV4_RE)
            self.assertFalse(addr.startswith("::ffff:"))
            self.assertFalse(addr.startswith("127."))
            self.assertFalse(addr.startswith("169.254."))


class TestUrlFileLifecycle(unittest.TestCase):
    """Lock down the remote-url.json write/read/remove helpers."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="kiss_urlfile_"))
        self.url_file = self.tmpdir / "remote-url.json"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_write_then_read_roundtrip_local_only(self) -> None:
        """Without a tunnel URL, the local URL is stored and read back."""
        _save_url_file(self.url_file, "https://localhost:8787")
        data = json.loads(self.url_file.read_text())
        self.assertEqual(data, {"local": "https://localhost:8787"})
        self.assertEqual(
            _read_url_from_file(self.url_file), "https://localhost:8787",
        )

    def test_tunnel_url_preferred_over_local(self) -> None:
        """When a tunnel URL is stored, reading returns it over local."""
        _save_url_file(
            self.url_file,
            "https://localhost:8787",
            "https://example.trycloudflare.com",
        )
        data = json.loads(self.url_file.read_text())
        self.assertEqual(data["local"], "https://localhost:8787")
        self.assertEqual(data["tunnel"], "https://example.trycloudflare.com")
        self.assertEqual(
            _read_url_from_file(self.url_file),
            "https://example.trycloudflare.com",
        )

    def test_remove_clears_file_and_read_returns_none(self) -> None:
        """``_remove_url_file`` deletes the file; reads then return None."""
        _save_url_file(self.url_file, "https://localhost:8787")
        self.assertTrue(self.url_file.is_file())
        _remove_url_file(self.url_file)
        self.assertFalse(self.url_file.exists())
        self.assertIsNone(_read_url_from_file(self.url_file))
        _remove_url_file(self.url_file)


if __name__ == "__main__":
    unittest.main()

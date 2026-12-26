# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2e regression tests for the web_server consistency fixer wave.

Covers two behavior changes:

1. ``_MAX_PROMPT_BYTES`` is now enforced in UTF-8 **bytes** (matching
   its name), not characters.  A 400k-character ``€`` prompt is
   1.2 MB on the wire — under the old character-based check it passed
   through; now it must be refused (``error`` with ``code:
   "prompt_refused"`` naming the size and the limit) so the composer
   keeps the draft instead of the agent running on a cut prompt.

2. ``_version_tuple`` is strict digits-only per component, so
   ``"+1"`` / ``"1_0"`` / unicode digits no longer parse.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kiss.server.web_server import (
    _MAX_LINE_BYTES,
    _MAX_PROMPT_BYTES,
    RemoteAccessServer,
    _compare_versions,
    _version_tuple,
)
from kiss.tests.local_ws import LocalReader, LocalWriter, open_local_connection
from kiss.tests.server.conftest import redirect_persistence, restore_persistence


async def _close(writer: LocalWriter) -> None:
    """Close a local connection and wait for its closing handshake."""
    writer.close()
    await writer.wait_closed()


def _refusal_of(tab_id: str) -> Callable[[dict[str, Any]], bool]:
    """A frame predicate: the ``error`` frame addressed to *tab_id*."""
    return lambda frame: frame.get("type") == "error" and frame.get("tabId") == tab_id


class _LocalHarness(unittest.IsolatedAsyncioTestCase):
    """Shared local-client harness: a private ``RemoteAccessServer``.

    The test's own event loop serves the server's loopback-only WSS
    listener (``start_private_async``) and persistence is pointed at a
    temp sqlite DB so nothing pollutes the user's real ``~/.kiss``.
    Each cleanup is registered as its resource is acquired (unittest
    skips the tear-down when the set-up fails) and runs in reverse:
    the connections close, the server stops, the database comes back,
    the directory goes.
    """

    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-fixer-webserver-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.server = RemoteAccessServer(
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        await self.server.start_private_async()
        self.addAsyncCleanup(self.server.stop_async)

    async def _open_conn(self) -> tuple[LocalReader, LocalWriter]:
        """Open a local client, closed when the test ends."""
        reader, writer = await open_local_connection(self.server, limit=_MAX_LINE_BYTES)
        self.addAsyncCleanup(_close, writer)
        return reader, writer

    @staticmethod
    async def _send_line(writer: LocalWriter, cmd: dict[str, Any]) -> None:
        """Write one JSON command line on *writer*."""
        writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await writer.drain()

    @staticmethod
    async def _frames_until(
        reader: LocalReader,
        found: Callable[[dict[str, Any]], bool],
        timeout: float = 10.0,
    ) -> list[dict[str, Any]]:
        """Every frame read, each decoded once, through the first that *found* accepts.

        Raises:
            TimeoutError: No such frame came within *timeout* seconds.
            AssertionError: The connection closed first.
        """
        frames: list[dict[str, Any]] = []
        async with asyncio.timeout(timeout):
            while not frames or not found(frames[-1]):
                line = await reader.readline()
                assert line, f"the connection closed after {frames}"
                frames.append(json.loads(line))
        return frames


class TestPromptTruncationIsByteBased(_LocalHarness):
    """``submit`` prompts are capped at ``_MAX_PROMPT_BYTES`` UTF-8
    bytes; an over-cap prompt is refused, not started."""

    async def test_multibyte_prompt_truncated_to_byte_cap(self) -> None:
        """A 400k-char (1.2 MB) '€' prompt is refused by the byte cap."""
        n_chars = 400_000
        prompt = "\u20ac" * n_chars
        self.assertGreater(
            len(prompt.encode("utf-8")), _MAX_PROMPT_BYTES,
            "test prompt must exceed the byte cap",
        )
        self.assertLess(
            len(prompt), _MAX_PROMPT_BYTES,
            "test prompt must be under the cap in CHARACTERS so the "
            "old char-based check would not have refused it",
        )

        reader, writer = await self._open_conn()
        await self._send_line(writer, {
            "type": "submit",
            "prompt": prompt,
            "promptId": "big-prompt-id",
            "tabId": "tab-big",
            "model": "",
            "attachments": [],
        })

        frames = await self._frames_until(reader, _refusal_of("tab-big"))
        refusal = frames[-1]
        self.assertEqual(refusal["code"], "prompt_refused")
        # The refusal names the prompt, so the page puts back that one.
        self.assertEqual(refusal["promptIds"], ["big-prompt-id"])
        self.assertIn("too long to send", refusal["text"])
        self.assertIn("1.2 MB", refusal["text"])
        self.assertIn("limit is 1 MB", refusal["text"])
        # The refusal lowers the tab's optimistic running state first,
        # and nothing was started: no setTaskText echo, no run.
        types = [d["type"] for d in frames if d.get("tabId") == "tab-big"]
        self.assertEqual(types[-2:], ["status", "error"], types)
        self.assertNotIn("setTaskText", types)
        self.assertNotIn("clear", types)

    async def test_a_prompt_that_is_not_text_is_refused(self) -> None:
        """A ``submit`` whose prompt is no string starts no task."""
        reader, writer = await self._open_conn()
        await self._send_line(writer, {
            "type": "submit",
            "prompt": ["not", "text"],
            "promptId": "odd-prompt-id",
            "tabId": "tab-odd",
            "model": "",
            "attachments": [],
        })

        frames = await self._frames_until(reader, _refusal_of("tab-odd"))
        refusal = frames[-1]
        self.assertEqual(refusal["code"], "prompt_refused")
        self.assertIn("must be text", refusal["text"])
        types = [d["type"] for d in frames if d.get("tabId") == "tab-odd"]
        self.assertNotIn("setTaskText", types)
        self.assertNotIn("clear", types)

    async def test_lone_surrogate_prompt_does_not_kill_transport(self) -> None:
        """JSON permits escaped lone surrogates; prompt sizing must too.

        A strict ``prompt.encode('utf-8')`` raises UnicodeEncodeError on
        this value and used to escape from the ``_ws_handler`` dispatch;
        the command produced no ``setTaskText`` reply (and less-isolated
        transports may close their receive loop).
        """
        prompt = "before-\ud800-after"
        reader, writer = await self._open_conn()
        await self._send_line(writer, {
            "type": "submit",
            "prompt": prompt,
            "tabId": "",
            "model": "",
            "attachments": [],
        })

        frames = await self._frames_until(reader, lambda d: d.get("type") == "setTaskText")
        self.assertEqual(frames[-1].get("text"), prompt)


class TestVersionHelpersStrict(unittest.TestCase):
    """Python version helpers must match the JS UpdateChecker twins."""

    def test_version_tuple_rejects_non_digit_components(self) -> None:
        """int()-isms like '+1', '1_0' and unicode digits are rejected."""
        self.assertIsNone(_version_tuple("+1"))
        self.assertIsNone(_version_tuple("2026.+1"))
        self.assertIsNone(_version_tuple("1_0"))
        self.assertIsNone(_version_tuple("2026.1_0"))
        self.assertIsNone(_version_tuple("\u0661.\u0662"))
        self.assertIsNone(_version_tuple("1.-2"))
        self.assertIsNone(_version_tuple(" "))

    def test_version_tuple_keeps_lenient_whitespace_and_dots(self) -> None:
        """Trim + empty-component filtering behavior is preserved."""
        self.assertEqual(_version_tuple("2026.6.1"), (2026, 6, 1))
        self.assertEqual(_version_tuple(" 2026.6 "), (2026, 6))
        self.assertEqual(_version_tuple("2026..6"), (2026, 6))

    def test_compare_versions_treats_malformed_as_equal(self) -> None:
        """Unparseable inputs compare equal — never a false update."""
        self.assertEqual(_compare_versions("2026.+1", "2026.0"), 0)
        self.assertEqual(_compare_versions("1_0", "0.1"), 0)
        self.assertEqual(_compare_versions("2026.7", "2026.6.9"), 1)
        self.assertEqual(_compare_versions("2026.6", "2026.6.0"), 0)


if __name__ == "__main__":
    unittest.main()

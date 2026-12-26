# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: Python trick parsing must unescape CommonMark backslashes.

``mdformat`` rewrites ``<<x>>`` as ``\\<<x>>`` and ``snake_case`` as
``snake\\_case`` in every ``## Trick`` body, so the parser in
``kiss.server.tricks`` must strip CommonMark backslash escapes to show
the trick the author actually wrote.  It feeds two consumers of the
same trick list: the chat page's ``window.__TRICKS__``
(``web_server._build_html``) and the daemon's ghost-text / picker
``trick`` completions
(``autocomplete._AutocompleteMixin._complete_many``).  Without the
unescaping the trick panel shows ``\\<<x>>`` and accepting the ghost
suggestion types literal backslashes into the prompt.

Exercised end to end through the real ``INJECTIONS.md`` /
``MY_INJECTION.md`` file reads (env overrides pin temp files), the real
autocomplete mixin, and a real ``RemoteAccessServer`` serving ``/``.
"""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase, TestCase

from kiss.server import tricks
from kiss.server.server import AgentServer
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.conftest import environ, find_free_port, no_verify_ssl

# Exactly what mdformat writes for ``Replace <<x>> with snake_case.``
_ESCAPED_BODY = "Replace \\<<x>> with snake\\_case in a\\*b. Keep \\q as is."
# Exactly what the unescaping yields for it: every
# CommonMark ASCII-punctuation escape is removed, ``\q`` is preserved.
_UNESCAPED_BODY = "Replace <<x>> with snake_case in a*b. Keep \\q as is."

_FAKE_INJECTIONS = "## Trick\n\n" + _ESCAPED_BODY + "\n"


class _RecordingPrinter:
    """Minimal printer capturing broadcast events (no transport)."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def broadcast(self, event: dict[str, Any]) -> None:
        self.events.append(event)


def _pin_tricks_home(test: TestCase | IsolatedAsyncioTestCase) -> Path:
    """Point ``KISS_HOME`` and ``KISS_INJECTIONS_PATH`` at fresh temp files for *test*.

    The home holds no config (so no remote password), an empty
    ``MY_INJECTION.md`` and the escaped bundled override; the directory
    removal and the environment restore are registered on *test*.

    Returns:
        The ``.kiss`` directory ``KISS_HOME`` points at.
    """
    home = Path(test.enterContext(
        tempfile.TemporaryDirectory(prefix="kiss_tricks_unescape_", ignore_cleanup_errors=True),
    ))
    kiss_dir = home / ".kiss"
    kiss_dir.mkdir()
    fake_path = kiss_dir / "fake_INJECTIONS.md"
    fake_path.write_text(_FAKE_INJECTIONS, encoding="utf-8")
    # An empty user file so only the bundled override contributes.
    (kiss_dir / "MY_INJECTION.md").write_text("", encoding="utf-8")
    test.enterContext(environ(KISS_HOME=str(kiss_dir), KISS_INJECTIONS_PATH=str(fake_path)))
    return kiss_dir


class _TricksEnv(TestCase):
    """Pin ``KISS_HOME`` and ``KISS_INJECTIONS_PATH`` to temp files."""

    def setUp(self) -> None:
        self.kiss_dir = _pin_tricks_home(self)


class TestReadTricksUnescapes(_TricksEnv):
    """``read_tricks_data`` must return the trick as the author wrote it."""

    def test_bundled_trick_is_unescaped(self) -> None:
        self.assertEqual(tricks.read_tricks_data()["tricks"], [_UNESCAPED_BODY])

    def test_user_trick_is_unescaped(self) -> None:
        (self.kiss_dir / "MY_INJECTION.md").write_text(
            "## Trick\n\nUse `a\\_b` and \\[x\\](y).\n", encoding="utf-8",
        )
        self.assertEqual(
            tricks.read_tricks_data()["tricks"],
            ["Use `a_b` and [x](y).", _UNESCAPED_BODY],
        )

    def test_prefix_match_returns_unescaped_trick(self) -> None:
        # The user typed the start of the trick as the panel displays it.
        self.assertEqual(
            tricks.prefix_match_tricks("Replace <<x>>"), [_UNESCAPED_BODY],
        )
        # ``\q`` is not a CommonMark escape and must survive unchanged.
        self.assertIn("\\q", tricks.prefix_match_tricks("Replace")[0])


class TestAutocompleteTrickCompletionUnescaped(_TricksEnv):
    """The daemon's ``trick`` completions carry the unescaped text."""

    def test_completions_and_ghost_are_unescaped(self) -> None:
        printer = _RecordingPrinter()
        server = AgentServer(printer=printer)  # type: ignore[arg-type]
        server._complete_seq_latest[""] = 1
        server._complete("Replace <<x", 1)
        by_type = {e["type"]: e for e in printer.events}
        completions = by_type["completions"]["completions"]
        trick_items = [c for c in completions if c["type"] == "trick"]
        self.assertEqual(
            trick_items, [{"type": "trick", "text": _UNESCAPED_BODY}],
        )
        self.assertEqual(
            by_type["ghost"]["suggestion"],
            _UNESCAPED_BODY[len("Replace <<x"):],
        )


class TestRemoteWebappTricksJsonUnescaped(IsolatedAsyncioTestCase):
    """``window.__TRICKS__`` served by the remote webapp is unescaped."""

    async def asyncSetUp(self) -> None:
        self.port = find_free_port()
        work_dir = _pin_tricks_home(self).parent / "work"
        work_dir.mkdir()
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=self.port, work_dir=str(work_dir),
        )
        await self.server.start_async()
        self.addAsyncCleanup(self.server.stop_async)

    async def test_served_tricks_json_is_unescaped(self) -> None:
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", self.port, ssl=no_verify_ssl(),
            server_hostname="localhost",
        )
        try:
            writer.write(
                b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            )
            await writer.drain()
            raw = await asyncio.wait_for(reader.read(), timeout=15)
        finally:
            writer.close()
            await asyncio.wait_for(writer.wait_closed(), 10)
        body = raw.split(b"\r\n\r\n", 1)[1].decode("utf-8")
        m = re.search(r"window\.__TRICKS__\s*=\s*(\[.*?\]);", body, re.DOTALL)
        assert m is not None, "TRICKS_JSON placeholder was not substituted"
        served = json.loads(m.group(1).replace("<\\/", "</"))
        self.assertEqual(served, [_UNESCAPED_BODY])

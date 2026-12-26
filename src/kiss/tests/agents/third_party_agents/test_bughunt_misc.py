# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for misc third-party-agent bugs.

Covers:
- govee.py: importing the module must not sys.exit when GOVEE_API_KEY is unset.
- imessage_sea.py: AppleScript source built by the real script-builder functions
  must escape backslashes and double quotes in interpolated values.
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

from kiss.agents.third_party_agents.imessage.imessage_sea import (
    _build_send_attachment_script,
    _build_send_message_script,
)


class TestGoveeImportSafe(unittest.TestCase):
    """govee.py must be importable without GOVEE_API_KEY set."""

    def test_import_does_not_exit_but_main_still_errors(self) -> None:
        """One interpreter: the import survives (sentinel printed), ``main`` then exits.

        A ``sys.exit`` at import time would never reach the sentinel, so
        the stdout check pins "importing does not exit" and the exit code
        plus stderr pin "running a command without the key still fails".
        """
        env = {k: v for k, v in os.environ.items() if k != "GOVEE_API_KEY"}
        code = (
            "from kiss.agents.third_party_agents import govee; print('imported', flush=True); "
            "govee.main(['govee.py', 'list'])"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
        self.assertEqual(result.stdout.strip(), "imported", result.stderr.strip())
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("GOVEE_API_KEY", result.stderr)


class TestIMessageAppleScriptEscaping(unittest.TestCase):
    """The real AppleScript builder functions must escape interpolated values."""

    def test_send_message_script_escapes_double_quotes(self) -> None:
        """A message like say "hi" must appear escaped in the generated script."""
        script = _build_send_message_script("+14155238886", 'say "hi"')
        self.assertIn('send "say \\"hi\\"" to targetBuddy', script)
        self.assertNotIn('send "say "hi"" to targetBuddy', script)

    def test_send_message_script_escapes_backslashes(self) -> None:
        """Backslashes in the text must be doubled before quote escaping."""
        script = _build_send_message_script("+14155238886", 'C:\\path "x"')
        self.assertIn('send "C:\\\\path \\"x\\"" to targetBuddy', script)

    def test_send_message_script_escapes_recipient(self) -> None:
        """The recipient is also interpolated and must be escaped."""
        script = _build_send_message_script('evil" & quit -- ', "hello")
        self.assertIn('buddy "evil\\" & quit -- " of targetService', script)

    def test_send_attachment_script_escapes_file_path(self) -> None:
        """File paths with quotes/backslashes must be escaped in the attachment script."""
        script = _build_send_attachment_script("+14155238886", '/tmp/a "b"\\c.txt')
        self.assertIn('send POSIX file "/tmp/a \\"b\\"\\\\c.txt" to targetBuddy', script)

    def test_invalid_service_rejected(self) -> None:
        """A service value outside iMessage/SMS must be rejected, not interpolated."""
        with self.assertRaises(ValueError):
            _build_send_message_script("+14155238886", "hi", service='x" & quit')


if __name__ == "__main__":
    unittest.main()

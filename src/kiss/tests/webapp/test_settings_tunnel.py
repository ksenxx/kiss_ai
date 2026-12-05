# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Pytest wrapper for the JSDOM test of the settings panel's tunnel subpanel.

The assertions live in ``src/kiss/webapp/test/settingsTunnel.test.js``:
the "Access my machine from the Internet" subpanel sits just before
the Voice and Speech subpanel and holds the sign-in, the URLs and the
remote password, opening the panel
asks for ``getTunnelStatus`` and every ``tunnelStatus`` shape is
painted, a machine nobody is signed in to holds the subpanel open with
the Google and Okta buttons alone, "Sign out" sends ``tunnelLogout``,
the dropdown sends ``setTunnelMode`` at once or waits for a sign-in or
for the token of the user's own Cloudflare tunnel, a sign-in button
sends ``startTunnelLogin`` and paints the ``tunnelLogin`` reply, the
status is polled until the tunnel is up, and none of the tunnel
controls travels through ``saveConfig``.  This wrapper runs that file
under node so ``uv run pytest`` picks it up with the webapp tests.
"""

from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

_KISS_ROOT = Path(__file__).resolve().parents[2]
_WEBAPP_DIR = _KISS_ROOT / "webapp"
_TEST_JS = _WEBAPP_DIR / "test" / "settingsTunnel.test.js"
_JSDOM_PKG = _WEBAPP_DIR / "node_modules" / "jsdom" / "package.json"


class TestSettingsTunnelIntegration(unittest.TestCase):
    """Drive the JSDOM integration test from pytest."""

    def test_settings_tunnel_subpanel(self) -> None:
        """The tunnel subpanel paints the status and sends its commands."""
        if shutil.which("node") is None:
            self.skipTest("node is not available on PATH")
        if not _JSDOM_PKG.is_file():
            self.skipTest(
                "jsdom is not installed under "
                f"{_WEBAPP_DIR / 'node_modules'} — run `npm install` there"
            )
        self.assertTrue(_TEST_JS.is_file(), f"missing test file: {_TEST_JS}")
        r = subprocess.run(
            ["node", str(_TEST_JS)],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(_WEBAPP_DIR),
        )
        if r.returncode != 0:
            self.fail(
                f"settingsTunnel.test.js failed (rc={r.returncode})\n"
                f"--- stdout ---\n{r.stdout}\n--- stderr ---\n{r.stderr}"
            )


if __name__ == "__main__":
    unittest.main()

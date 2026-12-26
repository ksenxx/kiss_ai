# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for install URL correctness in README and scripts."""

import re
import subprocess
import unittest
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]

RAW_URL_PATTERN = re.compile(
    r"https://raw\.githubusercontent\.com/ksenxx/kiss_ai/main/scripts/install\.sh"
)
BLOB_URL_PATTERN = re.compile(
    r"https://github\.com/ksenxx/kiss_ai/blob/main/scripts/install\.sh"
)


def _fetch(url: str) -> str:
    """Return the body that *url* answers with status 200; skip the test when offline.

    ``-q`` keeps a ``~/.curlrc`` of the caller (an ``output`` file, a
    proxy) out of it, and an answer with another status fails the test:
    an error page proves nothing about the URL.
    """
    result = subprocess.run(
        ["curl", "-q", "-sSL", "--max-time", "30", "-w", "\n%{http_code}", url],
        capture_output=True,
        encoding="utf-8",  # web pages are UTF-8, not the Windows code page
        errors="replace",
        timeout=40,
    )
    if result.returncode in (6, 7, 28):  # resolve, connect, time out: no network here
        pytest.skip(f"{url} cannot be reached: {result.stderr.strip()}")
    assert result.returncode == 0, f"curl failed: {result.stderr}"
    body, _, status = result.stdout.rpartition("\n")
    assert status == "200", f"{url} answered {status}: {body[:200]!r}"
    return body


class TestInstallUrl(unittest.TestCase):
    """Verify install URLs use raw.githubusercontent.com, not github.com/blob."""

    def test_readme_uses_raw_url(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertTrue(
            RAW_URL_PATTERN.search(readme),
            "README.md should contain raw.githubusercontent.com install URL",
        )
        self.assertFalse(
            BLOB_URL_PATTERN.search(readme),
            "README.md must not contain github.com/blob install URL (returns HTML)",
        )

    def test_install_script_has_shebang(self) -> None:
        script = (REPO_ROOT / "scripts" / "install.sh").read_text(encoding="utf-8")
        self.assertTrue(
            script.startswith("#!/bin/bash"),
            "scripts/install.sh must start with #!/bin/bash shebang",
        )


# The deployed site and GitHub, over the network: opt-in (``-m slow``).
@pytest.mark.slow
class TestDeployedInstallUrl(unittest.TestCase):
    """The published URLs answer as the README promises."""

    def test_curl_raw_url_returns_shell_not_html(self) -> None:
        """Confirm the raw URL returns actual shell script content, not HTML."""
        body = _fetch("https://raw.githubusercontent.com/ksenxx/kiss_ai/main/scripts/install.sh")
        self.assertNotIn("<!DOCTYPE html>", body)
        self.assertIn("git clone", body)

    def test_website_uses_raw_url(self) -> None:
        """Confirm kisssorcar.github.io install instruction uses raw URL."""
        body = _fetch("https://kisssorcar.github.io/")
        self.assertTrue(
            RAW_URL_PATTERN.search(body),
            "kisssorcar.github.io should contain raw.githubusercontent.com install URL",
        )
        self.assertFalse(
            BLOB_URL_PATTERN.search(body),
            "kisssorcar.github.io must not contain github.com/blob install URL",
        )

    def test_blob_url_returns_html(self) -> None:
        """Confirm the blob URL returns HTML (proving the old URL was broken)."""
        body = _fetch("https://github.com/ksenxx/kiss_ai/blob/main/scripts/install.sh").lstrip()
        self.assertIn("<html", body.lower(), f"not an HTML page: {body[:200]!r}")
        self.assertFalse(body.startswith("#!"), "the blob URL served the raw script")


if __name__ == "__main__":
    unittest.main()

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Catalog-drift check that stays behind from
``kiss.tests.webapp.test_server_api`` (now
``kiss.tests.server.test_server_api``): it runs the real
``media/api.js`` asset (bundled under ``src/kiss/webapp/media``)
in Chromium, so it lives in tests/webapp while the server-only
majority of the original file moved to tests/server.
"""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

from kiss.server.sorcar import API

_API_JS = Path(__file__).resolve().parents[2] / "webapp" / "media" / "api.js"

# The commands of the API the page builds: every method but ``send``.
_COMMANDS_JS = (
    "() => Object.keys(window.createSorcarApi(() => {}))"
    ".filter(name => name !== 'send')"
)


def test_browser_catalog_is_a_subset_of_the_server_api() -> None:
    """Every command the page's ``createSorcarApi`` offers, Git commit's
    ``autocommitAction`` among them, is one the daemon's API serves."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            page.add_script_tag(content=_API_JS.read_text(encoding="utf-8"))
            names = page.evaluate(_COMMANDS_JS)
        finally:
            browser.close()
    assert "autocommitAction" in names, names
    missing = set(names) - set(API)
    assert not missing, f"media/api.js lists commands missing from the API: {missing}"

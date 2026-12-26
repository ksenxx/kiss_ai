# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here


"""Tests that stay behind from ``kiss.tests.webapp.test_web_server``
(now ``kiss.tests.server.test_web_server``): they assert on assets outside
kiss.core/kiss.agents.sorcar/kiss.server (e.g. the real
chat.html/main.js media content), so they keep their original
location while the server-only majority of the file moved to
tests/server.

The loading overlay is driven in a real browser by
``test_webapp_loading_overlay_race``; the served ``main.css`` and
``main.js`` bytes over real HTTPS by
``test_simplification_lockdown_web_server`` and
``test_wave2_webserver_bugs``.
"""


from __future__ import annotations

import unittest

from kiss.core.brand import PRODUCT_NAME
from kiss.server.web_server import _build_html


class TestBuildHtml(unittest.TestCase):
    """Test HTML template generation."""

    def test_html_contains_key_elements(self) -> None:
        """The generated HTML includes all essential chat UI components."""
        html = _build_html()
        self.assertIn(f"<title>{PRODUCT_NAME}: ", html)
        self.assertIn('id="tab-bar"', html)
        self.assertIn('id="output"', html)
        self.assertIn('id="task-input"', html)
        self.assertIn('id="input-area"', html)
        self.assertIn('id="model-picker"', html)
        self.assertIn('id="sidebar"', html)
        self.assertIn('id="settings-panel"', html)
        self.assertNotIn('id="ask-user-modal"', html)
        self.assertIn('id="send-btn"', html)
        self.assertIn('id="stop-btn"', html)

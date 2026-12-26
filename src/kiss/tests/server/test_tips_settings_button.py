# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The settings-panel Tips button in the page the daemon serves.

The button's placement, icon, labels and uniqueness are asserted on
the real DOM by ``webapp/test/tipsSettingsButton.test.js``, which loads
``media/chat.html`` with its script tags removed.  What only the served
page shows is checked here: ``web_server._build_html`` fills in the
``tips.js`` script that wires the button's click handler, after the
button, so the handler always finds it in the DOM.
"""

from __future__ import annotations

import re

from kiss.server import web_server


def test_served_page_loads_tips_js_after_the_one_tips_button() -> None:
    html: str = web_server._build_html()  # type: ignore[attr-defined]
    assert html.count('id="tips-btn"') == 1
    script = re.search(r'<script[^>]*src="[^"]*tips\.js[^"]*"', html)
    assert script is not None, "the served page must load tips.js"
    assert html.index('id="tips-btn"') < script.start()

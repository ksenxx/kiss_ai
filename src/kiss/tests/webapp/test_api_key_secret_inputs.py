# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests: API-key inputs are masked in the delivered HTML.

The settings panel previously rendered the API-key fields as plain
``type="text"`` inputs, exposing saved keys to shoulder-surfing.  The
HTML ``_build_html()`` serves must mask them (``type="password"``)
before any script runs, so a saved key is never painted in the clear.
What main.js does with them afterwards (one eye toggle per key, a
click reveals and a second masks again, the AWS region left plain) is
driven in the page by ``src/kiss/webapp/test/
audit0911_api_key_inventory_parity.test.js``.
"""

from __future__ import annotations

import re
import unittest

from kiss.server.web_server import _build_html

API_KEY_INPUT_IDS = [
    "cfg-key-GEMINI_API_KEY",
    "cfg-key-OPENAI_API_KEY",
    "cfg-key-ANTHROPIC_API_KEY",
    "cfg-key-OPENROUTER_API_KEY",
    "cfg-key-AWS_BEARER_TOKEN_BEDROCK",
    "cfg-key-AWS_ACCESS_KEY_ID",
    "cfg-key-AWS_SECRET_ACCESS_KEY",
    "cfg-key-AWS_SESSION_TOKEN",
    "cfg-key-CLAUDE_CODE_OAUTH_TOKEN",
    "cfg-key-CODEX_ACCESS_TOKEN",
    "cfg-custom-api-key",
]


def _input_tags(html: str, input_id: str) -> list[str]:
    """Return every ``<input>`` tag of *html* whose id is *input_id*."""
    return re.findall(rf'<input\b[^>]*\bid="{re.escape(input_id)}"[^>]*>', html)


class TestApiKeyInputsMaskedInHtml(unittest.TestCase):
    """The served settings-panel HTML masks every API-key input."""

    def test_aws_region_is_plain_text(self) -> None:
        """The AWS region is an identifier, not a secret: a visible text input."""
        tags = _input_tags(_build_html(), "cfg-key-AWS_REGION")
        self.assertEqual(len(tags), 1)
        self.assertIn('type="text"', tags[0])

    def test_api_key_inputs_are_password_type(self) -> None:
        """Each API-key input is one ``type="password"`` box with autocomplete off."""
        html = _build_html()
        for input_id in API_KEY_INPUT_IDS:
            tags = _input_tags(html, input_id)
            self.assertEqual(len(tags), 1, f"{input_id} must be one input")
            self.assertIn(
                'type="password"',
                tags[0],
                f"{input_id} must be masked by default so saved API keys "
                "are not readable over the user's shoulder.",
            )
            self.assertIn('autocomplete="off"', tags[0])


if __name__ == "__main__":
    unittest.main()

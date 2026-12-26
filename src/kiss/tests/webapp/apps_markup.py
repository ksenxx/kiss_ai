# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The apps' styles and scripts inlined, for test pages built by hand from ``chat.html``.

The web server fills ``{{APPS_STYLE_TAGS}}`` and ``{{APPS_SCRIPT_TAGS}}``
of ``chat.html`` with tags that load the files of ``kiss/apps``; a test
that writes its page itself (``page.set_content``) puts these in their
place, before ``main.js``, which needs ``window.KissApps``.
"""

from __future__ import annotations

from kiss.apps import media_names
from kiss.server.helpers import media_text


def chat_body_without_scripts(html: str) -> str:
    """Extract the body of ``chat.html`` for a page that supplies its own script tags."""
    start = html.index(">", html.index("<body")) + 1
    # All scripts, including {{APPS_SCRIPT_TAGS}}, follow the page markup.
    return html[start:html.index("<script", start)]


def inline_app_styles() -> str:
    """Return one ``<style>`` element per stylesheet of the apps, in the page's order."""
    return "\n".join(f"<style>{media_text(name)}</style>" for name in media_names("styles"))


def inline_app_scripts() -> str:
    """Return one ``<script>`` element per script of the apps, in the page's order."""
    return "\n".join(f"<script>{media_text(name)}</script>" for name in media_names("scripts"))


def fill_app_tags(html: str) -> str:
    """Return *html* (``chat.html``) with its two apps placeholders filled inline."""
    return html.replace("{{APPS_STYLE_TAGS}}", inline_app_styles()).replace(
        "{{APPS_SCRIPT_TAGS}}", inline_app_scripts()
    )

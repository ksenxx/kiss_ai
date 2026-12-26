# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
#   kiss.tests.server.test_content_tab_file_links and is intentionally
#   shadowed by test parameters of the same name)
"""End-to-end tests: the webapp identifies itself as the brand's standalone app.

The page links the brand icons (favicon, Apple touch icon) and a web app
manifest; ``/manifest.webmanifest`` names the app after the brand and
asks for ``display: standalone``, so a Chromium app-mode window
(``kiss-app``) and a browser's "install as app" show the product's name
and icon.  Every request goes over HTTPS to a real daemon listening on
loopback; the branded case starts the same server code from a Seamless
Loop copy of the package (:mod:`kiss.tests.branded_package`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import urllib.request
from email.message import Message
from html.parser import HTMLParser
from pathlib import Path

import pytest

from kiss.core.brand import BRAND, PRODUCT_NAME
from kiss.server import web_server
from kiss.tests.branded_package import BRAND_ICON_PNG, SEAMLESS_LOOP, make_branded_package
from kiss.tests.server.conftest import no_verify_ssl
from kiss.tests.server.test_content_tab_file_links import (  # noqa: F401  (module fixture)
    harness,
)


def _get(base_url: str, path: str) -> tuple[int, Message, bytes]:
    """GET *path* from the daemon at *base_url*; return status, headers, body."""
    with urllib.request.urlopen(base_url + path, timeout=30, context=no_verify_ssl()) as resp:
        return resp.status, resp.headers, resp.read()


class _FirstChildOfStrip(HTMLParser):
    """Record the first element inside ``<div id="top-strip">``."""

    def __init__(self) -> None:
        super().__init__()
        self.in_strip = False
        self.first: tuple[str, dict[str, str | None]] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Note the strip's opening tag, then the first element after it."""
        if self.first is not None:
            return
        if self.in_strip:
            self.first = (tag, dict(attrs))
        elif tag == "div" and ("id", "top-strip") in attrs:
            self.in_strip = True

    def handle_endtag(self, tag: str) -> None:
        """An end tag before any child closes an empty strip: stop looking."""
        if self.first is None:
            self.in_strip = False


def _media_url(name: str) -> str:
    digest = hashlib.sha256((web_server.MEDIA_DIR / name).read_bytes()).hexdigest()[:16]
    return f"/media/{name}?v={digest}"


# The same requests, sent to a daemon a branded copy of the package starts
# on loopback in a subprocess.
_BRANDED_PROBE = """
import asyncio, json, ssl, sys, urllib.request
from pathlib import Path
from kiss.server import web_server

CTX = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

def get(port, path):
    url = f"https://127.0.0.1:{port}{path}"
    with urllib.request.urlopen(url, timeout=30, context=CTX) as resp:
        return resp.status, resp.read()

async def main():
    tmp = Path(sys.argv[1])  # the test's own directory
    server = web_server.RemoteAccessServer(
        host="127.0.0.1", port=0, work_dir=str(tmp),
        url_file=tmp / "remote-url.json", local_endpoint_file=tmp / "sorcar-local.json",
    )
    await server.start_async()
    try:
        status, manifest = await asyncio.to_thread(get, server.port, "/manifest.webmanifest")
        icon_src = json.loads(manifest)["icons"][0]["src"]
        icon_status, icon = await asyncio.to_thread(get, server.port, icon_src)
        _, html = await asyncio.to_thread(get, server.port, "/")
    finally:
        await server.stop_async()
    json.dump({
        "status": status, "manifest": json.loads(manifest), "icon_status": icon_status,
        "icon_hex": icon.hex(), "html": html.decode(),
    }, sys.stdout)

asyncio.run(main())
"""


def test_page_links_brand_icons_and_the_manifest() -> None:
    """The page head carries the cache-busted brand icons and the manifest link."""
    html = web_server._build_html()
    head = html[: html.index("</head>")]
    assert f'<link rel="icon" type="image/svg+xml" href="{_media_url("kiss-icon.svg")}">' in head
    assert (
        f'<link rel="icon" type="image/png" sizes="512x512" href="{_media_url("kiss-icon.png")}">'
        in head
    )
    assert f'<link rel="apple-touch-icon" href="{_media_url("kiss-icon.png")}">' in head
    # An iPhone's Home Screen names the app by its short name.
    assert '<meta name="apple-mobile-web-app-title" content="Sorcar">' in head
    # The strip along the top of the page starts with the app's icon.
    strip = _FirstChildOfStrip()
    strip.feed(html)
    assert strip.first == (
        "img",
        {
            "id": "top-strip-icon",
            "src": _media_url("kiss-icon.png"),
            "alt": "",
            "aria-hidden": "true",
        },
    )
    assert '<link rel="manifest" href="/manifest.webmanifest">' in head
    # The icons are part of the offline app shell the service worker precaches.
    shell = web_server._app_shell_urls(web_server._brand_css_asset_names())
    assert _media_url("kiss-icon.svg") in shell and _media_url("kiss-icon.png") in shell


def test_manifest_names_the_brand_and_asks_for_a_standalone_window(harness) -> None:
    """``/manifest.webmanifest`` is served with the brand's name, tagline and icons."""
    status, headers, body = _get(harness.base_url, "/manifest.webmanifest")
    assert status == 200
    assert headers["Content-Type"] == "application/manifest+json; charset=utf-8"
    assert headers["Cache-Control"] == "no-cache, no-store, must-revalidate"
    manifest = json.loads(body)
    assert manifest["name"] == PRODUCT_NAME == "KISS Sorcar"
    assert manifest["short_name"] == BRAND["short_name"] == "Sorcar"
    assert manifest["description"] == BRAND["tagline"]
    assert manifest["display"] == "standalone"
    assert manifest["start_url"] == "/" and manifest["scope"] == "/" and manifest["id"] == "/"
    # The launch splash and the window chrome take the canvas of the light
    # palette, which is what the page paints first.
    canvas = re.search(
        r"body\.remote-chat\.light-theme \{[^}]*?--theme-editor-background: (#[0-9a-f]{6});",
        _get(harness.base_url, "/")[2].decode(),
    )
    assert canvas, "the page inlines no light palette"
    assert manifest["background_color"] == manifest["theme_color"] == canvas.group(1)
    assert manifest["icons"] == [
        {"src": _media_url("kiss-icon.png"), "sizes": "512x512", "type": "image/png"},
        {"src": _media_url("kiss-icon.svg"), "sizes": "any", "type": "image/svg+xml"},
    ]
    for icon in manifest["icons"]:
        icon_status, icon_headers, icon_body = _get(harness.base_url, icon["src"])
        assert icon_status == 200
        assert icon_headers["Content-Type"] == icon["type"]
        assert (
            icon_body == (web_server.MEDIA_DIR / Path(icon["src"].split("?")[0]).name).read_bytes()
        )
        if icon["type"] == "image/png":
            assert icon_body[1:4] == b"PNG"
            assert struct.unpack(">II", icon_body[16:24]) == (512, 512)
            assert icon_body[25] == 6
        else:
            assert b"<svg" in icon_body and b"</svg>" in icon_body


def test_branded_install_serves_its_own_name_and_icon(tmp_path: Path) -> None:
    """From a Seamless Loop copy the manifest, page title and icon are the brand's."""
    src = make_branded_package(tmp_path)
    home = str(tmp_path / "home")
    env = {
        "PYTHONPATH": str(src),
        "HOME": home,
        "PATH": "/usr/bin:/bin",
        # Path.home() reads USERPROFILE on Windows, and the interpreter
        # itself needs SYSTEMROOT there (Winsock fails with WinError 10106
        # without it).
        "USERPROFILE": home,
        **{k: os.environ[k] for k in ("SYSTEMROOT",) if k in os.environ},
    }
    proc = subprocess.run(
        [sys.executable, "-c", _BRANDED_PROBE, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    probe = json.loads(proc.stdout)
    assert probe["status"] == 200
    manifest = probe["manifest"]
    assert manifest["name"] == "Seamless Loop"
    assert manifest["short_name"] == "s10s"
    assert manifest["description"] == SEAMLESS_LOOP["tagline"]
    assert manifest["display"] == "standalone"
    icon_src = manifest["icons"][0]["src"]
    assert re.fullmatch(r"/media/kiss-icon\.png\?v=[0-9a-f]{16}", icon_src)
    assert icon_src != _media_url("kiss-icon.png"), (
        "the brand's icon must get its own cache-busted URL"
    )
    assert probe["icon_status"] == 200
    assert bytes.fromhex(probe["icon_hex"]) == BRAND_ICON_PNG
    assert f'href="{icon_src}"' in probe["html"]
    assert "<title>Seamless Loop" in probe["html"]
    assert "KISS Sorcar" not in probe["html"][: probe["html"].index("</head>")]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__]))

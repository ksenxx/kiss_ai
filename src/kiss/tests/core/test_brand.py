# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for product branding (``kiss.core.brand``).

The brand strings live in ``media/brand.json``; the prompt files carry
an ``{{IDENTITY}}`` placeholder; the chat pages of the remote web app and
the share page are rendered from the same brand.  These tests exercise
the real files and renderers: no mocks.
"""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from kiss.agents.seas.ask import ask_sea
from kiss.core import brand as brand_module
from kiss.core._version import __version__
from kiss.core.base import SYSTEM_PROMPT, SYSTEM_PROMPT_LITE
from kiss.core.brand import (
    BRAND,
    BRAND_FILE,
    DEFAULT_BRAND,
    HOME_DIR,
    PRODUCT_NAME,
    chrome_extension_dir_name,
    load_brand,
    render_brand,
)
from kiss.server import machine_brand, web_server

_PLACEHOLDER = re.compile(
    r"\{\{(PRODUCT_NAME|SHORT_NAME|TAGLINE|IDENTITY|HOME_DIR|CHROME_EXTENSION_DIR|VERSION"
    r"|BRAND_JSON|BRAND_STYLE_HREF)\}\}",
)
# Stock-brand strings that must reach the prompt only through the brand's
# own ``identity`` sentence, never from the prompt template itself.
_STOCK_ONLY = ("You are KISS Sorcar", "ksenxx/kiss_ai", "kisssorcar.github.io")


def test_brand_module_reads_the_media_brand_file() -> None:
    """``BRAND`` is exactly what ``media/brand.json`` says; the fallback is KISS Sorcar.

    The checkout may carry a custom brand (a re-branded distribution), so
    the test pins the file-to-constant plumbing, not the stock strings.
    """
    assert BRAND_FILE.is_file(), BRAND_FILE
    assert BRAND_FILE.parent.name == "media"
    assert BRAND == load_brand(BRAND_FILE)
    assert PRODUCT_NAME == BRAND["product_name"]
    assert set(json.loads(BRAND_FILE.read_text(encoding="utf-8"))) <= set(DEFAULT_BRAND)
    assert DEFAULT_BRAND["product_name"] == "KISS Sorcar"
    assert DEFAULT_BRAND["tagline"] == "Your SI assistant. Ask me anything!"


def test_load_brand_custom_partial_and_broken_files(tmp_path: Path) -> None:
    """A partial brand.json overrides only the keys it names; junk falls back."""
    custom = tmp_path / "brand.json"
    custom.write_text(
        json.dumps({
            "product_name": "Seamless Loop",
            "short_name": "s10s",
            "tagline": "",
            "identity": 42,
        }),
        encoding="utf-8",
    )
    loaded = load_brand(custom)
    assert loaded["product_name"] == "Seamless Loop"
    assert loaded["short_name"] == "s10s"
    assert loaded["tagline"] == DEFAULT_BRAND["tagline"]
    assert loaded["identity"] == DEFAULT_BRAND["identity"]

    # home_dir must be a single directory name; anything else keeps ``.kiss``.
    for bad in ("", ".", "..", "a/b", "a\\b", 7):
        (tmp_path / "home.json").write_text(json.dumps({"home_dir": bad}), encoding="utf-8")
        assert load_brand(tmp_path / "home.json")["home_dir"] == ".kiss", bad
    (tmp_path / "home.json").write_text(json.dumps({"home_dir": ".s10s"}), encoding="utf-8")
    assert load_brand(tmp_path / "home.json")["home_dir"] == ".s10s"

    assert load_brand(tmp_path / "missing.json") == DEFAULT_BRAND
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert load_brand(tmp_path / "broken.json") == DEFAULT_BRAND
    (tmp_path / "list.json").write_text("[1, 2]", encoding="utf-8")
    assert load_brand(tmp_path / "list.json") == DEFAULT_BRAND


def test_render_brand_fills_known_tokens_only() -> None:
    """Known tokens are filled; foreign ``{{...}}`` tokens survive untouched."""
    text = (
        "{{IDENTITY}} {{PRODUCT_NAME}}/{{SHORT_NAME}} {{TAGLINE}} ~/{{HOME_DIR}}/x "
        "v{{VERSION}} {{VERSION_SUFFIX}}"
    )
    rendered = render_brand(text)
    assert rendered == (
        f"{BRAND['identity']} {BRAND['product_name']}/{BRAND['short_name']} "
        f"{BRAND['tagline']} ~/{BRAND['home_dir']}/x v{__version__} {{{{VERSION_SUFFIX}}}}"
    )
    custom = dict(
        DEFAULT_BRAND,
        product_name="Seamless Loop",
        identity="You are Seamless Loop.",
        home_dir=".s10s",
    )
    assert render_brand("{{IDENTITY}} {{PRODUCT_NAME}} {{VERSION}}", custom) == (
        f"You are Seamless Loop. Seamless Loop {__version__}"
    )
    # The Chrome extension's folder in the home directory is named after the
    # brand's state directory, without the dot that would hide it.
    folder = "~/{{CHROME_EXTENSION_DIR}} beside ~/{{HOME_DIR}}"
    assert render_brand(folder, DEFAULT_BRAND) == "~/kiss_chrome_extension beside ~/.kiss"
    assert render_brand(folder, custom) == "~/s10s_chrome_extension beside ~/.s10s"


def test_prompt_files_carry_placeholder_and_prompts_are_rendered() -> None:
    """SYSTEM.md/SYSTEM_LITE.md hold ``{{IDENTITY}}``; the loaded prompts hold the sentence."""
    pkg = Path(brand_module.__file__).resolve().parents[1]
    for name in ("SYSTEM.md", "SYSTEM_LITE.md", "TIPS.md"):
        raw = (pkg / name).read_text(encoding="utf-8")
        assert "~/.kiss" not in raw, name  # the state dir is the brand's: ~/{{HOME_DIR}}
    for name in ("SYSTEM.md", "SYSTEM_LITE.md"):
        raw = (pkg / name).read_text(encoding="utf-8")
        assert "{{IDENTITY}}" in raw, name
        for stock in _STOCK_ONLY:
            assert stock not in raw, (name, stock)
        assert "~/{{HOME_DIR}}/history.db" in raw, name
    # The version is not hard-coded in the template: it comes from _version.py.
    raw = (pkg / "SYSTEM.md").read_text(encoding="utf-8")
    assert "Version: {{VERSION}}" in raw
    assert not re.search(r"Version: \d", raw)
    for prompt in (SYSTEM_PROMPT, SYSTEM_PROMPT_LITE, ask_sea.AskSea().system_prompt("")):
        assert prompt.startswith("<identity>\n\n" + BRAND["identity"])
        assert not _PLACEHOLDER.search(prompt)
        assert f"~/{BRAND['home_dir']}/history.db" in prompt
    assert f"Version: {__version__}" in SYSTEM_PROMPT
    # Under the stock brand the identity sentence itself names the repo and
    # website (rendered explicitly: the checkout may carry a custom brand).
    stock_line = render_brand(raw, DEFAULT_BRAND).splitlines()[2]
    for stock in _STOCK_ONLY:
        assert stock in stock_line, stock


def test_remote_webapp_page_is_branded() -> None:
    """The remote chat page carries the name, tagline, skin link and brand JSON."""
    page = web_server._build_html()
    assert f"<title>{html.escape(PRODUCT_NAME)}: " in page
    assert f"{PRODUCT_NAME} Server is starting ..." in page
    assert f"<h2>Welcome to {PRODUCT_NAME}</h2>" in page
    assert f"<p>{html.escape(BRAND['tagline'])}</p>" in page
    if PRODUCT_NAME == DEFAULT_BRAND["product_name"]:
        # The stock brand's welcome line, as the shipped brand file words it.
        assert "<p>Your SI assistant. Ask me anything!</p>" in page
    assert re.search(r'<link href="/media/brand\.css\?v=[0-9a-f]+" rel="stylesheet">', page)
    brand_json = re.search(r"window\.__BRAND__ = (\{.*?\});</script>", page)
    assert brand_json is not None
    assert json.loads(brand_json.group(1)) == {
        "productName": PRODUCT_NAME,
        "shortName": BRAND["short_name"],
        "homeDir": HOME_DIR,
        "logos": machine_brand.brand_info()["logos"],
    }
    assert f"Refresh the model catalog in ~/{HOME_DIR}/MODEL_INFO.json" in page
    # The Settings help names the folder to load in Chrome.
    assert f">~/{chrome_extension_dir_name(HOME_DIR)}</span>. It is listed there as" in page
    assert not _PLACEHOLDER.search(page)
    # brand.css is part of the offline app shell the service worker precaches.
    shell = web_server._app_shell_urls(web_server._brand_css_asset_names())
    assert any(url.startswith("/media/brand.css?v=") for url in shell)


def test_share_page_inlines_brand_css_and_default_title() -> None:
    """The exported share page inlines brand.css and uses the escaped branded default title."""
    brand_css = (web_server.MEDIA_DIR / "brand.css").read_text(encoding="utf-8")
    page = web_server._build_share_page("", "<div>x</div>")
    assert f"<title>{html.escape(PRODUCT_NAME)} chat</title>" in page
    assert brand_css.strip() in page


def test_tips_and_brand_css_assets_are_branded() -> None:
    """TIPS.md placeholders are rendered and brand.css url() assets are precached."""
    from kiss.server import tips

    raw = tips._bundled_tips_path().read_text(encoding="utf-8")
    assert "{{PRODUCT_NAME}}" in raw
    rendered = tips.read_tips()
    assert rendered and all("{{" not in tip for tip in rendered)
    assert any(PRODUCT_NAME in tip for tip in rendered)
    # The folder a tip tells the user to load in Chrome is the brand's, not one user's.
    folder = f"select the folder ~/{chrome_extension_dir_name(HOME_DIR)}. It is listed"
    assert any(folder in tip for tip in rendered)
    names = web_server._brand_css_asset_names()
    shell = web_server._app_shell_urls(names)
    for name in names:
        assert f"/media/{name}" in shell
        assert (web_server.MEDIA_DIR / name).is_file()


def test_custom_brand_json_rebrands_a_fresh_process(tmp_path: Path) -> None:
    """Swapping brand.json (the customization patch) re-brands a fresh interpreter.

    Runs in a subprocess against a copy of the kiss package so the
    installed checkout's brand.json is never touched.
    """
    src_root = Path(brand_module.__file__).resolve().parents[2]
    copy = tmp_path / "src"
    shutil.copytree(
        src_root, copy, ignore=shutil.ignore_patterns("node_modules", "__pycache__")
    )
    brand_file = copy / "kiss" / "webapp" / "media" / "brand.json"
    brand_file.write_text(
        json.dumps({
            "product_name": "Seamless Loop",
            "short_name": "s10s",
            "tagline": "SeamlessLabs' assistant.",
            "identity": "You are Seamless Loop (s10s), the AI assistant of SeamlessLabs.",
            "home_dir": ".s10s",
        }),
        encoding="utf-8",
    )
    probe = (
        "from pathlib import Path\n"
        "from kiss.core.base import SYSTEM_PROMPT, SYSTEM_PROMPT_LITE\n"
        "from kiss.core.brand import BRAND, PRODUCT_NAME\n"
        "from kiss.core.config import kiss_home\n"
        "from kiss.core.models.model_info import USER_MY_MODELS_PATH, user_model_info_path\n"
        "from kiss.core.user_config import _RC_HOOK_LINE\n"
        "from kiss.agents.third_party_agents.telegram import telegram_sea\n"
        "from kiss.core import tls_certs\n"
        "from kiss.server import web_server\n"
        "print(PRODUCT_NAME); print(BRAND['short_name'])\n"
        "print(kiss_home() == Path.home() / '.s10s')\n"
        "print(USER_MY_MODELS_PATH == kiss_home() / 'MY_MODELS.json'\n"
        "      and user_model_info_path() == kiss_home() / 'MODEL_INFO.json')\n"
        "print(telegram_sea._config.path\n"
        "      == kiss_home() / 'third_party_agents' / 'telegram' / 'config.json')\n"
        "print(_RC_HOOK_LINE)\n"
        "print('~/.s10s/history.db' in SYSTEM_PROMPT and '~/.kiss' not in SYSTEM_PROMPT)\n"
        "print(SYSTEM_PROMPT.splitlines()[2][:63])\n"
        "print(SYSTEM_PROMPT_LITE.splitlines()[2][:63])\n"
        "print(not any(s in SYSTEM_PROMPT or s in SYSTEM_PROMPT_LITE\n"
        f"              for s in {_STOCK_ONLY!r}))\n"
        f"print('Version: {__version__}' in SYSTEM_PROMPT)\n"
        "page = web_server._build_html()\n"
        "print('<title>Seamless Loop: ' in page)\n"
        "print('Welcome to Seamless Loop</h2>' in page\n"
        "      and 'SeamlessLabs&#x27; assistant.' in page)\n"
        "print(tls_certs._CA_COMMON_NAME_PREFIX)\n"
    )
    # A minimal environment so no KISS_* variable or ~/.kiss of the test
    # runner leaks in.  ``USERPROFILE`` is ``Path.home()`` on Windows, and
    # python.exe cannot start without ``SYSTEMROOT``.
    env = {
        "PYTHONPATH": str(copy),
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        **{name: os.environ[name] for name in ("SYSTEMROOT",) if name in os.environ},
    }
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=copy,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert result.stdout.splitlines() == [
        "Seamless Loop",
        "s10s",
        "True",
        "True",
        "True",
        '[ -f "$HOME/.s10s/api_keys.env" ] && . "$HOME/.s10s/api_keys.env"',
        "True",
        "You are Seamless Loop (s10s), the AI assistant of SeamlessLabs.",
        "You are Seamless Loop (s10s), the AI assistant of SeamlessLabs.",
        "True",
        "True",
        "True",
        "True",
        "Seamless Loop Local CA",
    ]

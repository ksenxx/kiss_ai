# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for: API key deletion and the Chrome bridge toggle
through the daemon's saveConfig handler, and, in the Settings sheet of a
live page, the toggle's label with the help that its "?" unfolds and the
boxes of the API Keys section.

The core-only methods (budget limit, custom endpoint, config persistence,
key save/overwrite lifecycle) moved to
``tests/core/test_features_integration.py``; the methods here exercise
``kiss.agents.sorcar.sorcar_agent`` or ``kiss.server.server``.  The
``_restore_default_config`` autouse fixture is shared from the core twin.

Each test uses real HTTP servers, real file I/O, and real objects —
no mocks, patches, fakes, or test doubles (except monkeypatch for env
isolation, which is not a test double).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from playwright.sync_api import Page, expect, sync_playwright

from kiss.core.brand import PRODUCT_NAME
from kiss.core.user_config import API_KEY_ENV_VARS
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.core.test_features_integration import (  # noqa: F401
    _restore_default_config,
)
from kiss.tests.webapp.test_remote_tab_settings_button import _start_live_server


@contextmanager
def _live_settings_sheet(tmp_path: Path) -> Iterator[Page]:
    """Yield a Chromium page of a daemon serving *tmp_path*, with its Settings sheet open."""
    ready, done = threading.Event(), threading.Event()
    state: dict[str, object] = {}
    server = threading.Thread(
        target=_start_live_server, args=(tmp_path, ready, done, state), daemon=True
    )
    server.start()
    try:
        assert ready.wait(30) and "error" not in state, state
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--ignore-certificate-errors"])
            try:
                page = browser.new_page(ignore_https_errors=True)
                url = f"https://127.0.0.1:{state['port']}/"
                goto_retrying_network_change(page, url, wait_until="domcontentloaded")
                page.wait_for_selector("#more-btn", state="attached")
                page.wait_for_timeout(200)
                page.click("#more-btn")
                page.click("#settings-btn")
                page.wait_for_selector("#settings-panel.open", state="attached")
                yield page
            finally:
                browser.close()
    finally:
        done.set()
        server.join(timeout=30)


# The boxes around the help of "Drive my Chrome", read in one go (the
# form may still be filling in): the Settings panel, the grid of boxes,
# the help that follows the grid and the row of buttons after the help.
_HELP_BOXES_JS = """() => {
  const box = selector => document.querySelector(selector).getBoundingClientRect().toJSON();
  return {
    panel: box('#settings-panel'),
    grid: box('#settings-panel .config-toggles'),
    help: box('#cfg-chrome-bridge-help'),
    row: box('#cfg-chrome-bridge-help + .config-update-row'),
  };
}"""


class TestApiKeysSection:
    """The API Keys section of the Settings sheet, on a live page."""

    @pytest.mark.timeout(180)
    def test_it_lists_one_box_per_supported_key_with_gemini_above_openrouter(
        self, tmp_path: Path
    ) -> None:
        """The section shows the supported keys top to bottom, and no retired provider's.

        Nothing is typed and Settings stays open, so the page saves no key.
        """
        boxes = {
            "Anthropic API Key": "cfg-key-ANTHROPIC_API_KEY",
            "OpenAI API Key": "cfg-key-OPENAI_API_KEY",
            "Gemini API Key": "cfg-key-GEMINI_API_KEY",
            "OpenRouter API Key": "cfg-key-OPENROUTER_API_KEY",
        }
        with _live_settings_sheet(tmp_path) as page:
            page.click("#api-keys-toggle")
            labels = page.locator("#api-keys-body label.config-label")
            expect(labels).to_have_count(len(boxes))
            expect(page.locator("#api-keys-body input")).to_have_count(len(boxes))
            tops = []
            for index, (text, box_id) in enumerate(boxes.items()):
                label = labels.nth(index)
                expect(label).to_be_visible()
                assert " ".join(label.inner_text().split()) == text
                box = label.locator("input")
                expect(box).to_be_visible()
                assert box.get_attribute("id") == box_id
                position = label.bounding_box()
                assert position is not None
                tops.append(position["y"])
            assert tops == sorted(set(tops)), tops


class TestApiKeySetupAndDeletion:
    """Delete a key by saving it empty through the server's saveConfig."""

    @pytest.fixture(autouse=True)
    def _isolate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        monkeypatch.setenv("HOME", str(fake_home))
        import kiss.core.user_config as _vc

        monkeypatch.setitem(vars(_vc), "CONFIG_DIR", fake_home / ".kiss")
        monkeypatch.setitem(
            vars(_vc), "CONFIG_PATH", fake_home / ".kiss" / "config.json",
        )
        monkeypatch.setenv("SHELL", "/bin/zsh")
        for k in API_KEY_ENV_VARS:
            monkeypatch.delenv(k, raising=False)
        from kiss.core import config as config_module

        monkeypatch.setattr(config_module, "DEFAULT_CONFIG", config_module.DEFAULT_CONFIG)

    def test_delete_key_by_saving_empty(self) -> None:
        """Saving an empty key via the config panel deletes it everywhere.

        The AgentServer saveConfig handler forwards empty values to
        ``save_api_key``, which treats them as a delete: the ``export``
        line is removed from the canonical key store and the variable is
        dropped from ``os.environ`` — so the key stays gone across the
        next daemon start too.
        """
        from kiss.core import key_store
        from kiss.core.user_config import api_keys_env_path, load_api_keys
        from kiss.server.server import AgentServer

        server = AgentServer()

        server._handle_command({
            "type": "saveConfig",
            "config": {"max_budget": 100},
            "apiKeys": {"ANTHROPIC_API_KEY": "ant-key-to-delete"},
        })
        assert os.environ["ANTHROPIC_API_KEY"] == "ant-key-to-delete"
        home = api_keys_env_path().parent
        assert "ant-key-to-delete" in key_store.read(home)

        server._handle_command({
            "type": "saveConfig",
            "config": {"max_budget": 100},
            "apiKeys": {"ANTHROPIC_API_KEY": ""},
        })
        assert os.environ.get("ANTHROPIC_API_KEY") is None
        content = key_store.read(home)
        assert "ant-key-to-delete" not in content
        assert "ANTHROPIC_API_KEY" not in content

        # The delete must survive what a daemon restart would do.
        load_api_keys()
        assert os.environ.get("ANTHROPIC_API_KEY") is None


class TestChromeBridgeToggle:
    """Ticking "Drive my Chrome" in Settings starts the bridge at once."""

    @pytest.fixture(autouse=True)
    def _isolate(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import kiss.core.user_config as _vc

        monkeypatch.setitem(vars(_vc), "CONFIG_DIR", tmp_path / ".kiss")
        monkeypatch.setitem(vars(_vc), "CONFIG_PATH", tmp_path / ".kiss" / "config.json")

    def test_save_config_starts_the_bridge_when_enabled(self) -> None:
        from kiss.agents.sorcar.chrome_bridge import CONFIG_FILE_NAME, ChromeBridge, extension_dir
        from kiss.core.user_config import load_config
        from kiss.server.server import AgentServer

        ChromeBridge.shutdown()
        server = AgentServer()
        try:
            # On by default; turned off, saving leaves the bridge alone.
            assert load_config()["chrome_bridge"] is True
            server._handle_command(
                {"type": "saveConfig", "config": {"max_budget": 100, "chrome_bridge": False}}
            )
            assert load_config()["chrome_bridge"] is False
            assert ChromeBridge._instance is None

            server._handle_command({"type": "saveConfig", "config": {"chrome_bridge": True}})
            assert load_config()["chrome_bridge"] is True
            bridge = ChromeBridge._instance
            assert bridge is not None
            # The daemon owns the extension: its port and token are published
            # where the unpacked extension reads them.
            published = json.loads((extension_dir() / CONFIG_FILE_NAME).read_text())
            assert published == {"port": bridge.port, "token": bridge.token}
            # Saving again keeps the running bridge.
            server._handle_command({"type": "saveConfig", "config": {"chrome_bridge": True}})
            assert ChromeBridge._instance is bridge
        finally:
            ChromeBridge.shutdown()
        assert not (extension_dir() / CONFIG_FILE_NAME).exists()

    @pytest.mark.timeout(180)
    def test_the_help_says_how_to_install_the_extension_and_its_steps_work(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The box is named "Drive my Chrome"; its "?" unfolds the steps, which work as given.

        The help is a disclosure in the flow of the Settings panel, right
        under the grid of boxes: it covers nothing and a press beside it
        leaves it unfolded.  The "?", Escape or its Close button folds it
        and leaves Settings open, and closing Settings folds it too.
        """
        from kiss.agents.sorcar.chrome_bridge import CONFIG_FILE_NAME, ChromeBridge, extension_dir

        # Not the product's usual home, and no extension installed in it yet.
        home = tmp_path / "home"
        home.mkdir()
        # Opted out of the Tips window, which opens over a new home's first page.
        (home / "TIPS_DISABLED").write_text("opt-out\n")
        monkeypatch.setenv("KISS_HOME", str(home))
        ChromeBridge.shutdown()
        try:
            with _live_settings_sheet(tmp_path) as page:
                label = page.locator("label:has(#cfg-chrome-bridge)")
                label.scroll_into_view_if_needed()
                assert " ".join(label.inner_text().split()) == "Drive my Chrome"
                assert label.get_attribute("title") == (
                    f'Ticked: the bridge that the "{PRODUCT_NAME} Bridge" extension connects '
                    "to runs from daemon start. Clear: an agent's first use of your Chrome "
                    "starts it."
                )
                # The "?" is next to the label: after its text, on its line.
                help_button = page.get_by_role(
                    "button", name="How to set up Drive my Chrome", exact=True,
                )
                assert help_button.inner_text() == "?"
                label_box, button_box = label.bounding_box(), help_button.bounding_box()
                assert label_box is not None and button_box is not None
                gap = button_box["x"] - (label_box["x"] + label_box["width"])
                assert 0 <= gap <= 16, gap
                label_middle = label_box["y"] + label_box["height"] / 2
                button_middle = button_box["y"] + button_box["height"] / 2
                assert abs(label_middle - button_middle) <= 2
                # The "?" names what it unfolds and says that it is folded.
                help_panel = page.locator("#cfg-chrome-bridge-help")
                assert help_button.get_attribute("aria-controls") == "cfg-chrome-bridge-help"
                assert help_button.get_attribute("aria-expanded") == "false"
                expect(help_panel).to_be_hidden()
                folded = page.evaluate(_HELP_BOXES_JS)
                help_button.click()
                expect(help_panel).to_be_visible()
                assert help_button.get_attribute("aria-expanded") == "true"
                # A labelled group of the page: no popover, no dialog.
                expect(help_panel).to_have_role("group")
                expect(help_panel).to_have_accessible_name("Drive my Chrome")
                assert help_panel.get_attribute("popover") is None
                assert help_panel.get_attribute("aria-modal") is None
                # The folder is this daemon's own, wherever its home is.
                page.wait_for_function(
                    "folder => document.getElementById('cfg-chrome-extension-dir')"
                    ".textContent === folder",
                    arg=str(extension_dir()),
                )
                # With its text complete, the help lies inside the Settings
                # panel, right under the grid of boxes and as wide as the
                # grid, and takes its place in the flow: the row of buttons
                # below moved down by its height.
                help_panel.scroll_into_view_if_needed()
                unfolded = page.evaluate(_HELP_BOXES_JS)
                panel_box, grid_box = unfolded["panel"], unfolded["grid"]
                help_box = unfolded["help"]
                assert panel_box["left"] <= help_box["left"], unfolded
                assert help_box["right"] <= panel_box["right"], unfolded
                assert panel_box["top"] <= help_box["top"], unfolded
                assert help_box["bottom"] <= panel_box["bottom"], unfolded
                assert 0 <= help_box["top"] - grid_box["bottom"] <= 16, unfolded
                assert abs(help_box["left"] - grid_box["left"]) <= 1, unfolded
                assert abs(help_box["width"] - grid_box["width"]) <= 1, unfolded
                folded_gap = folded["row"]["top"] - folded["grid"]["bottom"]
                unfolded_gap = unfolded["row"]["top"] - grid_box["bottom"]
                assert unfolded_gap >= folded_gap + help_box["height"], (folded, unfolded)
                assert " ".join(help_panel.inner_text().split()) == (
                    "Drive my Chrome Tick this box and close Settings. Then, in Chrome on "
                    f"the computer that runs {PRODUCT_NAME}, open chrome://extensions, turn "
                    'on Developer mode, click "Load unpacked" and select the folder '
                    f"{home / 'chrome_extension'}. "
                    f'It is listed there as "{PRODUCT_NAME} Bridge". Leave Developer mode '
                    "on: without it Chrome switches the extension off. Close"
                )
                settings_open = (
                    "() => document.getElementById('settings-panel').classList.contains('open')"
                )
                # Escape folds it, from the "?" that the click left the focus
                # on and from inside the help, and closes nothing else.
                page.keyboard.press("Escape")
                expect(help_panel).to_be_hidden()
                assert help_button.get_attribute("aria-expanded") == "false"
                assert page.evaluate(settings_open)
                help_button.click()
                close_button = help_panel.get_by_role("button", name="Close")
                close_button.focus()
                page.keyboard.press("Escape")
                expect(help_panel).to_be_hidden()
                assert page.evaluate(settings_open)
                # The focus the help held is back on the "?".
                expect(help_button).to_be_focused()
                help_button.click()
                close_button.click()
                expect(help_panel).to_be_hidden()
                assert help_button.get_attribute("aria-expanded") == "false"
                assert page.evaluate(settings_open)
                expect(help_button).to_be_focused()
                # The "?" folds what it unfolded.
                help_button.click()
                expect(help_panel).to_be_visible()
                help_button.click()
                expect(help_panel).to_be_hidden()
                # A press beside the unfolded help (on the transcript, which no
                # scrim covers) leaves the help unfolded and Settings open.
                help_button.click()
                page.click("#output", position={"x": 40, "y": 8})
                expect(help_panel).to_be_visible()
                assert page.evaluate(settings_open)
                # Closing Settings folds it: reopened, Settings shows no help.
                page.focus("#settings-panel-close")
                page.keyboard.press("Enter")
                page.wait_for_function(f"!({settings_open})()")
                assert help_panel.evaluate("help => help.hidden")
                page.click("#more-btn")
                page.click("#settings-btn")
                page.wait_for_selector("#settings-panel.open", state="attached")
                expect(help_panel).to_be_hidden()
                assert help_button.get_attribute("aria-expanded") == "false"
                assert not extension_dir().exists()
                # Ticked by default; cleared and saved, it starts nothing: the
                # save installs the extension's files (the folder the help
                # names is there whatever the box says) and no bridge.
                assert page.is_checked("#cfg-chrome-bridge")
                page.uncheck("#cfg-chrome-bridge")
                page.click("#settings-panel-close")
                page.wait_for_function(f"!({settings_open})()")
                page.click("#more-btn")
                page.click("#settings-btn")
                page.wait_for_selector("#settings-panel.open", state="attached")
                assert not page.is_checked("#cfg-chrome-bridge")
                deadline = time.monotonic() + 30
                while not (extension_dir() / "manifest.json").exists():
                    assert time.monotonic() < deadline, "the save installed no extension"
                    time.sleep(0.05)
                assert not (extension_dir() / CONFIG_FILE_NAME).exists()
                page.check("#cfg-chrome-bridge")  # "Tick this box"
                page.click("#settings-panel-close")  # "and close Settings"
                deadline = time.monotonic() + 30
                while not (extension_dir() / CONFIG_FILE_NAME).exists():
                    assert time.monotonic() < deadline, "the save started no bridge"
                    time.sleep(0.05)
                # The folder the help named holds the extension, under the name the help gave.
                manifest = json.loads((home / "chrome_extension" / "manifest.json").read_text())
                assert manifest["name"] == f"{PRODUCT_NAME} Bridge"
                worker = manifest["background"]["service_worker"]
                assert (home / "chrome_extension" / worker).is_file()
        finally:
            ChromeBridge.shutdown()

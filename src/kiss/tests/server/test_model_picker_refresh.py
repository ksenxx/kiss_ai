# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: model picker recovers from a stale ``"No model"``.

On a fresh installation the ``AgentServer`` is constructed before any
API key is configured, so ``self._default_model`` is initialised to the
``"No model"`` sentinel.  When the user subsequently provides an
``ANTHROPIC_API_KEY`` (either by typing it into the settings panel or by
having it exported in the environment), ``DEFAULT_CONFIG`` is refreshed
but the cached ``self._default_model`` stays ``"No model"`` — so the
model picker keeps showing ``"No model"`` even though Claude models are
now available.

These tests drive ``_get_models`` (the method that builds the ``models``
broadcast consumed by the frontend picker) through that exact sequence
and assert that the broadcast ends up selecting a real, available model.
"""

from __future__ import annotations

import os
import time
from typing import Any
from unittest import TestCase

from kiss.core import config as config_module
from kiss.tests.server.parallel_agent_harness import CapturePrinter


def _make_server() -> Any:
    """Return a real ``AgentServer`` whose printer records its broadcasts."""
    os.environ.setdefault("KISS_WORKDIR", "/tmp")
    from kiss.server.server import AgentServer

    return AgentServer(CapturePrinter())


def _clear_all_keys() -> tuple[dict[str, str], config_module.Config]:
    """Clear every API key and ``KISS_MODEL`` from env + DEFAULT_CONFIG.

    Returns the saved values and the original ``DEFAULT_CONFIG`` singleton
    for :func:`_restore_keys`.  ``KISS_MODEL`` names the default model
    when the config names none, so an ambient one would decide the picks.
    """
    names = (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "KISS_MODEL",
    )
    saved = {n: os.environ.get(n, "") for n in names}
    for n in names:
        os.environ.pop(n, None)
    original = config_module.DEFAULT_CONFIG
    config_module.DEFAULT_CONFIG = config_module.Config()
    return saved, original


def _restore_keys(saved: tuple[dict[str, str], config_module.Config]) -> None:
    """Undo :func:`_clear_all_keys`: put the env keys and the original singleton back."""
    env, original = saved
    for n, v in env.items():
        if v:
            os.environ[n] = v
        else:
            os.environ.pop(n, None)
    config_module.DEFAULT_CONFIG = original


def _set_key(name: str, value: str) -> None:
    """Export the API key *name* (``""``: unset it) and rebuild the config from the environment."""
    if value:
        os.environ[name] = value
    else:
        os.environ.pop(name, None)
    config_module.DEFAULT_CONFIG = config_module.Config()


def _offer(server: Any) -> tuple[str, list[tuple[Any, ...]]]:
    """Return the selected model and the catalog entries of a ``models`` reply of *server*.

    The model-routing SEAs are left out: an entry of theirs waits for
    a check of its script, which a loaded machine may not finish in time.
    """
    server.printer.clear()
    server._get_models()
    (reply,) = server.printer.events_of_type("models")
    entries = [
        (model["name"], model["inp"], model["out"], model["vendor"], model["uses"], model["last"])
        for model in reply["models"]
        if model["vendor"] != "Router"
    ]
    return reply["selected"], entries


def _vendors(offer: tuple[str, list[tuple[Any, ...]]]) -> set[str]:
    """Return the vendors of the entries of *offer*."""
    return {entry[3] for entry in offer[1]}


class TestModelPickerRefresh(TestCase):
    """The picker must not stay stuck on ``"No model"`` after a key
    becomes available."""

    def test_picker_recovers_after_key_provided(self) -> None:
        """Server starts with no keys (``_default_model == "No model"``).
        After ANTHROPIC_API_KEY is set and config refreshed, ``_get_models``
        must broadcast a real, available model as ``selected``."""
        saved = _clear_all_keys()
        saved_path = os.environ.get("PATH", "")
        from kiss.core.models import codex_model as codex_module

        saved_codex_paths = codex_module._UI_CANDIDATE_PATHS
        import shutil
        import tempfile
        from pathlib import Path

        import kiss.core.user_config as vc

        saved_config_dir, saved_config_path = vc.CONFIG_DIR, vc.CONFIG_PATH
        tmpdir = tempfile.mkdtemp()
        try:
            vc.CONFIG_DIR = Path(tmpdir)
            vc.CONFIG_PATH = Path(tmpdir) / "config.json"
            os.environ["PATH"] = ""
            codex_module._UI_CANDIDATE_PATHS = ()

            server = _make_server()
            assert server._default_model == "No model", (
                f"precondition: expected 'No model', got {server._default_model!r}"
            )

            os.environ["ANTHROPIC_API_KEY"] = "test-anthropic-key"
            config_module.DEFAULT_CONFIG = config_module.Config()

            server._get_models()

            model_events = server.printer.events_of_type("models")
            assert model_events, "Expected a 'models' broadcast"
            ev = model_events[-1]
            names = {m["name"] for m in ev["models"]}
            assert names, "Expected at least one available model after key set"
            assert ev["selected"] != "No model", (
                f"Picker still shows 'No model' after key provided; "
                f"available={sorted(names)[:5]}"
            )
            assert ev["selected"] in names, (
                f"selected {ev['selected']!r} not in available models"
            )
            assert ev["selected"].startswith("claude-"), (
                f"expected a Claude model, got {ev['selected']!r}"
            )
        finally:
            os.environ["PATH"] = saved_path
            codex_module._UI_CANDIDATE_PATHS = saved_codex_paths
            vc.CONFIG_DIR, vc.CONFIG_PATH = saved_config_dir, saved_config_path
            shutil.rmtree(tmpdir, ignore_errors=True)
            _restore_keys(saved)

    def test_reply_follows_keys_aws_files_and_profile_as_they_change(self) -> None:
        """Each ``models`` reply of one server is the one for the credentials of its moment.

        An API key of the environment, the shared AWS files and the AWS
        profile appear, change and disappear between replies.  What the
        daemon keeps from one reply to the next (the AWS credential
        chain botocore built, the provider of each name) answers for
        none of the earlier states: a state that comes back is answered
        as it was the first time, entry by entry.  A file is followed
        while it is new and once it is old enough for the chain built
        from it to be kept.
        """
        import shutil
        import tempfile
        from pathlib import Path

        import kiss.core.user_config as vc
        from kiss.core.models import codex_model as codex_module
        from kiss.core.models import model_info

        saved = _clear_all_keys()
        saved_path = os.environ.get("PATH", "")
        saved_codex_paths = codex_module._UI_CANDIDATE_PATHS
        saved_config_dir, saved_config_path = vc.CONFIG_DIR, vc.CONFIG_PATH
        # Where the suite points botocore: at files that do not exist.
        credentials = Path(os.environ["AWS_SHARED_CREDENTIALS_FILE"])
        aws_config = Path(os.environ["AWS_CONFIG_FILE"])
        tmpdir = tempfile.mkdtemp()
        key_pair = "[default]\naws_access_key_id = AKIA\naws_secret_access_key = s\n"
        settled = Path(tmpdir) / "settled-credentials"
        try:
            settled.write_text(key_pair.replace("default", "another"), encoding="utf-8")
            time.sleep(model_info._AWS_RACY_WINDOW_NS / 1e9 + 0.3)
            vc.CONFIG_DIR = Path(tmpdir)
            vc.CONFIG_PATH = Path(tmpdir) / "config.json"
            os.environ["PATH"] = ""
            codex_module._UI_CANDIDATE_PATHS = ()
            server = _make_server()

            nothing = _offer(server)
            assert nothing[0] == "No model" and not _vendors(nothing) & {"Anthropic", "Bedrock"}
            assert _offer(server) == nothing

            _set_key("ANTHROPIC_API_KEY", "test-anthropic-key")
            claude = _offer(server)
            assert claude[0].startswith("claude-") and claude[0] in {e[0] for e in claude[1]}
            assert "Anthropic" in _vendors(claude) and "Bedrock" not in _vendors(claude)
            _set_key("ANTHROPIC_API_KEY", "")
            assert _offer(server) == nothing

            # A key pair in the shared credentials file: the machine's Bedrock models.
            credentials.write_text(key_pair, encoding="utf-8")
            bedrock = _offer(server)
            assert bedrock[0].startswith("bedrock/") and bedrock[0] in {e[0] for e in bedrock[1]}
            assert "Bedrock" in _vendors(bedrock) and "Anthropic" not in _vendors(bedrock)
            _set_key("ANTHROPIC_API_KEY", "test-anthropic-key")
            both = _offer(server)
            assert both[0] == claude[0]  # a key of Anthropic's comes before Bedrock
            assert sorted(both[1]) == sorted(claude[1] + bedrock[1])
            _set_key("ANTHROPIC_API_KEY", "")
            assert _offer(server) == bedrock
            credentials.unlink()
            assert _offer(server) == nothing

            # A profile selected by the environment, defined by the shared config file.
            os.environ["AWS_PROFILE"] = "dev"
            assert _offer(server) == nothing  # no such profile anywhere
            aws_config.write_text(
                "[profile dev]\ncredential_process = /usr/bin/get-creds\n", encoding="utf-8"
            )
            assert _offer(server) == bedrock
            os.environ["AWS_PROFILE"] = "prod"
            assert _offer(server) == nothing
            os.environ["AWS_PROFILE"] = "dev"
            assert _offer(server) == bedrock
            aws_config.unlink()
            assert _offer(server) == nothing

            # The old file: the chain built from it is kept from one reply to the
            # next, and an edit that leaves its size and its modification time is
            # followed all the same.
            del os.environ["AWS_PROFILE"]
            os.environ["AWS_SHARED_CREDENTIALS_FILE"] = str(settled)
            assert _offer(server) == nothing and _offer(server) == nothing
            written = settled.stat()
            settled.write_text(key_pair, encoding="utf-8")
            os.utime(settled, ns=(written.st_atime_ns, written.st_mtime_ns))
            assert settled.stat().st_size == written.st_size
            assert _offer(server) == bedrock
        finally:
            os.environ["AWS_SHARED_CREDENTIALS_FILE"] = str(credentials)
            os.environ.pop("AWS_PROFILE", None)
            os.environ["PATH"] = saved_path
            codex_module._UI_CANDIDATE_PATHS = saved_codex_paths
            vc.CONFIG_DIR, vc.CONFIG_PATH = saved_config_dir, saved_config_path
            shutil.rmtree(tmpdir, ignore_errors=True)
            _restore_keys(saved)

    def test_picker_keeps_valid_user_selection(self) -> None:
        """The default model the user set must not be overridden by
        ``_get_models`` as long as it is still available.

        ``_get_models`` re-reads the stored ``default_model`` (see
        ``_refresh_default_model``), the Settings sheet's "Default
        model", and names it as ``selected``.  The config store is
        pointed at a fresh temp dir so a default left in the
        session-shared config by earlier tests cannot override this
        test's.
        """
        import shutil
        import tempfile
        from pathlib import Path

        import kiss.core.user_config as vc

        saved = _clear_all_keys()
        saved_config_dir = vars(vc).get("CONFIG_DIR")
        saved_config_path = vars(vc).get("CONFIG_PATH")
        tmpdir = tempfile.mkdtemp()
        try:
            vc.CONFIG_DIR = Path(tmpdir)
            vc.CONFIG_PATH = Path(tmpdir) / "config.json"
            os.environ["ANTHROPIC_API_KEY"] = "test-anthropic-key"
            config_module.DEFAULT_CONFIG = config_module.Config()

            server = _make_server()
            assert server._default_model != "claude-sonnet-4-6"
            vc.save_config({"default_model": "claude-sonnet-4-6"})
            server._get_models()

            model_events = server.printer.events_of_type("models")
            assert model_events
            ev = model_events[-1]
            assert ev["selected"] == "claude-sonnet-4-6", (
                f"valid user selection overridden: {ev['selected']!r}"
            )
        finally:
            if saved_config_dir is None:
                if "CONFIG_DIR" in vars(vc):
                    del vc.CONFIG_DIR
            else:
                vc.CONFIG_DIR = saved_config_dir
            if saved_config_path is None:
                if "CONFIG_PATH" in vars(vc):
                    del vc.CONFIG_PATH
            else:
                vc.CONFIG_PATH = saved_config_path
            shutil.rmtree(tmpdir, ignore_errors=True)
            _restore_keys(saved)

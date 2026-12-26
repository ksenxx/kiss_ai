# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``update_models.py`` names, in the ``openrouter_fallback`` of every
Anthropic, OpenAI and Gemini model, the OpenRouter entry serving the same
model.

The synthetic catalog goes through the real script as a subprocess
(``--scrub-only``: offline, no vendor key), which publishes it through
``_write_model_info_json`` as every other run does.  ``main()`` asks
``_has_thinking_normalization_changes`` whether a run with nothing else to
do must still write, but only after it has fetched the vendor listings,
which needs the network; the helper is therefore called directly here.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from kiss.scripts.update_models import _has_thinking_normalization_changes
from kiss.tests.scripts.test_update_models_responses_api import _keyless_env

_REPO = Path(__file__).resolve().parents[4]
_SCRIPT = _REPO / "src" / "kiss" / "scripts" / "update_models.py"
_BUNDLED = _REPO / "src" / "kiss" / "core" / "models" / "MODEL_INFO.json"

# Prints, for the model names in argv[1], the declared and the effective
# fallback without the OpenRouter key, then the effective one with it.
_RUNTIME_CHILD = """
import json, sys
from kiss.core import config
from kiss.core.models.model_info import declared_fallback, get_fallback_model

names = json.loads(sys.argv[1])
config.DEFAULT_CONFIG.OPENROUTER_API_KEY = ""
keyless = [[declared_fallback(n), get_fallback_model(n)] for n in names]
config.DEFAULT_CONFIG.OPENROUTER_API_KEY = "sk-or-test"
print(json.dumps({"keyless": keyless, "keyed": [get_fallback_model(n) for n in names]}))
"""


def _model(**extra: Any) -> dict[str, Any]:
    return {
        "context_length": 200000,
        "input_price_per_1M": 1.0,
        "output_price_per_1M": 2.0,
        "fc": True,
        "emb": False,
        "gen": True,
        **extra,
    }


def _catalog() -> dict[str, dict[str, Any]]:
    return {
        # Anthropic: dashes on the vendor side, dots on OpenRouter's.  An
        # effort alias keeps its level where OpenRouter has that alias.
        "claude-zeta-9-1": _model(thinking="high"),
        "claude-zeta-9-1-low": _model(thinking="low", alias_of="claude-zeta-9-1"),
        "claude-zeta-9-1-max": _model(thinking="max", alias_of="claude-zeta-9-1"),
        "openrouter/anthropic/claude-zeta-9.1": _model(thinking="high"),
        "openrouter/anthropic/claude-zeta-9.1-low": _model(
            thinking="low", alias_of="openrouter/anthropic/claude-zeta-9.1"
        ),
        # A dated snapshot without a dated OpenRouter slug gets the undated
        # one; its hand-set fallback is dropped: the twin replaces it.
        "claude-zeta-9-1-20991231": _model(fallback="claude-zeta-9-1"),
        "claude-zeta-9-1-20991231-low": _model(thinking="low", alias_of="claude-zeta-9-1-20991231"),
        # OpenAI: the dated OpenRouter slug wins over the undated one, and a
        # real id ending in an effort level is a model of its own.
        "gpt-zeta-2099-01-01": _model(),
        "gpt-zeta-2099-02-02": _model(),
        "gpt-zeta": _model(),
        "gpt-zeta-high": _model(),
        "openrouter/openai/gpt-zeta": _model(),
        "openrouter/openai/gpt-zeta-high": _model(),
        "openrouter/openai/gpt-zeta-2099-01-01": _model(),
        # Gemini, and an OpenRouter id of another namespace that must not match.
        "gemini-zeta-pro": _model(),
        "openrouter/google/gemini-zeta-pro": _model(),
        "gpt-orphan": _model(),
        "openrouter/synthetic/gpt-orphan": _model(),
        # No twin: a hand-set fallback stays, a twin that left the catalog goes.
        "claude-lonely-1": _model(fallback="claude-zeta-9-1"),
        "claude-lonely-2": _model(openrouter_fallback="openrouter/anthropic/claude-gone"),
        # Routed entries and other vendors are left alone.
        "bedrock/anthropic.claude-zeta-9-1-v1:0": _model(),
        "cc/claude-zeta-9-1": _model(),
        "codex/gpt-zeta": _model(),
        "deepseek-zeta": _model(),
        "openrouter/deepseek/deepseek-zeta": _model(),
        "openrouter/anthropic/claude-lonely-3": _model(fallback="openrouter/anthropic/gone"),
    }


def _scrub(path: Path) -> dict[str, dict[str, Any]]:
    """Publish the catalog at *path* through the real script; return what it wrote."""
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT), "--scrub-only", "--model-info", str(path)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(_REPO),
    )
    assert proc.returncode == 0, proc.stderr
    written: dict[str, dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return written


def test_vendor_models_get_their_openrouter_twin(tmp_path: Path) -> None:
    data = _catalog()
    assert _has_thinking_normalization_changes(data)
    path = tmp_path / "MODEL_INFO.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    written = _scrub(path)
    assert set(written) == set(data)
    generated = {
        name: entry["openrouter_fallback"]
        for name, entry in written.items()
        if "openrouter_fallback" in entry
    }
    assert generated == {
        "claude-zeta-9-1": "openrouter/anthropic/claude-zeta-9.1",
        "claude-zeta-9-1-low": "openrouter/anthropic/claude-zeta-9.1-low",
        "claude-zeta-9-1-max": "openrouter/anthropic/claude-zeta-9.1",
        "claude-zeta-9-1-20991231": "openrouter/anthropic/claude-zeta-9.1",
        "claude-zeta-9-1-20991231-low": "openrouter/anthropic/claude-zeta-9.1-low",
        "gpt-zeta-2099-01-01": "openrouter/openai/gpt-zeta-2099-01-01",
        "gpt-zeta-2099-02-02": "openrouter/openai/gpt-zeta",
        "gpt-zeta": "openrouter/openai/gpt-zeta",
        "gpt-zeta-high": "openrouter/openai/gpt-zeta-high",
        "gemini-zeta-pro": "openrouter/google/gemini-zeta-pro",
    }
    declared = {name: entry["fallback"] for name, entry in written.items() if "fallback" in entry}
    assert declared == {
        "claude-lonely-1": "claude-zeta-9-1",
        "openrouter/anthropic/claude-lonely-3": "openrouter/anthropic/gone",
    }
    assert _scrub(path) == written  # the fallbacks published are final


def test_bundled_catalog_is_normalized(tmp_path: Path) -> None:
    """The shipped catalog carries every OpenRouter fallback, and at run time
    each is used only with the OpenRouter key and is nobody's declared one.

    The run-time part is a child that loads the shipped catalog with a fresh
    home (no ``MY_MODELS.json`` overrides), not this process's registry."""
    data = json.loads(_BUNDLED.read_text(encoding="utf-8"))
    assert not _has_thinking_normalization_changes(data)
    twins = {
        name: entry["openrouter_fallback"]
        for name, entry in data.items()
        if "openrouter_fallback" in entry
    }
    assert twins["claude-fable-5"] == "openrouter/anthropic/claude-fable-5"
    assert twins["gemini-3.1-pro-preview"] == "openrouter/google/gemini-3.1-pro-preview"
    assert twins["gpt-4.1-mini-2025-04-14"] == "openrouter/openai/gpt-4.1-mini"
    for name, twin in twins.items():
        assert "/" not in name and twin in data and "fallback" not in data[name], name
    proc = subprocess.run(
        [sys.executable, "-c", _RUNTIME_CHILD, json.dumps(list(twins))],
        capture_output=True,
        text=True,
        timeout=120,
        env=_keyless_env(tmp_path / "home", _BUNDLED),
        check=True,
    )
    runtime = json.loads(proc.stdout.splitlines()[-1])
    assert runtime["keyless"] == [[None, None]] * len(twins)
    assert dict(zip(twins, runtime["keyed"], strict=True)) == twins
    # One stale fallback alone makes an otherwise idle run publish.
    del data["claude-fable-5"]["openrouter_fallback"]
    assert _has_thinking_normalization_changes(data)

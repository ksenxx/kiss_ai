# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Catalog helpers of the thinking-level alias tests of ``update_models.py``.

The updater is imported here, when pytest collects the tests that use these
helpers, before any test moves the working directory or sets ``KISS_WORKDIR``:
its import-time catalog paths come from those.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import kiss.scripts.update_models as mod
from kiss.tests.core.models import openai_sse_harness as sse

ALL_LEVELS = ("low", "medium", "high", "xhigh")

# The proxy variables urllib and httpx read, in either case.
_PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")


def use_catalog(
    monkeypatch: pytest.MonkeyPatch, target: Path, initial: dict[str, dict] | None = None
) -> None:
    """Point the updater at the catalog file *target*, writing *initial* to it first.

    Without *initial*, an existing *target* is kept and a missing one is created empty.

    Args:
        monkeypatch: The test's monkeypatch, which restores ``MODEL_INFO_PATH``.
        target: The catalog file (its folder is created when missing).
        initial: The catalog's entries.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if initial is not None or not target.exists():
        target.write_text(json.dumps(initial or {}, indent=2) + "\n")
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", target)


def on_disk(current: dict[str, dict]) -> dict[str, dict]:
    """The JSON form of ``current``: no ``None`` values, no false ``use_responses_api``."""
    return {
        k: {f: v for f, v in e.items() if v is not None and (f != "use_responses_api" or v)}
        for k, e in current.items()
    }


def read_catalog(target: Path) -> dict[str, dict]:
    """Return the entries of the catalog file *target*."""
    return json.loads(target.read_text())  # type: ignore[no-any-return]


def entry(
    thinking: str | None = None,
    alias_of: str | None = None,
    ctx: int = 400_000,
    inp: float = 5.0,
    out: float = 30.0,
) -> dict:
    """Return a stored catalog entry with the given level, alias marker, context and prices."""
    e: dict = {
        "context_length": ctx,
        "input_price_per_1M": inp,
        "output_price_per_1M": out,
        "fc": True,
        "emb": False,
        "gen": True,
    }
    if thinking is not None:
        e["thinking"] = thinking
    if alias_of is not None:
        e["alias_of"] = alias_of
    return e


def new_model(name: str, thinking: str | None, ctx: int = 400_000, **fields: Any) -> dict:
    """Return a discovered-model record for ``apply_updates_to_file``'s ``new_models``.

    *fields* override the defaults (``fc``, ``source``, ...).
    """
    return {
        "name": name,
        "context_length": ctx,
        "input_price_per_1M": 5.0,
        "output_price_per_1M": 30.0,
        "source": "openai",
        "fc": True,
        "emb": False,
        "gen": True,
        "thinking": thinking,
        "needs_pricing": False,
        **fields,
    }


def expanded_catalog(base: str) -> dict[str, dict]:
    """Return *base* at ``high`` with its four marked ``-{level}`` aliases."""
    catalog = {base: entry(thinking="high")}
    for level in ALL_LEVELS:
        catalog[f"{base}-{level}"] = entry(thinking=level, alias_of=base)
    return catalog


_CHAT_TEXT = sse.chat_chunk(
    {"choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": "stop"}]}
)


def answer_text(request: sse.Request) -> sse.Reply:
    """Answer Chat Completions with text at any effort; any other route (Responses) is 404.

    A model probed so generates, calls no tool and stays on Chat Completions.
    """
    if request.path.endswith("/chat/completions"):
        return sse.Reply(sse_chunks=[_CHAT_TEXT])
    return sse.Reply(status=404, json_body={"error": {"message": "no such route"}})


# The setup of the updater child (after ``_RETEST_SETUP``, which routes OpenAI's probes to
# the last argument): OpenRouter's probes go there too, and every listing to its path on the
# listing server named by the argument before it.
_UPDATER_SETUP = """
listing = sys.argv.pop()
model_info.OPENAI_COMPATIBLE_PROVIDERS = tuple(
    dataclasses.replace(p, base_url=endpoint + "/v1") if p.name == "openrouter" else p
    for p in model_info.OPENAI_COMPATIBLE_PROVIDERS
)
config.DEFAULT_CONFIG.OPENROUTER_API_KEY = "sk-test"
mod.OPENROUTER_MODELS_URL = listing + "/openrouter"
mod.OPENAI_MODELS_URL = listing + "/openai"
mod.ANTHROPIC_MODELS_URL = mod.OPENROUTER_DECISIONS_MODELS_URL = listing + "/empty"
mod._CODEX_MODELS_JSON_URL = listing + "/empty"
"""


def run_updater(
    tmp_path: Path,
    current: dict[str, dict],
    argv: list[str],
    openrouter: list[dict] | None = None,
    openai: list[dict] | None = None,
    answer: Callable[[sse.Request], sse.Reply] = answer_text,
) -> tuple[dict, str, list[str]]:
    """Run the real ``update_models.py --model-info`` on ``current`` in a fresh interpreter.

    The child (``_retest_child``: the runtime catalog is read at import) holds
    dummy keys of Anthropic, OpenAI and OpenRouter only, whose APIs answer on
    loopback.  The OpenRouter and OpenAI listings hold the ``openrouter`` and
    ``openai`` rows, every other listing is empty.  OpenAI and OpenRouter
    probes are answered by ``answer``; the Messages API answers with text at
    every effort level.  Its ``PATH`` names no ``claude`` CLI, so a ``cc/``
    key's probe is inconclusive.  Its proxy is a closed loopback port, so no
    request leaves the machine.

    Returns:
        The written catalog, the child's stdout and the ``model`` of every
        OpenAI or OpenRouter request, in order.
    """
    from kiss.tests.core.models.anthropic_sse_harness import ScriptedAnthropicServer
    from kiss.tests.scripts.test_update_models_responses_api import (
        _http_status_server,
        _keyless_env,
        _retest_child,
    )

    target = tmp_path / "MODEL_INFO.json"
    target.write_text(json.dumps(on_disk(current), indent=2) + "\n", encoding="utf-8")
    replies = {
        "/openrouter": (200, json.dumps({"data": openrouter or []}).encode()),
        "/openai": (200, json.dumps({"data": openai or []}).encode()),
        "/empty": (200, b'{"data": []}'),
    }
    with (
        ScriptedAnthropicServer() as messages,
        _http_status_server(404, replies) as listing,
        sse.ScriptedOpenAIServer(answer) as server,
    ):
        # Anything but loopback goes to a closed port: the run stays offline.  The
        # inherited proxy variables go in either case: urllib prefers lowercase ones.
        offline = {
            "http_proxy": "http://127.0.0.1:9",
            "https_proxy": "http://127.0.0.1:9",
            "no_proxy": "127.0.0.1",
        }
        inherited = _keyless_env(tmp_path / "home", target).items()
        env = {
            **{name: value for name, value in inherited if name.lower() not in _PROXY_VARS},
            **offline,
            **{name.upper(): value for name, value in offline.items()},
            "ANTHROPIC_API_KEY": "sk-ant-test",
            "OPENAI_API_KEY": "sk-test",
            "ANTHROPIC_BASE_URL": messages.base_url,
            "PATH": str(Path(sys.executable).parent),
            "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "credentials"),
            "AWS_CONFIG_FILE": str(tmp_path / "config"),
        }
        command = [
            *(sys.executable, "-c", _retest_child(_UPDATER_SETUP), "--model-info", str(target)),
            *argv,
            listing,
            server.base_url.removesuffix("/v1"),
        ]
        run = subprocess.run(
            command, env=env, check=True, timeout=300, capture_output=True, text=True
        )
        models = [request.body["model"] for request in server.requests]
    return json.loads(target.read_text(encoding="utf-8")), run.stdout, models

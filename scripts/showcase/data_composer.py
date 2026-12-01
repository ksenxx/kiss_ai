# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Welcome, composer and Settings fixtures built from the product's real catalogue."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from showcase import world

# Fresh process: the page builder already imported kiss, whose home paths are
# import-time constants. No server is instantiated and no CLI is run.
_CATALOGUE_SCRIPT = """
import json
from unittest.mock import patch
from kiss.core.models import model_info
from kiss.core.user_config import DEFAULTS
from kiss.agents.sorcar import sea_commands
from kiss.server.server import AgentServer
from kiss.server.tips import read_tips
from kiss.server.tricks import read_tricks_data
providers = {name: True for name in model_info._configured_providers()}
with patch.object(model_info, '_configured_providers', return_value=providers):
    models = AgentServer._offered_models(None)
print(json.dumps({
    'models': models, 'commands': sea_commands.list_commands(),
    'defaults': DEFAULTS, 'tips': read_tips(),
    'bundledTricks': read_tricks_data()['tricks'],
}))
"""


@lru_cache(maxsize=1)
def _catalogue() -> dict[str, Any]:
    """Read product-owned public data with an isolated KISS_HOME, never the user's."""
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="showcase-catalogue-") as home:
        env = dict(os.environ, KISS_HOME=home)
        env["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(root / "projects")))
        result = subprocess.run(
            [sys.executable, "-c", _CATALOGUE_SCRIPT],
            env=env, capture_output=True, text=True, check=True, timeout=60,
        )
    catalogue: dict[str, Any] = json.loads(result.stdout)
    return catalogue


def _models(catalogue: dict[str, Any]) -> list[dict[str, Any]]:
    """Add plausible pick counts and dates, preserving catalogue order and prices."""
    recent = (world.MODEL, world.ROUTER, world.REVIEW_MODEL)
    frequent = (world.FAST_MODEL, "gpt-6-astra-high", "claude-opus-5-5", "gemini-4-carbon")
    counts = {world.MODEL: 86, world.ROUTER: 31, world.REVIEW_MODEL: 44}
    counts = dict(zip(frequent, (67, 53, 29, 18), strict=True)) | counts
    models = []
    for raw in catalogue["models"]:
        row = dict(raw)
        name = row["name"]
        row["uses"] = counts.get(name, 0)
        row["last"] = (
            world.NOW.timestamp() - (recent.index(name) + 1) * 600
            if name in recent
            else world.NOW.timestamp() - 86400 * 2 if name in frequent else 0
        )
        models.append(row)
    return models


def build() -> dict[str, Any]:
    """Return JSON data for every composer, welcome and Settings daemon answer."""
    catalogue = _catalogue()
    config = dict(catalogue["defaults"])
    config.update(
        model_name=world.MODEL, work_dir=world.STOREFRONT,
        # user_config.recent_work_dirs: {path, ts} rows, most recent first.
        recent_work_dirs=[
            {"path": path, "ts": world.NOW.timestamp() - 3600 * hours}
            for hours, path in enumerate(world.WORK_DIRS)
        ],
        last_machine="", max_budget=25,
        use_web_browser=True, use_memory=True, compaction=True, chrome_bridge=True,
        claude_code_use_subscription=True, codex_use_subscription=True,
        remote_password="DEMO-NOT-A-REAL-PASSWORD",
        chrome_extension_dir=f"{world.HOME}/.kiss/chrome_extension",
        voice_chat_id="voice-maya-showcase",
    )
    commands = catalogue["commands"]
    promptlets = [
        "Start with the recommendation, then show the evidence and the trade-offs.",
        "Keep the change small. Add a regression test and explain why it failed before.",
        "State the assumptions, show the math, and flag anything that needs my approval.",
        "Compare three options in a table with total cost, risks, and the next action.",
        "Write for a busy teammate: concise, specific, and ready to act on.",
    ]
    return {
        "config": config, "machine": world.MACHINE, "user": world.USER,
        "selected": world.MODEL, "models": _models(catalogue),
        "apiKeys": {
            key: "DEMO-MASKED-NOT-A-REAL-KEY"
            for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY",
                        "OPENROUTER_API_KEY")
        },
        "myModels": [],
        "seaCommands": {
            "commands": commands,
            "recent": [name for name in ("browser", "review", "cron") if name in commands],
            "frequent": [name for name in ("research", "machine", "bestrouter")
                         if name in commands],
        },
        "inputHistory": [
            "Plan a 3-day team offsite with a shared budget and an accessible agenda.",
            world.CHECKOUT_TASK,
            "Reconcile November invoices and flag duplicate charges before approval.",
            "Turn the weekly support themes into five product improvements.",
            "Compare train routes for a weekend trip and save a printable itinerary.",
            "Write a launch checklist with owners, rollback steps, and success metrics.",
        ],
        "inputHistoryNewest": world.NOW.timestamp() - 600,
        "inputDraftPath": f"{world.HOME}/.kiss/saved_input.txt",
        "offsiteTask": world.OFFSITE_TASK,
        "completions": [
            # The top row is the one the ghost text completes (daemon_composer.js);
            # the words complete the one being typed when the typing stops
            # (storyboard.TYPED ends in "short").
            {"type": "task", "text": world.OFFSITE_TASK},
            {"type": "word", "text": "shortlist"},
            {"type": "word", "text": "shortlisted"},
        ],
        "tricks": promptlets + catalogue["bundledTricks"], "userCount": len(promptlets),
        "tips": catalogue["tips"],
        "welcomeInfo": {
            "type": "remote_url", "url": "https://sorcar.example.com",
            "loopbackUrl": "http://127.0.0.1:8000", "lanUrls": ["https://203.0.113.12:8000"],
            "localCa": True, "inDocker": False,
        },
    }

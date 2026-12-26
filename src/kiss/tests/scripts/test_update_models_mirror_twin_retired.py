# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The catalog writer does not add a new mirror whose twin another updater retired meanwhile.

A mirror's update was already skipped beside a twin another updater removed; a new mirror
(a candidate) was still added, as the copy of a model the catalog no longer holds.  Review
P187-4 (rest).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import kiss.scripts.update_models as mod
from kiss.tests.scripts.test_update_models_mirror_freshness import (
    _GEMINI,
    _SLUG,
    _row,
    catalog,  # noqa: F401 — pytest fixture
)


def test_a_new_mirror_is_not_added_when_its_twin_was_retired_meanwhile(
    catalog: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """This run copied the twin's ``high`` onto the new slug; another updater then retired the
    twin: the slug is not added as the mirror of a model the catalog no longer holds."""
    mod.apply_updates_to_file([], [_row(_GEMINI, thinking="high")], [], {})
    snapshot = mod.get_current_model_info()
    new_models = [_row(_SLUG)]
    mod._sync_openrouter_gemini_thinking(snapshot, [], new_models)
    assert new_models[0]["thinking"] == "high"
    mod.apply_updates_to_file([], [], [{"name": _GEMINI, "reason": "gone"}], snapshot)
    published = json.loads(catalog.read_text())
    assert _GEMINI not in published
    mod.apply_updates_to_file([], new_models, [], snapshot)
    assert f"{_SLUG}: its twin {_GEMINI} changed meanwhile, not added" in capsys.readouterr().out
    assert json.loads(catalog.read_text()) == published


def test_a_new_mirror_is_added_beside_the_twin_this_run_retires(catalog: Path) -> None:  # noqa: F811
    """A twin this run retires itself is not one another updater took away: the slug, whose
    listing outlives its twin's, is added."""
    mod.apply_updates_to_file([], [_row(_GEMINI, thinking="high")], [], {})
    snapshot = mod.get_current_model_info()
    retired = [{"name": _GEMINI, "reason": "no longer listed"}]
    mod.apply_updates_to_file([], [_row(_SLUG)], retired, snapshot)
    assert json.loads(catalog.read_text()).keys() == {_SLUG}

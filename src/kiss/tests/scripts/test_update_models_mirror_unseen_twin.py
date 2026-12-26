# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The catalog writer adds or updates a mirror only beside the twin this run planned on.

``test_update_models_mirror_freshness`` covers a twin another updater republished, and a
candidate twin another updater added first.  One more case: a twin another updater published
that this run neither holds in its snapshot nor proposes itself did not count as changed, so a
mirror was added or updated out of step with a twin the run never read.  Reviews P187-4 and
P187-19 (rest).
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


def test_a_new_mirror_is_not_added_beside_a_twin_this_run_never_saw(
    catalog: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """This run's listing had the slug alone, probed at ``low``; another updater published the
    twin at ``high`` meanwhile.  The slug would be added out of step with a twin it never read."""
    catalog.write_text("{}")
    mod.apply_updates_to_file([], [_row(_GEMINI, thinking="high")], [], {})
    published = json.loads(catalog.read_text())
    mod.apply_updates_to_file([], [_row(_SLUG, thinking="low")], [], {})
    assert f"{_SLUG}: its twin {_GEMINI} changed meanwhile, not added" in capsys.readouterr().out
    assert json.loads(catalog.read_text()) == published


def test_a_mirror_update_is_skipped_beside_a_twin_this_run_never_saw(
    catalog: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The slug had no twin when this run retested it down to ``low``; another updater published
    the twin at ``high`` meanwhile: the slug keeps its level until a run reads that twin."""
    mod.apply_updates_to_file([], [_row(_SLUG, thinking="high")], [], {})
    snapshot = mod.get_current_model_info()
    mod.apply_updates_to_file([], [_row(_GEMINI, thinking="high")], [], snapshot)
    published = json.loads(catalog.read_text())
    updates = [{"name": _SLUG, "changes": {"thinking": "low"}, "source": "retest"}]
    mod.apply_updates_to_file(updates, [], [], snapshot)
    skipped = f"{_SLUG}: its twin {_GEMINI} changed meanwhile, update skipped"
    assert skipped in capsys.readouterr().out
    assert json.loads(catalog.read_text()) == published

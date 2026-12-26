"""The catalog writer publishes a mirror's update only beside the twin it was copied from.

A mirror entry (an OpenRouter Gemini slug, a ``bedrock/`` id) takes its effort level, and a
Bedrock id its prices, from its direct twin.  The updater derives them before it takes the
catalog lock, from the twin as it plans to leave it; another updater can publish that twin
otherwise meanwhile.  Reviews P187-4 and P187-19.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import kiss.scripts.update_models as mod

_GEMINI, _SLUG = "gemini-test", "openrouter/google/gemini-test"
_OPUS, _US_OPUS = "claude-opus-4-6", "bedrock/us.anthropic.claude-opus-4-6-v1"


def _row(name: str, **fields: object) -> dict:
    """A candidate for the model *name* with *fields* on top of a priced, tool-calling row."""
    row = {"context_length": 1000, "input_price_per_1M": 1.0, "output_price_per_1M": 2.0}
    return {"name": name, **row, "fc": True, "emb": False, "gen": True, **fields}


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The path of the catalog the updater writes; the file does not exist yet."""
    path = tmp_path / "MODEL_INFO.json"
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", path)
    return path


def _publish_gemini_pair(catalog: Path) -> dict[str, dict]:
    """Publish the Gemini model and its slug, both at ``high`` and flagged; return the snapshot."""
    rows = [_row(name, thinking="high", use_responses_api=True) for name in (_GEMINI, _SLUG)]
    mod.apply_updates_to_file([], rows, [], {})
    return mod.get_current_model_info()


@pytest.mark.parametrize("theirs", ["republished", "retired"])
def test_a_mirror_update_is_skipped_when_its_twin_changed_meanwhile(
    catalog: Path, capsys: pytest.CaptureFixture[str], theirs: str
) -> None:
    """A retest lowers the twin, the sync queues the same for the slug, another updater moves
    the twin: the writer drops the twin's stale verdict, and the slug's copy of it with it."""
    snapshot = _publish_gemini_pair(catalog)
    updates = [{"name": _GEMINI, "changes": {"thinking": "low"}, "source": "retest"}]
    mod._sync_openrouter_gemini_thinking(snapshot, updates, [])
    assert [update["name"] for update in updates] == [_GEMINI, _SLUG]
    if theirs == "republished":
        mod.apply_updates_to_file([{"name": _GEMINI, "changes": {"fc": False}}], [], [], snapshot)
    else:
        mod.apply_updates_to_file([], [], [{"name": _GEMINI, "reason": "gone"}], snapshot)
    published = json.loads(catalog.read_text())
    mod.apply_updates_to_file(updates, [], [], snapshot)
    skipped = f"{_SLUG}: its twin {_GEMINI} changed meanwhile, update skipped"
    assert skipped in capsys.readouterr().out
    assert json.loads(catalog.read_text()) == published


@pytest.mark.parametrize("republished", [True, False])
def test_a_mirror_keeps_its_level_when_the_retirement_of_its_twin_is_not_carried_out(
    catalog: Path, capsys: pytest.CaptureFixture[str], republished: bool
) -> None:
    """The mirror passes read the catalog as the retirements leave it; a retirement the writer
    does not carry out (the twin was republished) must not strip the slug of level and flag."""
    snapshot = _publish_gemini_pair(catalog)
    retired = [{"name": _GEMINI, "reason": "no longer listed"}]
    surviving = {
        name: row
        for name, row in snapshot.items()
        if name != _GEMINI and mod._alias_base_name(name, row) != _GEMINI
    }
    updates: list[dict] = []
    mod._sync_openrouter_gemini_thinking(surviving, updates, [])
    assert updates[0]["changes"] == {"thinking": None, "use_responses_api": False}
    if republished:
        mod.apply_updates_to_file([{"name": _GEMINI, "changes": {"fc": False}}], [], [], snapshot)
    published = json.loads(catalog.read_text())
    mod.apply_updates_to_file(updates, [], retired, snapshot)
    written = json.loads(catalog.read_text())
    if republished:
        kept = f"{_GEMINI}: republished since it was listed as gone, kept"
        assert kept in capsys.readouterr().out
        assert written == published
    else:  # the retirement stands: the slug has no twin left and keeps neither level nor flag
        fields = published[_SLUG].keys() - {"thinking", "use_responses_api"}
        assert written == {_SLUG: {field: published[_SLUG][field] for field in fields}}


def test_a_new_mirror_is_not_added_beside_a_twin_another_updater_added_first(
    catalog: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """This run probed the new twin at ``low``; the twin another updater added is at ``high``."""
    catalog.write_text("{}")
    new_models = [_row(_GEMINI, thinking="low"), _row(_SLUG)]
    mod._sync_openrouter_gemini_thinking({}, [], new_models)
    assert new_models[1]["thinking"] == "low"
    mod.apply_updates_to_file([], [_row(_GEMINI, thinking="high")], [], {})
    published = json.loads(catalog.read_text())
    mod.apply_updates_to_file([], new_models, [], {})
    assert f"{_SLUG}: its twin {_GEMINI} changed meanwhile, not added" in capsys.readouterr().out
    assert json.loads(catalog.read_text()) == published


def test_a_bedrock_mirror_does_not_take_a_price_its_twin_was_refused(catalog: Path) -> None:
    """The twin's new price is skipped (another updater repriced it); so is the mirror's copy."""
    mod.apply_updates_to_file([], [_row(_OPUS), _row(_US_OPUS)], [], {})
    snapshot = mod.get_current_model_info()
    cheaper = {"input_price_per_1M": 0.5, "output_price_per_1M": 1.0}
    updates = [{"name": _OPUS, "changes": cheaper, "source": "openrouter"}]
    listing = {_US_OPUS: {"source": "bedrock", "claude": _OPUS}}
    mod._add_bedrock_candidates(listing, snapshot, {}, updates, [])
    assert updates[1]["name"] == _US_OPUS and "input_price_per_1M" in updates[1]["changes"]
    dearer = {"input_price_per_1M": 3.0, "output_price_per_1M": 6.0}
    mod.apply_updates_to_file([{"name": _OPUS, "changes": dearer}], [], [], snapshot)
    published = json.loads(catalog.read_text())
    mod.apply_updates_to_file(updates, [], [], snapshot)
    assert json.loads(catalog.read_text()) == published


def test_a_mirror_update_seeds_a_catalog_that_does_not_exist_yet(catalog: Path) -> None:
    """With no catalog file nothing was published by anyone: the mirror's update is applied."""
    snapshot = {row.pop("name"): row for row in (_row(_GEMINI, thinking="low"), _row(_SLUG))}
    updates: list[dict] = []
    mod._sync_openrouter_gemini_thinking(snapshot, updates, [])
    mod.apply_updates_to_file(updates, [], [], snapshot)
    assert json.loads(catalog.read_text())[_SLUG]["thinking"] == "low"

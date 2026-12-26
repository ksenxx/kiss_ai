# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the legacy ``-xhigh`` sibling layout in update_models.py.

An older catalog holds an xhigh-capable model as two entries:

* the base model name, with ``thinking`` downgraded to ``"high"``
* an unmarked sibling at ``<name>-xhigh`` with ``thinking="xhigh"`` and
  the base's context length / pricing / fc / emb / gen.

The writer of every ``-{level}`` alias is covered by
``test_update_models_thinking_levels.py``.  This module checks that
``apply_updates_to_file`` keeps, syncs, repairs, migrates and removes such
legacy siblings, and that a split writes the ``-xhigh`` entry, by writing a
real JSON file in ``tmp_path`` and re-reading it.  No mocks or fakes are used.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import kiss.scripts.update_models as mod
from kiss.tests.scripts.alias_catalog import entry, new_model, read_catalog, use_catalog


def _legacy_pair() -> dict[str, dict]:
    """Return a new ``gpt-5.5`` (high) + unmarked ``gpt-5.5-xhigh`` catalog."""
    return {
        "gpt-5.5": entry(thinking="high", ctx=900_000),
        "gpt-5.5-xhigh": entry(thinking="xhigh", ctx=900_000),
    }


def test_update_flipping_to_xhigh_creates_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An update changing thinking to xhigh must spawn the ``-xhigh`` sibling."""
    target = tmp_path / "MODEL_INFO.json"
    initial = {"gpt-5.4": entry(thinking="high", inp=2.5, out=10.0)}
    use_catalog(monkeypatch, target, initial)

    updates = [{"name": "gpt-5.4", "changes": {"thinking": "xhigh"}, "source": "retest"}]
    mod.apply_updates_to_file(updates, [], [], dict(initial), dry_run=False)

    data = read_catalog(target)
    assert data["gpt-5.4"]["thinking"] == "high"
    assert data["gpt-5.4-xhigh"]["thinking"] == "xhigh"
    assert data["gpt-5.4-xhigh"]["context_length"] == 400_000
    assert data["gpt-5.4-xhigh"]["input_price_per_1M"] == 2.5
    assert data["gpt-5.4-xhigh"]["output_price_per_1M"] == 10.0


def test_update_flipping_away_from_xhigh_removes_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When thinking drops below xhigh, the ``-xhigh`` sibling must be dropped."""
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target, _legacy_pair())

    updates = [{"name": "gpt-5.5", "changes": {"thinking": None}, "source": "retest"}]
    mod.apply_updates_to_file(updates, [], [], _legacy_pair(), dry_run=False)

    data = read_catalog(target)
    assert "gpt-5.5" in data
    assert "thinking" not in data["gpt-5.5"], "Thinking must be removed from base"
    assert "gpt-5.5-xhigh" not in data, (
        "Stale sibling must be cleaned up when base no longer flagged xhigh"
    )


def test_xhigh_split_idempotent_on_rerun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retest repeating the xhigh level must leave the split catalog unchanged."""
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target)

    new = new_model("gpt-5.5", "xhigh", ctx=900_000)
    mod.apply_updates_to_file([], [new], [], {}, dry_run=False)
    first = read_catalog(target)

    updates = [{"name": "gpt-5.5", "changes": {"thinking": "xhigh"}, "source": "retest"}]
    mod.apply_updates_to_file(updates, [], [], mod.get_current_model_info(), dry_run=False)
    second = read_catalog(target)

    assert second == first, "Re-running the split must not change the catalog"
    assert "gpt-5.5-xhigh-xhigh" not in second


def test_xhigh_split_dry_run_does_not_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``dry_run=True`` must not write the file, even when xhigh-splitting."""
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target)

    new = new_model("gpt-5.5", "xhigh", ctx=900_000)
    mod.apply_updates_to_file([], [new], [], {}, dry_run=True)

    assert target.read_text() == "{}\n", (
        "dry_run=True must not modify the file even for xhigh splits"
    )
    assert list(tmp_path.iterdir()) == [target], "a dry run takes no catalog lock: no sidecar"


def test_xhigh_sibling_preserves_fc_emb_gen_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The -xhigh sibling must mirror fc/emb/gen flags of the base, not defaults."""
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target)

    new = new_model("weirdmodel", "xhigh", ctx=32_768, fc=False)
    mod.apply_updates_to_file([], [new], [], {}, dry_run=False)

    data = read_catalog(target)
    assert data["weirdmodel"]["fc"] is False
    assert data["weirdmodel-xhigh"]["fc"] is False
    assert data["weirdmodel-xhigh"]["gen"] is True
    assert data["weirdmodel-xhigh"]["emb"] is False


def test_xhigh_split_for_openrouter_openai_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenRouter-passthrough OpenAI models must split correctly too."""
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target)

    new = new_model("openrouter/openai/gpt-5.5", "xhigh", ctx=900_000, source="openrouter")
    mod.apply_updates_to_file([], [new], [], {}, dry_run=False)

    data = read_catalog(target)
    assert data["openrouter/openai/gpt-5.5"]["thinking"] == "high"
    assert data["openrouter/openai/gpt-5.5-xhigh"]["thinking"] == "xhigh"


def test_update_with_xhigh_when_base_entry_missing_in_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retest-update applied while the catalog file does not exist yet
    must still produce both the base ``thinking='high'`` entry and the
    ``-xhigh`` sibling, seeded from ``current``.

    Only a missing catalog file is seeded: an existing catalog that lacks
    the entry lost it to another updater, and the update is skipped (see
    ``test_stale_update_does_not_resurrect_a_model_another_updater_retired``).
    """
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target)
    target.unlink()

    current = {"gpt-5.5": entry(ctx=900_000)}
    updates = [{"name": "gpt-5.5", "changes": {"thinking": "xhigh"}, "source": "retest"}]
    mod.apply_updates_to_file(updates, [], [], current, dry_run=False)

    data = read_catalog(target)
    assert data["gpt-5.5"]["thinking"] == "high"
    assert data["gpt-5.5-xhigh"]["thinking"] == "xhigh"
    assert data["gpt-5.5-xhigh"]["context_length"] == 900_000


def test_non_thinking_update_preserves_and_syncs_xhigh_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Routine non-thinking updates must not destroy generated xhigh aliases.

    After a previous run has split ``gpt-5.5`` into base + ``-xhigh``, later
    OpenRouter/OpenAI updates often only change pricing or capabilities. Those
    updates are not evidence that the model lost xhigh support, so the sibling
    must remain and receive the same non-thinking field changes.
    """
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target, _legacy_pair())

    updates = [
        {
            "name": "gpt-5.5",
            "changes": {
                "context_length": 950_000,
                "input_price_per_1M": 4.5,
                "output_price_per_1M": 28.0,
                "fc": False,
            },
            "source": "openai",
        }
    ]
    mod.apply_updates_to_file(updates, [], [], _legacy_pair(), dry_run=False)

    data = read_catalog(target)
    assert "gpt-5.5-xhigh" in data, "Non-thinking updates must preserve sibling"
    for name, expected_thinking in (("gpt-5.5", "high"), ("gpt-5.5-xhigh", "xhigh")):
        assert data[name]["context_length"] == 950_000
        assert data[name]["input_price_per_1M"] == 4.5
        assert data[name]["output_price_per_1M"] == 28.0
        assert data[name]["fc"] is False
        assert data[name]["thinking"] == expected_thinking


def test_find_deprecated_models_ignores_generated_xhigh_aliases() -> None:
    """Generated ``-xhigh`` aliases must not be deprecated via vendor APIs."""
    current = {
        "gpt-5.5": {"source": "openai"},
        "gpt-5.5-xhigh": {"source": "openai"},
        "openrouter/openai/gpt-5.5": {"source": "openrouter"},
        "openrouter/openai/gpt-5.5-xhigh": {"source": "openrouter"},
    }
    openai = {"gpt-5.5": {"source": "openai"}}
    openrouter = {"openrouter/openai/gpt-5.5": {"source": "openrouter"}}

    deprecated = mod.find_deprecated_models(current, openrouter, {}, {}, openai)

    assert deprecated == [], (
        "Generated -xhigh aliases are managed with their base entries and must "
        "not be probed as independent upstream model names"
    )


def test_existing_unsplit_xhigh_entry_is_migrated_without_other_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing JSON entries with thinking=xhigh must be split even without updates."""
    target = tmp_path / "MODEL_INFO.json"
    initial = {"gpt-5.5": entry(thinking="xhigh", ctx=900_000)}
    use_catalog(monkeypatch, target, initial)

    mod.apply_updates_to_file([], [], [], dict(initial), dry_run=False)

    data = read_catalog(target)
    assert data["gpt-5.5"]["thinking"] == "high"
    assert data["gpt-5.5-xhigh"]["thinking"] == "xhigh"
    assert data["gpt-5.5-xhigh"]["context_length"] == 900_000


def test_malformed_generated_xhigh_sibling_is_repaired(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normalization must repair generated siblings with stale fields."""
    target = tmp_path / "MODEL_INFO.json"
    initial = _legacy_pair()
    initial["gpt-5.5-xhigh"] = {
        "context_length": 123,
        "input_price_per_1M": 99.0,
        "output_price_per_1M": 99.0,
        "fc": False,
        "emb": True,
        "gen": False,
        "thinking": "high",
    }
    use_catalog(monkeypatch, target, initial)

    mod.apply_updates_to_file([], [], [], dict(initial), dry_run=False)

    data = read_catalog(target)
    assert data["gpt-5.5-xhigh"] == {
        **data["gpt-5.5"],
        "thinking": "xhigh",
        "alias_of": "gpt-5.5",
    }


def test_orphan_generated_xhigh_alias_is_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generated aliases without a base entry must not survive normalization."""
    target = tmp_path / "MODEL_INFO.json"
    initial = {"gpt-5.5-xhigh": entry(thinking="xhigh", ctx=900_000)}
    use_catalog(monkeypatch, target, initial)

    mod.apply_updates_to_file([], [], [], dict(initial), dry_run=False)

    assert read_catalog(target) == {}, "Orphan generated aliases should be cleaned up"


def test_deprecated_base_also_drops_xhigh_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the base model is deprecated, its ``-xhigh`` sibling must go too."""
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target, _legacy_pair())

    deprecated = [{"name": "gpt-5.5", "reason": "removed upstream"}]
    mod.apply_updates_to_file([], [], deprecated, _legacy_pair(), dry_run=False)

    data = read_catalog(target)
    assert "gpt-5.5" not in data
    assert "gpt-5.5-xhigh" not in data, (
        "Sibling must be removed when its base model is deprecated"
    )

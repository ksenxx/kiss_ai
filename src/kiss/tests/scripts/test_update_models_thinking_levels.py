# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for per-thinking-level alias generation in update_models.py.

For every model that supports a varying ``reasoning_effort`` level, the
script must materialize one catalog entry per supported level by adding a
``-{thinking_level}`` suffix (e.g. ``gpt-5.6-sol-high``), in addition to
the base entry:

* ``thinking="xhigh"`` → ``-low`` / ``-medium`` / ``-high`` / ``-xhigh``
* ``thinking="high"``  → ``-low`` / ``-medium`` / ``-high``
* ``thinking="medium"`` → ``-low`` / ``-medium``

Every generated alias mirrors the base entry's context length, pricing and
capability flags, carries ``thinking=<level>``, and is marked with
``alias_of=<base>`` so that real upstream models whose names merely end in
``-high`` (e.g. ``openrouter/openai/o3-mini-high``) are never confused with
synthetic aliases.

These tests run end-to-end through ``apply_updates_to_file`` / ``main``,
writing real JSON files in ``tmp_path`` and re-reading them. No mocks or
fakes are used for the code under test; only module path constants and
network-fetch entry points are redirected.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import kiss.scripts.update_models as mod
from kiss.tests.core.models import openai_sse_harness as sse
from kiss.tests.scripts.alias_catalog import (
    ALL_LEVELS,
    answer_text,
    entry,
    expanded_catalog,
    new_model,
    read_catalog,
    run_updater,
    use_catalog,
)


def test_new_model_with_xhigh_emits_alias_per_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new xhigh-capable model must produce base + all four level aliases."""
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target)

    new = new_model("gpt-5.5", "xhigh", ctx=900_000)
    mod.apply_updates_to_file([], [new], [], {}, dry_run=False)

    data = read_catalog(target)
    assert set(data) == {"gpt-5.5"} | {f"gpt-5.5-{lvl}" for lvl in ALL_LEVELS}
    assert data["gpt-5.5"]["thinking"] == "high"
    assert data["gpt-5.5"]["context_length"] == 900_000
    assert data["gpt-5.5"]["comment"] == "NEW"
    assert "alias_of" not in data["gpt-5.5"]
    for level in ALL_LEVELS:
        alias = data[f"gpt-5.5-{level}"]
        assert alias["thinking"] == level
        assert alias["alias_of"] == "gpt-5.5"
        for field in (
            "context_length",
            "input_price_per_1M",
            "output_price_per_1M",
            "fc",
            "emb",
            "gen",
            "comment",
        ):
            assert alias[field] == data["gpt-5.5"][field], f"-{level} alias must inherit {field}"


def test_new_model_with_high_emits_low_medium_high_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model whose max level is ``high`` gets aliases for low/medium/high only.

    This is the primary regression for the reported issue: before the fix,
    a varying-thinking model produced no per-level aliases at all unless it
    accepted ``xhigh`` (and then only the single ``-xhigh`` sibling).
    """
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target)

    mod.apply_updates_to_file([], [new_model("o4-mini", "high")], [], {}, dry_run=False)

    data = read_catalog(target)
    assert set(data) == {"o4-mini", "o4-mini-low", "o4-mini-medium", "o4-mini-high"}
    assert data["o4-mini"]["thinking"] == "high"
    for level in ("low", "medium", "high"):
        assert data[f"o4-mini-{level}"]["thinking"] == level
        assert data[f"o4-mini-{level}"]["alias_of"] == "o4-mini"


def test_new_model_with_medium_caps_base_and_aliases_at_medium(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model whose max level is ``medium`` keeps base thinking=medium."""
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target)

    mod.apply_updates_to_file([], [new_model("gpt-6-mini", "medium")], [], {}, dry_run=False)

    data = read_catalog(target)
    assert set(data) == {"gpt-6-mini", "gpt-6-mini-low", "gpt-6-mini-medium"}
    assert data["gpt-6-mini"]["thinking"] == "medium"
    assert data["gpt-6-mini-low"]["thinking"] == "low"
    assert data["gpt-6-mini-medium"]["thinking"] == "medium"


def test_new_model_without_thinking_gets_no_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Models that reject ``reasoning_effort`` must stay single-entry."""
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target)

    mod.apply_updates_to_file([], [new_model("gpt-4o", None)], [], {}, dry_run=False)

    data = read_catalog(target)
    assert set(data) == {"gpt-4o"}
    assert "thinking" not in data["gpt-4o"]


def test_legacy_xhigh_pair_is_expanded_to_all_levels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Old-format base(high) + ``-xhigh`` catalogs must gain the new aliases.

    This covers the migration of the bundled catalog: ``gpt-5.6-sol`` was
    shipped as base + ``gpt-5.6-sol-xhigh`` only, and a plain re-run of the
    script (no updates at all) must create ``gpt-5.6-sol-low`` / ``-medium``
    / ``-high`` and stamp ``alias_of`` onto the legacy ``-xhigh`` sibling.
    """
    target = tmp_path / "MODEL_INFO.json"
    initial = {
        "gpt-5.6-sol": entry(thinking="high"),
        "gpt-5.6-sol-xhigh": entry(thinking="xhigh"),
    }
    use_catalog(monkeypatch, target, initial)

    mod.apply_updates_to_file([], [], [], {}, dry_run=False)

    data = read_catalog(target)
    assert set(data) == {"gpt-5.6-sol"} | {f"gpt-5.6-sol-{lvl}" for lvl in ALL_LEVELS}
    for level in ALL_LEVELS:
        assert data[f"gpt-5.6-sol-{level}"]["thinking"] == level
        assert data[f"gpt-5.6-sol-{level}"]["alias_of"] == "gpt-5.6-sol"


def test_real_upstream_high_model_is_not_treated_as_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``o3-mini-high``-style real models must survive normalization untouched.

    ``openrouter/openai/o3-mini-high`` is a real upstream model whose name
    happens to end in ``-high`` while its base ``o3-mini`` also exists.
    Without the ``alias_of`` marker it must be neither repaired, removed,
    nor overwritten.
    """
    target = tmp_path / "MODEL_INFO.json"
    real_high = entry(ctx=200_000, inp=1.1, out=4.4)
    initial = {
        "openrouter/openai/o3-mini": entry(ctx=200_000, inp=1.1, out=4.4),
        "openrouter/openai/o3-mini-high": dict(real_high),
    }
    use_catalog(monkeypatch, target, initial)

    mod.apply_updates_to_file([], [], [], {}, dry_run=False)

    data = read_catalog(target)
    assert data["openrouter/openai/o3-mini-high"] == real_high
    assert set(data) == set(initial)


def test_real_upstream_high_model_survives_base_deprecation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deprecating a base removes its generated aliases but no real siblings."""
    target = tmp_path / "MODEL_INFO.json"
    initial = {
        "o3-mini": entry(thinking="high"),
        "o3-mini-low": entry(thinking="low", alias_of="o3-mini"),
        "o3-mini-medium": entry(thinking="medium", alias_of="o3-mini"),
        # Real upstream model, NOT a generated alias (no alias_of marker).
        "o3-mini-high": entry(ctx=200_000, inp=1.1, out=4.4),
    }
    use_catalog(monkeypatch, target, initial)

    deprecated = [{"name": "o3-mini", "reason": "removed upstream"}]
    mod.apply_updates_to_file([], [], deprecated, dict(initial), dry_run=False)

    data = read_catalog(target)
    assert "o3-mini" not in data
    assert "o3-mini-low" not in data, "Generated alias must go with its base"
    assert "o3-mini-medium" not in data, "Generated alias must go with its base"
    assert "o3-mini-high" in data, "Real upstream model must survive"


def test_update_flipping_thinking_to_none_removes_all_generated_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a retest reports no thinking support, every alias must vanish."""
    target = tmp_path / "MODEL_INFO.json"
    initial = expanded_catalog("gpt-5.5")
    use_catalog(monkeypatch, target, initial)

    updates = [{"name": "gpt-5.5", "changes": {"thinking": None}, "source": "retest"}]
    mod.apply_updates_to_file(updates, [], [], dict(initial), dry_run=False)

    data = read_catalog(target)
    assert set(data) == {"gpt-5.5"}
    assert "thinking" not in data["gpt-5.5"]


def test_update_lowering_max_level_removes_higher_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retest downgrade xhigh→high must drop only the ``-xhigh`` alias."""
    target = tmp_path / "MODEL_INFO.json"
    initial = expanded_catalog("gpt-5.5")
    use_catalog(monkeypatch, target, initial)

    updates = [{"name": "gpt-5.5", "changes": {"thinking": "high"}, "source": "retest"}]
    mod.apply_updates_to_file(updates, [], [], dict(initial), dry_run=False)

    data = read_catalog(target)
    assert set(data) == {"gpt-5.5", "gpt-5.5-low", "gpt-5.5-medium", "gpt-5.5-high"}
    assert data["gpt-5.5"]["thinking"] == "high"


def test_routine_update_preserves_and_syncs_all_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-thinking updates must propagate fields to every generated alias."""
    target = tmp_path / "MODEL_INFO.json"
    initial = expanded_catalog("gpt-5.5")
    use_catalog(monkeypatch, target, initial)

    updates = [
        {
            "name": "gpt-5.5",
            "changes": {"input_price_per_1M": 4.5, "context_length": 500_000},
            "source": "openai",
        }
    ]
    mod.apply_updates_to_file(updates, [], [], dict(initial), dry_run=False)

    data = read_catalog(target)
    assert set(data) == {"gpt-5.5"} | {f"gpt-5.5-{lvl}" for lvl in ALL_LEVELS}, (
        "A routine update is no evidence of lost xhigh support"
    )
    for name in data:
        assert data[name]["input_price_per_1M"] == 4.5
        assert data[name]["context_length"] == 500_000
    assert data["gpt-5.5-xhigh"]["thinking"] == "xhigh"


def test_routine_update_does_not_trust_foreign_xhigh_sibling() -> None:
    """An ``-xhigh`` entry aliased to a DIFFERENT base is no xhigh evidence."""
    data = {
        "gpt-5.5": entry(thinking="high"),
        "other-base": entry(thinking="high"),
        "gpt-5.5-xhigh": entry(thinking="xhigh", alias_of="other-base"),
    }
    mod._write_entry_with_thinking_split(
        data, "gpt-5.5", entry(thinking="high"), remove_stale_siblings=False
    )
    assert data["gpt-5.5"]["thinking"] == "high"
    assert "gpt-5.5-xhigh" in data, "Foreign-marked entry is not ours to manage"
    assert data["gpt-5.5-xhigh"]["alias_of"] == "other-base"


def test_update_targeting_marked_alias_preserves_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An update naming an alias directly must keep its ``alias_of`` marker."""
    target = tmp_path / "MODEL_INFO.json"
    initial = {
        "gpt-5.5": entry(thinking="high"),
        "gpt-5.5-medium": entry(thinking="medium", alias_of="gpt-5.5"),
    }
    use_catalog(monkeypatch, target, initial)

    updates = [{"name": "gpt-5.5-medium", "changes": {"fc": False}, "source": "retest"}]
    mod.apply_updates_to_file(updates, [], [], dict(initial), dry_run=False)

    data = read_catalog(target)
    assert data["gpt-5.5-medium"]["fc"] is False
    assert data["gpt-5.5-medium"]["alias_of"] == "gpt-5.5"
    assert data["gpt-5.5-medium"]["thinking"] == "medium"
    assert "gpt-5.5-medium-low" not in data, "Aliases must never be split further"


def test_update_targeting_legacy_xhigh_name_writes_plainly() -> None:
    """An update naming a legacy ``-xhigh`` entry must not nest aliases."""
    data: dict[str, dict] = {}
    mod._write_entry_with_thinking_split(data, "gpt-5.5-xhigh", entry(thinking="xhigh"))
    assert set(data) == {"gpt-5.5-xhigh"}
    assert data["gpt-5.5-xhigh"]["thinking"] == "xhigh"
    assert "gpt-5.5-xhigh-xhigh" not in data


def test_orphan_marked_alias_is_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A marked alias whose base entry vanished must be cleaned up."""
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(
        monkeypatch, target, {"gpt-5.5-medium": entry(thinking="medium", alias_of="gpt-5.5")}
    )

    mod.apply_updates_to_file([], [], [], {}, dry_run=False)

    assert read_catalog(target) == {}


def test_malformed_level_alias_is_repaired(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normalization must overwrite a generated alias with drifted fields."""
    target = tmp_path / "MODEL_INFO.json"
    initial = {
        "gpt-5.5": entry(thinking="high"),
        "gpt-5.5-low": entry(thinking="high", alias_of="gpt-5.5", ctx=1, inp=9.9, out=9.9),
    }
    use_catalog(monkeypatch, target, initial)

    mod.apply_updates_to_file([], [], [], {}, dry_run=False)

    data = read_catalog(target)
    assert data["gpt-5.5-low"] == {
        **data["gpt-5.5"],
        "thinking": "low",
        "alias_of": "gpt-5.5",
    }


def test_alias_generation_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-running the script on an already-expanded catalog changes nothing."""
    target = tmp_path / "MODEL_INFO.json"
    use_catalog(monkeypatch, target)

    mod.apply_updates_to_file([], [new_model("gpt-5.6-sol", "xhigh")], [], {}, dry_run=False)
    first = read_catalog(target)
    assert not mod._has_thinking_normalization_changes(first), (
        "Freshly written catalog must already be normalized"
    )
    mod.apply_updates_to_file([], [], [], {}, dry_run=False)
    second = read_catalog(target)
    assert second == first
    assert "gpt-5.6-sol-high-high" not in second
    assert "gpt-5.6-sol-xhigh-xhigh" not in second


def test_find_deprecated_models_skips_marked_aliases() -> None:
    """Generated ``-{level}`` aliases must never be probed upstream."""
    current = {
        "gpt-5.6-sol": {"source": "openai"},
        "gpt-5.6-sol-low": {"source": "openai", "alias_of": "gpt-5.6-sol"},
        "gpt-5.6-sol-medium": {"source": "openai", "alias_of": "gpt-5.6-sol"},
        "gpt-5.6-sol-high": {"source": "openai", "alias_of": "gpt-5.6-sol"},
        "gpt-5.6-sol-xhigh": {"source": "openai", "alias_of": "gpt-5.6-sol"},
    }
    openai = {"gpt-5.6-sol": {"source": "openai"}}

    deprecated = mod.find_deprecated_models(current, {}, {}, {}, openai)

    assert deprecated == [], (
        "Generated aliases are managed with their base entries and must not "
        "be checked as independent upstream model names"
    )


class _AcceptUpTo:
    """Answer like ``answer_text`` up to the effort ``top``; refuse a higher one with HTTP 400."""

    def __init__(self, top: str) -> None:
        self.top = top

    def __call__(self, request: sse.Request) -> sse.Reply:
        """Refuse a ``reasoning_effort`` above ``top``, answer any other request with text."""
        effort = request.body.get("reasoning_effort")
        if effort in _LADDER and _LADDER.index(effort) > _LADDER.index(self.top):
            return sse.Reply(status=400, json_body={"error": {"message": "unsupported effort"}})
        return answer_text(request)


_LADDER = ("low", "medium", "high", "xhigh", "max")


def _probed(output: str) -> list[str]:
    """The model of every ``Testing <model>...`` line of a ``--verbose`` run."""
    return [
        line.split()[1].removesuffix("...") for line in output.splitlines() if "Testing " in line
    ]


@pytest.mark.parametrize("layout", ["marked", "legacy"])
def test_main_test_existing_skips_level_aliases(tmp_path: Path, layout: str) -> None:
    """``--test-existing`` must probe only base models, never level aliases.

    Both catalog layouts are inputs: the marked one (every ``-{level}`` alias
    carries ``alias_of``) and the legacy base + unmarked ``-xhigh`` pair.  A
    base stored at ``high`` whose probe reports ``xhigh`` is not a change.
    """
    if layout == "marked":
        initial = expanded_catalog("gpt-5.6-sol")
    else:
        initial = {
            "gpt-5.6-sol": entry(thinking="high"),
            "gpt-5.6-sol-xhigh": entry(thinking="xhigh"),
        }

    data, output, models = run_updater(
        tmp_path, initial, ["--test-existing", "--verbose"], answer=_AcceptUpTo("xhigh")
    )

    assert _probed(output) == ["gpt-5.6-sol"], output
    assert set(models) == {"gpt-5.6-sol"}
    assert "thinking=xhigh" in output
    assert "thinking changed" not in output
    assert data["gpt-5.6-sol"]["thinking"] == "high"
    for name in initial:
        assert data[name]["thinking"] == initial[name]["thinking"]


def test_main_reports_up_to_date_when_catalog_already_normalized(tmp_path: Path) -> None:
    """A fully-expanded catalog with no vendor changes must short-circuit."""
    initial = expanded_catalog("gpt-5.6-sol")

    data, output, models = run_updater(tmp_path, initial, [])

    assert "Everything is up to date!" in output
    assert models == []
    assert data == initial


def test_main_discovers_new_model_and_writes_level_aliases(tmp_path: Path) -> None:
    """Full main() flow: a newly-fetched model with thinking=high must land
    in MODEL_INFO.json together with its ``-low``/``-medium``/``-high``
    aliases (this exact flow produced only the bare entry before the fix).

    OpenAI lists ``gpt-6`` and OpenRouter its slug, priced and naming the
    efforts ``high``/``medium``/``low``.  The direct model's level is its
    probe's (the endpoint refuses ``xhigh`` and ``max``); the slug's probe
    is gated, and its ladder is the one the listing names.
    """
    listed = {
        "id": "openai/gpt-6",
        "context_length": 400_000,
        "pricing": {"prompt": "0.000005", "completion": "0.00003"},
        "reasoning": {"supported_efforts": ["high", "medium", "low"]},
    }

    data, _, models = run_updater(
        tmp_path,
        {},
        [],
        openrouter=[listed],
        openai=[{"id": "gpt-6"}],
        answer=_AcceptUpTo("high"),
    )

    assert "gpt-6" in models
    for base in ("gpt-6", "openrouter/openai/gpt-6"):
        assert base in data
        assert data[base]["thinking"] == "high"
        for level in ("low", "medium", "high"):
            alias = data[f"{base}-{level}"]
            assert alias["thinking"] == level
            assert alias["alias_of"] == base
        assert f"{base}-xhigh" not in data


def test_bundled_catalog_ships_gpt_5_6_sol_level_aliases() -> None:
    """The shipped MODEL_INFO.json must contain the per-level aliases.

    This pins the user-visible outcome: ``gpt-5.6-sol-high`` (and friends)
    are selectable model names in the bundled catalog.
    """
    data = json.loads(
        (Path(mod.PROJECT_ROOT) / "src" / "kiss" / "core" / "models" / "MODEL_INFO.json").read_text(
            encoding="utf-8"
        )
    )
    for level in ALL_LEVELS:
        name = f"gpt-5.6-sol-{level}"
        assert name in data, f"{name} missing from bundled catalog"
        assert data[name]["thinking"] == level
        assert data[name]["alias_of"] == "gpt-5.6-sol"
    # GPT-5.6 and the GPT-6 family also take ``max``, direct and through
    # OpenRouter; gpt-5.5 and the GPT ids on Bedrock stop at ``xhigh``.
    for base in ("gpt-5.6-sol", "gpt-6.3-astra", "openrouter/openai/gpt-6.3-astra"):
        assert (data[f"{base}-max"]["thinking"], data[f"{base}-max"]["alias_of"]) == ("max", base)
    for base in ("gpt-5.5", "openrouter/openai/gpt-5.5", "bedrock/us.openai.gpt-6-astra"):
        assert f"{base}-xhigh" in data and f"{base}-max" not in data
    assert not mod._has_thinking_normalization_changes(data), (
        "Bundled catalog must be fully normalized"
    )
    # OpenRouter delisted o3-mini-high; qwen3.7-max is a real upstream model
    # whose name likewise ends in a level suffix (``max``).
    assert "alias_of" not in data["openrouter/qwen/qwen3.7-max"], (
        "Real upstream level-suffixed models must not be marked as aliases"
    )

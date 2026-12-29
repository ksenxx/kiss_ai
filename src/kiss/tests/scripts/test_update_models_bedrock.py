# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests that ``update_models.py`` onboards Amazon Bedrock's Claude and OpenAI GPT ids.

``fetch_bedrock`` lists the Claude ids the configured region serves (the
``ON_DEMAND`` foundation ids plus the system-defined cross-region inference
profiles) and its OpenAI GPT inference profiles, and ``compute_changes``
mirrors each as a ``bedrock/<id>`` entry copied from its ``claude-*`` or
``gpt-*`` twin: same context and capabilities, prices scaled by the
Bedrock regional premium, and the twin's effort ladder.
``find_deprecated_models`` retires a ``bedrock/`` entry the region no
longer lists, but only when the listing succeeded.

The tests drive the production functions end-to-end on synthetic
listings; the one live test runs the real listing when AWS credentials are
in the environment.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kiss.core import config as config_module
from kiss.scripts import update_models
from kiss.scripts.update_models import (
    _add_bedrock_candidates,
    _assume_untested_capabilities,
    _probe_new_models,
    _readme_provider_category,
    _sync_bedrock_thinking,
    _thinking_scale_for,
    apply_updates_to_file,
    compute_changes,
    fetch_bedrock,
    find_deprecated_models,
    sync_readme_catalog,
)

_US_OPUS = "bedrock/us.anthropic.claude-opus-4-6-v1"
_GLOBAL_OPUS = "bedrock/global.anthropic.claude-opus-4-6-v1"
_US_HAIKU = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"
_US_SONNET_4 = "bedrock/us.anthropic.claude-sonnet-4-20250514-v1:0"
_US_CLAUDE_3 = "bedrock/us.anthropic.claude-3-haiku-20240307-v1:0"
_US_ASTRA = "bedrock/us.openai.gpt-6-astra"
_GLOBAL_ASTRA = "bedrock/global.openai.gpt-6-astra"
_US_NOVA = "bedrock/us.openai.gpt-9-nova"

_AWS_FIELDS = (
    "AWS_BEARER_TOKEN_BEDROCK",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_REGION",
)
_AWS_ENV = (
    *_AWS_FIELDS,
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_PROFILE",
)
# Snapshot of the developer's ambient AWS variables, taken at import: the
# autouse ``no_ambient_aws_credentials`` fixture (conftest.py) unsets them
# for every test, so the live test below puts this snapshot back.
_AMBIENT_AWS = {name: os.environ[name] for name in _AWS_ENV if name in os.environ}
_LIVE_CREDENTIALS = bool(_AMBIENT_AWS.get("AWS_BEARER_TOKEN_BEDROCK")) or bool(
    _AMBIENT_AWS.get("AWS_ACCESS_KEY_ID") and _AMBIENT_AWS.get("AWS_SECRET_ACCESS_KEY")
)


def _claude_entry(inp: float, out: float, thinking: str | None = None, **extra) -> dict:
    """Build a direct ``claude-*`` catalog entry as ``get_current_model_info`` returns it."""
    entry = {
        "context_length": 200000,
        "input_price_per_1M": inp,
        "output_price_per_1M": out,
        "fc": True,
        "emb": False,
        "gen": True,
        "thinking": thinking,
        "alias_of": None,
        "use_responses_api": False,
    }
    entry.update(extra)
    return entry


def _catalog_with_opus() -> dict[str, dict]:
    """A catalog holding Opus 4.6 at $5/$25 with its ``-low`` … ``-max`` aliases."""
    current = {"claude-opus-4-6": _claude_entry(5.0, 25.0, "high")}
    for level in ("low", "medium", "high", "max"):
        current[f"claude-opus-4-6-{level}"] = _claude_entry(
            5.0, 25.0, level, alias_of="claude-opus-4-6"
        )
    return current


def _catalog_with_astra() -> dict[str, dict]:
    """A catalog holding GPT-6 Astra at $10/$50 with its ``-low`` … ``-max`` aliases."""
    astra = {"context_length": 500000, "use_responses_api": True}
    current = {"gpt-6-astra": _claude_entry(10.0, 50.0, "high", **astra)}
    for level in ("low", "medium", "high", "xhigh", "max"):
        current[f"gpt-6-astra-{level}"] = _claude_entry(
            10.0, 50.0, level, alias_of="gpt-6-astra", **astra
        )
    return current


def _listing(*names: str) -> dict[str, dict]:
    """A ``fetch_bedrock`` result for *names*: Claude ids and OpenAI GPT ids."""
    from kiss.core.models.model_info import bedrock_claude_name, bedrock_openai_name

    listing = {}
    for name in names:
        gpt = bedrock_openai_name(name)
        direct = {"openai": gpt} if gpt else {"claude": bedrock_claude_name(name)}
        listing[name] = {"source": "bedrock", **direct}
    return listing


def _by_name(new_models: list[dict]) -> dict[str, dict]:
    """Index a ``new_models`` list by model name."""
    return {m["name"]: m for m in new_models}


def _changes(
    current: dict[str, dict], bedrock: dict[str, dict], openrouter: dict[str, dict] | None = None
) -> tuple[list[dict], list[dict]]:
    """Run the updater's Bedrock pipeline (candidates, then the thinking sync) on *bedrock*."""
    updates, new_models = compute_changes(
        current, openrouter or {}, {}, {}, {}, bedrock=bedrock
    )
    _sync_bedrock_thinking(bedrock, current, updates, new_models)
    return updates, new_models


def test_bedrock_ids_mirror_their_claude_twin() -> None:
    """A geographic profile pays 10% over the twin; a global one pays the twin's rate."""
    updates, new_models = _changes(_catalog_with_opus(), _listing(_US_OPUS, _GLOBAL_OPUS))
    assert updates == []
    by_name = _by_name(new_models)
    us, glob = by_name[_US_OPUS], by_name[_GLOBAL_OPUS]
    assert (us["input_price_per_1M"], us["output_price_per_1M"]) == (5.5, 27.5)
    assert (glob["input_price_per_1M"], glob["output_price_per_1M"]) == (5.0, 25.0)
    for entry in (us, glob):
        assert entry["context_length"] == 200000
        assert (entry["fc"], entry["emb"], entry["gen"]) == (True, False, True)
        assert entry["source"] == "bedrock"
        assert entry["needs_pricing"] is False
        # The twin's base stores "high"; its -max alias proves the real top.
        assert entry["thinking"] == "max"


def test_dated_id_resolves_to_the_undated_twin() -> None:
    """``...-20251001-v1:0`` is priced by ``claude-haiku-4-5`` when no dated entry exists."""
    current = {"claude-haiku-4-5": _claude_entry(1.0, 5.0)}
    _, new_models = _changes(current, _listing(_US_HAIKU))
    entry = _by_name(new_models)[_US_HAIKU]
    assert (entry["input_price_per_1M"], entry["output_price_per_1M"]) == (1.1, 5.5)
    assert entry["thinking"] is None


def test_openrouter_twin_prices_an_id_the_catalog_lacks() -> None:
    """Without a ``claude-*`` entry the OpenRouter twin supplies context and prices."""
    openrouter = {
        "openrouter/anthropic/claude-sonnet-4": {
            "context_length": 1000000,
            "input_price_per_1M": 3.0,
            "output_price_per_1M": 15.0,
        }
    }
    _, new_models = _changes({}, _listing(_US_SONNET_4), openrouter)
    entry = _by_name(new_models)[_US_SONNET_4]
    # Sonnet 4 predates the regional premium (factor 1.0); the 1M window is capped.
    assert (entry["input_price_per_1M"], entry["output_price_per_1M"]) == (3.0, 15.0)
    assert entry["context_length"] == 500000
    assert entry["needs_pricing"] is False
    assert entry["thinking"] is None


def test_unknown_claude_model_is_added_unpriced() -> None:
    """An id neither the catalog nor OpenRouter knows is flagged ``needs_pricing``."""
    _, new_models = _changes({}, _listing(_US_CLAUDE_3))
    entry = _by_name(new_models)[_US_CLAUDE_3]
    assert entry["needs_pricing"] is True
    assert (entry["input_price_per_1M"], entry["output_price_per_1M"]) == (0.0, 0.0)
    assert entry["context_length"] == 200000
    assert (entry["fc"], entry["emb"], entry["gen"]) == (True, False, True)


def test_gpt_ids_mirror_their_gpt_twin_on_the_openai_ladder(tmp_path: Path, monkeypatch) -> None:
    """A GPT profile copies its ``gpt-*`` twin: premium prices, ``-low`` … ``-xhigh`` aliases.

    The twin's ``use_responses_api`` flag stays behind: the Bedrock
    adapter has the one transport, whatever the entry says.  So does the
    twin's ``max``: the Bedrock ladder of a GPT id stops at ``xhigh``.
    """
    current = _catalog_with_astra()
    updates, new_models = _changes(current, _listing(_US_ASTRA, _GLOBAL_ASTRA))
    assert updates == []
    by_name = _by_name(new_models)
    us, glob = by_name[_US_ASTRA], by_name[_GLOBAL_ASTRA]
    assert (us["input_price_per_1M"], us["output_price_per_1M"]) == (11.0, 55.0)
    assert (glob["input_price_per_1M"], glob["output_price_per_1M"]) == (10.0, 50.0)
    for entry in (us, glob):
        assert (entry["openai"], entry["context_length"]) == ("gpt-6-astra", 500000)
        assert (entry["thinking"], entry["needs_pricing"]) == ("xhigh", False)
        assert "use_responses_api" not in entry

    target = tmp_path / "MODEL_INFO.json"
    target.write_text(json.dumps(current), encoding="utf-8")  # the catalog that was snapshotted
    monkeypatch.setattr(update_models, "MODEL_INFO_PATH", target)
    apply_updates_to_file([], new_models, [], current)
    data = json.loads(target.read_text(encoding="utf-8"))
    base = data[_US_ASTRA]
    assert base["thinking"] == "high" and "use_responses_api" not in base
    suffixes = {name.removeprefix(_US_ASTRA) for name in data if name.startswith(_US_ASTRA)}
    assert suffixes == {"", "-low", "-medium", "-high", "-xhigh"}
    assert data[f"{_US_ASTRA}-xhigh"] == {**base, "thinking": "xhigh", "alias_of": _US_ASTRA}


def test_gpt_id_without_a_twin_is_priced_by_openrouter_or_added_unpriced() -> None:
    """Without a ``gpt-*`` entry OpenRouter's OpenAI namespace prices the id, else nothing does."""
    openrouter = {
        "openrouter/openai/gpt-6-astra": {
            "context_length": 1050000,
            "input_price_per_1M": 10.0,
            "output_price_per_1M": 50.0,
        }
    }
    _, new_models = _changes({}, _listing(_US_ASTRA, _US_NOVA), openrouter)
    by_name = _by_name(new_models)
    astra, nova = by_name[_US_ASTRA], by_name[_US_NOVA]
    assert (astra["input_price_per_1M"], astra["output_price_per_1M"]) == (11.0, 55.0)
    assert (astra["context_length"], astra["needs_pricing"]) == (500000, False)
    # An OpenAI model nobody prices starts at OpenAI's default window, not Anthropic's.
    assert (nova["input_price_per_1M"], nova["output_price_per_1M"]) == (0.0, 0.0)
    assert (nova["context_length"], nova["needs_pricing"]) == (400000, True)


def test_existing_entry_follows_a_twin_price_change() -> None:
    """A ``bedrock/`` entry already in the catalog is repriced when its twin moves."""
    current = _catalog_with_opus()
    current[_US_OPUS] = _claude_entry(4.4, 22.0, "max")  # written when Opus cost $4/$20
    current[_GLOBAL_OPUS] = _claude_entry(5.0, 25.0, "max")  # already in step
    updates, new_models = _changes(current, _listing(_US_OPUS, _GLOBAL_OPUS))
    assert new_models == []
    assert updates == [
        {
            "name": _US_OPUS,
            "changes": {"input_price_per_1M": 5.5, "output_price_per_1M": 27.5},
            "source": "bedrock",
        }
    ]


def test_mirrors_follow_a_twin_repaired_or_retested_in_the_same_run() -> None:
    """Both mirrors copy the twin as this run leaves it, not the snapshot it started from.

    The twin's zero price and context are repaired from OpenRouter in the same
    ``compute_changes`` pass.  The pass ``main`` runs after the probes and retests then picks
    up a retested ``fc``, and the probed ``fc`` of a twin that is itself new this run,
    without leaving a second record behind.
    """
    current = {
        "claude-opus-4-6": _claude_entry(0.0, 0.0, context_length=0),
        _GLOBAL_OPUS: _claude_entry(0.0, 0.0, context_length=0),
    }
    openrouter = {
        "openrouter/anthropic/claude-opus-4.6": {
            "context_length": 300000,
            "input_price_per_1M": 7.0,
            "output_price_per_1M": 35.0,
        }
    }
    bedrock = _listing(_US_OPUS, _GLOBAL_OPUS, _US_HAIKU)
    # The Anthropic listing: a twin new this run.
    listed: dict[str, dict] = {"claude-haiku-4-5-20251001": {}}
    updates, new_models = compute_changes(current, openrouter, {}, listed, {}, bedrock=bedrock)
    repaired = {"context_length": 300000, "input_price_per_1M": 7.0, "output_price_per_1M": 35.0}
    changes = {upd["name"]: upd["changes"] for upd in updates}
    assert changes == {"claude-opus-4-6": repaired, _GLOBAL_OPUS: repaired}
    us_opus = _by_name(new_models)[_US_OPUS]
    assert {field: us_opus[field] for field in repaired} == {
        "context_length": 300000,
        "input_price_per_1M": 7.7,
        "output_price_per_1M": 38.5,
    }

    changes["claude-opus-4-6"]["fc"] = False  # what a retest of the twin records
    _by_name(new_models)["claude-haiku-4-5-20251001"]["fc"] = False  # and a probe of a new one
    _add_bedrock_candidates(bedrock, current, openrouter, updates, new_models)
    assert len(updates) == 2
    assert {upd["name"]: upd["changes"] for upd in updates} == {
        "claude-opus-4-6": {**repaired, "fc": False},
        _GLOBAL_OPUS: {**repaired, "fc": False},
    }
    mirrors = [(nm["name"], nm["fc"]) for nm in new_models if nm["source"] == "bedrock"]
    assert mirrors == [(_US_HAIKU, False), (_US_OPUS, False)]


def test_existing_entry_without_a_twin_is_left_alone() -> None:
    """A hand-priced entry of an unknown Claude model keeps its prices."""
    current = {_US_CLAUDE_3: _claude_entry(0.25, 1.25)}
    updates: list[dict] = []
    new_models: list[dict] = []
    _add_bedrock_candidates(_listing(_US_CLAUDE_3), current, {}, updates, new_models)
    assert updates == [] and new_models == []


def test_bedrock_entries_skip_the_openrouter_repricing_pass() -> None:
    """An unpriced ``bedrock/`` entry is not repriced from OpenRouter like a ``claude-*`` one."""
    current = {_US_CLAUDE_3: _claude_entry(0.0, 0.0)}
    openrouter = {
        "openrouter/anthropic/claude-3-haiku": {
            "context_length": 200000,
            "input_price_per_1M": 0.25,
            "output_price_per_1M": 1.25,
        }
    }
    updates, _ = compute_changes(current, openrouter, {}, {}, {})
    assert updates == []


def test_mirror_window_and_bases_ignore_what_the_twin_cannot_give() -> None:
    """A twin listed without a window (0) gives none, and a legacy ``-xhigh`` row is no base.

    The mirror wrote the twin's 0 over its own window, and a new one got 0 instead of the
    vendor default; every mirror pass took an unmarked ``-xhigh`` sibling for a base model.
    """
    current = {
        "claude-opus-4-6": _claude_entry(5.0, 25.0, context_length=0),
        _US_OPUS: _claude_entry(5.5, 27.5, context_length=300000),
    }
    updates: list[dict] = []
    new_models: list[dict] = []
    _add_bedrock_candidates(_listing(_US_OPUS, _GLOBAL_OPUS), current, {}, updates, new_models)
    assert updates == []
    default = update_models._DEFAULT_CONTEXT_LENGTH_BY_SOURCE["anthropic"]
    assert _by_name(new_models)[_GLOBAL_OPUS]["context_length"] == default

    # A twin that prices nothing usable (OpenRouter's listing has no sheet for it, or the
    # regional premium lifts it past the loader's ceiling) leaves the mirror's prices alone,
    # while its window still counts.
    router_name, mirror = "openrouter/openai/gpt-7", "bedrock/us.openai.gpt-7"
    unpriced = {**update_models._UNPRICED, "context_length": 32768}
    too_dear = {"input_price_per_1M": 1e12, "output_price_per_1M": 1.0, "context_length": 32768}
    for twin in (unpriced, too_dear):
        current = {mirror: _claude_entry(5.5, 33.0, context_length=16384)}
        updates = []
        _add_bedrock_candidates(_listing(mirror), current, {router_name: twin}, updates, [])
        assert updates == [
            {"name": mirror, "changes": {"context_length": 32768}, "source": "bedrock"}
        ]
    # A direct twin admitted in this run without a price (``needs_pricing`` at $0) has no
    # sheet either: the paid mirror, an estimate marked as one, kept neither its prices
    # nor its marker.
    marked = update_models._estimate_comment("gpt-6")
    current = {mirror: {**_claude_entry(5.5, 33.0, context_length=16384), "comment": marked}}
    waiting = {"name": "gpt-7", **_claude_entry(0.0, 0.0, context_length=32768)}
    updates = []
    new_models = [{**waiting, "needs_pricing": True}]
    _add_bedrock_candidates(_listing(mirror), current, {}, updates, new_models)
    assert updates == [{"name": mirror, "changes": {"context_length": 32768}, "source": "bedrock"}]
    router = {router_name: _claude_entry(5.0, 30.0, context_length=16384)}
    updates, _ = update_models.compute_changes(router, {router_name: unpriced}, {}, {}, {})
    assert updates == [
        {"name": router_name, "changes": {"context_length": 32768}, "source": "openrouter"}
    ]
    same_window = {router_name: {**unpriced, "context_length": 16384}}
    assert update_models.compute_changes(router, same_window, {}, {}, {})[0] == []

    legacy: dict[str, dict] = {
        "openrouter/anthropic/claude-x": {},
        "openrouter/anthropic/claude-x-xhigh": {},
    }
    bases = update_models._mirror_bases("openrouter/anthropic/", legacy, [])
    assert bases == ["openrouter/anthropic/claude-x"]


def test_a_paid_mirror_keeps_its_prices_while_its_twin_waits_for_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run after run, a paid mirror is not repriced at the $0 of a twin that has no sheet yet.

    OpenAI lists ``gpt-7`` before OpenRouter prices it: the first run writes the direct
    entry at $0 / $0 ("NEW: needs pricing") and leaves the paid mirror alone.  The next run
    reads that entry back without its ``needs_pricing`` flag, took its $0 for a price sheet
    and wrote $0 / $0 over the mirror, so a call of 100K in + 10K out cost $0 instead of
    $0.88 until OpenRouter listed the model.  Once it does, both entries follow its sheet.
    """
    mirror = "bedrock/us.openai.gpt-7"
    paid = {"input_price_per_1M": 5.5, "output_price_per_1M": 33.0}
    flags = {"context_length": 400000, "fc": True, "emb": False, "gen": True}
    target = tmp_path / "MODEL_INFO.json"
    target.write_text(json.dumps({mirror: {**flags, **paid}}), encoding="utf-8")
    monkeypatch.setattr(update_models, "MODEL_INFO_PATH", target)
    sheet = {"context_length": 400000, "input_price_per_1M": 6.0, "output_price_per_1M": 36.0}
    listed = {"openrouter/openai/gpt-7": sheet}
    runs: tuple[tuple[dict[str, dict], tuple[float, float], tuple[float, float]], ...] = (
        ({}, (0.0, 0.0), (5.5, 33.0)),
        ({}, (0.0, 0.0), (5.5, 33.0)),
        (listed, (6.0, 36.0), (6.6, 39.6)),
    )
    for openrouter, direct_prices, mirror_prices in runs:
        current = update_models.get_current_model_info()
        updates, new_models = compute_changes(
            current, openrouter, {}, {}, {"gpt-7": {}}, bedrock=_listing(mirror)
        )
        apply_updates_to_file(updates, new_models, [], current)
        data = json.loads(target.read_text(encoding="utf-8"))
        stored = {
            name: (data[name]["input_price_per_1M"], data[name]["output_price_per_1M"])
            for name in ("gpt-7", mirror)
        }
        assert stored == {"gpt-7": direct_prices, mirror: mirror_prices}


def test_a_garbled_vendor_listing_retires_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A vendor listing that is no listing raises instead of reading as one that lists nothing.

    An error object, a document without its row list, or a row that names no model
    read as an empty (or partial) listing, which retired every model it did not name.
    """
    from kiss.tests.scripts.test_update_models_responses_api import _http_status_server

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    garbled: tuple[dict[str, object], ...] = (
        {"error": {"type": "overloaded_error"}, "data": [{"id": "claude-opus-4-6"}]},
        {},
        {"data": [{"id": "claude-opus-4-6"}, {"id": " "}]},
        {"data": ["claude-opus-4-6"]},
    )
    for document in garbled:
        with _http_status_server(404, {"/listing": (200, json.dumps(document).encode())}) as url:
            monkeypatch.setattr(update_models, "ANTHROPIC_MODELS_URL", url + "/listing")
            with pytest.raises(ValueError, match="the listing"):
                update_models.fetch_anthropic()
    listed = {"data": [{"id": "claude-opus-4-6"}, {"id": "gpt-x"}], "has_more": False}
    with _http_status_server(404, {"/listing": (200, json.dumps(listed).encode())}) as url:
        monkeypatch.setattr(update_models, "ANTHROPIC_MODELS_URL", url + "/listing")
        assert update_models.fetch_anthropic() == {"claude-opus-4-6": {"source": "anthropic"}}
    assert update_models._openrouter_rows({}) == []


def test_deprecation_needs_a_successful_listing() -> None:
    """An entry missing from a non-empty listing is retired; an empty listing retires nothing."""
    current = {_US_OPUS: _claude_entry(5.5, 27.5), _GLOBAL_OPUS: _claude_entry(5.0, 25.0)}
    current[f"{_US_OPUS}-max"] = _claude_entry(5.5, 27.5, "max", alias_of=_US_OPUS)
    assert find_deprecated_models(current, {}, {}, {}, {}, bedrock={}) == []
    assert find_deprecated_models(current, {}, {}, {}, {}) == []
    deprecated = find_deprecated_models(current, {}, {}, {}, {}, bedrock=_listing(_GLOBAL_OPUS))
    assert deprecated == [{"name": _US_OPUS, "reason": "not listed by Bedrock in this region"}]


@pytest.mark.parametrize(
    ("name", "scale"),
    [
        (_US_OPUS, ("low", "medium", "high", "max")),
        ("bedrock/global.anthropic.claude-opus-4-5-20251101-v1:0", ("low", "medium", "high")),
        ("bedrock/us.anthropic.claude-fable-5-1", ("low", "medium", "high", "xhigh", "max")),
        ("bedrock/amazon.nova-pro-v1:0", ("low", "medium", "high", "xhigh", "max")),
        (_US_ASTRA, ("low", "medium", "high", "xhigh")),
    ],
)
def test_bedrock_names_use_the_effort_ladder_of_their_model(
    name: str, scale: tuple[str, ...]
) -> None:
    """The ladder is the one of the model behind the id: a Claude model's, or OpenAI's for a GPT."""
    assert _thinking_scale_for(name) == scale


def test_mirror_candidates_are_neither_probed_nor_reset() -> None:
    """Neither the live probe nor ``--skip-test`` touches a ``bedrock/`` candidate."""
    _, new_models = _changes(_catalog_with_opus(), _listing(_US_OPUS))
    before = [dict(nm) for nm in new_models]
    assert _probe_new_models(new_models) == before
    _assume_untested_capabilities(new_models)
    assert new_models == before


def test_apply_writes_entries_with_effort_aliases(tmp_path: Path, monkeypatch) -> None:
    """The written entry carries ``-low`` … ``-max`` siblings on the Anthropic ladder."""
    target = tmp_path / "MODEL_INFO.json"
    current = _catalog_with_opus()
    target.write_text(
        json.dumps(
            {
                k: {f: v for f, v in e.items() if v is not None and f != "use_responses_api"}
                for k, e in current.items()
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(update_models, "MODEL_INFO_PATH", target)
    _, new_models = _changes(current, _listing(_US_OPUS))
    apply_updates_to_file([], new_models, [], current)
    data = json.loads(target.read_text(encoding="utf-8"))
    base = data[_US_OPUS]
    assert base["thinking"] == "high"
    assert (base["input_price_per_1M"], base["output_price_per_1M"]) == (5.5, 27.5)
    assert base["comment"] == "NEW"
    for level in ("low", "medium", "high", "max"):
        sibling = data[f"{_US_OPUS}-{level}"]
        assert sibling["alias_of"] == _US_OPUS
        assert sibling["thinking"] == level
        assert sibling["input_price_per_1M"] == 5.5
    assert f"{_US_OPUS}-xhigh" not in data

    # Retiring the base removes its aliases with it.
    apply_updates_to_file([], [], [{"name": _US_OPUS, "reason": "gone"}], current)
    data = json.loads(target.read_text(encoding="utf-8"))
    assert not any(name.startswith(_US_OPUS) for name in data)


def test_docs_sync_counts_bedrock_as_its_own_category(tmp_path: Path) -> None:
    """``bedrock/`` entries fill the "Amazon Bedrock" row and list of MODELS.md."""
    assert _readme_provider_category(_US_OPUS) == "Amazon Bedrock (`bedrock/*`)"
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(
        json.dumps(
            {
                "claude-opus-4-6": {
                    "context_length": 1,
                    "input_price_per_1M": 1,
                    "output_price_per_1M": 1,
                    "fc": True,
                    "emb": False,
                    "gen": True,
                },
                _US_OPUS: {
                    "context_length": 1,
                    "input_price_per_1M": 1,
                    "output_price_per_1M": 1,
                    "fc": True,
                    "emb": False,
                    "gen": True,
                },
                _GLOBAL_OPUS: {
                    "context_length": 1,
                    "input_price_per_1M": 1,
                    "output_price_per_1M": 1,
                    "fc": True,
                    "emb": False,
                    "gen": True,
                },
            }
        ),
        encoding="utf-8",
    )
    doc = tmp_path / "MODELS.md"
    header = "<summary><strong>Amazon Bedrock (bedrock/*) ({})</strong></summary>"
    doc.write_text(
        "| Anthropic | 0 |\n| Amazon Bedrock (`bedrock/*`) | 0 |\n\n"
        f"<details>\n{header.format(0)}\n\n</details>\n",
        encoding="utf-8",
    )
    assert sync_readme_catalog(doc, catalog) is True
    text = doc.read_text(encoding="utf-8")
    assert "| Anthropic | 1 |" in text
    assert "| Amazon Bedrock (`bedrock/*`) | 2 |" in text
    assert f"{header.format(2)}\n\n- `{_GLOBAL_OPUS}`\n- `{_US_OPUS}`\n" in text


def test_fetch_is_skipped_without_credentials(monkeypatch, tmp_path: Path, capsys) -> None:
    """No token, key pair or ambient source: the listing is skipped, nothing retired."""
    for field in _AWS_FIELDS:
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, field, "")
    for var in _AWS_ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    assert fetch_bedrock(verbose=True) == {}
    assert "skipping Bedrock" in capsys.readouterr().out


def _use_local_bedrock(monkeypatch: pytest.MonkeyPatch, endpoint: str) -> None:
    """Send boto3's Bedrock control-plane calls to *endpoint*.

    botocore skips a configured endpoint URL when
    ``AWS_IGNORE_CONFIGURED_ENDPOINT_URLS`` is true, so it is set false.
    """
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK", endpoint)
    monkeypatch.setenv("AWS_IGNORE_CONFIGURED_ENDPOINT_URLS", "false")


def test_fetch_lists_gpt_profiles_beside_claude_ones(monkeypatch, capsys) -> None:
    """boto3 against a local control plane: active Claude and closed-weight GPT profiles only."""
    from kiss.tests.scripts.test_update_models_responses_api import _http_status_server

    profiles = [
        {"inferenceProfileId": _US_OPUS[len("bedrock/") :], "status": "ACTIVE"},
        {"inferenceProfileId": _US_ASTRA[len("bedrock/") :], "status": "ACTIVE"},
        {"inferenceProfileId": _GLOBAL_ASTRA[len("bedrock/") :]},
        {"inferenceProfileId": "us.openai.gpt-6-sol", "status": "INACTIVE"},
        {"inferenceProfileId": "us.openai.gpt-oss-120b-1:0", "status": "ACTIVE"},
        {"inferenceProfileId": "us.amazon.nova-pro-v1:0", "status": "ACTIVE"},
    ]
    replies = {
        "/foundation-models?byProvider=Anthropic": (200, b'{"modelSummaries": []}'),
        "/inference-profiles?type=SYSTEM_DEFINED&maxResults=1000": (
            200,
            json.dumps({"inferenceProfileSummaries": profiles}).encode(),
        ),
    }
    key_pair = {
        "AWS_ACCESS_KEY_ID": "AKIAIOSFODNN7EXAMPLE",
        "AWS_SECRET_ACCESS_KEY": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    }
    for field in _AWS_FIELDS:
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, field, key_pair.get(field, ""))
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    with _http_status_server(404, replies) as endpoint:
        _use_local_bedrock(monkeypatch, endpoint)
        listing = fetch_bedrock(verbose=True)
    assert listing == _listing(_US_OPUS, _US_ASTRA, _GLOBAL_ASTRA)
    assert "Found 1 Claude ids and 2 OpenAI GPT ids" in capsys.readouterr().out

    # A profile page that is an error document is no empty page: the whole listing is
    # given up (it retires nothing) instead of reading as the foundation models alone.
    replies["/inference-profiles?type=SYSTEM_DEFINED&maxResults=1000"] = (
        200,
        b'{"error": {"message": "upstream failed"}}',
    )
    with _http_status_server(404, replies) as endpoint:
        _use_local_bedrock(monkeypatch, endpoint)
        assert fetch_bedrock(verbose=True) == {}
    assert "no 'inferenceProfileSummaries' list), skipping Bedrock" in capsys.readouterr().out


def test_bad_credentials_skip_the_listing_without_raising(monkeypatch, capsys) -> None:
    """A rejected listing (bogus key pair) is reported and yields an empty result.

    A local control plane answers as AWS answers an unknown key pair (HTTP 403).
    """
    from kiss.tests.scripts.test_update_models_responses_api import _http_status_server

    for field in _AWS_FIELDS:
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, field, "")
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "AWS_ACCESS_KEY_ID", "AKIAIOSFODNN7EXAMPLE")
    monkeypatch.setattr(
        config_module.DEFAULT_CONFIG,
        "AWS_SECRET_ACCESS_KEY",
        "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    )
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "AWS_REGION", "us-east-1")
    listing = "/foundation-models?byProvider=Anthropic"
    refusal = b'{"__type": "UnrecognizedClientException", "message": "invalid token"}'
    seen: list[str] = []
    with _http_status_server(404, {listing: (403, refusal)}, seen) as endpoint:
        _use_local_bedrock(monkeypatch, endpoint)
        assert fetch_bedrock() == {}
    assert seen == [listing]
    out = capsys.readouterr().out
    assert "Bedrock listing failed (An error occurred (UnrecognizedClientException)" in out
    # A client that cannot even be built (invalid region) is skipped the same way.
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "AWS_REGION", "bad region")
    assert fetch_bedrock() == {}
    assert "Bedrock listing failed" in capsys.readouterr().out


def test_twin_discovered_in_the_same_run_hands_over_its_probed_level() -> None:
    """A Bedrock id of a Claude model that is itself new this run gets the probed level.

    ``compute_changes`` cannot know the level yet (the twin is not in the
    catalog); the probe settles it on the twin's candidate, and the sync
    after the probes copies it to the mirror.
    """
    openrouter = {
        "openrouter/anthropic/claude-opus-4.6": {
            "context_length": 200000,
            "input_price_per_1M": 5.0,
            "output_price_per_1M": 25.0,
        }
    }
    bedrock = _listing(_GLOBAL_OPUS)
    updates, new_models = compute_changes(
        {}, openrouter, {}, {"claude-opus-4-6": {"source": "anthropic"}}, {}, bedrock=bedrock
    )
    by_name = _by_name(new_models)
    assert by_name[_GLOBAL_OPUS]["thinking"] is None
    by_name["claude-opus-4-6"]["thinking"] = "max"  # what the live probe records
    _sync_bedrock_thinking(bedrock, {}, updates, new_models)
    assert by_name[_GLOBAL_OPUS]["thinking"] == "max"


def test_existing_entry_follows_the_twin_level(tmp_path: Path, monkeypatch) -> None:
    """An existing Bedrock entry whose effort level differs from its twin's is resynced.

    Covers both a retest that changed the twin this run (the level comes
    from the update record) and a stored difference from an earlier run
    (the level comes from the twin's aliases); ``--test-existing`` never
    probes the Bedrock entry itself, so its aliases are never wiped.
    """
    current = _catalog_with_opus()
    current[_US_OPUS] = _claude_entry(5.5, 27.5)  # written before the twin had a level
    bedrock = _listing(_US_OPUS)
    updates, new_models = _changes(current, bedrock)
    assert new_models == []
    assert updates == [{"name": _US_OPUS, "changes": {"thinking": "max"}, "source": "bedrock"}]

    # The twin's retest lowered it this run: the mirror follows the retest, not the disk.
    updates = [{"name": "claude-opus-4-6", "changes": {"thinking": "high"}, "source": "retest"}]
    _sync_bedrock_thinking(bedrock, current, updates, [])
    assert updates[1] == {"name": _US_OPUS, "changes": {"thinking": "high"}, "source": "bedrock"}

    # Already in step: nothing to update.
    current[f"{_US_OPUS}-max"] = _claude_entry(5.5, 27.5, "max", alias_of=_US_OPUS)
    current[_US_OPUS]["thinking"] = "high"
    assert _changes(current, bedrock) == ([], [])

    # Nor for a listed id that is neither in the catalog nor a candidate of this run.
    updates = []
    _sync_bedrock_thinking(_listing(_GLOBAL_OPUS), current, updates, [])
    assert updates == []

    # Applying the resync materializes the siblings on disk.
    target = tmp_path / "MODEL_INFO.json"
    on_disk = {_US_OPUS: {k: v for k, v in _claude_entry(5.5, 27.5).items() if v is not None}}
    on_disk[_US_OPUS].pop("use_responses_api")
    target.write_text(json.dumps(on_disk), encoding="utf-8")
    monkeypatch.setattr(update_models, "MODEL_INFO_PATH", target)
    update = {"name": _US_OPUS, "changes": {"thinking": "max"}, "source": "bedrock"}
    # The snapshot is the file's: one with another level reads as a concurrent republish.
    apply_updates_to_file([update], [], [], update_models.get_current_model_info())
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data[_US_OPUS]["thinking"] == "high"
    assert {data[f"{_US_OPUS}-{lvl}"]["thinking"] for lvl in ("low", "medium", "high", "max")} == {
        "low",
        "medium",
        "high",
        "max",
    }


def _profiles_reply(*names: str) -> dict[str, tuple[int, bytes]]:
    """Loopback Bedrock control-plane replies that list the inference profiles *names*."""
    profiles = [{"inferenceProfileId": name[len("bedrock/") :]} for name in names]
    return {
        "/foundation-models?byProvider=Anthropic": (200, b'{"modelSummaries": []}'),
        "/inference-profiles?type=SYSTEM_DEFINED&maxResults=1000": (
            200,
            json.dumps({"inferenceProfileSummaries": profiles}).encode(),
        ),
    }


def _run_updater(
    tmp_path: Path, target: Path, child: str, replies: dict, *args: str, anthropic: bool = False
) -> str:
    """Run the real updater ``child`` on *target* against one loopback endpoint; return stdout.

    boto3 (and, with *anthropic*, the Anthropic SDK under a dummy key) sends its calls
    to the endpoint, which answers *replies* and 404 to everything else.
    """
    import subprocess
    import sys

    from kiss.tests.scripts.test_update_models_responses_api import (
        _http_status_server,
        _keyless_env,
    )

    with _http_status_server(404, replies) as endpoint:
        child_env = {
            **_keyless_env(tmp_path / "home", target),
            "AWS_ACCESS_KEY_ID": "AKIAIOSFODNN7EXAMPLE",
            "AWS_SECRET_ACCESS_KEY": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            "AWS_REGION": "us-east-1",
            "AWS_ENDPOINT_URL_BEDROCK": endpoint,
            "AWS_IGNORE_CONFIGURED_ENDPOINT_URLS": "false",
            "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "credentials"),
            "AWS_CONFIG_FILE": str(tmp_path / "config"),
        }
        if anthropic:
            child_env.update(ANTHROPIC_API_KEY="sk-ant-test", ANTHROPIC_BASE_URL=endpoint)
        command = [sys.executable, "-c", child, "--model-info", str(target), *args, endpoint]
        done = subprocess.run(
            command, env=child_env, check=True, timeout=300, capture_output=True, text=True
        )
    return done.stdout


def test_main_repairs_a_thinking_only_drift(tmp_path: Path) -> None:
    """A run with nothing else to do still gives a level-less Bedrock entry its twin's aliases.

    ``main()`` short-circuits with "Everything is up to date!" when no
    update, new model or retirement is pending, so a thinking-only drift
    must count as an update already at change computation, not only in
    the post-probe sync.  The real updater loads the catalog file and
    lists Bedrock through boto3 against a loopback endpoint.
    """
    from kiss.tests.scripts.test_update_models_responses_api import _RETEST_CHILD

    on_disk = {
        k: {f: v for f, v in e.items() if v is not None and f != "use_responses_api"}
        for k, e in _catalog_with_opus().items()
    }
    on_disk[_US_OPUS] = {
        "context_length": 200000,
        "input_price_per_1M": 5.5,
        "output_price_per_1M": 27.5,
        "fc": True,
        "emb": False,
        "gen": True,
    }
    target = tmp_path / "MODEL_INFO.json"
    target.write_text(json.dumps(on_disk, indent=2) + "\n", encoding="utf-8")
    replies = {"/listing": (200, b'{"data": []}'), **_profiles_reply(_US_OPUS)}
    out = _run_updater(tmp_path, target, _RETEST_CHILD, replies)
    assert "Everything is up to date!" not in out
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data[_US_OPUS]["thinking"] == "high"
    assert data[f"{_US_OPUS}-max"]["alias_of"] == _US_OPUS


@pytest.mark.parametrize("retired", [False, True])
def test_main_carries_a_retested_twin_to_its_mirror_in_the_same_run(
    tmp_path: Path, retired: bool
) -> None:
    """The real updater: a retest that clears the twin's flags clears its mirror's in that run.

    boto3 and the Anthropic SDK talk to one loopback endpoint, which lists the Bedrock
    profile of Opus 4.6 and answers 404 to everything else: the twin's probes.  A twin
    the Anthropic listing no longer names is retired in that run and is no twin any more:
    the final mirror passes read the catalog as the retirements leave it, so the still
    listed mirror keeps its own (drifted) price instead of the retired twin's.
    """
    from kiss.tests.scripts.test_update_models_responses_api import _retest_child

    twin = {
        "context_length": 200000,
        "input_price_per_1M": 5.0,
        "output_price_per_1M": 25.0,
        "fc": True,
        "emb": False,
        "gen": True,
    }
    mirror = {**twin, "input_price_per_1M": 6.0 if retired else 5.5, "output_price_per_1M": 27.5}
    catalog = {"claude-opus-4-6": twin, _US_OPUS: mirror}
    anthropic = [{"id": "claude-opus-4-7"}] if retired else []
    target = tmp_path / "MODEL_INFO.json"
    target.write_text(json.dumps(catalog), encoding="utf-8")
    replies = {
        "/listing": (200, json.dumps({"data": anthropic}).encode()),
        **_profiles_reply(_US_OPUS),
    }
    child = _retest_child('mod.ANTHROPIC_MODELS_URL = endpoint + "/listing"')
    _run_updater(tmp_path, target, child, replies, "--test-existing", anthropic=True)
    written = json.loads(target.read_text(encoding="utf-8"))
    if retired:
        assert "claude-opus-4-6" not in written
        assert written[_US_OPUS] == mirror
        return
    cleared = {"fc": False, "gen": False}
    assert written == {name: {**entry, **cleared} for name, entry in catalog.items()}


@pytest.mark.live_api
@pytest.mark.skipif(not _LIVE_CREDENTIALS, reason="no Bedrock credentials in the environment")
def test_live_listing_returns_claude_profiles(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real listing yields ``bedrock/`` Claude and GPT ids, cross-region profiles among them.

    Credentials whose IAM policy lacks ``bedrock:ListFoundationModels`` make
    ``fetch_bedrock`` warn and return ``{}`` (its documented behaviour, covered
    by the offline tests); that environment cannot exercise the live listing,
    so the test skips rather than fail.
    """
    for name, value in _AMBIENT_AWS.items():
        monkeypatch.setenv(name, value)
    listing = fetch_bedrock(verbose=True)
    if not listing and "AccessDeniedException" in capsys.readouterr().out:
        pytest.skip("Bedrock credentials are not authorized to list foundation models")
    assert listing
    for name, info in listing.items():
        assert name.startswith("bedrock/")
        assert info == _listing(name)[name]
        assert (info.get("claude") or info["openai"]).startswith(("claude-", "gpt-"))
    assert any(
        name.startswith(("bedrock/us.", "bedrock/global.", "bedrock/eu.")) for name in listing
    )

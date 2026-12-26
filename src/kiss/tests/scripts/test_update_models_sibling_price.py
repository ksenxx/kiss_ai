# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A new vendor model without a price of its own is priced as its nearest sibling.

The Gemini, Anthropic and OpenAI listings carry no prices: ``update_models.py``
takes them from the model's OpenRouter twin.  A model whose twin is missing
or unpriced used to enter the catalog at $0 / $0 (``"NEW: needs pricing"``),
so every call on it was shown, and budgeted, as free.  On 2026-11-25 that
added ``gpt-6.2-astra-healthcare``, ``gpt-6.2-sol-healthcare``,
``gpt-6-astra-healthcare`` and ``gpt-6.1-sol-healthcare`` at $0; the prices
OpenAI published for them were those of ``gpt-6.2-astra``, ``gpt-6.2-sol``,
``gpt-6-astra`` and ``gpt-6.1-sol``.

Such a model now takes the prices of the nearest priced catalog entry its
name extends, under the comment ``"NEW: needs pricing (priced as <sibling>)"``,
until its twin publishes a price.

The tests drive the production ``get_current_model_info`` /
``compute_changes`` / ``apply_updates_to_file`` pipeline with synthetic
vendor listings and a catalog file in a temp directory (the module's
``MODEL_INFO_PATH`` points at it, as ``--model-info`` makes it).
"""

import json
from pathlib import Path
from typing import Any

import pytest

import kiss.scripts.update_models as mod

_OPENAI_CONTEXT = mod._DEFAULT_CONTEXT_LENGTH_BY_SOURCE["openai"]
_SOL_TIERS = [{"min_prompt_tokens": 272000, "input_price_per_1M": 4.0, "output_price_per_1M": 15.0}]


def _entry(inp: float, out: float, **extra: Any) -> dict[str, Any]:
    """Return a catalog entry of a chat model priced ``inp`` / ``out`` plus ``extra`` fields."""
    return {
        "context_length": 500000,
        "input_price_per_1M": inp,
        "output_price_per_1M": out,
        "fc": True,
        "emb": False,
        "gen": True,
        "comment": "NEW",
        **extra,
    }


_HEALTHCARE_BASES: dict[str, dict[str, Any]] = {
    "gpt-6.2-astra": _entry(8.0, 40.0),
    "gpt-6.2-sol": _entry(2.0, 10.0, cache_read_price_per_1M=0.2, prompt_tiers=_SOL_TIERS),
    "gpt-6-astra": _entry(
        10.0, 50.0, audio_input_price_per_1M=32.0, audio_output_price_per_1M=64.0
    ),
    "gpt-6.1-sol": _entry(2.5, 12.5, image_output_price_per_1M=30.0, cache_write_price_per_1M=3.0),
}
_HEALTHCARE_LISTING = {f"{base}-healthcare": {"source": "openai"} for base in _HEALTHCARE_BASES}


def _use_catalog(monkeypatch: pytest.MonkeyPatch, path: Path, entries: dict[str, dict]) -> None:
    """Write ``entries`` to ``path`` and make it the catalog the updater reads and writes."""
    path.write_text(json.dumps(entries, indent=2) + "\n")
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", path)


def _run(
    *,
    openrouter: dict[str, dict] | None = None,
    gemini: dict[str, dict] | None = None,
    anthropic: dict[str, dict] | None = None,
    openai: dict[str, dict] | None = None,
    bedrock: dict[str, dict] | None = None,
    thinking: str | None = None,
) -> tuple[list[dict], list[dict], dict[str, dict]]:
    """Run one ``--skip-test`` update of the temp catalog on the given listings.

    Args:
        openrouter: The OpenRouter listing (:func:`fetch_openrouter`'s shape).
        gemini: The Gemini listing.
        anthropic: The Anthropic listing.
        openai: The OpenAI listing.
        bedrock: The Amazon Bedrock listing (:func:`fetch_bedrock`'s shape).
        thinking: The effort level a live probe would have found for the
            new models (``_probe_new_models`` stores it the same way).

    Returns:
        The updates, the new-model candidates and the catalog as written.
    """
    current = mod.get_current_model_info()
    updates, new_models = mod.compute_changes(
        current, openrouter or {}, gemini or {}, anthropic or {}, openai or {}, bedrock=bedrock
    )
    new_models = mod._assume_untested_capabilities(new_models)
    for candidate in new_models:
        candidate["thinking"] = thinking
    mod.apply_updates_to_file(updates, new_models, [], current)
    return updates, new_models, json.loads(mod.MODEL_INFO_PATH.read_text())


def _twin(inp: float, out: float, **extra: Any) -> dict[str, Any]:
    """Return one OpenRouter listing entry priced ``inp`` / ``out``."""
    return {
        "context_length": _OPENAI_CONTEXT,
        "input_price_per_1M": inp,
        "output_price_per_1M": out,
        "source": "openrouter",
        **extra,
    }


def _price_fields(entry: dict[str, Any]) -> dict[str, Any]:
    """Return every price field ``entry`` stores."""
    return {
        field: value
        for field, value in entry.items()
        if field.endswith("_price_per_1M") or field == "prompt_tiers"
    }


def test_healthcare_models_are_priced_as_their_base_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The four models added at $0 on 2026-11-25 take their bases' whole price sheets."""
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", _HEALTHCARE_BASES)
    # The copied tiers are the new entry's own: editing one does not edit the base's.
    current = mod.get_current_model_info()
    _, proposed = mod.compute_changes(current, {}, {}, {}, _HEALTHCARE_LISTING)
    base_tiers = current["gpt-6.2-sol"]["prompt_tiers"]
    copied = next(c for c in proposed if c["name"] == "gpt-6.2-sol-healthcare")["prompt_tiers"]
    assert copied == base_tiers == _SOL_TIERS
    assert copied is not base_tiers and copied[0] is not base_tiers[0]

    _, new_models, written = _run(openai=_HEALTHCARE_LISTING)

    for base, base_entry in _HEALTHCARE_BASES.items():
        entry = written[f"{base}-healthcare"]
        assert _price_fields(entry) == _price_fields(base_entry)
        assert entry["input_price_per_1M"] > 0
        assert entry["comment"] == f"NEW: needs pricing (priced as {base})"
        assert entry["context_length"] == _OPENAI_CONTEXT
    by_name = {candidate["name"]: candidate for candidate in new_models}
    candidate = by_name["gpt-6.2-sol-healthcare"]
    assert (candidate["needs_pricing"], candidate["priced_as"]) == (True, "gpt-6.2-sol")
    assert mod._candidate_pricing_note(candidate) == " $2.0/10.0 as gpt-6.2-sol, needs pricing"
    assert candidate["prompt_tiers"] == _SOL_TIERS


@pytest.mark.parametrize(
    ("vendor", "name", "base"),
    [
        ("openai", "gpt-6.1-sol-2026-11-30", "gpt-6.1-sol"),
        ("anthropic", "claude-fable-5-1-20261130", "claude-fable-5-1"),
        ("gemini", "gemini-4-argon-2026-11-30", "gemini-4-argon"),
    ],
)
def test_dated_snapshot_takes_the_price_of_its_undated_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vendor: str, name: str, base: str
) -> None:
    """A date-suffixed id whose undated base is in the catalog gets exactly that price."""
    catalog = {
        **_HEALTHCARE_BASES,
        "claude-fable-5-1": _entry(10.0, 50.0),
        "gemini-4-argon": _entry(4.0, 20.0, cache_read_price_per_1M=0.2),
    }
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", catalog)
    listings: dict[str, dict[str, dict]] = {
        vendor: {name: {"source": vendor, "context_length": 250000}}
    }
    _, _, written = _run(
        gemini=listings.get("gemini"),
        anthropic=listings.get("anthropic"),
        openai=listings.get("openai"),
    )

    assert _price_fields(written[name]) == _price_fields(catalog[base])
    assert written[name]["comment"] == f"NEW: needs pricing (priced as {base})"


def test_model_without_priced_sibling_stays_unpriced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No catalog entry the name extends has a price: $0 and the plain comment, as before."""
    catalog = {**_HEALTHCARE_BASES, "gpt-9-nova": _entry(0.0, 0.0, comment="NEW: needs pricing")}
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", catalog)
    listing = {"gpt-9-nova-mini": {"source": "openai"}, "gpt-7.5": {"source": "openai"}}
    _, new_models, written = _run(openai=listing)

    for candidate in new_models:
        assert candidate["needs_pricing"] is True
        assert "priced_as" not in candidate
        assert mod._candidate_pricing_note(candidate) == ""
    for name in listing:
        assert _price_fields(written[name]) == {
            "input_price_per_1M": 0.0,
            "output_price_per_1M": 0.0,
        }
        assert written[name]["comment"] == "NEW: needs pricing"

    # Its twin's price fills it in later, as it always did.
    _, _, written = _run(openrouter={"openrouter/openai/gpt-7.5": _twin(6.0, 30.0)}, openai=listing)
    assert _price_fields(written["gpt-7.5"]) == {
        "input_price_per_1M": 6.0,
        "output_price_per_1M": 30.0,
    }
    assert written["gpt-7.5"]["comment"] == "NEW"
    assert written["gpt-9-nova-mini"]["comment"] == "NEW: needs pricing"


def test_walk_passes_unpriced_entries_and_generated_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sibling is the nearest PRICED real entry: a $0 one and a thinking alias are passed."""
    astra = _entry(8.0, 40.0, thinking="high")
    catalog = {
        "gpt-6.2-astra": astra,
        "gpt-6.2-astra-high": {**astra, "alias_of": "gpt-6.2-astra"},
        "gpt-9-nova": _entry(3.0, 15.0),
        "gpt-9-nova-mini": _entry(0.0, 0.0, comment="NEW: needs pricing"),
    }
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", catalog)
    listing = {
        "gpt-6.2-astra-high-fast": {"source": "openai"},
        "gpt-9-nova-mini-2026-11-30": {"source": "openai"},
    }
    _, _, written = _run(openai=listing)

    fast = written["gpt-6.2-astra-high-fast"]
    assert (fast["input_price_per_1M"], fast["output_price_per_1M"]) == (8.0, 40.0)
    assert fast["comment"] == "NEW: needs pricing (priced as gpt-6.2-astra)"
    dated = written["gpt-9-nova-mini-2026-11-30"]
    assert (dated["input_price_per_1M"], dated["output_price_per_1M"]) == (3.0, 15.0)
    assert dated["comment"] == "NEW: needs pricing (priced as gpt-9-nova)"


def test_embedding_and_chat_models_do_not_share_prices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An embedder is priced only as an embedder, a chat model only as a chat model."""
    embedder = {**_entry(0.02, 0.0), "fc": False, "emb": True, "gen": False}
    catalog = {"gemini-4-argon": _entry(4.0, 20.0), "text-embedding-4-small": embedder}
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", catalog)
    gemini = {
        "gemini-4-argon-embedding": {
            "source": "gemini",
            "context_length": 8192,
            "is_embedding": True,
            "is_generation": False,
        }
    }
    openai: dict[str, dict] = {
        "text-embedding-4-small-chat": {"source": "openai"},
        "text-embedding-4-small-v2": {"source": "openai", "is_embedding": True},
    }
    _, _, written = _run(gemini=gemini, openai=openai)

    for name in ("gemini-4-argon-embedding", "text-embedding-4-small-chat"):
        assert written[name]["input_price_per_1M"] == 0.0
        assert written[name]["comment"] == "NEW: needs pricing"
    v2 = written["text-embedding-4-small-v2"]
    assert (v2["emb"], v2["input_price_per_1M"], v2["output_price_per_1M"]) == (True, 0.02, 0.0)
    assert v2["comment"] == "NEW: needs pricing (priced as text-embedding-4-small)"


def test_mirror_entry_is_never_the_sibling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``bedrock/`` (or ``cc/``, ``codex/``) entry prices no vendor-listed model.

    No vendor lists an id under a mirror prefix today; the synthetic id
    is the only way a mirror can be reached by shortening a name.
    """
    catalog = {"bedrock/us.openai.gpt-6-astra": _entry(11.0, 55.0)}
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", catalog)
    _, new_models, _ = _run(openai={"bedrock/us.openai.gpt-6-astra-v2": {"source": "openai"}})

    (candidate,) = new_models
    assert candidate["input_price_per_1M"] == 0.0
    assert "priced_as" not in candidate


def test_priced_twin_is_used_directly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A model whose OpenRouter twin has a price takes it; no sibling is consulted."""
    catalog = {**_HEALTHCARE_BASES, "gemini-4-argon": _entry(4.0, 20.0)}
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", catalog)
    openrouter = {
        "openrouter/openai/gpt-6.2-sol-healthcare": _twin(3.0, 12.0),
        "openrouter/google/gemini-4-argon-lite": _twin(0.5, 2.5),
    }
    listing = {"gpt-6.2-sol-healthcare": {"source": "openai"}}
    gemini = {"gemini-4-argon-lite": {"source": "gemini", "context_length": 250000}}
    _, new_models, written = _run(openrouter=openrouter, gemini=gemini, openai=listing)

    candidate = next(nm for nm in new_models if nm["name"] == "gpt-6.2-sol-healthcare")
    assert candidate["needs_pricing"] is False
    assert "priced_as" not in candidate
    assert mod._candidate_pricing_note(candidate) == " $3.0/12.0"
    entry = written["gpt-6.2-sol-healthcare"]
    assert _price_fields(entry) == {"input_price_per_1M": 3.0, "output_price_per_1M": 12.0}
    assert entry["comment"] == "NEW"
    lite = written["gemini-4-argon-lite"]
    assert _price_fields(lite) == {"input_price_per_1M": 0.5, "output_price_per_1M": 2.5}
    assert lite["comment"] == "NEW"


@pytest.mark.parametrize(
    ("vendor", "name", "twin"),
    [
        ("openai", "gpt-7-canvas", "openrouter/openai/gpt-7-canvas"),
        ("anthropic", "claude-easel-6", "openrouter/anthropic/claude-easel-6"),
        ("gemini", "gemini-5-canvas", "openrouter/google/gemini-5-canvas"),
    ],
)
def test_new_model_takes_the_image_output_rate_of_its_priced_twin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vendor: str, name: str, twin: str
) -> None:
    """Generated images are priced at the twin's image rate, whatever vendor lists the model.

    Only the new-Gemini branch copied it: a new OpenAI or Anthropic image
    model was added without the rate, so its images were priced as text
    output ($10 instead of $40 per 1M here).
    """
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", _HEALTHCARE_BASES)
    listings: dict[str, dict[str, dict]] = {
        vendor: {name: {"source": vendor, "context_length": 250000}}
    }
    _, _, written = _run(
        openrouter={twin: _twin(10.0, 10.0, image_output_price_per_1M=40.0)},
        gemini=listings.get("gemini"),
        anthropic=listings.get("anthropic"),
        openai=listings.get("openai"),
    )

    assert _price_fields(written[name]) == {
        "input_price_per_1M": 10.0,
        "output_price_per_1M": 10.0,
        "image_output_price_per_1M": 40.0,
    }
    assert written[name]["comment"] == "NEW"


def test_priced_twin_later_replaces_the_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once the twin has a price the estimated entry ends as a fresh add of that day would.

    The second run sets the twin's input and output prices (also where
    they equal the estimate, as the healthcare prices did), drops the
    fields copied from the sibling and clears the marker, on the entry
    and on its thinking aliases.  A third run finds nothing left to do.
    """
    openrouter = {
        "openrouter/openai/gpt-6.2-astra-healthcare": _twin(8.0, 40.0),
        "openrouter/openai/gpt-6.2-sol-healthcare": _twin(3.0, 12.0),
        "openrouter/openai/gpt-6-astra-healthcare": _twin(10.0, 50.0),
        "openrouter/openai/gpt-6.1-sol-healthcare": _twin(2.0, 10.0),
    }
    fresh_path = tmp_path / "fresh.json"
    _use_catalog(monkeypatch, fresh_path, _HEALTHCARE_BASES)
    _, _, fresh = _run(openrouter=openrouter, openai=_HEALTHCARE_LISTING, thinking="high")

    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", _HEALTHCARE_BASES)
    _, _, estimated = _run(openai=_HEALTHCARE_LISTING, thinking="high")
    alias = estimated["gpt-6.2-sol-healthcare-low"]
    assert alias["alias_of"] == "gpt-6.2-sol-healthcare"
    assert alias["comment"] == "NEW: needs pricing (priced as gpt-6.2-sol)"
    assert _price_fields(alias) == _price_fields(_HEALTHCARE_BASES["gpt-6.2-sol"])

    updates, _, repaired = _run(openrouter=openrouter, openai=_HEALTHCARE_LISTING, thinking="high")
    sol = next(upd for upd in updates if upd["name"] == "gpt-6.2-sol-healthcare")
    assert sol["changes"] == {
        "input_price_per_1M": 3.0,
        "output_price_per_1M": 12.0,
        "cache_read_price_per_1M": None,
        "prompt_tiers": None,
    }
    for name, entry in fresh.items():
        if "healthcare" in name:
            assert repaired[name] == entry, name
    assert repaired["gpt-6.2-astra-healthcare"]["comment"] == "NEW"
    assert repaired["gpt-6.2-sol-healthcare-low"]["comment"] == "NEW"

    updates, new_models, _ = _run(openrouter=openrouter, openai=_HEALTHCARE_LISTING)
    assert (updates, new_models) == ([], [])


def test_context_update_keeps_the_estimate_marked_until_the_twin_is_priced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An update that brings no price leaves the estimate and its marker in place.

    The Gemini listing reports a new context window, then an OpenRouter
    twin still without a price; only the priced twin of the last run
    replaces the estimate, the sibling's image rate included.
    """
    sibling = _entry(4.0, 20.0, cache_read_price_per_1M=0.2, image_output_price_per_1M=60.0)
    catalog = {"gemini-4-argon": sibling}
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", catalog)
    name = "gemini-4-argon-image"
    marker = "NEW: needs pricing (priced as gemini-4-argon)"
    _, _, written = _run(gemini={name: {"source": "gemini", "context_length": 250000}})
    assert written[name]["comment"] == marker

    listing = {name: {"source": "gemini", "context_length": 300000}}
    free_twin = {f"openrouter/google/{name}": _twin(0.0, 0.0)}
    updates, _, written = _run(openrouter=free_twin, gemini=listing)
    assert updates == [{"name": name, "changes": {"context_length": 300000}, "source": "gemini"}]
    assert written[name]["context_length"] == 300000
    assert written[name]["comment"] == marker
    assert _price_fields(written[name]) == _price_fields(catalog["gemini-4-argon"])

    priced_twin = {f"openrouter/google/{name}": _twin(5.0, 25.0, image_output_price_per_1M=30.0)}
    _, _, written = _run(openrouter=priced_twin, gemini=listing)
    assert _price_fields(written[name]) == {
        "input_price_per_1M": 5.0,
        "output_price_per_1M": 25.0,
        "image_output_price_per_1M": 30.0,
    }
    assert written[name]["comment"] == "NEW"


def test_plain_needs_pricing_comment_is_still_cleared_by_any_update_of_a_priced_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plain marker keeps its rule: an update of an entry that has a price clears it."""
    catalog = {"gemini-4-argon": _entry(4.0, 20.0, comment="NEW: needs pricing")}
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", catalog)
    listing = {"gemini-4-argon": {"source": "gemini", "context_length": 300000}}
    _, _, written = _run(gemini=listing)

    assert written["gemini-4-argon"]["context_length"] == 300000
    assert written["gemini-4-argon"]["comment"] == "NEW"


_US_HEALTHCARE = "bedrock/us.openai.gpt-6.2-astra-healthcare"
_BEDROCK_LISTING = {_US_HEALTHCARE: {"source": "bedrock", "openai": "gpt-6.2-astra-healthcare"}}
_ASTRA_MARKER = "NEW: needs pricing (priced as gpt-6.2-astra)"


def test_bedrock_mirror_of_an_estimate_is_marked_until_its_twin_is_priced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``bedrock/`` mirror carries its twin's marker, and loses it with the twin.

    The mirror of a model priced as a sibling holds that estimate times
    the Bedrock factor: it is written marked like its twin, an idle run
    changes nothing, and the run that finds the twin's own price clears
    the mirror's marker as well, although (the price being the estimate)
    none of the mirror's figures moves.
    """
    listing = {"gpt-6.2-astra-healthcare": {"source": "openai"}}
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", _HEALTHCARE_BASES)
    _, new_models, written = _run(openai=listing, bedrock=_BEDROCK_LISTING)

    mirror = next(candidate for candidate in new_models if candidate["name"] == _US_HEALTHCARE)
    assert mirror["needs_pricing"] is True and mirror["priced_as"] == "gpt-6.2-astra"
    assert written["gpt-6.2-astra-healthcare"]["comment"] == _ASTRA_MARKER
    assert written[_US_HEALTHCARE]["comment"] == _ASTRA_MARKER
    assert _price_fields(written[_US_HEALTHCARE]) == {
        "input_price_per_1M": 8.8,
        "output_price_per_1M": 44.0,
    }
    assert mod._is_price_estimate(mod.get_current_model_info()[_US_HEALTHCARE])

    updates, new_models, _ = _run(openai=listing, bedrock=_BEDROCK_LISTING)
    assert (updates, new_models) == ([], [])

    twin = {"openrouter/openai/gpt-6.2-astra-healthcare": _twin(8.0, 40.0)}
    updates, _, written = _run(openrouter=twin, openai=listing, bedrock=_BEDROCK_LISTING)
    assert {"name": _US_HEALTHCARE, "changes": {"comment": "NEW"}, "source": "bedrock"} in updates
    assert written["gpt-6.2-astra-healthcare"]["comment"] == "NEW"
    assert written[_US_HEALTHCARE]["comment"] == "NEW"
    assert written[_US_HEALTHCARE]["input_price_per_1M"] == 8.8

    updates, new_models, _ = _run(openrouter=twin, openai=listing, bedrock=_BEDROCK_LISTING)
    assert (updates, new_models) == ([], [])


def test_bedrock_mirror_follows_a_twin_whose_own_price_differs_from_the_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The twin's own price reprices the mirror and clears its marker in one update."""
    listing = {"gpt-6.2-astra-healthcare": {"source": "openai"}}
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", _HEALTHCARE_BASES)
    _run(openai=listing, bedrock=_BEDROCK_LISTING)

    twin = {"openrouter/openai/gpt-6.2-astra-healthcare": _twin(6.0, 30.0)}
    _, _, written = _run(openrouter=twin, openai=listing, bedrock=_BEDROCK_LISTING)
    assert written["gpt-6.2-astra-healthcare"]["comment"] == "NEW"
    assert written[_US_HEALTHCARE]["comment"] == "NEW"
    assert _price_fields(written[_US_HEALTHCARE]) == {
        "input_price_per_1M": 6.6,
        "output_price_per_1M": 33.0,
    }


def test_existing_unpriced_bedrock_mirror_takes_the_estimate_and_its_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mirror added at $0 before its twin was listed is marked when the twin is an estimate.

    The update sets the mirror's prices and words its comment; the rule
    that turns a plain ``"NEW: needs pricing"`` into ``"NEW"`` once an
    entry has a price must not overrule it.  A mirror whose twin stays
    unknown keeps the plain marker.
    """
    plain = _entry(0.0, 0.0, comment="NEW: needs pricing")
    _use_catalog(
        monkeypatch, tmp_path / "MODEL_INFO.json", {**_HEALTHCARE_BASES, _US_HEALTHCARE: plain}
    )
    updates, _, written = _run(bedrock=_BEDROCK_LISTING)
    assert updates == [] and written[_US_HEALTHCARE]["comment"] == "NEW: needs pricing"

    listing = {"gpt-6.2-astra-healthcare": {"source": "openai"}}
    _, _, written = _run(openai=listing, bedrock=_BEDROCK_LISTING)
    assert written[_US_HEALTHCARE]["comment"] == _ASTRA_MARKER
    assert written[_US_HEALTHCARE]["input_price_per_1M"] == 8.8
    assert mod._priced_as(written[_US_HEALTHCARE]) == "gpt-6.2-astra"
    assert mod._priced_as(written["gpt-6.2-astra"]) == ""

    updates, new_models, _ = _run(openai=listing, bedrock=_BEDROCK_LISTING)
    assert (updates, new_models) == ([], [])


def test_marked_bedrock_mirror_keeps_its_marker_when_only_its_figures_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repricing the mirror of an estimate is no arrival of the model's own price.

    An in-region id is billed by the AWS region's factor: the same
    catalog updated for GovCloud moves the mirror's figures while its
    twin is still priced as a sibling.  The marker stays, on the mirror
    and on its thinking aliases, until the twin's own price arrives.
    """
    from kiss.core.models import model_info

    name = "gpt-6.2-astra-healthcare"
    mirror = f"bedrock/openai.{name}"
    listing = {name: {"source": "openai"}}
    bedrock = {mirror: {"source": "bedrock", "openai": name}}
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", _HEALTHCARE_BASES)

    def family(written: dict[str, dict]) -> list[dict]:
        """The mirror and the thinking aliases generated for it."""
        aliases = [entry for entry in written.values() if entry.get("alias_of") == mirror]
        assert aliases, "the mirror has thinking aliases"
        return [written[mirror], *aliases]

    monkeypatch.setattr(model_info.config_module.DEFAULT_CONFIG, "AWS_REGION", "us-east-1")
    _, _, written = _run(openai=listing, bedrock=bedrock, thinking="high")
    for entry in family(written):
        assert (entry["comment"], entry["input_price_per_1M"]) == (_ASTRA_MARKER, 8.8)

    monkeypatch.setattr(model_info.config_module.DEFAULT_CONFIG, "AWS_REGION", "us-gov-west-1")
    updates, _, written = _run(openai=listing, bedrock=bedrock, thinking="high")
    assert [upd["name"] for upd in updates] == [mirror]
    assert written[name]["comment"] == _ASTRA_MARKER
    # AWS GovCloud bills GPT at 1.32x OpenAI's list rate, $8 / $40 for this model.
    for entry in family(written):
        assert (entry["comment"], entry["input_price_per_1M"]) == (_ASTRA_MARKER, 10.56)
        assert entry["output_price_per_1M"] == 52.8

    updates, new_models, _ = _run(openai=listing, bedrock=bedrock, thinking="high")
    assert (updates, new_models) == ([], [])

    twin = {f"openrouter/openai/{name}": _twin(8.0, 40.0)}
    _, _, written = _run(openrouter=twin, openai=listing, bedrock=bedrock, thinking="high")
    assert written[name]["comment"] == "NEW"
    for entry in family(written):
        assert (entry["comment"], entry["input_price_per_1M"]) == ("NEW", 10.56)


def test_bedrock_mirror_of_a_twin_without_any_price_is_no_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mirror marked as an estimate whose twin holds no price ends unpriced and marked so.

    The updater never takes a price away from a twin, but a catalog can
    be edited: the mirror follows its twin to $0, and a $0 entry is
    neither ``"NEW"`` nor "priced as" anything.
    """
    catalog = {
        **_HEALTHCARE_BASES,
        "gpt-6.2-astra-healthcare": _entry(0.0, 0.0, comment="NEW: needs pricing"),
        _US_HEALTHCARE: _entry(8.8, 44.0, comment=_ASTRA_MARKER),
    }
    _use_catalog(monkeypatch, tmp_path / "MODEL_INFO.json", catalog)
    _, _, written = _run(bedrock=_BEDROCK_LISTING)

    assert written[_US_HEALTHCARE]["comment"] == "NEW: needs pricing"
    assert _price_fields(written[_US_HEALTHCARE]) == {
        "input_price_per_1M": 0.0,
        "output_price_per_1M": 0.0,
    }
    updates, new_models, _ = _run(bedrock=_BEDROCK_LISTING)
    assert (updates, new_models) == ([], [])

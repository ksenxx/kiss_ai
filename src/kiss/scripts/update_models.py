#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Fetch latest model pricing/context from vendor APIs, test new models,
and update MODEL_INFO.json.

Capability testing covers generation, embeddings, function calling, the
highest accepted ``reasoning_effort`` level, and OpenAI v2 (Responses API)
support: every tested model is live-probed through ``/v1/responses`` (see
``update_responses_api_support.probe_responses_support``) and gets
``"use_responses_api": true`` only when the probe passes, which makes the
``model()`` factory build it on the v2 transport.  OpenRouter
``text->decisions`` models (TypeSafe Jev) are fetched from the
``?output_modalities=decisions`` listing, probed through
``POST /api/alpha/decisions`` with one ``noul``/``choice``/``score``
question each, and written with ``"dec": true`` (``gen``/``fc``/``emb``
false).  An ``openrouter/*`` entry takes the prices of its listing record,
except a closed-weight model listed at a regional endpoint's surcharge,
which takes those of its cheapest serving standard-tier endpoint (see
``prefer_standard_endpoint_prices``).

Amazon Bedrock is onboarded from the configured region's listing (see
``fetch_bedrock``): every Claude id Bedrock serves there — the
``ON_DEMAND`` foundation ids and the system-defined cross-region
inference profiles — and every OpenAI GPT inference profile becomes a
``bedrock/<id>`` entry copied from its ``claude-*`` or ``gpt-*`` twin
(context, capabilities, effort aliases) with the prices scaled by the
Bedrock regional premium; an id the region stops listing is retired.
Bedrock credentials (``AWS_BEARER_TOKEN_BEDROCK``, an access key pair, or
boto3's default chain) and ``AWS_REGION`` select the listing; without them
the Bedrock step is skipped and the existing ``bedrock/`` entries are kept.

Every direct Anthropic, OpenAI and Gemini entry whose model the catalog
also lists in the vendor's OpenRouter namespace is written with an
``"openrouter_fallback"``: that ``openrouter/<vendor>/<id>`` entry (see
``_normalize_openrouter_fallbacks``), which an agent switches to when the
vendor rejects a request for a billing or availability reason and
``OPENROUTER_API_KEY`` is configured (see
``kiss.core.models.model_info.get_fallback_model``).

By default the script writes the source-of-truth
``src/kiss/core/models/MODEL_INFO.json`` in the repo.  The ``--model-info``
option points it at a different catalog file instead — most importantly the
user-local ``MODEL_INFO.json`` of the KISS home directory
(``config.kiss_home()``), which the installer seeds from the
bundled catalog and which an installed KISS Sorcar reads at runtime (see
``kiss.core.models.model_info``); the settings panel's "Update Models"
button runs this script against that copy.  When a non-default target is
updated, the repo's ``README.md`` catalog totals and the per-provider model
lists in ``MODELS.md`` are left untouched.  The
write is atomic (temp file + ``os.replace``) because ``model_info`` loads
the catalog at import time, so a truncating rewrite would break every
process that starts while the script is running.

Usage:
    uv run python -m kiss.scripts.update_models [OPTIONS]

Options:
    --model-info PATH  Location of the MODEL_INFO.json catalog to update
                       (default: the repo's bundled
                       src/kiss/core/models/MODEL_INFO.json)
    --dry-run        Show what would change without modifying files
    --skip-test      Skip model capability testing for new models
    --test-existing  Re-test capabilities of existing models too
    --scrub-only     Offline: drop the excluded models and resync the docs
    --verbose        Print detailed progress
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import logging
import math
import os
import re
import ssl
import stat
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator
from concurrent.futures import Future
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

_EXPECTED_SUBPATH = Path("src") / "kiss" / "core" / "models" / "MODEL_INFO.json"


def _find_project_root() -> Path:
    """Find the project root directory for writing MODEL_INFO.json.

    Checks in order:
    1. KISS_WORKDIR environment variable (set by the KISS agent runtime)
    2. Current working directory if it contains a .git directory and the
       expected source structure
    3. __file__-based resolution (fallback for direct invocation)

    This avoids a bug where running from the installed copy of the
    project would write to the install directory instead of the actual
    source repository.
    """
    workdir = os.environ.get("KISS_WORKDIR", "")
    if workdir:
        p = Path(workdir)
        if (p / _EXPECTED_SUBPATH).exists():
            return p

    cwd = Path.cwd()
    if (cwd / ".git").exists() and (cwd / _EXPECTED_SUBPATH).exists():
        return cwd

    return Path(__file__).resolve().parent.parent.parent.parent


PROJECT_ROOT = _find_project_root()
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DEFAULT_MODEL_INFO_PATH = (
    PROJECT_ROOT / "src" / "kiss" / "core" / "models" / "MODEL_INFO.json"
)
MODEL_INFO_PATH = DEFAULT_MODEL_INFO_PATH
README_PATH = PROJECT_ROOT / "README.md"
# The full per-provider model list lives in MODELS.md; README.md keeps only
# the catalog totals. Both are synced by sync_catalog_docs.
MODELS_PATH = PROJECT_ROOT / "MODELS.md"


def _writes_default_catalog() -> bool:
    """Return True when the update targets the repo's bundled catalog.

    The README's "Models Supported" totals describe the bundled
    ``src/kiss/core/models/MODEL_INFO.json`` only, so a run pointed at a
    different catalog via ``--model-info`` (e.g. the user-local one of
    the KISS home directory) must not rewrite them.  Both sides are
    resolved so a symlinked spelling of the default still counts as the
    default.
    """
    try:
        return MODEL_INFO_PATH.resolve() == DEFAULT_MODEL_INFO_PATH.resolve()
    except OSError:
        logger.debug("Exception caught", exc_info=True)
        return MODEL_INFO_PATH == DEFAULT_MODEL_INFO_PATH

_EXCLUDED_PREFIXES: tuple[str, ...] = (
    "minimax-",
    "MiniMaxAI/",
)
"""Name prefixes of a retired provider's own routes: MiniMax's API and Together's
hosting of its models.  The provider's OpenRouter route (``openrouter/minimax/...``)
is not excluded, as Z.AI's and Moonshot's are not: the autorouter runs a model of it."""

_SSL_CTX = ssl.create_default_context()

_CONTEXT_CAP_THRESHOLD = 1_000_000
_CAPPED_CONTEXT_LENGTH = 500_000

# Context length written for a vendor's model when neither the vendor API nor
# OpenRouter reports one.  A catalog entry must never carry ``context_length``
# 0: ``KISSAgent._handoff_context_tokens`` would evaluate to ``0.0`` and the
# agent would raise ``ContextWindowExceededError`` on its first step.
_OPENAI_DEFAULT_CONTEXT_LENGTH = 400_000
_ANTHROPIC_DEFAULT_CONTEXT_LENGTH = 200_000
_DEFAULT_CONTEXT_LENGTH_BY_SOURCE = {
    "openai": _OPENAI_DEFAULT_CONTEXT_LENGTH,
    "anthropic": _ANTHROPIC_DEFAULT_CONTEXT_LENGTH,
    "gemini": _CAPPED_CONTEXT_LENGTH,
}


def _cap_context_length(ctx: int) -> int:
    """Return ``ctx`` capped at 500000 when it is 1000000 or above.

    Applied to every context length fetched from vendor APIs and to every
    entry written to ``MODEL_INFO.json`` so the catalog never advertises a
    context window of one million tokens or more.
    """
    if ctx >= _CONTEXT_CAP_THRESHOLD:
        return _CAPPED_CONTEXT_LENGTH
    return ctx


def _settle(outcome: Future[Any], function: Callable[..., Any], args: tuple[Any, ...]) -> None:
    """Record ``function(*args)``, or the exception it raised, in *outcome*."""
    try:
        outcome.set_result(function(*args))
    except BaseException as error:  # noqa: BLE001 - re-raised on the waiting thread
        outcome.set_exception(error)


def _call_with_deadline(function: Callable[..., Any], args: tuple[Any, ...], seconds: float) -> Any:
    """Return ``function(*args)``, giving up once *seconds* have passed.

    A thread blocked on a peer cannot be interrupted, so the call runs on
    a daemon thread of its own: one that outlives the deadline is left
    behind with its result dropped, and cannot keep the process alive.

    Args:
        function: The blocking call.
        args: Its positional arguments.
        seconds: The wall-clock budget of the whole call.

    Raises:
        TimeoutError: When the call has not returned after *seconds*.
    """
    outcome: Future[Any] = Future()
    worker = threading.Thread(target=_settle, args=(outcome, function, args), daemon=True)
    worker.start()
    worker.join(seconds)
    if not outcome.done():
        raise TimeoutError(f"{function.__name__} did not finish within {seconds:g}s")
    return outcome.result()


# One listing attempt, connection to last body byte.  The 60 s socket
# timeout bounds only the silence between two reads, which a peer that
# trickles bytes never exceeds.
_LISTING_DEADLINE_SECONDS = 300.0


def _fetch_json(req: Request, deadline: float) -> Any:
    """Return the JSON body of *req*'s response, read up to the monotonic *deadline*.

    The body is taken one socket read at a time, so a peer that keeps
    sending is noticed between two of them and the connection closed;
    :func:`api_get` bounds the connection and header phase.

    Raises:
        TimeoutError: When the body is still arriving at *deadline*.
    """
    chunks: list[bytes] = []
    with urlopen(req, timeout=60, context=_SSL_CTX) as resp:
        while chunk := resp.read1(65536):
            if time.monotonic() > deadline:
                raise TimeoutError("listing still arriving at its deadline")
            chunks.append(chunk)
    return json.loads(b"".join(chunks))


def api_get(url: str, headers: dict[str, str] | None = None, deadline: float = math.inf) -> Any:
    """Return the JSON document at *url*: three attempts, each bounded as a whole.

    An attempt that fails, or is still running after
    :data:`_LISTING_DEADLINE_SECONDS`, is retried; the last failure is raised.

    Args:
        url: The document's address.
        headers: The request headers.
        deadline: A ``time.monotonic()`` moment that bounds every attempt
            and the pauses between them (a paged listing's, see
            :class:`_PageCursors`); once it is near, the failure is raised.
    """
    req = Request(url, headers=headers or {})
    for pause in (1.0, 2.0, None):  # seconds before the next attempt; None after the last
        end = min(time.monotonic() + _LISTING_DEADLINE_SECONDS, deadline)
        try:
            return _call_with_deadline(_fetch_json, (req, end), max(0.0, end - time.monotonic()))
        except Exception:
            logger.debug("Exception caught", exc_info=True)
            if pause is None or time.monotonic() + pause >= deadline:
                raise
            time.sleep(pause)


# A whole paged listing, first request to last page: what one page may
# take with its retries.  The vendors' listings are a few pages of about a
# second each, so only one whose pages never end is still going then.
_PAGED_LISTING_DEADLINE_SECONDS = 900.0


class _PageCursors:
    """The cursors one paged listing hands out: each followed once, all before a deadline.

    A listing that names a cursor twice would be read in a circle, and one
    that always names another would be read without end.  Both stop with an
    exception rather than at the pages read so far: a partial listing
    reaches :func:`find_deprecated_models`, which retires every model on
    the pages it lacks.
    """

    def __init__(self) -> None:
        self._followed: set[str] = set()
        # The time.monotonic() moment the whole listing ends at: every page
        # request is bounded by it too (api_get's deadline).
        self.deadline = time.monotonic() + _PAGED_LISTING_DEADLINE_SECONDS

    def follow(self, cursor: str | None) -> str:
        """Return *cursor*, which a page named as the way to the next one, to request it.

        Raises:
            RuntimeError: When the page named no cursor, or one named before.
            TimeoutError: When the listing is still going at its deadline.
        """
        if not cursor:
            raise RuntimeError("the listing has more pages but names no cursor")
        if cursor in self._followed:
            raise RuntimeError(f"the listing repeats its page cursor {cursor!r}")
        if time.monotonic() > self.deadline:
            raise TimeoutError("the listing still has pages at its deadline")
        self._followed.add(cursor)
        return cursor


OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_DECISIONS_MODELS_URL = f"{OPENROUTER_MODELS_URL}?output_modalities=decisions"
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
ANTHROPIC_MODELS_URL = "https://api.anthropic.com/v1/models"
OPENAI_MODELS_URL = "https://api.openai.com/v1/models"


# OpenRouter ``pricing`` fields (USD per token) carried into the catalog
# beside the plain input/output prices: cache hits, cache writes and, for
# image-generation models, the per-token rate of generated images
# (gemini-nano-banana-2.1 bills images at $30/1M vs $7.50/1M for text),
# and audio input/output rates (gemini-3.5-flash bills audio input at
# $3/1M vs $1.50/1M for text; voxtral-small $100/1M vs $0.10/1M).
# ``calculate_cost`` derives the audio cache-read rate from these as
# ``audio_input * cache_read / input``, which matches OpenRouter's
# ``input_audio_cache`` for every model that publishes one.
_OPENROUTER_CACHE_PRICE_FIELDS = (
    ("input_cache_read", "cache_read_price_per_1M"),
    ("input_cache_write", "cache_write_price_per_1M"),
    ("image_output", "image_output_price_per_1M"),
    ("audio", "audio_input_price_per_1M"),
    ("audio_output", "audio_output_price_per_1M"),
)
_CACHE_PRICE_CATALOG_FIELDS = tuple(field for _api, field in _OPENROUTER_CACHE_PRICE_FIELDS)
# Catalog fields an update removes when OpenRouter stops publishing them.
_REMOVABLE_PRICE_FIELDS = (*_CACHE_PRICE_CATALOG_FIELDS, "prompt_tiers")


def _price_changed(current: float, fetched: float) -> bool:
    """Whether a fetched per-1M price differs materially from the stored one.

    The comparison is relative (a tenth of a percent) rather than an
    absolute $0.005/M: that floor hid a 14% change on a $0.035/M model
    while still letting float noise through on expensive ones.  The
    1e-9 floor keeps a stored zero stable against a fetched zero.

    Args:
        current: The catalog's price per 1M tokens.
        fetched: The provider listing's price per 1M tokens.

    Returns:
        ``True`` when the catalog should take the fetched price.
    """
    return abs(fetched - current) > max(1e-9, 0.001 * abs(current))


def openrouter_cache_prices(pricing: dict[str, Any]) -> dict[str, float]:
    """Convert OpenRouter per-token cache/image prices to catalog per-1M fields.

    OpenRouter publishes ``pricing.input_cache_read`` and
    ``pricing.input_cache_write`` (USD per token, as strings) for every
    model whose upstream bills cache hits / cache writes at a rate other
    than the plain input price, and ``pricing.image_output`` for
    image-generation models whose generated images cost more than text
    output, and ``pricing.audio`` / ``pricing.audio_output`` for models
    that bill audio tokens.  They are the billing authority for
    ``openrouter/*`` models, so the catalog stores them verbatim as
    ``cache_read_price_per_1M`` / ``cache_write_price_per_1M`` /
    ``image_output_price_per_1M`` / ``audio_input_price_per_1M`` /
    ``audio_output_price_per_1M`` (but for a cache-read price above the
    input price, see :func:`_cap_cache_reads_at_input`) and
    ``model_info._apply_cache_pricing`` leaves such entries alone.  A
    field OpenRouter omits (``None`` / ``""``) is left out of the result
    so ``calculate_cost`` falls back to the input (or text output) price
    for it, and so is one that is no catalog price (:func:`_per_1m`).

    Args:
        pricing: The ``pricing`` object of one ``/api/v1/models`` entry.

    Returns:
        Zero to five catalog fields, rounded to 6 decimals per 1M
        tokens (sub-cent cache rates such as $0.0083/M need the extra
        precision that the 3-decimal input/output rounding would drop).
    """
    prices: dict[str, float] = {}
    for api_field, catalog_field in _OPENROUTER_CACHE_PRICE_FIELDS:
        price = _per_1m(pricing.get(api_field))
        if price is not None:
            prices[catalog_field] = price
    return prices


def _per_1m(raw: Any) -> float | None:
    """Return OpenRouter's per-token price *raw* per 1M tokens, rounded to 6 decimals.

    ``None`` when *raw* is no price the catalog loader accepts
    (``model_info._is_price``): missing or blank, not a number, the "-1"
    of a router priced per request, infinite or out of range.  Such a
    figure, published, would make the whole catalog fail its import.
    """
    from kiss.core.models.model_info import _is_price

    try:
        price = round(float(raw) * 1_000_000, 6)
    except (TypeError, ValueError, OverflowError):
        return None
    return price if _is_price(price) else None


# OpenRouter override price keys (USD per token) -> catalog prompt-tier
# fields (USD per 1M tokens); see model_info._parse_prompt_tiers.
_OPENROUTER_TIER_PRICE_FIELDS = (
    ("prompt", "input_price_per_1M"),
    ("completion", "output_price_per_1M"),
    ("input_cache_read", "cache_read_price_per_1M"),
    ("input_cache_write", "cache_write_price_per_1M"),
    ("input_cache_write_1h", "cache_write_1h_price_per_1M"),
    ("audio", "audio_input_price_per_1M"),
    ("audio_output", "audio_output_price_per_1M"),
)
# Other ``pricing`` keys an override may set that the catalog does not
# tier.  Any key outside these two sets is a condition this importer does
# not understand (e.g. the ``utc_*`` time-of-day windows).
_OPENROUTER_UNTIERED_PRICE_KEYS = frozenset(
    {
        "discount",
        "image",
        "image_output",
        "image_token",
        "input_audio_cache",
        "internal_reasoning",
        "request",
        "web_search",
    }
)


def openrouter_prompt_tiers(pricing: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Convert OpenRouter long-prompt price overrides to catalog ``prompt_tiers``.

    OpenRouter lists conditional prices in ``pricing.overrides``.  An
    entry whose only condition is ``min_prompt_tokens`` applies to
    requests whose prompt is strictly longer than that; later entries
    win per key and absent keys keep the base price (the semantics
    ``model_info.calculate_cost`` implements).  Entries with any other
    condition (time-of-day ``utc_*`` windows, or keys this importer does
    not know) are skipped, as OpenRouter's docs ask, so the base price
    applies to them.  An entry with a missing, non-numeric or negative
    price (:func:`_per_1m`) is skipped too.

    Args:
        pricing: The ``pricing`` object of one ``/api/v1/models`` entry.

    Returns:
        ``{"prompt_tiers": [...]}`` in OpenRouter's order, each tier a
        ``min_prompt_tokens`` plus the catalog fields it sets (rounded to
        6 decimals per 1M tokens); ``{}`` when no entry qualifies.
    """
    overrides = pricing.get("overrides")
    if not isinstance(overrides, list):
        return {}
    tiered_keys = {api_field for api_field, _catalog in _OPENROUTER_TIER_PRICE_FIELDS}
    tiers: list[dict[str, Any]] = []
    for override in overrides:
        if not isinstance(override, dict):
            continue
        conditions = set(override) - tiered_keys - _OPENROUTER_UNTIERED_PRICE_KEYS
        threshold = override.get("min_prompt_tokens")
        if isinstance(threshold, float) and threshold.is_integer():
            threshold = int(threshold)
        if (
            conditions != {"min_prompt_tokens"}
            or not isinstance(threshold, int)
            or isinstance(threshold, bool)
            or threshold <= 0
        ):
            continue
        tier: dict[str, Any] = {"min_prompt_tokens": threshold}
        for api_field, catalog_field in _OPENROUTER_TIER_PRICE_FIELDS:
            raw = override.get(api_field)
            if raw is None or raw == "":
                continue
            per_million = _per_1m(raw)
            if per_million is None:
                break
            tier[catalog_field] = per_million
        else:
            if len(tier) > 1:
                tiers.append(tier)
    return {"prompt_tiers": tiers} if tiers else {}


class OpenRouterModels(dict[str, dict]):
    """OpenRouter's live models by catalog name, as :func:`fetch_openrouter` returns them.

    Attributes:
        listed: Which of the two listings named any model, expired ones
            included: ``False`` stands for the text listing, ``True`` for
            the decisions one.  A listing that named none says nothing
            about its models, so :func:`find_deprecated_models` retires
            none of its kind.
    """

    def __init__(self) -> None:
        super().__init__()
        self.listed: set[bool] = set()


def _listing_rows(document: Any, rows_key: str, id_key: str) -> list[dict]:
    """Return the model rows of the vendor listing *document* (one page of it).

    Args:
        document: The listing's JSON document.
        rows_key: The key of its row list (``data``, ``models``).
        id_key: The key of the model id in each row (``id``, ``name``, ``slug``).

    Raises:
        ValueError: When the document is no listing.  One that reports an
            ``error`` is none, whatever rows come with it: they are the
            part that could be read, and a model missing among them is not
            gone.  Neither is one without a row list, or with a row that
            names no model (not a mapping, or without a non-blank string
            id): which models it lists cannot be told from what it garbled.
    """
    if not isinstance(document, dict) or document.get("error"):
        raise ValueError(f"the listing reports an error: {str(document)[:200]}")
    rows = document.get(rows_key)
    if not isinstance(rows, list):
        raise ValueError(f"the listing has no {rows_key!r} list")
    for row in rows:
        model_id = row.get(id_key) if isinstance(row, dict) else None
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError(f"the listing has a row without a model {id_key!r}: {row!r}")
    return rows


def _openrouter_rows(document: Any) -> list[dict]:
    """Return the model rows of an OpenRouter listing *document*: none unless it is one.

    See :func:`_listing_rows` for what is none.
    """
    try:
        return _listing_rows(document, "data", "id")
    except ValueError:
        return []


def fetch_openrouter(verbose: bool = False) -> OpenRouterModels:
    """Fetch all models from OpenRouter (public API, no auth).

    Models with an expiration_date in the past are filtered out.  A
    listing answered with an error object, without rows or with a row
    that names no model contributes nothing and stays out of the result's
    ``listed``.

    Two listings are merged.  The unfiltered ``/api/v1/models`` contains
    only models whose output modality includes ``text`` (everything
    callable through ``/api/v1/chat/completions``).  Typed-decision models
    such as ``typesafe/jev-1.13`` / ``~typesafe/jev-latest``
    (``text->decisions``) are omitted from it and appear only under
    ``/api/v1/models?output_modalities=decisions``; they are served by
    ``POST /api/alpha/decisions`` (chat/completions rejects them with HTTP
    400 "is a decisions model") through
    :class:`kiss.core.models.decisions_model.DecisionsModel`.  Entries from
    the second listing carry ``"decisions": True`` so the new-model probe
    uses :func:`test_decisions` and the catalog entry is written with
    ``"dec": true``.  Merging both into one mapping also keeps
    :func:`find_deprecated_models` from flagging a catalogued decisions
    model as "not in OpenRouter API".

    A model the listing reports as closed-weight (a ``hugging_face_id`` that
    is null or empty) carries ``"endpoints_of"``: the id whose endpoint list
    prices it, which is its own id, or for a ``~`` alias the id of its
    ``alias_target`` (an alias lists no endpoints, and the listing reports
    no Hugging Face id for one whatever its target is).
    :func:`prefer_standard_endpoint_prices` reads it.

    A model whose listing names the effort levels it takes
    (``reasoning.supported_efforts``, e.g. ``["max", "xhigh", "high",
    "medium", "low"]`` for ``openai/gpt-6.3-astra``) carries them as
    ``"efforts"``; :func:`_sync_openrouter_listed_thinking` reads it.
    """
    if verbose:  # pragma: no branch
        print("  Fetching OpenRouter models...")
    today = datetime.date.today().isoformat()
    models = OpenRouterModels()
    skipped_deprecated = 0
    closed_weight: set[str] = set()
    alias_targets: dict[str, str] = {}
    for url, decisions in ((OPENROUTER_MODELS_URL, False), (OPENROUTER_DECISIONS_MODELS_URL, True)):
        rows = _openrouter_rows(api_get(url))
        if rows:
            models.listed.add(decisions)
        for m in rows:  # pragma: no branch
            model_id = m["id"]
            target = m.get("alias_target")
            if isinstance(target, dict) and isinstance(target.get("slug"), str):
                alias_targets[model_id] = target["slug"]
            elif "hugging_face_id" in m and not m["hugging_face_id"]:
                closed_weight.add(model_id)
            expiration = m.get("expiration_date")
            if expiration and expiration <= today:  # pragma: no branch
                skipped_deprecated += 1
                continue
            ctx = _cap_context_length(m.get("context_length", 0) or 0)
            name = f"openrouter/{model_id}"
            if _is_excluded_model(name):  # pragma: no branch
                continue
            models[name] = {
                "context_length": ctx,
                "source": "openrouter",
                "decisions": decisions,
                **_openrouter_price_fields(m.get("pricing", {})),
            }
            efforts = (m.get("reasoning") or {}).get("supported_efforts")
            if isinstance(efforts, list):
                models[name]["efforts"] = efforts
    for name, record in models.items():
        model_id = name.removeprefix("openrouter/")
        priced_by = alias_targets.get(model_id, model_id)
        if priced_by in closed_weight:
            record["endpoints_of"] = priced_by
    if verbose:  # pragma: no branch
        print(f"    Found {len(models)} models ({skipped_deprecated} deprecated filtered out)")
    return models


def _openrouter_price_fields(pricing: dict[str, Any]) -> dict[str, Any]:
    """Convert one OpenRouter ``pricing`` object to the catalog's price fields.

    A model's listing headline and each of its endpoints
    (``/api/v1/models/<id>/endpoints``) carry a ``pricing`` object of the
    same shape, so one conversion serves both.

    Args:
        pricing: A ``pricing`` object (USD per token, as strings).

    Returns:
        ``input_price_per_1M`` and ``output_price_per_1M`` (6 decimals),
        plus the cache/image/audio prices and ``prompt_tiers`` it publishes,
        no cache-read price above the input price it applies with (see
        :func:`_cap_cache_reads_at_input`).  A sheet whose prompt or
        completion price is no catalog price (:func:`_per_1m`; OpenRouter
        lists a router whose price varies by request at "-1" per token) is
        :data:`_UNPRICED`: the model is listed, but its figures price nothing.
    """
    inp, out = _per_1m(pricing.get("prompt")), _per_1m(pricing.get("completion"))
    if inp is None or out is None:
        return dict(_UNPRICED)
    sheet = {
        "input_price_per_1M": inp,
        "output_price_per_1M": out,
        **openrouter_cache_prices(pricing),
        **openrouter_prompt_tiers(pricing),
    }
    _cap_cache_reads_at_input(sheet)
    return sheet


_UNPRICED = {"input_price_per_1M": -1.0, "output_price_per_1M": -1.0}
"""The price fields of an OpenRouter model listed without a usable price sheet.

Negative, so no reader takes them for a price: :func:`compute_changes`
leaves such a model's catalog prices alone, and :func:`_lookup_openrouter_pricing`
reports the twin of a vendor model as unpriced.
"""


def _cap_cache_reads_at_input(sheet: dict[str, Any]) -> None:
    """Lower every cache-read price of *sheet* that exceeds the input price it applies with.

    A token read from cache is never billed above a fresh input token.
    OpenRouter's headline can still list one that is:
    ``~deepseek/deepseek-pro-latest`` stood at $0.2066/M input and $0.21/M
    cached input on 2026-11-20 (its cached rate has followed the input
    price rounded to a cent: $0.2428/$0.24, $0.2542/$0.25, $0.1318/$0.13),
    and the verbatim import made ``calculate_cost`` price a cache hit above
    the input it replaces.  Such a rate becomes the input price, which is
    what ``calculate_cost`` bills a cache hit at when a sheet publishes no
    cache-read price.

    The prices of a prompt are the base sheet's, replaced key by key by
    every ``prompt_tiers`` entry the prompt is longer than, in listing
    order (``calculate_cost``).  So the base and each tier threshold are
    one price regime each: in every regime the cache-read price in force
    is held to the input price in force, by lowering it where it is set
    (the base sheet or the tier).  No key is added and no price is raised;
    a regime that takes its cache-read price from the same place (a tier
    without one of its own) is billed the lowered price as well.

    Args:
        sheet: Catalog price fields of one price sheet; updated in place.
    """
    tiers: list[dict[str, Any]] = sheet.get("prompt_tiers", [])
    for threshold in [0, *sorted({tier["min_prompt_tokens"] for tier in tiers})]:
        input_price, holder = sheet["input_price_per_1M"], sheet
        for tier in tiers:
            if tier["min_prompt_tokens"] > threshold:
                continue
            input_price = tier.get("input_price_per_1M", input_price)
            if "cache_read_price_per_1M" in tier:
                holder = tier
        if holder.get("cache_read_price_per_1M", 0.0) > input_price:
            holder["cache_read_price_per_1M"] = input_price


# Every catalog field :func:`_openrouter_price_fields` may set.
_OPENROUTER_PRICE_FIELDS = ("input_price_per_1M", "output_price_per_1M", *_REMOVABLE_PRICE_FIELDS)


# A regional surcharge is a modest multiple of a model's list price (1.1 to
# 1.36 across OpenRouter's closed-weight models on 2026-11-16).  A headline
# further than this above the cheapest standard endpoint is something else
# (that endpoint is at a service tier's price, say: flex is half of standard)
# and is left alone.
_MAX_REGIONAL_SURCHARGE = 1.5


def _openrouter_standard_endpoint_pricing(model_id: str) -> dict[str, Any] | None:
    """Return the ``pricing`` of *model_id*'s cheapest serving standard-tier endpoint.

    ``/api/v1/models/<id>/endpoints`` lists every provider endpoint of a
    model with its own price sheet.  An endpoint counts when it reports
    ``status`` 0 (it is serving), a null ``service_tier`` (``flex`` and
    ``priority`` are opt-in tiers at other prices; an endpoint that does not
    say is not assumed to be standard) and a prompt price above zero.

    Args:
        model_id: The OpenRouter model id, e.g. ``openai/gpt-5.6-sol``.

    Returns:
        The ``pricing`` object with the lowest prompt price (then the lowest
        completion price, then the first listed), or ``None`` when the model
        lists no such endpoint or has no endpoint listing at all (HTTP 404,
        which is said on a line of its own).

    Raises:
        Exception: When the listing cannot be fetched (:func:`api_get`) or a
            price in it is not a number.
    """
    try:
        document = api_get(f"{OPENROUTER_MODELS_URL}/{model_id}/endpoints")
    except HTTPError as exc:
        if exc.code != 404:
            raise
        # OpenRouter's answer about this one model, not an outage: on 2026-12-21
        # openai/gpt-5.6-cyber's 404 ended the lookups of every model after it.
        print(f"  {model_id}: no endpoint listing at OpenRouter, its listed price stands")
        return None
    data = document.get("data") if isinstance(document, dict) else None
    endpoints = data.get("endpoints") if isinstance(data, dict) else None
    sheets: list[dict[str, Any]] = [
        endpoint["pricing"]
        for endpoint in (endpoints if isinstance(endpoints, list) else ())
        if isinstance(endpoint, dict)
        and endpoint.get("status") == 0
        and "service_tier" in endpoint
        and not endpoint["service_tier"]
        and isinstance(endpoint.get("pricing"), dict)
    ]
    priced = [
        (float(sheet.get("prompt") or "0"), float(sheet.get("completion") or "0"), index)
        for index, sheet in enumerate(sheets)
    ]
    paid = [entry for entry in priced if entry[0] > 0]
    return sheets[min(paid)[2]] if paid else None


def prefer_standard_endpoint_prices(openrouter: dict[str, dict]) -> list[str]:
    """Price a closed-weight model listed at a regional surcharge by its standard endpoint.

    The price ``/api/v1/models`` shows for a model is that of one of its
    endpoints, and for a closed-weight model it can be a regional one's.
    Regional endpoints (``azure/us``, ``amazon-bedrock/us-east-1``,
    ``google-vertex/us``) bill a premium over the model's list price, and
    requests to ``https://openrouter.ai``, the ones KISS sends, are not
    routed to them while a standard-priced endpoint exists (OpenRouter's
    In-Region Routing guide, "Regional Endpoints on the Global Domain").
    ``openai/gpt-5.6-sol`` was listed at $4.40/$22 on some days and at
    OpenAI's $4/$20 on others (2026-11-12 to 11-15) while every request was
    billed $4/$20, and each flip rewrote the catalog entry and its aliases;
    ``google/gemini-3.8-flash`` stayed listed, and catalogued, at
    ``google-vertex/us``'s $0.825/$4.125 while Google served it at
    $0.75/$3.75.

    So for every model :func:`fetch_openrouter` marked closed-weight
    (``endpoints_of``) the headline is compared with the model's cheapest
    serving standard-tier endpoint.  When the headline is that endpoint's
    price plus a premium (at least as high on input and on output,
    materially higher on one, and at most :data:`_MAX_REGIONAL_SURCHARGE`
    times it), the endpoint's whole price sheet (base, cache, image, audio
    and long-prompt tiers) replaces the headline's in *openrouter*, before
    anything reads a price from it.  The headline stands in every other
    case: an open-weight model (its hosts compete on price, regional ones
    included), a free or per-request-priced one, a ``:variant``, a model
    with no serving standard-tier endpoint or no endpoint listing (HTTP 404),
    a headline that is already the cheapest, and an endpoint listing that
    cannot be read (after the first such failure no further model is looked
    up in this run, so an outage costs one request's retries).

    Args:
        openrouter: :func:`fetch_openrouter`'s listing; updated in place.

    Returns:
        The names whose fetched prices were replaced, in listing order.
    """
    replaced: list[str] = []
    standard: dict[str, dict[str, Any] | None] = {}  # endpoints_of -> its price fields
    for name, fetched in openrouter.items():
        model_id = fetched.get("endpoints_of")
        if not model_id or ":" in name.split("/")[-1]:
            continue
        head_in, head_out = fetched["input_price_per_1M"], fetched["output_price_per_1M"]
        if head_in <= 0:
            continue
        if model_id not in standard:
            try:
                pricing = _openrouter_standard_endpoint_pricing(model_id)
                standard[model_id] = None if pricing is None else _openrouter_price_fields(pricing)
            except Exception as exc:
                print(
                    f"  WARNING: OpenRouter endpoint listing failed for {model_id} ({exc}); "
                    "keeping the listing's prices from there on"
                )
                break
        own = standard[model_id]
        if own is None:
            continue
        own_in, own_out = own["input_price_per_1M"], own["output_price_per_1M"]
        if (
            own_in <= head_in <= _MAX_REGIONAL_SURCHARGE * own_in
            and own_out <= head_out <= _MAX_REGIONAL_SURCHARGE * own_out
            and (_price_changed(head_in, own_in) or _price_changed(head_out, own_out))
        ):
            for field in _OPENROUTER_PRICE_FIELDS:
                fetched.pop(field, None)
            fetched.update(copy.deepcopy(own))  # an alias and its target share ``own``
            replaced.append(name)
    return replaced


def fetch_gemini(verbose: bool = False) -> dict[str, dict]:
    """Fetch models from Google Gemini API (context lengths, no pricing)."""
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:  # pragma: no branch
        print("  WARNING: GEMINI_API_KEY not set, skipping Gemini")
        return {}
    if verbose:  # pragma: no branch
        print("  Fetching Gemini models...")
    skip_fragments = (
        "-latest",
        "-preview-tts",
        "-image-generation",
        "-image-preview",
        "-customtools",
        "-native-audio",
        "-computer-use",
        "-robotics",
    )
    models: dict[str, dict] = {}
    # The listing is paged: every page after the first is reached through
    # its predecessor's ``nextPageToken``.  A page that cannot be fetched
    # or read (:func:`_listing_rows`) raises (like the first page), so a
    # partial listing never reaches find_deprecated_models, which would
    # retire every model on the pages it did not see.
    cursors = _PageCursors()
    query = {"key": api_key}
    while True:
        data = api_get(f"{GEMINI_MODELS_URL}?{urlencode(query)}", deadline=cursors.deadline)
        for m in _listing_rows(data, "models", "name"):  # pragma: no branch
            model_id = m["name"].replace("models/", "")
            if not model_id.startswith("gemini-"):  # pragma: no branch
                continue
            if any(s in model_id for s in skip_fragments):  # pragma: no branch
                continue
            ctx = _cap_context_length(m.get("inputTokenLimit", 0) or 0)
            methods = m.get("supportedGenerationMethods", [])
            is_emb = "embedContent" in methods
            is_gen = "generateContent" in methods
            models[model_id] = {
                "context_length": ctx,
                "source": "gemini",
                "is_embedding": is_emb,
                "is_generation": is_gen,
            }
        if not data.get("nextPageToken"):
            break
        query["pageToken"] = cursors.follow(data["nextPageToken"])
    if verbose:  # pragma: no branch
        print(f"    Found {len(models)} models")
    return models


def fetch_anthropic(verbose: bool = False) -> dict[str, dict]:
    """Fetch model list from Anthropic API (IDs only, no pricing/context)."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:  # pragma: no branch
        print("  WARNING: ANTHROPIC_API_KEY not set, skipping Anthropic")
        return {}
    if verbose:  # pragma: no branch
        print("  Fetching Anthropic models...")
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    models: dict[str, dict] = {}
    # Paged like Gemini's listing: ``has_more`` + ``last_id`` lead to the
    # next page through ``after_id``; a page that cannot be fetched raises
    # so no partial listing retires the models on the pages not seen.
    cursors = _PageCursors()
    url = ANTHROPIC_MODELS_URL
    while True:
        data = api_get(url, headers=headers, deadline=cursors.deadline)
        for m in _listing_rows(data, "data", "id"):  # pragma: no branch
            model_id = m["id"]
            if not model_id.startswith("claude-"):  # pragma: no branch
                continue
            models[model_id] = {"source": "anthropic"}
        if not data.get("has_more"):
            break
        after_id = cursors.follow(data.get("last_id"))
        url = f"{ANTHROPIC_MODELS_URL}?{urlencode({'after_id': after_id})}"
    if verbose:  # pragma: no branch
        print(f"    Found {len(models)} models")
    return models


def fetch_openai(verbose: bool = False) -> dict[str, dict]:
    """Fetch model list from OpenAI API (IDs only, no pricing or context).

    Filters to models matching _OPENAI_PREFIXES so we only pick up chat /
    embedding models, not internal fine-tune artefacts.  The listing names
    no capability, so a ``text-embedding-*`` id is marked ``is_embedding``
    here, as the other vendors' listings mark theirs.

    Audio-capable chat models (e.g. ``gpt-audio``, ``gpt-audio-mini``,
    ``gpt-4o-audio-preview``) are intentionally *not* filtered out: they
    accept plain text requests on ``/v1/chat/completions`` (audio is an
    optional input/output modality), so they work with KISS's
    ``OpenAICompatibleModel`` and pass the capability probes. Models that
    require entirely different endpoints (``/v1/realtime``,
    ``/v1/audio/transcriptions``, ``/v1/audio/speech``) remain excluded.
    """
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:  # pragma: no branch
        print("  WARNING: OPENAI_API_KEY not set, skipping OpenAI")
        return {}
    if verbose:  # pragma: no branch
        print("  Fetching OpenAI models...")
    data = api_get(OPENAI_MODELS_URL, headers={"Authorization": f"Bearer {api_key}"})
    from kiss.core.models.model_info import _OPENAI_PREFIXES

    skip_fragments = (
        "realtime",
        "transcribe",
        "tts",
        "whisper",
        "dall-e",
        "davinci",
        "babbage",
        "instruct",
        "search-api",
    )
    models: dict[str, dict] = {}
    for m in _listing_rows(data, "data", "id"):  # pragma: no branch
        model_id = m["id"]
        if not model_id.startswith(_OPENAI_PREFIXES):  # pragma: no branch
            continue
        if any(f in model_id for f in skip_fragments):  # pragma: no branch
            continue
        models[model_id] = {
            "source": "openai",
            "is_embedding": model_id.startswith("text-embedding"),
        }
    if verbose:  # pragma: no branch
        print(f"    Found {len(models)} models")
    return models


def _bedrock_control_plane_client() -> Any | None:
    """Return a boto3 ``bedrock`` (control-plane) client, or None without credentials.

    The listing APIs (``ListFoundationModels``, ``ListInferenceProfiles``)
    accept the same credentials as the model adapter: a Bedrock API key
    (bearer token, valid for every Amazon Bedrock and Bedrock Runtime
    action), an access key pair, or boto3's default chain (web-identity
    token, container credentials, a shared profile, an instance role).
    boto3 reads the bearer token only from ``AWS_BEARER_TOKEN_BEDROCK`` in
    the environment, so a token held in the settings key store is exported
    there first.  The region is the one the adapter calls (``AWS_REGION``,
    default ``us-east-1``), so the listing is what that region can serve.
    """
    from kiss.core.config import DEFAULT_CONFIG
    from kiss.core.models.anthropic_model import _bedrock_credentials
    from kiss.core.models.model_info import _ambient_aws_credentials_configured

    access_key, secret_key, session_token, region = _bedrock_credentials()
    bearer_token = DEFAULT_CONFIG.AWS_BEARER_TOKEN_BEDROCK
    if bearer_token:
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = bearer_token
        access_key = secret_key = session_token = ""
    elif not (access_key and secret_key) and not _ambient_aws_credentials_configured():
        return None
    import boto3  # type: ignore[import-untyped]

    return boto3.client(
        "bedrock",
        region_name=region,
        aws_access_key_id=access_key or None,
        aws_secret_access_key=secret_key or None,
        aws_session_token=session_token or None,
    )


def _bedrock_listings(verbose: bool) -> tuple[list[dict], list[dict]] | None:
    """Return Bedrock's ``(foundation models, inference profiles)``, or None without credentials.

    :func:`fetch_bedrock` runs this under a deadline: boto3 bounds the
    silence between two reads, not a credential source that stalls or an
    answer that keeps arriving.

    Raises:
        ImportError: Without ``boto3``.
        Exception: Whatever botocore or :class:`_PageCursors` raised.
    """
    client = _bedrock_control_plane_client()
    if client is None:
        return None
    if verbose:  # pragma: no branch
        print(f"  Fetching Bedrock models ({client.meta.region_name})...")
    foundation = _listing_rows(
        client.list_foundation_models(byProvider="Anthropic"), "modelSummaries", "modelId"
    )
    profiles: list[dict] = []
    cursors = _PageCursors()
    page: dict[str, Any] = {"typeEquals": "SYSTEM_DEFINED", "maxResults": 1000}
    while True:
        response = client.list_inference_profiles(**page)
        profiles.extend(_listing_rows(response, "inferenceProfileSummaries", "inferenceProfileId"))
        if not response.get("nextToken"):
            return foundation, profiles
        page["nextToken"] = cursors.follow(response["nextToken"])


def fetch_bedrock(verbose: bool = False) -> dict[str, dict]:
    """Fetch the Claude and OpenAI GPT ids the configured Bedrock region serves (ids only).

    Two listings make up the result, both keyed ``bedrock/<id>`` so a key
    is the catalog name the ``model()`` factory routes to Bedrock:

    * ``ListFoundationModels`` filtered to the Anthropic provider, keeping
      the ids callable directly (``ON_DEMAND`` inference) — most Claude
      models are ``INFERENCE_PROFILE``-only today and are skipped here;
    * ``ListInferenceProfiles`` (system-defined cross-region profiles such
      as ``us.anthropic.claude-opus-4-6-v1``,
      ``global.anthropic.claude-haiku-4-5-20251001-v1:0`` or
      ``us.openai.gpt-6-astra``), keeping the ``ACTIVE`` ones whose
      underlying model is a Claude or an OpenAI GPT model.

    Only the ids KISS has an adapter for are listed: a Claude id runs
    through the Anthropic SDK's Bedrock client and an OpenAI GPT id
    through the OpenAI-compatible API of Bedrock's runtime endpoint
    (``BedrockOpenAIModel``), which takes inference-profile ids only, so
    the foundation listing stays Anthropic's.  Each value carries
    ``source`` (``"bedrock"``) and the direct name behind the id: under
    ``claude`` a Claude name (see :func:`bedrock_claude_name`), under
    ``openai`` a GPT name (see :func:`bedrock_openai_name`).

    Without SigV4 credentials, without ``boto3``, when Bedrock refuses the
    call (no ``bedrock:ListFoundationModels`` permission, an unknown
    region), when its paged profile listing does not end
    (:class:`_PageCursors`) or when the two listings together are not
    read within :data:`_PAGED_LISTING_DEADLINE_SECONDS`, the listing is
    skipped with a warning and ``{}`` is returned, which
    :func:`find_deprecated_models` treats as "nothing known": no
    ``bedrock/`` entry is retired on the strength of a failed listing.
    """
    from kiss.core.models.model_info import bedrock_claude_name, bedrock_openai_name

    try:
        listings = _call_with_deadline(
            _bedrock_listings, (verbose,), _PAGED_LISTING_DEADLINE_SECONDS
        )
    except ImportError:
        print("  WARNING: boto3 not installed, skipping Bedrock")
        return {}
    except Exception as exc:  # botocore raises per-call exception classes
        print(f"  WARNING: Bedrock listing failed ({exc}), skipping Bedrock")
        return {}
    if listings is None:
        print("  WARNING: no AWS access key pair or credential source, skipping Bedrock")
        return {}
    foundation, profiles = listings

    models: dict[str, dict] = {}
    for summary in foundation:
        if summary.get("modelLifecycle", {}).get("status", "ACTIVE") != "ACTIVE":
            continue
        if "ON_DEMAND" not in summary.get("inferenceTypesSupported", []):
            continue
        name = f"bedrock/{summary['modelId']}"
        claude = bedrock_claude_name(name)
        if claude:
            models[name] = {"source": "bedrock", "claude": claude}
    for profile in profiles:
        if profile.get("status", "ACTIVE") != "ACTIVE":
            continue
        name = f"bedrock/{profile['inferenceProfileId']}"
        claude = bedrock_claude_name(name)
        gpt = bedrock_openai_name(name)
        if claude:
            models[name] = {"source": "bedrock", "claude": claude}
        elif gpt:
            models[name] = {"source": "bedrock", "openai": gpt}
    if verbose:  # pragma: no branch
        gpt_ids = sum("openai" in fetched for fetched in models.values())
        print(f"    Found {len(models) - gpt_ids} Claude ids and {gpt_ids} OpenAI GPT ids")
    return models


def get_current_model_info() -> dict[str, dict]:
    """Return the catalog this run updates as plain dicts keyed like MODEL_INFO.json.

    The entries are read from the target file (the bundled catalog while
    the target does not exist yet), never from the process's
    ``MODEL_INFO``: that table also holds the user's ``MY_MODELS.json``
    models and overrides, which must be neither diffed against the vendor
    listings nor published, and on an installed copy it can come from
    another catalog than the one written.

    Cache prices and ``prompt_tiers`` are the stored ones, never
    ``ModelInfo``'s: ``model_info._apply_cache_pricing`` fills unpublished
    entries with provider defaults, and comparing those derived values
    with OpenRouter's listing would make ``compute_changes`` re-emit (or
    wrongly remove) cache prices on every run.  Only explicitly stored
    fields count as "current".  The ``comment`` of an entry priced as a
    sibling (:func:`_is_price_estimate`) is carried, so that
    ``compute_changes`` replaces the estimate once the model's OpenRouter
    twin has a price.
    """
    from kiss.core.models.model_info import _build_model_info_entry
    from kiss.core.utils import read_text_waiting_for_writer

    try:
        # The read itself finds out whether the target is there: a look
        # first would miss it while Windows publishes an update of it.
        catalog = json.loads(read_text_waiting_for_writer(MODEL_INFO_PATH, regular_only=True))
    except FileNotFoundError:
        catalog = _read_model_info_json(DEFAULT_MODEL_INFO_PATH)
    current: dict[str, dict] = {}
    for name, raw in catalog.items():
        info = _build_model_info_entry(raw)
        entry = {
            "context_length": info.context_length,
            "input_price_per_1M": info.input_price_per_1M,
            "output_price_per_1M": info.output_price_per_1M,
            "fc": info.is_function_calling_supported,
            "emb": info.is_embedding_supported,
            "gen": info.is_generation_supported,
            "dec": info.is_decisions_supported,
            "thinking": info.thinking,
            "alias_of": info.alias_of,
            "use_responses_api": info.use_responses_api,
        }
        for field in _REMOVABLE_PRICE_FIELDS:
            if field in raw:
                entry[field] = raw[field]
        if _is_price_estimate(raw):
            entry["comment"] = raw["comment"]
        current[name] = entry
    return current


def _noop_token_callback(_token: str) -> None:
    """No-op token callback used during capability probes.

    Some vendor models reject Chat Completions requests without
    ``stream=true``. KISS's
    ``OpenAICompatibleModel._stream_text`` only switches on streaming when
    a ``token_callback`` is registered, so probes must register one even
    if they don't care about the streamed deltas — otherwise the request
    is sent non-streaming and the vendor returns HTTP 400.
    """


def _tiny_wav_bytes() -> bytes:
    """Return a minimal valid WAV file (0.1s of 16-bit mono silence at 8kHz).

    Used as probe input for audio-capable chat models, which reject
    text-only requests. Built in-process so the script has no test-asset
    dependency.
    """
    import struct

    sample_rate = 8000
    data = b"\x00\x00" * (sample_rate // 10)
    fmt_chunk = b"fmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16
    )
    data_chunk = b"data" + struct.pack("<I", len(data)) + data
    riff_size = 4 + len(fmt_chunk) + len(data_chunk)
    return b"RIFF" + struct.pack("<I", riff_size) + b"WAVE" + fmt_chunk + data_chunk


def _probe_attachments(model_name: str) -> list[Any] | None:
    """Return the attachments needed to capability-probe ``model_name``.

    Audio-capable chat models (``gpt-audio``, ``gpt-audio-mini``,
    ``gpt-4o-audio-preview``, and their dated snapshots / OpenRouter
    passthroughs) reject text-only requests on ``/v1/chat/completions``
    with HTTP 400: "This model requires that either input content or
    output modality contain audio." Probes for those models must therefore
    include an audio input part; this returns a single tiny silent WAV
    attachment for them and ``None`` for every other model.
    """
    base = model_name.rsplit("/", 1)[-1]
    if "audio" not in base:
        return None
    from kiss.core.models.model import Attachment

    return [Attachment(data=_tiny_wav_bytes(), mime_type="audio/wav")]


UNVERIFIED = "unverified"
"""The ``thinking`` verdict of a probe that endpoint or credential trouble cut short.

Unlike ``None`` ("no level accepted") it never reaches the catalog: a
retest keeps the stored level and its aliases, a new entry gets no level.
"""

_ANTHROPIC_ENDPOINT_ERRORS = frozenset(
    {"rate_limit_error", "api_error", "timeout_error", "overloaded_error"}
)
"""Anthropic's error types for an HTTP 429, 500, 504 and 529.

An ``error`` event inside a stream that had answered 200 carries one in
place of that status, and the SDK raises it with the stream's status.
"""


def _probe_error_status(error: BaseException) -> int | None:
    """Read an HTTP status or a gateway's numeric error code from a model probe."""
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    # OpenAI 3 turns even a gateway's numeric stream code into a string.
    if isinstance(status, str) and re.fullmatch(r"[0-9]{3}", status):
        return int(status)
    return status if isinstance(status, int) else None


def _is_inconclusive_probe_error(exc: Exception) -> bool:
    """Return True when a failed probe says nothing about the model's capability.

    A missing or rejected credential, an account out of credits (402:
    OpenRouter's ``payment_required``, Anthropic's ``billing_error``), a
    rate limit, a timeout, a dropped connection or a vendor 5xx is trouble
    with the endpoint, the key or the account, not a verdict on the model,
    so the capability it was testing must keep its stored value.  Only a
    definitive rejection of the request itself (an unknown model, an
    unsupported parameter) or an empty answer is a verdict.  A transport
    failure is recognised by type: the builtin
    ``TimeoutError`` / ``ConnectionError``, httpx's (what google-genai and
    the decisions adapter raise or wrap) and the openai / anthropic SDKs'
    ``APIConnectionError``.  Status codes are read from the openai /
    anthropic SDK (``status_code``), google-genai (``code``) and the
    decisions adapter's ``KISSError`` message (``HTTP nnn``); an error
    with the status 200 was reported inside a stream, and its type
    decides (:data:`_ANTHROPIC_ENDPOINT_ERRORS`).  An adapter
    wraps the SDK's error in its own (``raise KISSError(...) from err``),
    so the ``__cause__`` chain is walked, outermost verdict first.  Each
    error of the chain is first put to the Responses probe's test of a
    transient error, which also knows a failure the vendor's server
    reported inside the stream (a 5xx or 429 of a request already
    accepted) by the provider's code on the error, and OpenRouter's
    "Provider returned error", which it may report as its own 400.

    Args:
        exc: The exception a probe caught.
    """
    import httpx
    from anthropic import APIConnectionError as AnthropicConnectionError
    from openai import APIConnectionError as OpenAIConnectionError

    from kiss.scripts.update_responses_api_support import _is_transient_error

    transport = (
        TimeoutError,
        ConnectionError,
        httpx.TransportError,
        AnthropicConnectionError,
        OpenAIConnectionError,
    )
    error: BaseException | None = exc
    while error is not None:
        if isinstance(error, transport) or _is_transient_error(error):
            return True
        status = _probe_error_status(error)
        if status == 200:
            return getattr(error, "type", None) in _ANTHROPIC_ENDPOINT_ERRORS
        if status is None:
            match = re.search(r"\bHTTP (\d{3})\b", str(error))
            status = int(match.group(1)) if match else None
        if status is not None:
            return status in (401, 402, 403, 408, 429) or status >= 500
        error = error.__cause__
    return False


def _probe_credential_configured(model_name: str) -> bool:
    """Return whether the key the probes of ``model_name`` would send is configured.

    Without it every probe would fail before reaching the vendor, which
    says nothing about the model; a provider the registry does not know
    counts as configured so that its probes decide.

    Args:
        model_name: The catalog name about to be probed.
    """
    from kiss.core.models.model_info import _configured_providers, get_model_provider

    return _configured_providers().get(get_model_provider(model_name), True)


def test_generate(model_name: str, model_config: dict[str, Any] | None = None) -> bool | None:
    """Live-probe plain text generation.

    Args:
        model_name: The catalog name to probe.
        model_config: Passed to the ``model()`` factory;
            :func:`test_model_capabilities` pins the transport with it.

    Returns:
        True when the model answered, False when the request was
        rejected or answered empty, None when endpoint or credential
        trouble (:func:`_is_inconclusive_probe_error`) left it untested.
    """
    from kiss.core.models.model_info import model as create_model

    try:
        m = create_model(model_name, model_config=model_config, token_callback=_noop_token_callback)
        m.initialize("Say hello in one word.", attachments=_probe_attachments(model_name))
        text, _ = m.generate()
        return bool(text and text.strip())
    except Exception as e:
        logger.debug("Exception caught", exc_info=True)
        return None if _is_inconclusive_probe_error(e) else False


def test_embedding(model_name: str) -> bool | None:
    """Live-probe embeddings; ``None`` when endpoint or credential trouble left it unknown."""
    from kiss.core.models.model_info import model as create_model

    try:
        m = create_model(model_name)
        m.initialize("")
        vec = m.get_embedding("Hello world")
        return isinstance(vec, list) and len(vec) > 0
    except Exception as e:
        logger.debug("Exception caught", exc_info=True)
        return None if _is_inconclusive_probe_error(e) else False


def test_decisions(model_name: str) -> bool | None:
    """Live-probe a decisions model with one question of each type.

    The candidate is not in the catalog yet, so the ``model()`` factory
    cannot route it; the adapter is built directly against OpenRouter.
    Passes when the endpoint answers all three questions with the
    documented shapes (a ``noul`` probability, a ``choice`` key, a
    ``score`` value).

    Args:
        model_name: Catalog name, e.g. ``openrouter/~typesafe/jev-latest``.

    Returns:
        True when the probe round-trips, False when the endpoint rejected
        it or answered off-shape, None when the key is missing or the
        failure was endpoint trouble (:func:`_is_inconclusive_probe_error`).
    """
    from kiss.core.models.decisions_model import DecisionsModel, choice, noul, score

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        return None
    try:
        m = DecisionsModel(model_name, api_key=api_key)
        answers = m.decide(
            "The package arrived crushed and the item inside is broken.",
            {
                "damaged": noul("Was the delivered item damaged?"),
                "issue": choice("What kind of issue is this?", ["damage", "delay", "other"]),
                "severity": score("How severe is the problem?", ["minor", "moderate", "severe"]),
            },
        )["answers"]
        return (
            isinstance(answers["damaged"].get("noul"), (int, float))
            and answers["issue"].get("choice") in ("damage", "delay", "other")
            and isinstance(answers["severity"].get("score"), (int, float))
        )
    except Exception as e:
        logger.debug("Exception caught", exc_info=True)
        return None if _is_inconclusive_probe_error(e) else False


_THINKING_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
"""The default ``reasoning_effort`` scale, in ascending order of effort.

Every vendor without an entry in :func:`_thinking_scale_for` uses it;
OpenAI's own models add ``max`` (:data:`_OPENAI_THINKING_LEVELS`)."""

_OPENAI_THINKING_LEVELS: tuple[str, ...] = (*_THINKING_LEVELS, "max")
"""The ``reasoning.effort`` scale of OpenAI's own models, in ascending order.

GPT-5.6 and the GPT-6 family take ``max`` above ``xhigh``; ``gpt-5.5``
and older answer HTTP 400 ("Supported values are: 'none', 'low',
'medium', 'high', and 'xhigh'").  OpenAI takes ``max`` over
``/v1/responses`` only: ``/v1/chat/completions`` refuses it for every
model ("Supported values are: 'low', 'medium', 'high', and 'xhigh'" for
``gpt-6.3-astra``), so an entry carries it only beside
``use_responses_api`` (:func:`_write_entry_with_thinking_split`).  Source:
https://developers.openai.com/api/docs/guides/reasoning."""

_MOONSHOT_THINKING_LEVELS: tuple[str, ...] = ("low", "high", "max")
"""The Moonshot/Kimi ``reasoning_effort`` scale, in ascending order.

Kimi K3 accepts ``low`` / ``high`` / ``max`` (vendor default ``max``);
``medium`` and ``xhigh`` are rejected with HTTP 400, and thinking cannot
be disabled. Source:
https://platform.kimi.ai/docs/guide/use-reasoning-effort."""

_ALL_THINKING_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
"""Union of every vendor scale, used when sweeping generated ``-{level}``
aliases regardless of which scale produced them."""

_ANTHROPIC_EFFORT_LEVELS_NO_XHIGH: tuple[str, ...] = ("low", "medium", "high", "max")
"""Effort scale of Opus 4.6 and Sonnet 4.6: ``max`` is accepted but ``xhigh``
returns HTTP 400 ("Not every model that supports max supports xhigh")."""

_ANTHROPIC_EFFORT_LEVELS_OPUS_4_5: tuple[str, ...] = ("low", "medium", "high")
"""Effort scale of Opus 4.5 (the only extended-thinking-only model with
effort): ``xhigh`` and ``max`` return HTTP 400."""


def _anthropic_effort_scale(model_name: str) -> tuple[str, ...]:
    """Return the ``output_config.effort`` scale for a direct ``claude-*`` model.

    The ladder depends on the model generation (see the per-model
    availability table in the effort docs):

    * Opus 4.5 → ``low`` / ``medium`` / ``high``;
    * Opus 4.6 and Sonnet 4.6 → ``low`` / ``medium`` / ``high`` / ``max``;
    * every other Claude (Opus 4.7+, Sonnet 5+, Fable, Mythos, ...) → the
      full :data:`kiss.core.models.anthropic_model.ANTHROPIC_EFFORT_LEVELS`
      ladder.  ``AnthropicModel`` sends the level
      ``model_config["reasoning_effort"]`` selects, else the catalog
      ``thinking`` level of the entry — the base entry's own level
      (``high``, the cap :func:`_write_entry_with_thinking_split` stores on
      a base) for a bare name, the suffix level for a generated
      ``-{level}`` alias — exactly as the OpenAI adapters send
      ``reasoning_effort``; so the probe result written here is the effort
      the bare name runs at, not a nominal cap.

    Models that reject the parameter altogether (Haiku 4.5, Sonnet 4.5)
    fail every probe in :func:`detect_thinking_level`, so the scale
    returned for them never materializes an alias.

    Args:
        model_name: A direct ``claude-*`` catalog key.

    Returns:
        The ordered tuple of effort levels to probe and alias.
    """
    from kiss.core.models.anthropic_model import ANTHROPIC_EFFORT_LEVELS, _parse_claude_version

    version = _parse_claude_version(model_name)
    if version is not None:
        family, major, minor = version
        if family == "opus" and major == 4 and minor == 5:
            return _ANTHROPIC_EFFORT_LEVELS_OPUS_4_5
        if family in ("opus", "sonnet") and major == 4 and minor == 6:
            return _ANTHROPIC_EFFORT_LEVELS_NO_XHIGH
    return ANTHROPIC_EFFORT_LEVELS

_MOONSHOT_MODEL_PREFIXES: tuple[str, ...] = (
    "openrouter/moonshotai/",
    "openrouter/~moonshotai/",
)
"""Catalog-key prefixes of Moonshot/Kimi models, which only OpenRouter routes."""

_GROK_EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high")
"""The xAI Grok ``reasoning_effort`` scale for the ``grok-4.3`` / ``grok-4.5``
family. xAI docs (https://docs.x.ai/developers/model-capabilities/text/reasoning)
document three levels; ``xhigh`` and ``max`` are rejected and thinking cannot
be disabled entirely for these models."""

_GROK_3_MINI_EFFORT_LEVELS: tuple[str, ...] = ("low", "high")
"""The xAI ``grok-3-mini`` / ``grok-3-mini-beta`` ``reasoning_effort`` scale.
Unlike ``grok-4.5``/``grok-4.3``, the mini family accepts ONLY ``low`` and
``high`` — ``medium`` returns HTTP 400 (docs.x.ai). The alias-writer emits
``-low`` and ``-high`` siblings only; a bogus ``-medium`` alias would be a
correctness bug."""

_GEMINI_THINKING_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
"""The Gemini ``thinking_config.thinking_level`` scale that ``GeminiModel``
sends. ``gemini-4-neon`` and ``gemini-4-hydrogen`` accept all four;
``gemini-4-argon``, ``gemini-4-carbon`` and ``gemini-3.8-flash`` reject
``xhigh`` with HTTP 400 ("Thinking level XHIGH is not supported for this
model") and stop at ``high`` (live probe, 2026-12-01; thinking-level table
of https://ai.google.dev/gemini-api/docs/thinking).  ``minimal`` is left
out: the Gemini 4 models reject it.  Models without thinking levels
(Gemini 2.5) reject them all.  OpenRouter's ``google/gemini-*`` slugs run
the same ladder (``reasoning.supported_efforts`` of its model listing) and
mirror their direct twin (:func:`_sync_openrouter_gemini_thinking`)."""

_OPENROUTER_GEMINI_PREFIX = "openrouter/google/gemini-"
"""Catalog-key prefix of the Gemini models routed through OpenRouter.

The ``openrouter/~google/*-latest`` rolling aliases are not covered: they
name no fixed Gemini model, so no direct twin exists.
"""

_XAI_MODEL_PREFIXES: tuple[str, ...] = (
    "openrouter/x-ai/",
    "openrouter/~x-ai/",
)
"""Catalog-key prefixes for xAI Grok models. Only routed through OpenRouter
today; a direct-xAI namespace can be added here alongside if/when KISS adds
a native xAI backend."""

_GLM_5_2_EFFORT_LEVELS: tuple[str, ...] = ("high", "max")
"""The z-ai ``GLM-5.2`` ``reasoning_effort`` scale. Per Zhipu docs the native
levels are ``high`` and ``max``; OpenRouter's Zhipu routes accept both plus
``xhigh`` as an alias for ``max``, so the source-of-truth 2-level ladder is
preserved and ``xhigh`` is not materialized. Every other GLM (4.5 / 4.6 /
4.7 / 5.0 / 5.1 / 5v-turbo) uses the older ``thinking.type`` boolean surface
and is deliberately kept behind the probe gate."""

_GLM_5_2_MODEL_PREFIXES: tuple[str, ...] = (
    "openrouter/z-ai/",
    "openrouter/~z-ai/",
)
"""Catalog-key prefixes under which a ``GLM-5.2`` model may appear. The
narrower :func:`_is_glm_5_2_family` predicate refines the check to the
5.2 base name; other GLMs sharing these prefixes stay gated out."""

_OPENROUTER_LISTED_LADDERS: dict[str, tuple[str, ...]] = {
    "openrouter/deepseek/deepseek-v4.1-flash": ("low", "high", "max"),
    "openrouter/meta/muse-ember": ("low", "medium", "high", "xhigh", "max"),
    "openrouter/tencent/hy4.1-flash": ("high",),
}
"""Catalog-key prefixes of further OpenRouter-only model families with an effort
ladder, each with its scale.

The scales are the ``reasoning.supported_efforts`` of OpenRouter's listing
(2026-12-27): DeepSeek V4.1 Flash takes ``low`` / ``high`` / ``max`` (default
``high``), Meta's Muse Ember ``low`` … ``max`` (default ``max``; its ``minimal``
is not materialized) and Tencent's Hy4.1 flash ``high`` alone (its other
setting, ``none``, turns reasoning off).  OpenRouter answers 200 at every
level for these models too (live probe, 2026-12-27), so their ladder is not
probed: :func:`_sync_openrouter_listed_thinking` reads its top off the listing,
as for the OpenAI slugs (:data:`_OPENROUTER_LISTED_PREFIXES`)."""


def _is_grok_effort_family(model_name: str) -> bool:
    """Return True for xAI Grok models that accept ``reasoning_effort``.

    Admits only the three ``reasoning_effort``-capable Grok families:
    ``grok-4.5``, ``grok-4.3`` (three-level ladder), and ``grok-3-mini`` /
    ``grok-3-mini-beta`` (two-level ladder). Every other Grok slug —
    including the boolean-thinking ``grok-4`` / ``grok-4-fast`` /
    ``grok-4.20`` / ``grok-4.20-multi-agent`` / ``grok-4.1-fast`` and every
    non-reasoning legacy Grok (``grok-3``, ``grok-2*``, ``grok-code-*``,
    ``grok-build-*``, ``grok-beta``, ``grok-vision-*``, ``grok-latest``) —
    stays behind the probe gate: those models either don't accept the
    parameter at all or repurpose it for agent count rather than depth.

    The match is on the last ``/``-separated segment, case-insensitively,
    so it covers both ``openrouter/x-ai/grok-4.5`` and any future direct
    xAI routing.

    Args:
        model_name: The catalog key of the model.

    Returns:
        True when the model belongs to the Grok reasoning-effort family.
    """
    base = model_name.rsplit("/", 1)[-1].lower()
    return _is_grok_3_mini_family(model_name) or base in ("grok-4.5", "grok-4.3")


def _is_grok_3_mini_family(model_name: str) -> bool:
    """Return True when ``model_name`` is a ``grok-3-mini`` variant.

    ``grok-3-mini`` and ``grok-3-mini-beta`` accept only ``low`` and
    ``high`` (no ``medium``), unlike ``grok-4.5``/``grok-4.3`` which
    accept ``low``/``medium``/``high``. Distinguishing them is critical
    to :func:`_thinking_scale_for`: emitting a ``-medium`` alias for a
    ``grok-3-mini`` model would fabricate a level the API rejects.
    """
    base = model_name.rsplit("/", 1)[-1].lower()
    return base in ("grok-3-mini", "grok-3-mini-beta")


def _is_glm_5_2_family(model_name: str) -> bool:
    """Return True when ``model_name`` is exactly a z-ai GLM-5.2 model.

    Per the November 2026 audit, ``openrouter/z-ai/glm-5.2`` is the
    **only** Zhipu / GLM entry that accepts the ``reasoning_effort`` API
    surface (native values ``high`` and ``max``). Every other GLM (4.5 /
    4.6 / 4.7 / 5.0 / 5.1 / 5v-turbo / ``glm-4.5-air`` etc.) uses the older
    ``thinking.type`` boolean and must stay behind the probe gate.

    The match requires:

    * a recognized GLM-5.2 route prefix (``openrouter/z-ai/``,
      ``openrouter/~z-ai/``), AND
    * a last-segment name equal to ``glm-5.2`` (case-insensitive) — so a
      hypothetical ``glm-5.2v-turbo`` or ``glm-5.2-air`` stays gated out
      unless it is separately verified to accept ``reasoning_effort``.

    Args:
        model_name: The catalog key of the model.

    Returns:
        True when the model is exactly a GLM-5.2 base.
    """
    if not model_name.startswith(_GLM_5_2_MODEL_PREFIXES):
        return False
    base = model_name.rsplit("/", 1)[-1].lower()
    return base == "glm-5.2"


def _is_kimi_k3_family(model_name: str) -> bool:
    """Return True when ``model_name`` is a Kimi K3-generation model.

    ``reasoning_effort`` is a K3-introduced API surface: Moonshot's docs
    define it (``low``/``high``/``max``) for ``kimi-k3*`` only, while
    K2.x models control thinking via the separate ``thinking.type``
    request field and ``moonshot-v1-*`` models have no thinking at all.
    The probe gate in :func:`detect_thinking_level` therefore admits only
    the K3 family — probing older Moonshot models through a gateway that
    silently drops unknown parameters (e.g. a passthrough that ignores
    ``reasoning_effort``) would otherwise fabricate alias levels the
    model does not honor.

    The check is on the last ``/``-separated segment, case-insensitively
    (``openrouter/moonshotai/kimi-k3``).

    Args:
        model_name: The catalog key of the model.

    Returns:
        True when the model belongs to the Kimi K3 family.
    """
    base = model_name.rsplit("/", 1)[-1].lower()
    return base.startswith("kimi-k3")


def _thinking_scale_for(model_name: str) -> tuple[str, ...]:
    """Return the ascending ``reasoning_effort`` scale for ``model_name``.

    The scale is vendor-specific:

    * Moonshot/Kimi models use :data:`_MOONSHOT_THINKING_LEVELS`
      (``low``/``high``/``max``).
    * xAI ``grok-3-mini`` / ``grok-3-mini-beta`` use
      :data:`_GROK_3_MINI_EFFORT_LEVELS` (``low``/``high``).
    * xAI ``grok-4.5`` / ``grok-4.3`` use :data:`_GROK_EFFORT_LEVELS`
      (``low``/``medium``/``high``).
    * z-ai ``GLM-5.2`` uses :data:`_GLM_5_2_EFFORT_LEVELS`
      (``high``/``max``).
    * Direct ``gemini-*`` models and their ``openrouter/google/gemini-*``
      slugs use :data:`_GEMINI_THINKING_LEVELS`
      (``low``/``medium``/``high``/``xhigh``).
    * Direct ``claude-*`` models use the Anthropic ``output_config.effort``
      ladder from :func:`_anthropic_effort_scale` (up to
      ``low``/``medium``/``high``/``xhigh``/``max``); a ``bedrock/`` id,
      an ``openrouter/anthropic/claude-*`` slug and a ``cc/claude-*`` key
      use the ladder of the Claude model behind them (OpenRouter forwards
      ``reasoning.effort`` to Anthropic unchanged; the Claude Code CLI
      takes the level as ``--effort``).
    * OpenAI's own models (``gpt-*``, ``o3``, …) and their OpenRouter
      slugs (``openrouter/openai/``, ``openrouter/~openai/``) use
      :data:`_OPENAI_THINKING_LEVELS`
      (``low``/``medium``/``high``/``xhigh``/``max``); the open-weight
      ``openrouter/openai/gpt-oss-*`` entries among them naturally top
      at ``high``.
    * DeepSeek V4.1 Flash, Meta's Muse Ember and Tencent's Hy4.1 flash on
      OpenRouter use their scale of :data:`_OPENROUTER_LISTED_LADDERS`.
    * Every other model uses the default ladder :data:`_THINKING_LEVELS`
      (``low``/``medium``/``high``/``xhigh``) — including an OpenAI GPT
      id on Bedrock (``bedrock/us.openai.gpt-6-astra``), where ``max``
      is unverified, and a ``codex/`` key, which carries no level.

    Every scale is required to contain ``"high"`` — the level stored on
    base entries when the detected maximum is higher (see
    :func:`_write_entry_with_thinking_split`).

    Args:
        model_name: The catalog key of the model.

    Returns:
        The ordered tuple of levels the vendor accepts.
    """
    if model_name.startswith(_MOONSHOT_MODEL_PREFIXES):
        return _MOONSHOT_THINKING_LEVELS
    if model_name.startswith(_XAI_MODEL_PREFIXES) and _is_grok_effort_family(model_name):
        if _is_grok_3_mini_family(model_name):
            return _GROK_3_MINI_EFFORT_LEVELS
        return _GROK_EFFORT_LEVELS
    if _is_glm_5_2_family(model_name):
        return _GLM_5_2_EFFORT_LEVELS
    if model_name.startswith(("gemini-", _OPENROUTER_GEMINI_PREFIX)):
        return _GEMINI_THINKING_LEVELS
    if model_name.startswith("claude-"):
        return _anthropic_effort_scale(model_name)
    if model_name.startswith("bedrock/"):
        from kiss.core.models.model_info import bedrock_claude_name, bedrock_openai_name

        if bedrock_openai_name(model_name) is not None:
            return _THINKING_LEVELS
        return _anthropic_effort_scale(bedrock_claude_name(model_name) or model_name)
    if model_name.startswith(_OPENROUTER_CLAUDE_PREFIX):
        return _anthropic_effort_scale(_openrouter_claude_slug(model_name))
    if model_name.startswith(_CLAUDE_CODE_PREFIX):
        return _anthropic_effort_scale(model_name.removeprefix(_CLAUDE_CODE_PREFIX))
    if model_name.startswith(_OPENROUTER_OPENAI_PREFIXES) or _is_direct_openai(model_name):
        return _OPENAI_THINKING_LEVELS
    for prefix, scale in _OPENROUTER_LISTED_LADDERS.items():
        if model_name.startswith(prefix):
            return scale
    return _THINKING_LEVELS


def _is_direct_openai(model_name: str) -> bool:
    """Return whether ``model_name`` is a model of OpenAI's own API.

    True for the ``gpt-*`` / ``o3`` / … keys, false for a ``codex/`` key
    (the Codex CLI's route) and for every key with a routing prefix.
    """
    from kiss.core.models.model_info import _OPENAI_PREFIXES

    return model_name.startswith(_OPENAI_PREFIXES) and not model_name.startswith("codex/")


def _base_thinking_level(scale: tuple[str, ...], max_level: str) -> str:
    """Return the level a base entry stores when its ladder ``scale`` tops out at ``max_level``.

    At most ``high``: the levels above it are reached through the generated
    ``-xhigh`` / ``-max`` siblings (see :func:`_write_entry_with_thinking_split`),
    so this is the effort a request to the base name carries by default.

    Args:
        scale: The model's vendor ladder (:func:`_thinking_scale_for`).
        max_level: The highest level of ``scale`` the model accepts.
    """
    return "high" if scale.index(max_level) > scale.index("high") else max_level


def _default_effort(model_name: str, thinking: str | None) -> str | None:
    """Return the effort a request to ``model_name`` carries by default once its level is written.

    Args:
        model_name: The catalog key of a base entry.
        thinking: The level the entry is written with (``None``: none), see
            :func:`_write_entry_with_thinking_split`.
    """
    scale = _thinking_scale_for(model_name)
    return _base_thinking_level(scale, thinking) if thinking in scale else thinking


def detect_thinking_level(
    model_name: str,
    model_config: dict[str, Any] | None = None,
    abandoned: threading.Event | None = None,
) -> str | None:
    """Detect the highest ``reasoning_effort`` level the model accepts.

    ``model_config`` is passed to the ``model()`` factory beside the
    probed level; :func:`test_model_capabilities` pins the transport with it.
    It also passes ``abandoned``, the event it sets once it has stopped
    waiting for the model's probes: no further level is asked for then, and
    the answer is :data:`UNVERIFIED`.

    Probes each level of the model's vendor scale (see
    :func:`_thinking_scale_for`) in descending order — ``max``, ``xhigh``,
    ``high``, ``medium``, ``low`` for OpenAI's own models; ``max``,
    ``high``, ``low`` for Moonshot/Kimi — by issuing a minimal generate
    call with ``model_config={"reasoning_effort": <level>}`` explicitly so
    that the vendor's API itself decides the verdict, regardless of
    whether the model is already flagged in ``MODEL_INFO``
    (:func:`_probe_level_config` words the request per vendor).
    Returns the first (highest) level that succeeds, or ``None`` if none
    did. Levels below the returned one are assumed supported too — the
    probed vendors accept every level of their scale once they accept any.

    The verdict is for the route the probe runs on: the one ``model_config``
    pins, else the catalog's.  One of OpenAI's own models is asked for
    ``max`` over ``/v1/responses`` only: its Chat Completions route has no
    such level (HTTP 400 for every model), so there the probe starts at
    ``xhigh``, and :func:`_probe_capabilities` asks again once the model is
    known to work over ``/v1/responses``.

    Returns ``None`` (without making any API call) for backends that don't
    accept ``reasoning_effort`` at all:

    * ``codex/*`` — routed through the Codex CLI, which controls reasoning
      via its own ``model_reasoning_effort`` config rather than per-call.
    * ``cc/*`` — routed through the Claude Code CLI, which runs an
      unsupported ``--effort`` level at the highest one below it instead
      of rejecting it, so a probe proves nothing; the level is mirrored
      from the direct ``claude-*`` twin by :func:`_sync_claude_code_thinking`.
    * Variants known to reject ``reasoning_effort`` entirely: OpenAI's
      ``-pro`` models (:func:`_is_excluded_openai_pro`), ``-chat-latest``
      and ``-image``.

    Direct ``claude-*`` models ARE probed: ``AnthropicModel`` translates
    ``reasoning_effort`` into ``output_config.effort``, and the Messages
    API rejects unsupported levels with HTTP 400, so the same descending
    probe yields the model's ladder top (see :func:`_anthropic_effort_scale`
    for the per-generation ladders). Claude models without the effort
    parameter (Haiku 4.5, Sonnet 4.5) fail every level and return ``None``.

    Direct ``gemini-*`` models are probed too, the ``-pro`` ones included
    (Gemini 3.1 Pro takes ``low`` / ``medium`` / ``high``).  The probe
    asks for the level as ``thinking_config.thinking_level`` itself
    (:func:`_probe_level_config`), which Gemini 2.5 models and unsupported
    levels reject with HTTP 400: ``GeminiModel`` lowers a
    ``reasoning_effort`` of ``xhigh`` to ``high`` for a model the catalog
    lists without an ``-xhigh`` alias, so that spelling would pass on
    every model.  An ``xhigh`` verdict (``gemini-4-neon``) makes
    :func:`_write_entry_with_thinking_split` emit the ``-low`` …
    ``-xhigh`` aliases, a ``high`` one (``gemini-4-argon``) ``-low`` /
    ``-medium`` / ``-high``.

    Also returns ``None`` without an API call for:

    * Moonshot models outside the Kimi K3 family (K2.x controls thinking
      via ``thinking.type``, ``moonshot-v1-*`` has none; see
      :func:`_is_kimi_k3_family`).
    * xAI Grok models outside the reasoning-effort family: only
      ``grok-4.5``, ``grok-4.3``, ``grok-3-mini``, and ``grok-3-mini-beta``
      are probed (see :func:`_is_grok_effort_family`). The boolean-only
      variants (``grok-4``, ``grok-4-fast``, ``grok-4.20*``, ``grok-4.1*``,
      etc.) either don't accept ``reasoning_effort`` or repurpose the
      levels for agent count rather than depth.
    * GLMs other than exactly ``GLM-5.2`` (see :func:`_is_glm_5_2_family`).
    * ``openrouter/anthropic/*`` — OpenRouter accepts every level for
      every Claude model, so a probe proves nothing; the level is mirrored
      from the direct twin by :func:`_sync_openrouter_claude_thinking`.
    * ``openrouter/google/*`` — OpenRouter answers 200 at ``xhigh`` for
      every Gemini model (``gemini-4-argon`` included, which Google
      refuses at that level), so the level of an
      ``openrouter/google/gemini-*`` slug is mirrored from its direct
      twin by :func:`_sync_openrouter_gemini_thinking`.
    * ``openrouter/openai/*`` and ``openrouter/~openai/*`` — OpenRouter
      answers 200 at every level for every OpenAI model too (see
      :data:`_OPENROUTER_OPENAI_PREFIXES`); the ladder is read off the
      listing by :func:`_sync_openrouter_listed_thinking`, as is that of
      the families of :data:`_OPENROUTER_LISTED_LADDERS`.
    * Every other vendor not yet verified to support the parameter (only
      OpenAI's own models, Kimi K3, the xAI Grok effort family, and z-ai
      GLM-5.2 are probed).
    """
    from kiss.core.models.model_info import (
        _OPENAI_PREFIXES,
        _lookup_model_info,
        _wants_responses_api,
    )

    if model_name.startswith(("codex/", "cc/")):
        return None
    if _is_excluded_openai_pro(model_name) or any(
        marker in model_name for marker in ("chat-latest", "-image")
    ):
        return None
    is_openai = model_name.startswith(_OPENAI_PREFIXES) and not model_name.startswith(
        "text-embedding"
    )
    is_anthropic = model_name.startswith("claude-")
    is_moonshot_k3 = model_name.startswith(_MOONSHOT_MODEL_PREFIXES) and _is_kimi_k3_family(
        model_name
    )
    is_grok_effort = model_name.startswith(_XAI_MODEL_PREFIXES) and _is_grok_effort_family(
        model_name
    )
    is_glm_5_2 = _is_glm_5_2_family(model_name)
    if not (
        model_name.startswith("gemini-")
        or is_openai
        or is_anthropic
        or is_moonshot_k3
        or is_grok_effort
        or is_glm_5_2
    ):
        return None

    from kiss.core.models.model_info import model as create_model

    scale = _thinking_scale_for(model_name)
    if is_openai and not _wants_responses_api(_lookup_model_info(model_name), model_config):
        scale = _THINKING_LEVELS  # Chat Completions: no ``max``
    for level in reversed(scale):
        if abandoned is not None and abandoned.is_set():
            return UNVERIFIED
        try:
            m = create_model(
                model_name,
                model_config={**(model_config or {}), **_probe_level_config(model_name, level)},
                token_callback=_noop_token_callback,
            )
            m.initialize("Say hello in one word.", attachments=_probe_attachments(model_name))
            text, _ = m.generate()
            if text and text.strip():
                return level
        except Exception as e:
            logger.debug("Exception caught", exc_info=True)
            if _is_inconclusive_probe_error(e):
                # The ladder's maximum is unknown: a lower level answering
                # would wrongly demote the stored level and delete aliases.
                return UNVERIFIED
            continue
    return None


def _probe_level_config(model_name: str, level: str) -> dict[str, Any]:
    """Return the ``model_config`` entry asking ``model_name`` for the effort ``level``.

    A direct ``gemini-*`` model is asked through its native
    ``thinking_config.thinking_level``, which ``GeminiModel`` sends as
    given; its ``reasoning_effort`` would be lowered from ``xhigh`` to
    ``high`` for a model the catalog lists without an ``-xhigh`` alias,
    so the vendor would never see the level being probed.  Every other
    model is asked through ``reasoning_effort``.
    """
    if model_name.startswith("gemini-"):
        return {"thinking_config": {"thinking_level": level}}
    return {"reasoning_effort": level}


_ALLOWED_ARITHMETIC_NODES = (
    "Expression",
    "BinOp",
    "UnaryOp",
    "Constant",
    "Add",
    "Sub",
    "Mult",
    "Div",
    "FloorDiv",
    "Mod",
    "USub",
    "UAdd",
)
# ``**`` is deliberately NOT allowed: a hostile expression like
# ``9**9**9**9`` would pin the CPU and exhaust memory before any
# whitelist of node types could help.


def safe_arithmetic(expression: str) -> str:
    """Evaluate a plain arithmetic expression without executing code.

    Capability probes hand this to live third-party models as a
    ``calculator`` tool, so the argument is **attacker-controlled**: a
    model can return ``__import__('os').system(...)`` as the expression.
    A bare ``eval`` would execute it with the developer's privileges.
    This evaluator therefore parses the expression with :mod:`ast` and
    accepts only numeric literals combined with ``+ - * / // %`` and
    unary sign — anything else (names, calls, attributes, subscripts,
    strings, and ``**``, which enables CPU/memory exhaustion) is rejected.

    Args:
        expression: A math expression string like ``'25*4'``.

    Returns:
        The numeric result as a string, or ``"error"`` when the
        expression is not plain arithmetic (a probe only needs the happy
        path; models that send garbage simply get an error result back).
    """
    import ast

    try:
        tree = ast.parse(expression, mode="eval")
        for node in ast.walk(tree):
            if type(node).__name__ not in _ALLOWED_ARITHMETIC_NODES:
                return "error"
            if isinstance(node, ast.Constant) and not isinstance(
                node.value, (int, float)
            ):
                return "error"
        return str(eval(compile(tree, "<arithmetic>", "eval"), {"__builtins__": {}}))
    except Exception:
        logger.debug("Exception caught", exc_info=True)
        return "error"


# The wire tool name is this function's ``__name__`` (the schema builder uses
# it), so it must stay ``calculator``: the probes check the model called
# exactly that tool.
def calculator(expression: str = "") -> str:
    """Compute a math expression.

    Args:
        expression: A math expression string like '25*4'.
    """
    return safe_arithmetic(expression)


def test_function_calling(
    model_name: str, model_config: dict[str, Any] | None = None
) -> bool | None:
    """Live-probe tool calling; ``None`` when endpoint or credential trouble left it unknown.

    The model must call the one tool it is offered: an answer that names
    another tool (a built-in of the vendor's, an invented one) is one the
    agent loop could not run.

    ``model_config`` is passed to the ``model()`` factory;
    :func:`test_model_capabilities` pins the transport with it.
    """
    from kiss.core.models.model_info import model as create_model

    try:
        m = create_model(model_name, model_config=model_config, token_callback=_noop_token_callback)
        m.initialize(
            "What is 2+3? Use the calculator tool.",
            attachments=_probe_attachments(model_name),
        )
        calls, _, _ = m.generate_and_process_with_tools({"calculator": calculator})
        return bool(calls) and all(call["name"] == "calculator" for call in calls)
    except Exception as e:
        logger.debug("Exception caught", exc_info=True)
        return None if _is_inconclusive_probe_error(e) else False


def test_responses_api(
    model_name: str,
    fc: bool,
    thinking: str | None = UNVERIFIED,
    abandoned: threading.Event | None = None,
) -> bool | None:
    """Live-probe whether *model_name* works over the OpenAI v2 Responses API.

    Delegates to ``update_responses_api_support.probe_responses_support``
    (lazy import — that module imports helpers from this one): a plain
    streaming generation through ``/v1/responses``, plus a full tool
    round-trip when *fc* is true.  Models without an OpenAI-compatible
    endpoint (Anthropic/Gemini native, CLIs) report a definitive ``False``,
    keeping them on the Chat Completions v1 adapter.

    Args:
        model_name: The model name (with any routing prefix).
        fc: Whether the model supports function calling.
        thinking: The level the entry is written with: this run's
            :func:`detect_thinking_level` verdict, or the level a mirror
            takes from its ``claude-*`` twin (:func:`_set_mirror_thinking`).
            The probe asks for the default effort of that entry
            (:func:`_default_effort`; none for ``None``), so the flag is
            verified for the configuration it is published beside.
            :data:`UNVERIFIED` keeps the stored level: the runtime
            catalog's default is asked for.
        abandoned: The event :func:`test_model_capabilities` sets once it
            has stopped waiting for the model's probes: the request under
            way is then the probe's last (no retry, no further turn).

    Returns:
        True when every applicable probe passed, False when the endpoint
        definitively rejected the model, and ``None`` when nothing could
        be verified (missing or rejected vendor key, exhausted transient
        endpoint errors) — callers must not flip a stored flag on ``None``.

    Raises:
        TimeoutError: When *abandoned* was set before the probe's last request.
    """
    from kiss.scripts.update_responses_api_support import (
        _RUNTIME_DEFAULT,
        probe_responses_support,
    )

    effort = _RUNTIME_DEFAULT if thinking == UNVERIFIED else _default_effort(model_name, thinking)
    result = probe_responses_support(model_name, fc=fc, thinking=effort, abandoned=abandoned)
    if not result.conclusive:
        return None
    return result.supported


def _print_capability_flags(results: dict[str, Any]) -> None:
    """Print one probe's results as ``key=Y/N`` flags (``?`` untested, or the level string)."""
    flags = " ".join(
        f"{k}={v if isinstance(v, str) else '?' if v is None else ('Y' if v else 'N')}"
        for k, v in results.items()
    )
    print(f" {flags}")


# All the probes of one model.  A slow research model needs minutes for
# each of them; a vendor stream that never ends (its events keep the
# adapters' stall watchdog quiet) would otherwise hold the updater forever.
_CAPABILITY_DEADLINE_SECONDS = 1800.0


def test_model_capabilities(
    model_name: str,
    verbose: bool = False,
    decisions: bool = False,
) -> dict[str, Any]:
    """Live-probe every capability flag the catalog records for a model.

    Args:
        model_name: The catalog name to probe.
        verbose: Print a one-line ``key=Y/N`` summary.
        decisions: True for an OpenRouter ``text->decisions`` model.  Such
            a model is neither a generator nor an embedder, so the text
            probes (which would all fail) are skipped and the single
            :func:`test_decisions` round-trip decides ``dec``.

    Returns:
        ``{"gen", "emb", "fc", "thinking", "use_responses_api", "dec"}``.
        ``gen``, ``emb``, ``fc``, ``dec`` and ``use_responses_api`` are ``None`` and
        ``thinking`` is :data:`UNVERIFIED` when endpoint or credential
        trouble left the capability untested; callers keep the stored
        value then (a probe that was never answered is not a verdict),
        also for a model whose probes are still running after
        :data:`_CAPABILITY_DEADLINE_SECONDS`; those start no further
        probe once the one under way returns (:func:`_pause`).
    """
    if verbose:  # pragma: no branch
        print(f"    Testing {model_name}...", end="", flush=True)
    abandoned = threading.Event()
    try:
        results: dict[str, Any] = _call_with_deadline(
            _probe_capabilities, (model_name, decisions, abandoned), _CAPABILITY_DEADLINE_SECONDS
        )
    except TimeoutError:
        abandoned.set()
        results = {
            "dec": None,
            "gen": None,
            "emb": None,
            "fc": None,
            "thinking": UNVERIFIED,
            "use_responses_api": None,
        }
    if verbose:  # pragma: no branch
        _print_capability_flags(results)
    return results


def _pause(abandoned: threading.Event, seconds: float = 0.5) -> None:
    """Wait *seconds* between two probes of one model, unless its check was abandoned.

    Raises:
        TimeoutError: When :func:`test_model_capabilities` stopped waiting
            for the probes.  Their results are dropped, so the thread that
            runs them sends the vendor no further request.
    """
    if abandoned.wait(seconds):
        raise TimeoutError("the capability check was abandoned")


def _probe_capabilities(
    model_name: str, decisions: bool, abandoned: threading.Event
) -> dict[str, Any]:
    """Run the probes of :func:`test_model_capabilities` and return its result.

    Prints nothing: the caller may have given up on this thread by then.
    It sets *abandoned* when it has, and no probe starts after that
    (:func:`_pause`; :func:`detect_thinking_level` asks for no further level,
    :func:`test_responses_api` sends no retry and no further turn).
    """
    from kiss.core.models.model_info import _lookup_model_info, _wants_responses_api

    results: dict[str, Any] = {}
    configured = _probe_credential_configured(model_name)
    # The lookup may have outlasted the caller: no probe starts then.
    _pause(abandoned, 0)
    if decisions:
        results.update(
            gen=False,
            emb=False,
            fc=False,
            thinking=None,
            use_responses_api=None,
            dec=test_decisions(model_name) if configured else None,
        )
        return results
    results["dec"] = False
    if not configured:
        # No key to send: no probe runs, so there is nothing to pause between.
        results.update(gen=None, emb=None, fc=None, thinking=UNVERIFIED, use_responses_api=None)
        return results

    results["gen"] = test_generate(model_name)
    chat_only: dict[str, Any] | None = None
    if results["gen"] is False and _wants_responses_api(_lookup_model_info(model_name), None):
        # The stored v2 route (the factory's own test) was refused, which
        # is no verdict on the model: Chat Completions decides whether it
        # still generates and carries the probes that follow.
        chat_only = {"use_responses_api": False}
        _pause(abandoned, 0)
        results["gen"] = test_generate(model_name, chat_only)
    _pause(abandoned)

    results["emb"] = test_embedding(model_name)
    _pause(abandoned)

    if results["gen"]:  # pragma: no branch
        results["fc"] = test_function_calling(model_name, chat_only)
        _pause(abandoned)
        results["thinking"] = detect_thinking_level(model_name, chat_only, abandoned)
        _pause(abandoned)
        if chat_only:
            # The refusal above is the verdict on the v2 route.
            results["use_responses_api"] = False
        elif results["fc"] is None:
            # Whether v2 carries tools is only verified for a model known to
            # call them; an untested ``fc`` leaves the transport unverified too.
            results["use_responses_api"] = None
        else:
            # The level of an OpenRouter Claude or Gemini slug, or of one whose
            # ladder the listing names, is its direct twin's or the listing's,
            # whatever its own (gated) ladder probe says: its stored level is
            # asked for, and the sync that gives it another settles the flag
            # again (_set_mirror_thinking).
            mirrored = model_name.startswith(
                (_OPENROUTER_CLAUDE_PREFIX, _OPENROUTER_GEMINI_PREFIX, *_OPENROUTER_LISTED_PREFIXES)
            )
            level = UNVERIFIED if mirrored else results["thinking"]
            # Without a v2 entry (a new model has none) an OpenAI-compatible
            # model had its tools probed on Chat Completions, where OpenAI
            # refuses those of its reasoning models ("Function tools with
            # reasoning_effort are not supported for gpt-6.3-astra in
            # /v1/chat/completions. To use function tools, use
            # /v1/responses"); a native-adapter model has no v2 route and
            # keeps its verdict.  Not a mirrored slug: the sync may withdraw
            # its flag at the level it brings, and the entry would call tools
            # on the route that refused them.
            refused_off_v2 = (
                results["fc"] is False
                and not mirrored
                and not _wants_responses_api(_lookup_model_info(model_name), None)
            )
            if refused_off_v2 and test_responses_api(model_name, True, level, abandoned):
                # The tool round-trip passed on the route the entry is
                # written with: that is the verdict.
                results["fc"] = results["use_responses_api"] = True
            else:
                _pause(abandoned, 0)
                results["use_responses_api"] = test_responses_api(
                    model_name, results["fc"], level, abandoned
                )
            if (
                results["use_responses_api"]
                and results["thinking"] == "xhigh"
                and _is_direct_openai(model_name)
                and not _wants_responses_api(_lookup_model_info(model_name), None)
            ):
                # Measured on Chat Completions, where OpenAI has no ``max``;
                # the entry is written for /v1/responses, where it may.
                _pause(abandoned, 0)
                top = detect_thinking_level(model_name, {"use_responses_api": True}, abandoned)
                if top in _OPENAI_THINKING_LEVELS:
                    results["thinking"] = top
        _pause(abandoned)
    elif results["gen"] is None:
        # Endpoint outage or missing key: nothing about the model was
        # verified, so no dependent capability gets a verdict either.
        results["fc"] = None
        results["thinking"] = UNVERIFIED
        results["use_responses_api"] = None
    else:
        # The model definitively does not generate text (rejected or
        # deprecated): it calls no tools and has no effort ladder, and
        # its transport flag gets no verdict.
        results["fc"] = False
        results["thinking"] = None
        results["use_responses_api"] = None
    return results


def _openrouter_kinds(row: dict) -> set[bool]:
    """Return which OpenRouter listings (``decisions`` True or False) may name catalog *row*."""
    if row.get("dec"):
        return {True}
    if row.get("gen", True) or row.get("emb", False) or row.get("fc", True):
        return {False}
    return {True, False}


def find_deprecated_models(
    current: dict[str, dict],
    openrouter: dict[str, dict],
    anthropic: dict[str, dict],
    gemini: dict[str, dict],
    openai: dict[str, dict],
    codex_slugs: set[str] | None = None,
    bedrock: dict[str, dict] | None = None,
) -> list[dict]:
    """Identify models in current MODEL_INFO that are deprecated upstream.

    A model is considered deprecated if:
    - It's an excluded model (:func:`_is_excluded_model`): an excluded
      provider or an OpenAI ``-pro`` model such as ``openrouter/openai/o3-pro``.
    - It's a codex/ model whose slug is not in the Codex CLI's official
      models.json (except ``codex/default`` which is always kept).
    - It's a bedrock/ model not in the (non-empty) Bedrock listing of the
      configured region (:func:`fetch_bedrock`); a skipped or failed
      listing retires nothing.
    - It's a cc/ (Claude Code CLI) model whose ``claude-*`` slug is gone from
      the Anthropic models API, using the same dated-snapshot/alias rules as
      direct ``claude-*`` entries. The short aliases (``cc/haiku``,
      ``cc/opus``, ``cc/sonnet``) are always kept.
    - It's an openrouter/ model not present in the fetched OpenRouter list
      (which already filters out expired models).  The list is two
      listings, text and decisions models (:func:`fetch_openrouter`): one
      that named no model (:class:`OpenRouterModels`) retires nothing of
      its kind.  A row with every capability off may be a decisions model
      whose probe failed as well as a text model, so only both listings
      retire it.
    - It's a claude- model not returned by the Anthropic models API and not an
      alias (aliases don't have date suffixes and resolve to snapshot versions).
    - It's a gemini- model not returned by the Gemini models API.
    - It's an OpenAI model (gpt-/o1-/o3-/o4-/codex-) not returned by the
      OpenAI models API and not an alias whose dated snapshots still exist.
    """
    from kiss.core.models.model_info import _OPENAI_PREFIXES

    deprecated: list[dict] = []
    # The listings that named a model: a live one (among *openrouter*, all a
    # hand-built mapping has to say) or one the fetch dropped as expired.
    openrouter_listings = {bool(fetched.get("decisions")) for fetched in openrouter.values()}
    openrouter_listings |= getattr(openrouter, "listed", set())

    for name in current:  # pragma: no branch
        if _is_excluded_model(name):  # pragma: no branch
            deprecated.append({"name": name, "reason": "excluded model"})
            continue
        if _alias_base_name(name, current[name]) is not None:
            continue
        if name.startswith("codex/"):  # pragma: no branch
            slug = name.removeprefix("codex/")
            if slug in SUBSCRIPTION_INCOMPATIBLE_CODEX_SLUGS:
                deprecated.append({
                    "name": name,
                    "reason": "rejected by Codex CLI on ChatGPT subscriptions",
                })
            elif codex_slugs and name != "codex/default":
                if slug not in codex_slugs:
                    deprecated.append({"name": name, "reason": "not in Codex CLI models.json"})
            continue
        if name.startswith("bedrock/"):
            if bedrock and name not in bedrock:
                deprecated.append({"name": name, "reason": "not listed by Bedrock in this region"})
            continue
        if name.startswith("cc/"):
            slug = name.removeprefix("cc/")
            if anthropic and slug.startswith("claude-"):
                reason = _gone_from_listing(slug, anthropic, "Anthropic")
                if reason:
                    deprecated.append({"name": name, "reason": reason})
            continue
        if name.startswith("openrouter/"):  # pragma: no branch
            if name not in openrouter and _openrouter_kinds(current[name]) <= openrouter_listings:
                base_name = name.split("/")[-1]
                if ":" in base_name:  # pragma: no branch
                    continue
                deprecated.append({"name": name, "reason": "not in OpenRouter API"})
        elif name.startswith("claude-"):  # pragma: no branch
            if anthropic and (reason := _gone_from_listing(name, anthropic, "Anthropic")):
                deprecated.append({"name": name, "reason": reason})
        elif (  # pragma: no branch
            name.startswith("gemini-") and not name.startswith("gemini-embedding")
        ):
            if gemini and name not in gemini:  # pragma: no branch
                deprecated.append({"name": name, "reason": "not in Gemini API"})
        elif name.startswith(_OPENAI_PREFIXES):  # pragma: no branch
            if openai and (reason := _gone_from_listing(name, openai, "OpenAI")):
                deprecated.append({"name": name, "reason": reason})

    return deprecated


_SNAPSHOT_DATE = {"Anthropic": r"\d{8}", "OpenAI": r"(?:\d{8}|\d{4}-\d{2}-\d{2})"}
"""How each vendor dates a snapshot: Anthropic ``YYYYMMDD``, OpenAI that or ``YYYY-MM-DD``."""


def _gone_from_listing(name: str, listing: Collection[str], vendor: str) -> str | None:
    """Return why *vendor*'s model listing no longer serves *name*; None while it does.

    A dated snapshot (a name that ends in the vendor's :data:`_SNAPSHOT_DATE`)
    must be listed itself.  An undated name is an alias that resolves to a
    snapshot, so it is served for as long as the listing holds it or one of
    its snapshots (``<name>-<date>``).

    Args:
        name: The vendor's model id (``claude-opus-4-6``, ``gpt-5.5-2026-04-23``).
        listing: The ids the vendor's models API returned.
        vendor: The vendor as the reason names it, a key of :data:`_SNAPSHOT_DATE`.
    """
    if name in listing:
        return None
    date = _SNAPSHOT_DATE[vendor]
    if re.search(rf"{date}$", name):
        return f"not in {vendor} API"
    snapshot = re.compile(rf"^{re.escape(name)}-{date}$")
    if any(snapshot.match(listed) for listed in listing):
        return None
    return f"alias with no snapshot in {vendor} API"


_OPENAI_PRO_RE = re.compile(r"^(?:gpt-.*|o\d+(?:\.\d+)?)-pro(?:[-:]|$)")

_GPT_CODEX_RE = re.compile(r"^gpt-.*-codex(?:[-:]|$)")


def _is_excluded_openai_pro(name: str) -> bool:
    """Return True for OpenAI ``-pro`` models, which the catalog never lists.

    Covers the ``o<n>-pro`` reasoning family (``o1-pro``, ``o3-pro``,
    ``o3-pro-2025-06-10``) and the GPT ``-pro`` tier (``gpt-5-pro``,
    ``gpt-5.5-pro-2026-04-23``).  The ``o<n>-pro`` models answer only on
    ``/v1/responses`` (chat completions returns HTTP 404); the GPT ``-pro``
    slugs reject ``reasoning_effort``, are billed at premium tiers, and the
    Codex CLI refuses them for ChatGPT-account users.  Pro models are
    therefore dropped from every vendor listing, never proposed as new
    candidates, and flagged deprecated when a stale entry is still in
    ``MODEL_INFO.json``.

    The match is scoped to the last ``/``-separated segment, so it applies
    equally to bare OpenAI names, OpenRouter passthroughs
    (``openrouter/openai/o3-pro``, including ``:nitro`` / ``:floor`` route
    modifiers) and Codex CLI keys (``codex/gpt-5-pro``), while unrelated
    vendor models such as ``openrouter/acme/super-pro`` or ``gemini-2.5-pro``
    stay eligible.
    """
    base = name.rsplit("/", 1)[-1]
    return bool(_OPENAI_PRO_RE.match(base))


def _is_excluded_gpt_codex(name: str) -> bool:
    """Return True for GPT ``-codex`` variants we never auto-add.

    GPT ``-codex`` slugs (``gpt-5-codex``, ``gpt-5.1-codex-max``, ...) are
    intended to be exercised through the Codex CLI backend rather than
    direct Chat Completions, so the discovery flow silently skips them.
    Matches undated forms (``gpt-5.3-codex``), dated snapshots, OpenRouter
    passthroughs (``openrouter/openai/gpt-5-codex``) and Codex CLI keys
    (``codex/gpt-5.3-codex``); the base name must start with ``gpt-``.
    """
    base = name.rsplit("/", 1)[-1]
    return bool(_GPT_CODEX_RE.match(base))


def _is_excluded_model(name: str) -> bool:
    """Return True if ``name`` must never appear in ``MODEL_INFO.json``.

    A permanently excluded provider (:data:`_EXCLUDED_PREFIXES`) or an
    OpenAI ``-pro`` model (:func:`_is_excluded_openai_pro`).  Applied when
    vendor listings are fetched, when deprecated entries are collected, and
    in scrub-only mode, so an excluded model is neither added nor kept.
    """
    return name.startswith(_EXCLUDED_PREFIXES) or _is_excluded_openai_pro(name)


def _strip_date_suffix(name: str) -> str:
    """Remove trailing date suffixes (YYYYMMDD or YYYY-MM-DD) for fuzzy lookup."""
    stripped = re.sub(r"-\d{8}$", "", name)
    if stripped != name:  # pragma: no branch
        return stripped
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", name)


def _dot_version(name: str) -> str:
    """Convert a hyphenated minor version to dotted form for OpenRouter lookup.

    Anthropic model IDs separate major and minor versions with a hyphen
    (``claude-fable-5-1``, ``claude-opus-4-6``) while OpenRouter slugs use a
    dot (``claude-fable-5.1``, ``claude-opus-4.6``). Rewrites every
    ``<digits>-<digits>`` pair to ``<digits>.<digits>`` so
    ``claude-3-5-sonnet`` also maps to ``claude-3.5-sonnet``. Names without
    hyphen-separated version pairs are returned unchanged.
    """
    return re.sub(r"(\d)-(\d)", r"\1.\2", name)


_VENDOR_OR_PREFIX: dict[str, str] = {
    "openai": "openrouter/openai/",
    "anthropic": "openrouter/anthropic/",
    "gemini": "openrouter/google/",
}

_CODEX_MODELS_JSON_URL = (
    "https://raw.githubusercontent.com/openai/codex/main/codex-rs/models-manager/models.json"
)

SUBSCRIPTION_INCOMPATIBLE_CODEX_SLUGS = frozenset({
    "gpt-5.2",
    "gpt-daybreak-blue-latest",
    "gpt-daybreak-red-latest",
})
"""Codex CLI slugs rejected under a ChatGPT subscription.

Verified live on 2026-09-02: the Codex CLI returns HTTP 400 ("not
supported when using Codex with a ChatGPT account") for these slugs
even though the upstream ``models.json`` lists them.  They must stay
out of ``MODEL_INFO.json``: ``_add_codex_candidates`` never adds them
and :func:`find_deprecated_models` flags existing entries.  The
``test_codex_model.py`` guard test imports this set, so there is a
single source of truth.
"""


def fetch_codex_supported_slugs(verbose: bool = False) -> set[str]:
    """Fetch the list of model slugs the Codex CLI actually supports.

    Reads the official ``models.json`` from the openai/codex repository on
    GitHub. Returns a set of slug strings (e.g. ``{"gpt-5.5", "gpt-5.4"}``).
    Returns an empty set on network failure so the caller can skip codex
    candidate generation rather than adding unsupported models.
    """
    if verbose:  # pragma: no branch
        print("  Fetching Codex supported models...")
    try:
        data = api_get(_CODEX_MODELS_JSON_URL)
        slugs = {m["slug"] for m in _listing_rows(data, "models", "slug")}
        if verbose:  # pragma: no branch
            print(f"    Found {len(slugs)} supported Codex slugs")
        return slugs
    except Exception:
        logger.debug("Failed to fetch Codex models.json", exc_info=True)
        if verbose:  # pragma: no branch
            print("    WARNING: Could not fetch Codex models.json, skipping codex candidates")
        return set()


def _add_codex_candidates(
    codex_slugs: set[str],
    current: dict[str, dict],
    openrouter: dict[str, dict],
    new_models: list[dict],
) -> None:
    """Add ``codex/<slug>`` entries for models the Codex CLI supports.

    Only models whose slug appears in the official Codex CLI ``models.json``
    are added. This avoids adding models that the Codex CLI rejects at
    runtime (e.g. ``gpt-5.5-pro`` is not supported with a ChatGPT account).
    Slugs in :data:`SUBSCRIPTION_INCOMPATIBLE_CODEX_SLUGS` are skipped even
    when the upstream ``models.json`` lists them: they were verified live to
    fail on ChatGPT subscriptions.

    Context length is taken from the matching OpenRouter entry when
    available, falling back to 400000 (the default for codex/* models).
    All entries get $0/0 pricing since Codex is billed via the user's
    ChatGPT subscription.
    """
    for slug in codex_slugs:  # pragma: no branch
        if slug in SUBSCRIPTION_INCOMPATIBLE_CODEX_SLUGS:
            continue
        codex_name = f"codex/{slug}"
        if codex_name in current:  # pragma: no branch
            continue
        if _is_excluded_model(codex_name) or _is_excluded_gpt_codex(codex_name):
            continue
        or_info = _lookup_openrouter_pricing(slug, "openai", openrouter) or {}
        ctx = _cap_context_length(or_info.get("context_length") or _OPENAI_DEFAULT_CONTEXT_LENGTH)
        new_models.append(
            {
                "name": codex_name,
                "context_length": ctx,
                "input_price_per_1M": 0.0,
                "output_price_per_1M": 0.0,
                "source": "codex",
                "needs_pricing": False,
                "gen": True,
                "fc": True,
                "emb": False,
            }
        )


_CLAUDE_CODE_ALIASES: tuple[str, ...] = ("haiku", "opus", "sonnet")
"""Short model aliases the Claude Code CLI resolves itself (``--model opus``
picks the newest Opus tier available to the subscription). They never appear
in the Anthropic ``/v1/models`` list, so they are seeded here and — like
``codex/default`` — never marked deprecated."""


def _add_claude_code_candidates(
    anthropic: dict[str, dict],
    current: dict[str, dict],
    openrouter: dict[str, dict],
    new_models: list[dict],
) -> None:
    """Add ``cc/<model>`` entries for models the Claude Code CLI supports.

    The Claude Code backend passes the part after ``cc/`` verbatim as the
    ``claude`` CLI's ``--model`` flag, which accepts any Anthropic model ID
    plus the short aliases in :data:`_CLAUDE_CODE_ALIASES`. Every
    ``claude-*`` model returned by the Anthropic models API therefore
    becomes a ``cc/claude-*`` candidate, alongside the always-present
    alias entries.

    Context length is taken from the matching OpenRouter entry when
    available, then from the direct ``claude-*`` catalog entry, falling
    back to 200000 (the Anthropic default). All entries get $0/0 pricing
    since Claude Code is billed via the user's Claude subscription.
    """
    for slug in list(_CLAUDE_CODE_ALIASES) + sorted(anthropic):
        cc_name = f"cc/{slug}"
        if cc_name in current:
            continue
        or_info = _lookup_openrouter_pricing(slug, "anthropic", openrouter) or {}
        ctx = (
            or_info.get("context_length")
            or current.get(slug, {}).get("context_length")
            or _ANTHROPIC_DEFAULT_CONTEXT_LENGTH
        )
        new_models.append(
            {
                "name": cc_name,
                "context_length": _cap_context_length(ctx),
                "input_price_per_1M": 0.0,
                "output_price_per_1M": 0.0,
                "source": "claude-code",
                "needs_pricing": False,
                "gen": True,
                "fc": True,
                "emb": False,
            }
        )


def _bedrock_twin_key(direct: str, names: Iterable[str]) -> str | None:
    """Return the key in ``names`` naming the model behind a Bedrock id.

    ``direct`` is the Claude or GPT name behind the id.  The dated name is
    preferred, else the undated one, as
    :func:`model_info.bedrock_catalog_name` resolves a Claude id at runtime.
    """
    candidates = set(names)
    for key in dict.fromkeys((direct, _strip_date_suffix(direct))):
        if key in candidates:
            return key
    return None


_OPENROUTER_CLAUDE_PREFIX = "openrouter/anthropic/"
"""Catalog-key prefix of the Claude models routed through OpenRouter.

The ``openrouter/~anthropic/*-latest`` rolling aliases are deliberately
not covered: they name no fixed Claude model, so no direct twin exists.
"""


def _openrouter_claude_slug(name: str) -> str:
    """Return the direct Claude id behind an ``openrouter/anthropic/`` key.

    OpenRouter slugs dot the minor version (``claude-opus-5.5``) where the
    Anthropic ids hyphenate it (``claude-opus-5-5``); the result is the
    catalog key of the direct twin when the catalog has one.
    """
    from kiss.core.models.model_info import _twin_key

    return _twin_key(name.rsplit("/", 1)[-1])


_CLAUDE_CODE_PREFIX = "cc/"
"""Catalog-key prefix of the models routed through the Claude Code CLI."""

_OPENROUTER_OPENAI_PREFIXES = ("openrouter/openai/", "openrouter/~openai/")
"""Catalog-key prefixes of the OpenAI models routed through OpenRouter.

OpenRouter answers 200 at every effort level for every one of them and
runs the highest the model takes (asked for ``max``, ``gpt-5.5`` runs
``xhigh``, ``gpt-5.1`` ``high`` and ``gpt-4.1`` none), so their ladder is
not probed: :func:`_sync_openrouter_listed_thinking` reads it off the
listing.
"""

_OPENROUTER_LISTED_PREFIXES = (*_OPENROUTER_OPENAI_PREFIXES, *_OPENROUTER_LISTED_LADDERS)
"""Catalog-key prefixes of the OpenRouter slugs whose ladder is read off the listing:
the OpenAI ones and the families of :data:`_OPENROUTER_LISTED_LADDERS`."""

_MIRRORED_PREFIXES = (
    _OPENROUTER_CLAUDE_PREFIX,
    _OPENROUTER_GEMINI_PREFIX,
    *_OPENROUTER_LISTED_PREFIXES,
    _CLAUDE_CODE_PREFIX,
)
"""Catalog-key prefixes whose thinking level a sync sets (from a direct twin, or
from the listing for the slugs of :data:`_OPENROUTER_LISTED_PREFIXES`), never their
own probe."""


def _claude_code_twin_key(name: str, names: Iterable[str]) -> str | None:
    """Return the direct ``claude-*`` key in ``names`` behind a ``cc/`` key.

    The slug after ``cc/`` is the Anthropic model id the CLI is given
    (``cc/claude-opus-5-5`` → ``claude-opus-5-5``), dated or not, so the
    twin is resolved like a Bedrock id's (:func:`_bedrock_twin_key`: the
    dated key first, else the undated one).  None when ``name`` is not a
    ``cc/`` key, for the CLI's own short aliases (``cc/opus`` names
    whichever Opus the CLI picks) and when ``names`` lacks the twin.
    """
    if not name.startswith(_CLAUDE_CODE_PREFIX):
        return None
    return _bedrock_twin_key(name.removeprefix(_CLAUDE_CODE_PREFIX), names)


def _openrouter_claude_twin_key(name: str, names: Iterable[str]) -> str | None:
    """Return the direct ``claude-*`` key in ``names`` serving an OpenRouter Claude id.

    Only the undated base key matches (``claude-opus-5-5``, never its
    ``-max`` alias or a dated snapshot), as :func:`model_info.openrouter_twin`
    matches in the other direction.  None when ``name`` is not an
    ``openrouter/anthropic/`` key or ``names`` lacks the twin.
    """
    if not name.startswith(_OPENROUTER_CLAUDE_PREFIX):
        return None
    twin = _openrouter_claude_slug(name)
    return twin if twin in names else None


def _bedrock_direct(fetched: dict) -> tuple[str, str]:
    """Return ``(direct name, vendor)`` of one :func:`fetch_bedrock` value.

    The vendor is the ``source`` the direct model is listed under
    (``"openai"`` for a GPT id, ``"anthropic"`` for a Claude id): the key
    of its OpenRouter namespace and of its default context length.
    """
    if "openai" in fetched:
        return fetched["openai"], "openai"
    return fetched["claude"], "anthropic"


def _bedrock_twin_entry(
    fetched: dict,
    current: dict[str, dict],
    openrouter: dict[str, dict],
    new_by_name: dict[str, dict],
    update_by_name: dict[str, dict],
) -> dict | None:
    """Return the entry whose context, prices and flags a Bedrock id mirrors.

    The direct ``claude-*`` or ``gpt-*`` entry of ``fetched`` (one
    :func:`fetch_bedrock` value) as this run leaves it: a candidate new
    this run, else the catalog entry with its pending changes applied (a
    zero price repaired from OpenRouter, a retested flag).  Without one,
    the OpenRouter listing's twin (:func:`_lookup_openrouter_pricing`);
    None when neither knows the model.
    """
    direct, vendor = _bedrock_direct(fetched)
    key = _bedrock_twin_key(direct, current.keys() | new_by_name.keys())
    if key is None:
        return _lookup_openrouter_pricing(direct, vendor, openrouter)
    if key in new_by_name:
        return new_by_name[key]
    pending = update_by_name.get(key)
    if not pending:
        return current[key]
    entry = {**current[key], **pending["changes"]}
    if pending["changes"].get("input_price_per_1M", 0) > 0:
        # The update brings the model's own price: what was a sibling's
        # estimate (see _is_price_estimate) is none once it is applied.
        entry.pop("comment", None)
    return entry


def _mirror_comment(sibling: str, mirrored: dict[str, Any], cur: dict[str, Any]) -> str | None:
    """Return the comment an existing ``bedrock/`` mirror must carry after this run.

    The mirror's prices are its twin's: an estimate while the twin is
    priced as a sibling, and never one afterwards.

    Args:
        sibling: The entry the twin is priced as (:func:`_priced_as`), ``""``
            when the twin's prices are its own or it has none.
        mirrored: The fields the mirror takes from its twin in this run.
        cur: The mirror's catalog entry.

    Returns:
        The twin's marker (:func:`_estimate_comment`) for the mirror of an
        estimate; for a mirror still marked as one although its twin no
        longer is, ``"NEW"``, or the plain needs-pricing comment when the
        twin has no price at all; None when the comment is not this
        function's to decide (:func:`apply_updates_to_file`'s rules apply).
    """
    if sibling:
        return _estimate_comment(sibling)
    if _is_price_estimate(cur):
        return "NEW" if mirrored["input_price_per_1M"] > 0 else _NEEDS_PRICING_COMMENT
    return None


def _add_bedrock_candidates(
    bedrock: dict[str, dict],
    current: dict[str, dict],
    openrouter: dict[str, dict],
    updates: list[dict],
    new_models: list[dict],
) -> None:
    """Mirror every Bedrock Claude and OpenAI GPT id as a ``bedrock/<id>`` catalog entry.

    A ``bedrock/`` name runs the same model as its ``claude-*`` or
    ``gpt-*`` entry through Amazon Bedrock, so the entry is a copy of that
    twin: context length, ``fc`` / ``emb`` / ``gen`` flags, and the per-1M
    prices scaled by :func:`model_info.bedrock_price_factor` (Bedrock
    bills a geographic or in-region profile of a Claude 4.5-or-later model
    or of a GPT model 10% above the ``global.`` rate the direct entry
    holds, every profile of GPT-5.5 and GPT-5.4 at that one rate, and
    more in AWS GovCloud).  The twin's ``use_responses_api`` flag is not
    copied: a GPT id has the one transport of its adapter.  The effort
    level is not set
    here: :func:`_sync_bedrock_thinking` copies it from the twin once this
    run's probes and retests have settled it.

    The twin is read as this run leaves it (:func:`_bedrock_twin_entry`).
    :func:`compute_changes` calls this once its other updates are known
    and ``main`` again after the probes and retests, each time followed
    by :func:`_sync_bedrock_thinking`; a pass first drops the Bedrock
    records of the pass before it.

    An id whose model is in neither the catalog nor the OpenRouter
    listing is added with its vendor's default context and
    ``needs_pricing`` set, like any other unpriced vendor model.  An
    existing ``bedrock/`` entry whose mirrored fields drifted from its
    twin (a price change upstream) gets an update.  The mirror of a twin
    that is priced as a sibling (:func:`_sibling_price_estimate`) carries
    the twin's marker (:func:`_estimate_comment`), a new one through
    ``needs_pricing`` and ``priced_as``, an existing one through a
    ``comment`` change (:func:`_mirror_comment`) that goes with every
    update of it, and that also clears the marker (``"NEW"``) once the
    twin has a price of its own, whether or not the figures moved.

    Args:
        bedrock: :func:`fetch_bedrock`'s result.
        current: The current catalog (``bedrock/`` entries included).
        openrouter: :func:`fetch_openrouter`'s result, for twin-less ids.
        updates: Receives ``{"name", "changes", "source"}`` records.
        new_models: Receives the candidate dicts for new ids.
    """
    from kiss.core.models.model_info import _is_price, bedrock_price_factor

    updates[:] = [upd for upd in updates if upd["name"] not in bedrock]
    new_models[:] = [nm for nm in new_models if nm["name"] not in bedrock]
    new_by_name = {nm["name"]: nm for nm in new_models}
    update_by_name = {upd["name"]: upd for upd in updates}
    for name, fetched in sorted(bedrock.items()):
        twin = _bedrock_twin_entry(fetched, current, openrouter, new_by_name, update_by_name)
        factor = bedrock_price_factor(name)
        cur = current.get(name)
        # A twin listed without a window (0) gives none: the mirror keeps its
        # own, else takes the vendor default.
        default_ctx = (cur or {}).get("context_length") or _DEFAULT_CONTEXT_LENGTH_BY_SOURCE[
            _bedrock_direct(fetched)[1]
        ]
        # The twin's sheet is one to mirror unless the twin has none: an
        # OpenRouter twin listed unpriced, or a direct candidate of this run
        # that waits for its prices (``needs_pricing``, $0, no sibling).
        # The catalog entry an earlier run wrote for such a candidate is
        # read back without that flag: at $0 it is no sheet either for a
        # mirror that holds a price of its own, while a mirror that is
        # only an estimate ("priced as") still follows it to $0.
        own_price = (
            cur is not None and cur.get("input_price_per_1M", 0.0) > 0 and not _priced_as(cur)
        )
        priced = (
            twin is not None
            and "input_price_per_1M" in twin
            and not (twin.get("needs_pricing") and not _priced_as(twin))
            and not (own_price and twin["input_price_per_1M"] <= 0)
        )
        if twin is None:
            mirrored: dict[str, Any] = {
                "context_length": default_ctx,
                "input_price_per_1M": 0.0,
                "output_price_per_1M": 0.0,
                "fc": True,
                "emb": False,
                "gen": True,
            }
        else:
            inp = round(twin.get("input_price_per_1M", 0.0) * factor, 6)
            out = round(twin.get("output_price_per_1M", 0.0) * factor, 6)
            if not (priced and _is_price(inp) and _is_price(out)):
                # No sheet to mirror, or a premium past the loader's ceiling:
                # the mirror keeps its own prices (and its marker, below); a
                # new one has none yet.
                priced = False
                inp = (cur or {}).get("input_price_per_1M", 0.0)
                out = (cur or {}).get("output_price_per_1M", 0.0)
            mirrored = {
                "context_length": _cap_context_length(twin["context_length"] or default_ctx),
                "input_price_per_1M": inp,
                "output_price_per_1M": out,
                "fc": twin.get("fc", True),
                "emb": twin.get("emb", False),
                "gen": twin.get("gen", True),
            }
        # The mirror of a twin priced as a sibling is an estimate as well,
        # marked like its twin until the twin has a price of its own.
        sibling = _priced_as(twin) if twin is not None else ""
        if cur is not None:
            if twin is not None:
                changed = {f: v for f, v in mirrored.items() if cur.get(f) != v}
                # Stated with every change of an estimate, not only when it
                # differs: an update that moves the figures (another
                # region's factor) would otherwise read as the model's
                # own price and clear the marker.
                comment = _mirror_comment(sibling, mirrored, cur) if priced else None
                if comment is not None and (changed or cur.get("comment") != comment):
                    changed["comment"] = comment
                if changed:
                    updates.append({"name": name, "changes": changed, "source": "bedrock"})
            continue
        new_models.append(
            {
                "name": name,
                **mirrored,
                **fetched,
                "needs_pricing": mirrored["input_price_per_1M"] == 0 or bool(sibling),
                **({"priced_as": sibling} if sibling else {}),
                "thinking": None,
            }
        )


def _sync_bedrock_thinking(
    bedrock: dict[str, dict],
    current: dict[str, dict],
    updates: list[dict],
    new_models: list[dict],
) -> None:
    """Give every listed ``bedrock/`` entry the effort level of its ``claude-*`` or ``gpt-*`` twin.

    The twin's level is the latest this run knows: a twin discovered in
    the same run carries its probed level in ``new_models`` (None until
    probed), a retested twin its new level in ``updates``, any other twin
    the maximum recorded on disk (base entry plus generated aliases, see
    :func:`_stored_max_thinking_level`).  :func:`compute_changes` calls
    this once from the catalog alone and ``main`` again after the probes
    and retests; the second pass overwrites the first's levels.  A
    new Bedrock candidate takes that level; an existing entry whose
    recorded maximum differs gets a ``thinking`` update, which
    :func:`apply_updates_to_file` turns into the matching siblings on the
    twin's ladder (``-low`` … ``-max`` for a Claude id, ``-low`` …
    ``-xhigh`` for a GPT id, see :func:`_thinking_scale_for`).  Bedrock
    ids are never probed themselves: the level is a property of the model.

    Args:
        bedrock: :func:`fetch_bedrock`'s result.
        current: The current catalog (``bedrock/`` entries included).
        updates: This run's update records; extended in place.
        new_models: This run's candidates (probed); mutated in place.
    """
    _mirror_twin_thinking(
        sorted(bedrock), _bedrock_id_twin_key, "bedrock", current, updates, new_models
    )


def _sync_openrouter_claude_thinking(
    current: dict[str, dict],
    updates: list[dict],
    new_models: list[dict],
) -> None:
    """Give every ``openrouter/anthropic/`` entry the effort level of its ``claude-*`` twin.

    OpenRouter forwards ``reasoning.effort`` to Anthropic, so a Claude slug
    runs the same ``low`` … ``max`` ladder as the direct model, yet it can
    never be probed: OpenRouter answers 200 at every level for every
    Claude (``max`` on Opus 4.5, ``low`` on Sonnet 4.5), so
    :func:`detect_thinking_level` would record the ladder top for models
    that have no effort parameter at all.  The level is therefore a
    mirror of the direct twin's, resolved exactly as
    :func:`_sync_bedrock_thinking` resolves a Bedrock id's: a twin new
    this run hands over its probed level, a retested twin its new level,
    any other twin the maximum recorded on disk.  A slug without a direct
    twin (``claude-opus-4.1``, the ``:thinking`` variants) keeps no level.
    The slug's ``use_responses_api`` flag follows the level it is given
    (:func:`_set_mirror_thinking`): its own probe asked Responses for the
    stored one.  Called from :func:`compute_changes` and again from
    ``main`` after the probes and retests, like the Bedrock sync.

    Args:
        current: The current catalog.
        updates: This run's update records; extended in place.
        new_models: This run's candidates (probed); mutated in place.
    """
    _mirror_twin_thinking(
        _mirror_bases(_OPENROUTER_CLAUDE_PREFIX, current, new_models),
        _openrouter_claude_twin_key,
        "openrouter-claude",
        current,
        updates,
        new_models,
    )


def _sync_claude_code_thinking(
    current: dict[str, dict],
    updates: list[dict],
    new_models: list[dict],
) -> None:
    """Give every ``cc/claude-*`` entry the effort level of its ``claude-*`` twin.

    ``ClaudeCodeModel`` passes the entry's ``thinking`` level to the CLI
    as ``--effort``, which runs the same ``low`` … ``max`` ladder as the
    direct model's ``output_config.effort``, yet a ``cc/`` key is never
    probed (:func:`detect_thinking_level` is gated off for it: the CLI
    runs an unsupported level at the highest one below it instead of
    rejecting it, so a probe proves nothing).  The level is therefore a
    mirror of the direct twin's, resolved exactly as
    :func:`_sync_openrouter_claude_thinking` resolves a slug's.  The
    CLI's short aliases (``cc/opus``, ``cc/sonnet``, ``cc/haiku``) name no
    fixed model and keep no level: the CLI's own default applies.  Called
    from :func:`compute_changes` and again from ``main`` after the probes
    and retests, like the other mirror syncs.

    Args:
        current: The current catalog.
        updates: This run's update records; extended in place.
        new_models: This run's candidates (probed); mutated in place.
    """
    _mirror_twin_thinking(
        _mirror_bases(_CLAUDE_CODE_PREFIX, current, new_models),
        _claude_code_twin_key,
        "claude-code",
        current,
        updates,
        new_models,
    )


def _sync_openrouter_gemini_thinking(
    current: dict[str, dict],
    updates: list[dict],
    new_models: list[dict],
) -> None:
    """Give every ``openrouter/google/gemini-*`` entry the thinking level of its ``gemini-*`` twin.

    OpenRouter forwards ``reasoning.effort`` to Google as the thinking
    level, so a Gemini slug runs the direct model's ``low`` … ``xhigh``
    ladder, yet it cannot be probed: OpenRouter answers 200 at ``xhigh``
    for every Gemini (``gemini-4-argon`` and ``gemini-3.8-flash``
    included, which Google refuses at that level), so
    :func:`detect_thinking_level` would record the ladder top for all of
    them.  The level is therefore a mirror of the direct twin's, resolved
    as :func:`_sync_openrouter_claude_thinking` resolves a Claude slug's.
    A slug without a direct twin (Gemma, Lyria, a ``:batch`` variant)
    keeps no level.  Called from :func:`compute_changes` and again from
    ``main`` after the probes and retests, like the other mirror syncs.

    Args:
        current: The current catalog.
        updates: This run's update records; extended in place.
        new_models: This run's candidates (probed); mutated in place.
    """
    _mirror_twin_thinking(
        _mirror_bases(_OPENROUTER_GEMINI_PREFIX, current, new_models),
        _openrouter_gemini_twin_key,
        "openrouter-gemini",
        current,
        updates,
        new_models,
    )


def _sync_openrouter_listed_thinking(
    openrouter: dict[str, dict],
    current: dict[str, dict],
    updates: list[dict],
    new_models: list[dict],
) -> None:
    """Set the ladder top of each slug of :data:`_OPENROUTER_LISTED_PREFIXES` from the listing.

    The ladder of an ``openrouter/openai/`` or ``openrouter/~openai/`` slug
    is not probed (:data:`_OPENROUTER_OPENAI_PREFIXES`), nor is that of a
    family of :data:`_OPENROUTER_LISTED_LADDERS`; the listing names
    it (``efforts`` of :func:`fetch_openrouter`).  A slug new this run and
    a slug with a ladder get the highest level of their scale the listing
    names, hence the ``-max`` alias exactly where OpenRouter lists
    ``max``.  Where the listing names no efforts a new slug gets no ladder
    and an existing one keeps its level, ``max`` excepted: nothing says it
    has that rung, so it stops at the one below (``xhigh``, or ``high`` on
    a scale without it).  An existing slug without a
    ladder is given none (a ladder brings a default effort the entry has
    not had), and one missing from the listing is left as it is.  Called
    like the mirror syncs, from :func:`compute_changes` and again from
    ``main`` after the probes and retests, and through the same
    :func:`_set_mirror_thinking`, so the ``use_responses_api`` flag follows
    the entry's default effort as theirs does.

    Args:
        openrouter: :func:`fetch_openrouter`'s result.
        current: The current catalog.
        updates: This run's update records; extended in place.
        new_models: This run's candidates (probed); mutated in place.
    """
    new_by_name = {nm["name"]: nm for nm in new_models}
    update_by_name = {upd["name"]: upd for upd in updates}
    for name in _mirror_bases(_OPENROUTER_LISTED_PREFIXES, current, new_models):
        new = name in new_by_name
        level = None if new else _run_thinking_level(name, current, update_by_name)
        if name not in openrouter or not (new or level):
            continue
        scale = _thinking_scale_for(name)
        efforts = openrouter[name].get("efforts")
        if efforts is None:
            top = _level_on_scale(level, tuple(lv for lv in scale if lv != "max"))
        else:
            listed = [lv for lv in scale if lv in efforts]
            top = listed[-1] if listed else None
        _set_mirror_thinking(
            name, top, "openrouter-efforts", current, updates, new_by_name, update_by_name
        )


def _openrouter_gemini_twin_key(name: str, names: Iterable[str]) -> str | None:
    """Return the direct ``gemini-*`` key in ``names`` serving an OpenRouter Gemini id.

    OpenRouter and Google spell Gemini ids alike
    (``openrouter/google/gemini-4-neon`` → ``gemini-4-neon``).  None when
    ``name`` is not an ``openrouter/google/gemini-`` key or ``names`` lacks
    the twin.
    """
    if not name.startswith(_OPENROUTER_GEMINI_PREFIX):
        return None
    twin = name.removeprefix("openrouter/google/")
    return twin if twin in names else None


def _bedrock_id_twin_key(name: str, names: Iterable[str]) -> str | None:
    """Return the direct ``claude-*`` or ``gpt-*`` key in ``names`` behind the ``bedrock/`` key."""
    from kiss.core.models.model_info import bedrock_claude_name, bedrock_openai_name

    return _bedrock_twin_key(bedrock_claude_name(name) or bedrock_openai_name(name) or "", names)


def _moved_twin(name: str, moved: Collection[str]) -> str | None:
    """Return the direct twin of the mirror entry ``name`` among ``moved``, None without one.

    ``moved`` are the models the catalog holds otherwise than this run
    planned on (see :func:`apply_updates_to_file`).  The twin is resolved
    as the mirror syncs resolve it, so a name that is no mirror (it is no
    ``bedrock/`` id, OpenRouter Claude or Gemini slug or ``cc/`` key) has
    none.
    """
    if not moved:
        return None
    for twin_key in (
        _bedrock_id_twin_key,
        _openrouter_claude_twin_key,
        _openrouter_gemini_twin_key,
        _claude_code_twin_key,
    ):
        if (key := twin_key(name, moved)) is not None:
            return key
    return None


def _mirror_bases(
    prefix: str | tuple[str, ...], current: dict[str, dict], new_models: list[dict]
) -> list[str]:
    """Return the keys under ``prefix`` in the catalog or new this run, generated aliases apart."""
    return [
        name
        for name in sorted(set(current) | {nm["name"] for nm in new_models})
        if name.startswith(prefix) and _alias_base_name(name, current.get(name) or {}) is None
    ]


def _mirror_twin_thinking(
    names: Iterable[str],
    twin_key: Callable[[str, Iterable[str]], str | None],
    source: str,
    current: dict[str, dict],
    updates: list[dict],
    new_models: list[dict],
) -> None:
    """Give each mirror entry of ``names`` the effort level of its direct twin.

    The one resolution the mirror syncs share: a twin new this run
    hands over its probed level, a retested twin its new level, any other
    twin the maximum recorded on disk; an entry without a twin gets None.
    A level the mirror's own scale lacks becomes the highest one below it
    (:func:`_level_on_scale`): a Bedrock GPT id, whose ladder stops at
    ``xhigh``, keeps ``xhigh`` beside a ``gpt-*`` twin at ``max``.

    Args:
        names: The mirror keys to sync, in the order of their updates.
        twin_key: ``twin_key(name, keys)`` names the twin of ``name`` among
            ``keys``, or None when it has none there.
        source: The ``source`` of the ``thinking`` updates this records.
        current: The current catalog.
        updates: This run's update records; extended in place.
        new_models: This run's candidates (probed); mutated in place.
    """
    new_by_name = {nm["name"]: nm for nm in new_models}
    update_by_name = {upd["name"]: upd for upd in updates}
    for name in names:
        if (key := twin_key(name, new_by_name)) is not None:
            level = new_by_name[key].get("thinking")
        elif (key := twin_key(name, current)) is not None:
            level = _run_thinking_level(key, current, update_by_name)
        else:
            level = None
        level = _level_on_scale(level, _thinking_scale_for(name))
        _set_mirror_thinking(name, level, source, current, updates, new_by_name, update_by_name)


def _level_on_scale(level: str | None, scale: tuple[str, ...]) -> str | None:
    """Return ``level`` when ``scale`` has it, else the highest level of ``scale`` below it.

    Levels are ordered as in :data:`_ALL_THINKING_LEVELS`.  None stays
    None, and a level with nothing of ``scale`` below it becomes None.
    """
    if level is None or level in scale:
        return level
    rank = _ALL_THINKING_LEVELS.index(level)
    return next((lv for lv in reversed(scale) if _ALL_THINKING_LEVELS.index(lv) < rank), None)


def _run_thinking_level(
    key: str, current: dict[str, dict], update_by_name: dict[str, dict]
) -> str | None:
    """Return the effort level this run knows for the catalog entry ``key``.

    A pending ``thinking`` update (a retest this run) wins over the maximum
    recorded on disk (:func:`_stored_max_thinking_level`).
    """
    upd = update_by_name.get(key)
    if upd is not None and "thinking" in upd["changes"]:
        level = upd["changes"]["thinking"]
        return str(level) if level is not None else None
    return _stored_max_thinking_level(current, key, current[key])


def _set_mirror_thinking(
    name: str,
    level: str | None,
    source: str,
    current: dict[str, dict],
    updates: list[dict],
    new_by_name: dict[str, dict],
    update_by_name: dict[str, dict],
) -> None:
    """Record ``level`` as the effort level of the mirror entry ``name``.

    A candidate new this run takes the level directly; an existing entry
    whose level this run knows (:func:`_run_thinking_level`) differs gets
    a ``thinking`` update under ``source`` (joining its pending update
    record when there is one), which :func:`apply_updates_to_file` turns
    into the ``-low`` … ``-max`` siblings of the entry's ladder.

    ``use_responses_api`` is a verdict at the entry's default effort
    (:func:`test_responses_api`) and follows it.  A candidate flagged at
    another effort is probed again at the one ``level`` brings.  An
    existing entry whose default effort changes is written without the
    flag: its verdict, this run's or a stored one, was made at the stored
    level, and the next retest or Responses scan makes it at the new one.
    """
    effort = _default_effort(name, level)
    if name in new_by_name:
        nm = new_by_name[name]
        if nm.get("use_responses_api") and effort != _default_effort(name, nm.get("thinking")):
            nm["use_responses_api"] = _passes_responses_api(name, nm["fc"], level)
            verdict = "Y" if nm["use_responses_api"] else "N"
            print(f"    {name}: use_responses_api={verdict} at its default effort {effort!r}")
        nm["thinking"] = level
        return
    if name not in current:  # neither a candidate nor an entry: nothing to record
        return
    cur = current[name]
    upd = update_by_name.get(name)
    pending: dict[str, Any] = upd["changes"] if upd is not None else {}
    changes: dict[str, Any] = {}
    if level != _run_thinking_level(name, current, update_by_name):
        changes["thinking"] = level
    flagged = pending.get("use_responses_api", cur.get("use_responses_api"))
    if flagged and effort != cur.get("thinking"):
        changes["use_responses_api"] = False
    if not changes:
        return
    if upd is None:
        upd = {"name": name, "changes": {}, "source": source}
        updates.append(upd)
        update_by_name[name] = upd
    upd["changes"].update(changes)


def _passes_responses_api(model_name: str, fc: bool, thinking: str | None) -> bool:
    """Return whether :func:`test_responses_api` passes for an entry written with ``thinking``.

    Asked outside :func:`test_model_capabilities`, so bounded here by the
    same :data:`_CAPABILITY_DEADLINE_SECONDS`.  A refusal, an inconclusive
    probe and one still running at the deadline are all ``False``: a new
    entry gets the flag only on a verified pass.
    """
    try:
        return bool(
            _call_with_deadline(
                test_responses_api, (model_name, fc, thinking), _CAPABILITY_DEADLINE_SECONDS
            )
        )
    except TimeoutError:
        return False


def _lookup_openrouter_pricing(
    model_name: str,
    source: str,
    openrouter: dict[str, dict],
) -> dict | None:
    """Cross-reference a vendor model name against OpenRouter for pricing/context.

    Tries an exact match first (e.g. ``gpt-5.4`` → ``openrouter/openai/gpt-5.4``),
    then the base name with date suffixes stripped (e.g.
    ``gpt-5.4-2026-03-05`` → ``openrouter/openai/gpt-5.4``), and finally the
    base name with hyphenated minor versions rewritten to dotted form, since
    Anthropic IDs use hyphens where OpenRouter slugs use dots (e.g.
    ``claude-fable-5-1`` → ``openrouter/anthropic/claude-fable-5.1``).
    A twin listed without a price sheet (:data:`_UNPRICED`) is returned
    without price fields, which every caller reads as "no price yet".
    """
    prefix = _VENDOR_OR_PREFIX.get(source)
    if not prefix:  # pragma: no branch
        return None
    base = _strip_date_suffix(model_name)
    for candidate in dict.fromkeys((model_name, base, _dot_version(base))):
        twin = openrouter.get(f"{prefix}{candidate}")
        if twin is not None:
            if twin["input_price_per_1M"] < 0 or twin["output_price_per_1M"] < 0:
                return {f: v for f, v in twin.items() if f not in _UNPRICED}
            return twin
    return None


_NEEDS_PRICING_COMMENT = "NEW: needs pricing"
"""Comment of an entry added without a price ($0 / $0 until one is found)."""


def _is_price_estimate(entry: dict[str, Any]) -> bool:
    """Whether ``entry`` holds the prices of a sibling instead of its own.

    Such an entry was added by :func:`compute_changes` for a vendor model
    without a priced OpenRouter twin (:func:`_sibling_price_estimate`) and
    carries the comment ``"NEW: needs pricing (priced as <sibling>)"``
    until the twin publishes a price.

    Args:
        entry: A catalog entry, as stored or as :func:`get_current_model_info` returns it.

    Returns:
        True while the entry's prices are an unverified estimate.
    """
    return str(entry.get("comment") or "").startswith(f"{_NEEDS_PRICING_COMMENT} (")


def _estimate_comment(sibling: str) -> str:
    """Return the comment of an entry that holds the prices of ``sibling``.

    Args:
        sibling: The catalog name whose prices the entry was given.

    Returns:
        ``"NEW: needs pricing (priced as <sibling>)"``, which
        :func:`_is_price_estimate` recognizes and :func:`_priced_as` reads back.
    """
    return f"{_NEEDS_PRICING_COMMENT} (priced as {sibling})"


def _priced_as(entry: dict[str, Any]) -> str:
    """Return the sibling whose prices ``entry`` holds instead of its own.

    Args:
        entry: A new-model candidate of :func:`compute_changes`
            (``needs_pricing`` with ``priced_as``) or a catalog entry (the
            comment of :func:`_estimate_comment`).

    Returns:
        The sibling's name; ``""`` when the entry's prices are its own
        or it has none.
    """
    if entry.get("needs_pricing") and entry.get("priced_as"):
        return str(entry["priced_as"])
    comment = str(entry.get("comment") or "")
    opening = _estimate_comment("")[:-1]
    if comment.startswith(opening) and comment.endswith(")"):
        return comment[len(opening) : -1]
    return ""


def _sibling_price_estimate(
    name: str, is_embedding: bool, current: dict[str, dict]
) -> dict[str, Any]:
    """Return the prices of the nearest priced catalog entry that ``name`` extends.

    A vendor lists a new model without a price, and OpenRouter may list it
    late or never (``gpt-6.2-astra-healthcare``): at $0 every call on it
    would be shown and budgeted as free.  The model is instead priced as
    its sibling: ``name`` without its date suffix, then with one trailing
    ``-segment`` dropped at a time (``gpt-6.2-astra-healthcare`` ->
    ``gpt-6.2-astra`` -> ``gpt-6.2`` -> ``gpt``), the first of these that
    is a catalog entry with an input price, of the same kind (embedding
    or not).  A generated thinking alias is passed over, its base comes
    next with the same prices; so is a mirror entry
    (:data:`_MIRROR_PREFIXES`), whose price is not the vendor's.

    Args:
        name: The id of a model new in a Gemini, Anthropic or OpenAI listing.
        is_embedding: Whether the listing marks the model as an embedder.
        current: The current catalog (:func:`get_current_model_info`).

    Returns:
        ``input_price_per_1M``, ``output_price_per_1M``, every optional
        price field the sibling stores (:data:`_REMOVABLE_PRICE_FIELDS`)
        and ``priced_as`` (the sibling's name); ``{}`` without a sibling.
    """
    candidate = _strip_date_suffix(name)
    while True:
        entry = current.get(candidate)
        if (
            entry is not None
            and entry["input_price_per_1M"] > 0
            and bool(entry.get("emb")) == is_embedding
            and _alias_base_name(candidate, entry) is None
            and not candidate.startswith(_MIRROR_PREFIXES)
        ):
            estimate = {
                field: copy.deepcopy(entry[field])
                for field in _OPENROUTER_PRICE_FIELDS
                if field in entry
            }
            return {**estimate, "priced_as": candidate}
        candidate, dash, _dropped = candidate.rpartition("-")
        if not dash:
            return {}


def _cache_price_changes(cur: dict[str, Any], fetched: dict[str, Any]) -> dict[str, float | None]:
    """Return the cache/image-price fields of ``fetched`` that differ from ``cur``.

    Compares ``cache_read_price_per_1M`` / ``cache_write_price_per_1M`` /
    ``image_output_price_per_1M``
    (see :func:`openrouter_cache_prices`) with the catalog entry ``cur``
    (``{}`` for a brand-new model) and returns the fields that moved
    past :func:`_price_changed`'s tolerance, the one the input and
    output prices use.  A fixed absolute tolerance ($0.0001/1M) once
    held a sub-cent cache rate while its equal input price moved
    (glm-flash-latest: input $0.0284, cache read $0.0285 -- a cache
    hit billed above a plain input token).  A
    price the catalog stores but OpenRouter no longer publishes is
    returned as ``None`` so :func:`apply_updates_to_file` drops the field
    and the model reverts to the input-price fallback.

    Args:
        cur: The current catalog entry, or ``{}`` when the model is new.
        fetched: One entry of :func:`fetch_openrouter`'s result.

    Returns:
        The changed fields, ready to merge into an ``updates`` ``changes``
        dict or a ``new_models`` entry.
    """
    changed: dict[str, float | None] = {}
    for _api_field, catalog_field in _OPENROUTER_CACHE_PRICE_FIELDS:
        value = fetched.get(catalog_field)
        current_value = cur.get(catalog_field)
        if value is None:
            if current_value is not None:
                changed[catalog_field] = None
        elif current_value is None or _price_changed(current_value, value):
            changed[catalog_field] = value
    return changed


def _same_prompt_tiers(current: Any, fetched: list[dict[str, Any]]) -> bool:
    """Whether stored ``prompt_tiers`` match freshly fetched ones.

    Tiers match when they come in the same order with the same
    thresholds and fields, and no price moved past
    :func:`_price_changed`'s tolerance.  A stored tier that
    ``model_info`` would reject (a non-integer threshold, a price that is
    not a finite non-negative number) never matches, so the fetched tier
    replaces it.
    """
    if not isinstance(current, list) or len(current) != len(fetched):
        return False
    for cur_tier, new_tier in zip(current, fetched, strict=True):
        if not isinstance(cur_tier, dict) or set(cur_tier) != set(new_tier):
            return False
        threshold = cur_tier.get("min_prompt_tokens")
        if type(threshold) is not int or threshold != new_tier["min_prompt_tokens"]:
            return False
        for field, value in new_tier.items():
            if field == "min_prompt_tokens":
                continue
            stored = cur_tier[field]
            if not isinstance(stored, int | float) or isinstance(stored, bool):
                return False
            try:
                stored_price = float(stored)
            except OverflowError:  # a hand-edited integer such as 10**400
                return False
            if not 0 <= stored_price < float("inf") or _price_changed(stored_price, value):
                return False
    return True


def _prompt_tier_changes(cur: dict[str, Any], fetched: dict[str, Any]) -> dict[str, Any]:
    """Return ``{"prompt_tiers": ...}`` when ``fetched``'s tiers differ from ``cur``'s.

    ``fetched`` is one :func:`fetch_openrouter` entry (tiers from
    :func:`openrouter_prompt_tiers`), ``cur`` the catalog entry (``{}``
    for a brand-new model).  Tiers the catalog stores but OpenRouter no
    longer publishes come back as ``None`` so
    :func:`apply_updates_to_file` drops the field.

    Args:
        cur: The current catalog entry, or ``{}`` when the model is new.
        fetched: One entry of :func:`fetch_openrouter`'s result.

    Returns:
        ``{}`` when nothing changed, else the field to merge into an
        ``updates`` ``changes`` dict or a ``new_models`` entry.
    """
    value = fetched.get("prompt_tiers")
    current_value = cur.get("prompt_tiers")
    if value is None:
        return {"prompt_tiers": None} if current_value is not None else {}
    if current_value is None or not _same_prompt_tiers(current_value, value):
        return {"prompt_tiers": value}
    return {}


def _capped_cache_reads(entry: dict[str, Any]) -> dict[str, Any]:
    """Return the cache-read prices of ``entry`` that :func:`_cap_cache_reads_at_input` lowers.

    A fetched price sheet meets that rule; a catalog entry updated from one
    may not, where :func:`_price_changed`'s tolerance kept a stored input or
    cache-read price beside a new one.

    Args:
        entry: A catalog entry under its pending changes (``None``: the
            field is dropped), its ``prompt_tiers`` valid; left as it is.

    Returns:
        ``cache_read_price_per_1M`` and ``prompt_tiers``, each only when a
        price in it came down; ``{}`` when none did.
    """
    sheet = copy.deepcopy({field: value for field, value in entry.items() if value is not None})
    _cap_cache_reads_at_input(sheet)
    return {field: value for field, value in sheet.items() if value != entry[field]}


def compute_changes(
    current: dict[str, dict],
    openrouter: dict[str, dict],
    gemini: dict[str, dict],
    anthropic: dict[str, dict],
    openai: dict[str, dict],
    codex_slugs: set[str] | None = None,
    bedrock: dict[str, dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Compare fetched data with current MODEL_INFO.

    Returns (updates, new_models) where each is a list of dicts with model
    info.  ``bedrock`` (:func:`fetch_bedrock`'s listing) adds one
    ``bedrock/<id>`` mirror of the ``claude-*`` or ``gpt-*`` entry per
    listed id, see :func:`_add_bedrock_candidates`.  No ``openrouter/``
    entry leaves with a cache-read price above the input price in force
    with it (:func:`_cap_cache_reads_at_input`).

    A listed id is new also where the catalog holds a generated effort
    alias under its name (:func:`_is_replaceable_alias`): the listing's
    prices are that model's, not the alias's, so the id becomes a
    candidate that replaces the alias when it is written, and the alias
    gets no update.

    A model new in the Gemini, Anthropic or OpenAI listing takes its price
    from its OpenRouter twin.  Without a priced twin it is flagged
    ``needs_pricing`` and takes the prices of its nearest priced sibling
    (:func:`_sibling_price_estimate`, named in ``priced_as``) rather than
    $0; a later run replaces that estimate (:func:`_is_price_estimate`)
    with the twin's price once there is one.
    """
    updates: list[dict] = []
    new_models: list[dict] = []
    listed = (
        openrouter.keys()
        | gemini.keys()
        | anthropic.keys()
        | openai.keys()
        | (bedrock or {}).keys()
        | {f"codex/{slug}" for slug in codex_slugs or ()}
        | {f"cc/{name}" for name in anthropic}
    )
    current = {
        name: entry
        for name, entry in current.items()
        if not (name in listed and _is_replaceable_alias(name, entry))
    }

    for name, fetched in openrouter.items():
        if ":" in name.split("/")[-1]:
            continue
        # Listed without a price sheet (_UNPRICED: a router priced per
        # request, a sheet missing or out of range).  That is no price: it
        # replaces none and prices no new entry, and the model, being
        # listed, is not retired either; its window still counts.
        unpriced = fetched["input_price_per_1M"] < 0 or fetched["output_price_per_1M"] < 0
        if unpriced and name not in current:
            continue
        if name in current:
            cur = current[name]
            changed = {}
            ctx = fetched["context_length"]
            if (  # pragma: no branch
                ctx and ctx != cur["context_length"]
            ):
                changed["context_length"] = ctx
            if not unpriced:
                if _price_changed(cur["input_price_per_1M"], fetched["input_price_per_1M"]):
                    changed["input_price_per_1M"] = fetched["input_price_per_1M"]
                if _price_changed(cur["output_price_per_1M"], fetched["output_price_per_1M"]):
                    changed["output_price_per_1M"] = fetched["output_price_per_1M"]
                changed.update(_cache_price_changes(cur, fetched))
                changed.update(_prompt_tier_changes(cur, fetched))
                changed.update(_capped_cache_reads({**cur, **changed}))
            if changed:
                updates.append({"name": name, "changes": changed, "source": "openrouter"})
        else:
            if _is_excluded_model(name) or _is_excluded_gpt_codex(name):
                continue
            is_preview = "preview" in name.split("/")[-1]
            has_pricing = fetched["input_price_per_1M"] > 0
            if fetched["context_length"] and (has_pricing or is_preview):
                new_models.append(
                    {
                        "name": name,
                        "context_length": fetched["context_length"],
                        "input_price_per_1M": fetched["input_price_per_1M"],
                        "output_price_per_1M": fetched["output_price_per_1M"],
                        "source": "openrouter",
                        "needs_pricing": not has_pricing,
                        "is_decisions": fetched.get("decisions", False),
                        **_cache_price_changes({}, fetched),
                        **_prompt_tier_changes({}, fetched),
                    }
                )

    for name, fetched in gemini.items():
        if name in current:  # pragma: no branch
            cur = current[name]
            if (  # pragma: no branch
                fetched["context_length"] and fetched["context_length"] != cur["context_length"]
            ):
                updates.append(
                    {
                        "name": name,
                        "changes": {"context_length": fetched["context_length"]},
                        "source": "gemini",
                    }
                )
        else:
            or_info = _lookup_openrouter_pricing(name, "gemini", openrouter) or {}
            inp = or_info.get("input_price_per_1M", 0.0)
            new_model = {
                "name": name,
                # Never 0 (see _DEFAULT_CONTEXT_LENGTH_BY_SOURCE): the listing's
                # own limit, else the OpenRouter twin's, else the vendor default.
                "context_length": fetched["context_length"]
                or or_info.get("context_length")
                or _DEFAULT_CONTEXT_LENGTH_BY_SOURCE["gemini"],
                "input_price_per_1M": inp,
                "output_price_per_1M": or_info.get("output_price_per_1M", 0.0),
                "source": "gemini",
                "needs_pricing": inp == 0,
                "is_embedding": fetched.get("is_embedding", False),
                "is_generation": fetched.get("is_generation", True),
            }
            # Image models bill generated images far above text output
            # (nano-banana-2.1: $30/1M vs $7.50/1M); without the rate the
            # catalog would price every image at the text rate.  Cache
            # rates are not copied: model_info derives Google's from the
            # input price.
            if "image_output_price_per_1M" in or_info:
                new_model["image_output_price_per_1M"] = or_info["image_output_price_per_1M"]
            if inp == 0:
                # No price of its own yet: a sibling's, marked as an estimate.
                new_model.update(_sibling_price_estimate(name, new_model["is_embedding"], current))
            new_models.append(new_model)

    # Listings of ids only: price and context come from the OpenRouter twin.
    for vendor, listing in (("anthropic", anthropic), ("openai", openai)):
        for name, fetched in listing.items():
            if name in current or _is_excluded_model(name) or _is_excluded_gpt_codex(name):
                continue
            or_info = _lookup_openrouter_pricing(name, vendor, openrouter) or {}
            inp = or_info.get("input_price_per_1M", 0.0)
            new_model = {
                "name": name,
                "context_length": or_info.get("context_length")
                or _DEFAULT_CONTEXT_LENGTH_BY_SOURCE[vendor],
                "input_price_per_1M": inp,
                "output_price_per_1M": or_info.get("output_price_per_1M", 0.0),
                "source": vendor,
                "needs_pricing": inp == 0,
                "is_embedding": fetched.get("is_embedding", False),
            }
            # As for a new Gemini model: the twin's rate for generated
            # images, without which they are priced as text output.
            if "image_output_price_per_1M" in or_info:
                new_model["image_output_price_per_1M"] = or_info["image_output_price_per_1M"]
            if inp == 0:
                new_model.update(_sibling_price_estimate(name, new_model["is_embedding"], current))
            new_models.append(new_model)

    if codex_slugs:  # pragma: no branch
        _add_codex_candidates(codex_slugs, current, openrouter, new_models)

    if anthropic:
        _add_claude_code_candidates(anthropic, current, openrouter, new_models)

    _sync_openrouter_claude_thinking(current, updates, new_models)
    _sync_openrouter_gemini_thinking(current, updates, new_models)
    _sync_openrouter_listed_thinking(openrouter, current, updates, new_models)
    _sync_claude_code_thinking(current, updates, new_models)

    from kiss.core.models.model_info import _OPENAI_PREFIXES

    update_by_name = {upd["name"]: upd for upd in updates}
    for name, cur in current.items():
        if name.startswith("openrouter/"):  # pragma: no branch
            continue
        if name.startswith(_MIRROR_PREFIXES):
            # Subscription-billed CLI backends: pricing stays $0/0 forever,
            # even though their slugs have priced OpenRouter twins.  A
            # bedrock/ entry is repriced from its claude-* or gpt-* twin below.
            continue
        if _alias_base_name(name, cur) is not None:
            # A generated thinking alias copies its base entry, which is
            # repaired under its own name: OpenRouter lists no twin of the
            # alias, and an update of its own would replace that copy.
            continue
        # A sibling's prices (see _sibling_price_estimate) are no price yet.
        estimated = _is_price_estimate(cur)
        has_pricing = cur["input_price_per_1M"] > 0 and not estimated
        has_context = cur["context_length"] > 0
        if has_pricing and has_context:  # pragma: no branch
            continue
        source = None
        if name.startswith(_OPENAI_PREFIXES):  # pragma: no branch
            source = "openai"
        elif name.startswith("claude"):  # pragma: no branch
            source = "anthropic"
        elif name.startswith("gemini-"):  # pragma: no branch
            source = "gemini"
        if not source:  # pragma: no branch
            continue
        or_info = _lookup_openrouter_pricing(name, source, openrouter) or {}
        pending = update_by_name.get(name)
        pending_changes = pending["changes"] if pending else {}
        changed = {}
        if not has_pricing and or_info.get("input_price_per_1M", 0) > 0:
            changed["input_price_per_1M"] = or_info["input_price_per_1M"]
            changed["output_price_per_1M"] = or_info["output_price_per_1M"]
            # An image model's generated images cost more than its text
            # output (see the new-Gemini-model branch above).
            if "image_output_price_per_1M" in or_info:
                changed["image_output_price_per_1M"] = or_info["image_output_price_per_1M"]
            if estimated:
                # The sibling's other rates leave with its prices, so the
                # entry ends as a model added with this twin would.
                for field in _REMOVABLE_PRICE_FIELDS:
                    if field in cur and field not in changed:
                        changed[field] = None
        if not has_context and "context_length" not in pending_changes:
            # Repair entries written with context 0: prefer the OpenRouter
            # twin's real window, else the vendor default.  A context the
            # vendor API itself reported (queued above, e.g. Gemini's
            # ``inputTokenLimit``) is authoritative and is kept.
            changed["context_length"] = (
                or_info.get("context_length") or _DEFAULT_CONTEXT_LENGTH_BY_SOURCE[source]
            )
        if not changed:
            continue
        if pending is not None:
            pending_changes.update(changed)
        else:
            updates.append({"name": name, "changes": changed, "source": "openrouter-xref"})

    if bedrock:
        # Last, so that a twin repaired above is mirrored as repaired.
        _add_bedrock_candidates(bedrock, current, openrouter, updates, new_models)
        # Levels known from the catalog now (so a thinking-only drift counts
        # as a change); main() re-syncs after the probes and retests.
        _sync_bedrock_thinking(bedrock, current, updates, new_models)
    return updates, new_models


def _build_entry(
    ctx: int,
    inp: float,
    out: float,
    fc: bool = True,
    emb: bool = False,
    gen: bool = True,
    thinking: str | None = None,
    comment: str = "",
    use_responses_api: bool = False,
    dec: bool = False,
) -> dict[str, Any]:
    """Build a MODEL_INFO.json entry dict for one model.

    Optional fields (``thinking``, ``comment``, ``use_responses_api``,
    ``dec``) are only included when set so the on-disk JSON stays compact
    and reviewable; required fields (``context_length``, prices,
    ``fc``/``emb``/``gen``) are always present.

    Args:
        ctx: Maximum context length in tokens.
        inp: Input price per 1M tokens (USD).
        out: Output price per 1M tokens (USD).
        fc: Whether the model supports function calling.
        emb: Whether the model is an embedding model.
        gen: Whether the model supports text generation.
        thinking: Highest ``reasoning_effort`` level the model accepts.
        comment: Free-form annotation (e.g. ``"NEW"`` /
            ``"NEW: needs pricing"``). Omitted when empty.
        use_responses_api: Whether the model passed the live OpenAI v2
            (``/v1/responses``) probe and should use that transport.
        dec: Whether the model is an OpenRouter decisions model (passed
            the live ``/api/alpha/decisions`` probe).

    Returns:
        A dict suitable for serialization to MODEL_INFO.json.
    """
    entry: dict[str, Any] = {
        "context_length": ctx,
        "input_price_per_1M": inp,
        "output_price_per_1M": out,
        "fc": fc,
        "emb": emb,
        "gen": gen,
    }
    if dec:
        entry["dec"] = True
    if thinking:  # pragma: no branch
        entry["thinking"] = thinking
    if comment:  # pragma: no branch
        entry["comment"] = comment
    if use_responses_api:
        entry["use_responses_api"] = True
    return entry


def _alias_base_name(name: str, entry: dict[str, Any]) -> str | None:
    """Return the base model name when ``entry`` is a generated thinking alias.

    A generated alias is recognized either by its explicit ``alias_of``
    marker (written by :func:`_write_entry_with_thinking_split` on every
    generated ``-{level}`` sibling) or — for catalogs written before the
    marker existed — by the legacy ``-xhigh`` name suffix. The marker is
    required for ``-low`` / ``-medium`` / ``-high`` because real upstream
    models can end in those suffixes (e.g. ``openrouter/openai/o3-mini-high``)
    and must never be mistaken for synthetic aliases.

    Args:
        name: The catalog key of the entry.
        entry: The entry dict (may or may not carry ``alias_of``).

    Returns:
        The base model name, or ``None`` when ``entry`` is a real model.
    """
    from kiss.core.models.model_info import _XHIGH_SUFFIX

    alias_of = entry.get("alias_of")
    if alias_of:
        return str(alias_of)
    if name.endswith(_XHIGH_SUFFIX):
        return name.removesuffix(_XHIGH_SUFFIX)
    return None


def _is_replaceable_alias(name: str, entry: dict[str, Any] | None) -> bool:
    """Return True when ``entry`` is a generated alias that a model listed as ``name`` replaces.

    A vendor may list a model under the very name the catalog generated
    for an effort alias (``openrouter/openai/o3-mini-high`` beside
    ``o3-mini`` at ``high``).  The name is that model's then: it is
    admitted as a new model (:func:`compute_changes`), probed under its own
    id (:func:`_probe_new_models`) and written in the alias's place
    (:func:`apply_updates_to_file`).  No model's own name ends in
    ``-xhigh`` (:func:`_alias_base_name`), so such an alias stays one.

    Args:
        name: The catalog key.
        entry: The entry under it, ``None`` when there is none.
    """
    from kiss.core.models.model_info import _XHIGH_SUFFIX

    return bool(entry and entry.get("alias_of")) and not name.endswith(_XHIGH_SUFFIX)


def _expected_alias_entry(base_name: str, base: dict[str, Any], level: str) -> dict[str, Any]:
    """Return the generated ``-{level}`` sibling expected for ``base``.

    The sibling mirrors every field of ``base`` (context length, pricing,
    ``fc`` / ``emb`` / ``gen``, ``comment``) except ``thinking``, which is
    pinned to ``level``, and ``alias_of``, which records the base name so
    runtime code and later runs can tell synthetic aliases apart from real
    upstream models.
    """
    sibling = dict(base)
    sibling["thinking"] = level
    sibling["alias_of"] = base_name
    return sibling


def _pop_generated_aliases(
    data: dict[str, dict],
    name: str,
    keep_levels: tuple[str, ...] = (),
) -> None:
    """Remove ``name``'s generated ``-{level}`` aliases not in ``keep_levels``.

    Only entries recognized as generated aliases of ``name`` (via
    :func:`_alias_base_name`) are removed; a real upstream model that
    happens to be called ``{name}-high`` (e.g. ``o3-mini-high``) is left
    untouched. The sweep covers :data:`_ALL_THINKING_LEVELS` (the union
    of every vendor scale) so aliases left behind by a scale change are
    cleaned up too.
    """
    for level in _ALL_THINKING_LEVELS:
        if level in keep_levels:
            continue
        sibling_name = f"{name}-{level}"
        sibling = data.get(sibling_name)
        if sibling is not None and _alias_base_name(sibling_name, sibling) == name:
            data.pop(sibling_name)


def _write_entry_with_thinking_split(
    data: dict[str, dict],
    name: str,
    entry: dict[str, Any],
    *,
    remove_stale_siblings: bool = True,
) -> None:
    """Write ``entry`` under ``name``, materializing one alias per thinking level.

    When ``entry["thinking"]`` is a level on the model's vendor scale
    (see :func:`_thinking_scale_for`), the catalog emits the base entry
    **plus one generated sibling per supported level** — every level from
    ``low`` up to the detected maximum:

    * OpenAI family, ``thinking="max"`` → base (downgraded to
      ``thinking="high"``) and ``-low`` / ``-medium`` / ``-high`` /
      ``-xhigh`` / ``-max`` siblings;
    * OpenAI family, ``thinking="xhigh"`` → base (downgraded to
      ``thinking="high"``) and ``-low`` / ``-medium`` / ``-high`` /
      ``-xhigh`` siblings;
    * OpenAI family, ``thinking="high"`` → base and ``-low`` /
      ``-medium`` / ``-high``;
    * Moonshot/Kimi, ``thinking="max"`` → base (downgraded to
      ``thinking="high"``) and ``-low`` / ``-high`` / ``-max`` siblings;
    * lower levels analogously.

    Each sibling inherits every other field on ``entry`` (context length,
    pricing, ``fc`` / ``emb`` / ``gen`` flags, ``comment``) and carries an
    ``alias_of`` marker naming the base, so its pricing / capability
    signature matches the base byte for byte aside from ``thinking`` and
    ``alias_of``.

    When ``entry`` has no recognized ``thinking`` level this is a plain
    ``data[name] = entry`` write. When ``remove_stale_siblings`` is true,
    pre-existing generated aliases at unsupported levels are removed so the
    catalog stays consistent with the latest probe results. Set it false
    for routine updates that did not re-test ``thinking``: those are not
    evidence that a level was lost, so the highest existing generated
    sibling above the base's level (``-xhigh`` or ``-max`` on the OpenAI
    scale, ``-max`` on the Moonshot scale) is trusted as proof of that
    level and the full alias set is regenerated (and synchronized) from it.

    One of OpenAI's own models without ``use_responses_api`` is written
    with ``xhigh`` at most, whatever probe, sibling or update says
    ``max``: the entry runs on Chat Completions, which has no such level,
    and this is where a flag withdrawn by any pass meets the ladder.

    The helper short-circuits with a plain write when ``name`` itself is a
    generated alias (marker on the incoming or on-disk entry, or the legacy
    ``-xhigh`` suffix), preserving the marker; we never produce nested
    aliases like ``foo-xhigh-xhigh``.
    """
    from kiss.core.models.model_info import _XHIGH_SUFFIX

    alias_base = entry.get("alias_of") or (data.get(name) or {}).get("alias_of")
    if alias_base or name.endswith(_XHIGH_SUFFIX):
        if alias_base:
            entry = dict(entry)
            entry["alias_of"] = alias_base
        data[name] = entry
        return
    entry = dict(entry)
    entry.pop("alias_of", None)
    scale = _thinking_scale_for(name)
    stored_level = entry.get("thinking")
    if stored_level not in scale:
        data[name] = entry
        if remove_stale_siblings:
            _pop_generated_aliases(data, name)
        return
    max_level = stored_level
    if not remove_stale_siblings:
        max_level = _recorded_max_level(data, name, scale, stored_level)
    if max_level == "max" and _is_direct_openai(name) and not entry.get("use_responses_api"):
        # Without the flag the entry runs on Chat Completions, where OpenAI
        # answers HTTP 400 to ``max`` (see _OPENAI_THINKING_LEVELS).
        max_level = "xhigh"
    base = dict(entry)
    base["thinking"] = _base_thinking_level(scale, max_level)
    data[name] = base
    supported = scale[: scale.index(max_level) + 1]
    for level in supported:
        sibling_name = f"{name}-{level}"
        existing = data.get(sibling_name)
        if existing is not None and _alias_base_name(sibling_name, existing) != name:
            # A real upstream model (e.g. o3-mini-high) or a foreign alias
            # occupies this name; never clobber it with a generated alias.
            continue
        data[sibling_name] = _expected_alias_entry(name, base, level)
    _pop_generated_aliases(data, name, keep_levels=supported)


def _stored_max_thinking_level(
    data: dict[str, dict],
    name: str,
    entry: dict[str, Any],
) -> str | None:
    """Return the max reasoning level recorded on disk for base entry ``name``.

    The base entry stores at most ``"high"`` (see
    :func:`_write_entry_with_thinking_split`), so the highest generated
    sibling above it — ``-xhigh`` or ``-max`` on the OpenAI scale,
    ``-max`` on the Moonshot scale — promotes the stored maximum to its
    level (:func:`_recorded_max_level`).
    """
    scale = _thinking_scale_for(name)
    level = entry.get("thinking")
    if level not in scale:
        return None
    return _recorded_max_level(data, name, scale, str(level))


def _recorded_max_level(
    data: dict[str, dict],
    name: str,
    scale: tuple[str, ...],
    stored_level: str,
) -> str:
    """Promote ``stored_level`` to the highest generated sibling above it.

    The base entry stores at most ``"high"``, so the real maximum lives in
    the generated siblings: on a five-level ladder (Anthropic
    ``low``…``max``) a model whose top is ``xhigh`` has a ``-xhigh`` alias
    but no ``-max`` one, so every level above ``stored_level`` is checked in
    descending order — not just the ladder's last rung.

    Args:
        data: The on-disk catalog.
        name: The base entry's catalog key.
        scale: The vendor ladder for ``name``.
        stored_level: The ``thinking`` level stored on the base entry; must
            be a member of ``scale``.

    Returns:
        The highest level with a generated sibling of ``name``, or
        ``stored_level`` when none exists above it.
    """
    stored_rank = scale.index(stored_level)
    for level in reversed(scale[stored_rank + 1 :]):
        sibling_name = f"{name}-{level}"
        sibling = data.get(sibling_name)
        if sibling is not None and _alias_base_name(sibling_name, sibling) == name:
            return level
    return stored_level


def _normalize_thinking_splits(data: dict[str, dict]) -> None:
    """Normalize entries to the base plus ``-{level}`` alias convention.

    Two passes:

    1. Drop orphan generated aliases whose base entry no longer exists.
    2. For every base entry with a recognized ``thinking`` level, regenerate
       the full set of ``-{level}`` siblings (repairing malformed ones and
       adding the ``alias_of`` marker to legacy ``-xhigh`` siblings).
    """
    for name, entry in list(data.items()):
        base_name = _alias_base_name(name, entry)
        if base_name is not None and base_name not in data:
            data.pop(name)
    for name, entry in list(data.items()):
        if _alias_base_name(name, entry) is not None:
            continue
        max_level = _stored_max_thinking_level(data, name, entry)
        if max_level is None:
            continue
        normalized = dict(entry)
        normalized["thinking"] = max_level
        _write_entry_with_thinking_split(data, name, normalized)


def _has_thinking_normalization_changes(data: dict[str, dict]) -> bool:
    """Return True when a write would normalize ``data``'s thinking aliases or fallbacks.

    A regenerated alias copies its base's ``openrouter_fallback``, which the
    write then points at the alias's own OpenRouter twin
    (:func:`_normalize_openrouter_fallbacks`), so the comparison is made
    after that step too.  It therefore also reports a catalog whose only
    stale field is an ``openrouter_fallback``.
    """
    normalized = {name: dict(entry) for name, entry in data.items()}
    _normalize_thinking_splits(normalized)
    _normalize_openrouter_fallbacks(normalized)
    return normalized != data


def catalog_lock(path: Path) -> AbstractContextManager[bool]:
    """Return the cross-process lock every writer of the catalog at ``path`` holds.

    Catalog writes are read-modify-write cycles: this script's updates,
    scrubbing and seeding, and the Responses scan of
    ``update_responses_api_support`` all read the file, change entries and
    publish the whole table.  Atomic replacement keeps the JSON intact but
    not the cycles apart: a scan that read the catalog before an update
    committed would publish its stale copy over the committed prices and
    new entries.  Each writer therefore holds this lock from its read to
    its publish (never during probes).  The lock is a sidecar file next
    to the resolved catalog, so that all writers of one catalog meet on
    it whatever ``KISS_HOME`` each runs under; ``.gitignore`` keeps the
    sidecar of the tracked default catalog out of the repository and the
    wheel.  A dry run takes no lock: it writes nothing, and the atomic
    replacement lets it read without one.  A writer waits at most
    :data:`CATALOG_LOCK_TIMEOUT` for another: one that wedged (its output
    pipe full, say) costs the others a ``TimeoutError``, not a hang.

    Args:
        path: The catalog file whose writers to serialize.
    """
    from kiss.core.file_lock import exclusive_file_lock

    catalog = path.resolve()
    return exclusive_file_lock(
        catalog.with_name(f".{catalog.name}.lock"), timeout=CATALOG_LOCK_TIMEOUT
    )


CATALOG_LOCK_TIMEOUT = 120.0
"""Seconds a catalog writer waits for :func:`catalog_lock`.

A holder reads, edits and publishes a file of a few hundred KB and probes
nothing meanwhile, so it holds the lock for well under a second.
"""


@contextmanager
def _catalog_write(path: Path, dry_run: bool = False) -> Iterator[list[str]]:
    """Hold :func:`catalog_lock` for the block and print its progress lines afterwards.

    The block appends what it has to report to the yielded list instead of
    printing it.  The lines are printed once the lock is released, also
    when the block raised: a writer whose output nobody reads (a full
    pipe) then stops after its publish, the lock free, and not in the
    middle of its read-modify-write.

    Args:
        path: The catalog file the block reads and publishes.
        dry_run: Take no lock (see :func:`catalog_lock`).
    """
    progress: list[str] = []
    try:
        with nullcontext() if dry_run else catalog_lock(path):
            yield progress
    finally:
        for line in progress:
            print(line)


def _read_model_info_json(path: Path) -> dict[str, dict]:
    """Read MODEL_INFO.json into a name → entry-dict mapping.

    Returns an empty dict when the file doesn't exist yet (lets the script
    bootstrap a brand new JSON file from scratch).  The read waits out a
    catalog that is being replaced (Windows) and refuses what is no
    regular file: a FIFO would block it, the lock held, until a writer came.
    """
    from kiss.core.utils import read_text_waiting_for_writer

    try:
        text = read_text_waiting_for_writer(path, regular_only=True)
    except FileNotFoundError:
        return {}
    return json.loads(text)  # type: ignore[no-any-return]


def _has_context_cap_changes(data: dict[str, dict]) -> bool:
    """Return True when any entry's context length still needs capping."""
    return any(
        entry.get("context_length", 0) >= _CONTEXT_CAP_THRESHOLD for entry in data.values()
    )


def _normalize_context_caps(data: dict[str, dict]) -> None:
    """Cap every entry's context length (:func:`_cap_context_length`)."""
    for entry in data.values():
        if "context_length" in entry:
            entry["context_length"] = _cap_context_length(entry["context_length"])


# The OpenRouter namespace serving each direct vendor's models, keyed by the
# provider label of :func:`kiss.core.models.model_info.get_model_provider`.
_FALLBACK_OR_PREFIX: dict[str, str] = {
    "Anthropic": _VENDOR_OR_PREFIX["anthropic"],
    "OpenAI": _VENDOR_OR_PREFIX["openai"],
    "Gemini": _VENDOR_OR_PREFIX["gemini"],
}


def _openrouter_base_index(data: dict[str, dict]) -> dict[str, dict[str, str]]:
    """Index the OpenRouter base entries of ``data`` by vendor namespace and model id.

    Args:
        data: The catalog, name -> entry dict.

    Returns:
        ``{prefix: {twin key: catalog key}}`` for every prefix of
        :data:`_FALLBACK_OR_PREFIX`, the twin key being the id after the
        prefix normalised by :func:`kiss.core.models.model_info._twin_key`.
        Generated ``-{level}`` aliases are left out.
    """
    from kiss.core.models.model_info import _twin_key

    index: dict[str, dict[str, str]] = {prefix: {} for prefix in _FALLBACK_OR_PREFIX.values()}
    for key, entry in data.items():
        for prefix, ids in index.items():
            if key.startswith(prefix) and _alias_base_name(key, entry) is None:
                ids[_twin_key(key[len(prefix) :])] = key
    return index


def _openrouter_fallback(
    data: dict[str, dict], index: dict[str, dict[str, str]], name: str
) -> str | None:
    """Return the OpenRouter entry of ``data`` serving the vendor model ``name``.

    Only a direct Anthropic, OpenAI or Gemini key (no ``/``: not
    ``bedrock/``, ``cc/``, ``codex/`` or ``openrouter/``) has one.  The
    model id is matched against the base entries of the vendor's own
    OpenRouter namespace with dots and dashes alike
    (``claude-opus-4-8`` == ``openrouter/anthropic/claude-opus-4.8``); a
    dated snapshot without a dated OpenRouter slug matches its undated
    one (``claude-opus-4-5-20251101`` ->
    ``openrouter/anthropic/claude-opus-4.5``).  A generated ``-{level}``
    alias gets the OpenRouter alias at the same level when that exists,
    else the twin's base entry.

    Args:
        data: The catalog, name -> entry dict.
        index: :func:`_openrouter_base_index` of ``data``.
        name: A catalog key of ``data``.

    Returns:
        The OpenRouter catalog key, or ``None`` when there is none.
    """
    from kiss.core.models.model_info import _twin_key, get_model_provider

    if "/" in name:
        return None
    prefix = _FALLBACK_OR_PREFIX.get(get_model_provider(name))
    if prefix is None:
        return None
    base = _alias_base_name(name, data[name]) or name
    by_key = index[prefix]
    twin = by_key.get(_twin_key(base)) or by_key.get(_twin_key(_strip_date_suffix(base)))
    if twin is None:
        return None
    leveled = twin + name[len(base) :]
    if leveled != twin and leveled in data and _alias_base_name(leveled, data[leveled]) == twin:
        return leveled
    return twin


def _normalize_openrouter_fallbacks(data: dict[str, dict]) -> None:
    """Give every vendor model its OpenRouter twin as ``openrouter_fallback``.

    Every direct Anthropic, OpenAI and Gemini entry with an OpenRouter
    twin (:func:`_openrouter_fallback`) names it in ``openrouter_fallback``,
    so a model the vendor stops serving to the user (no credit, gated,
    withdrawn) keeps running through OpenRouter, and declares no
    ``fallback`` of its own, which would be used instead (see
    :func:`kiss.core.models.model_info.get_fallback_model`).  The key is
    this function's alone: no other entry carries it, and an entry whose
    twin left the catalog loses it.  An entry without a twin keeps its
    ``fallback``.
    """
    index = _openrouter_base_index(data)
    for name, entry in data.items():
        twin = _openrouter_fallback(data, index, name)
        if twin is None:
            entry.pop("openrouter_fallback", None)
        else:
            entry["openrouter_fallback"] = twin
            entry.pop("fallback", None)


def _write_model_info_json(path: Path, data: dict[str, dict]) -> None:
    """Write ``data`` to ``path`` as sorted, pretty-printed JSON.

    Context lengths of 1000000 or above are capped at 500000 before
    writing so the on-disk catalog never advertises a >=1M context window,
    and every Anthropic, OpenAI and Gemini model that has an OpenRouter
    twin names it as its ``openrouter_fallback``
    (:func:`_normalize_openrouter_fallbacks`).

    The publish is **atomic**: the ~200 KB catalog is written to a
    sibling temp file and then ``os.replace``d over the target.  A plain
    ``write_text`` truncates first, and ``model_info`` reads this file at
    **import time** — so any kiss process starting during the write (a
    ``run_parallel`` fan-out can start dozens per second) used to read a
    truncated prefix and die with a ``JSONDecodeError`` out of the import
    itself.

    Args:
        path: The catalog file to publish.
        data: The catalog contents, mutated in place by the context cap.
    """
    from kiss.core.utils import atomic_write_text

    _normalize_context_caps(data)
    _normalize_openrouter_fallbacks(data)
    sorted_data = dict(sorted(data.items()))
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(sorted_data, indent=2, allow_nan=False) + "\n")


# What the live probes decide (test_model_capabilities); the rest of an entry
# is the vendor listings'.
_CAPABILITY_FIELDS = ("gen", "emb", "fc", "dec", "thinking", "use_responses_api")


def _capabilities(data: dict[str, dict], name: str) -> tuple[Any, ...]:
    """Return the :data:`_CAPABILITY_FIELDS` of *data*'s model *name*, an absent one as loaded.

    ``thinking`` is the highest level recorded for the model: a base row
    stores at most ``high``, and its generated aliases the levels above
    (:func:`_stored_max_thinking_level`).  The row's own level and
    ``alias_of`` come with it: splitting a row stored at ``max`` leaves the
    highest as it was but moves the row's default effort, and a row that
    became an alias routes elsewhere, so a verdict reached on the row
    before either is not one for it after.
    """
    entry = data[name]
    return (
        entry.get("gen", True),
        entry.get("emb", False),
        entry.get("fc", True),
        bool(entry.get("dec")),
        _stored_max_thinking_level(data, name, entry) or entry.get("thinking"),
        entry.get("thinking"),
        entry.get("alias_of"),
        bool(entry.get("use_responses_api")),
    )


_PRICE_FIELDS = ("input_price_per_1M", "output_price_per_1M", *_REMOVABLE_PRICE_FIELDS)


def _prices(entry: dict) -> tuple[Any, ...]:
    """Return the price sheet of *entry*: every :data:`_PRICE_FIELDS` value, an absent one None."""
    return tuple(entry.get(field) for field in _PRICE_FIELDS)


def apply_updates_to_file(
    updates: list[dict],
    new_models: list[dict],
    deprecated: list[dict],
    current: dict[str, dict],
    dry_run: bool = False,
) -> None:
    """Apply MODEL_INFO updates/additions/removals to the target catalog.

    Mutates ``MODEL_INFO_PATH`` — the repo's bundled ``MODEL_INFO.json``
    by default, or the catalog selected with ``--model-info`` (see the
    module docstring) — and nothing else.

    Args:
        updates: ``[{"name": str, "changes": {field: value, ...}}]``.
            ``changes`` may target ``context_length``, ``input_price_per_1M``,
            ``output_price_per_1M``, ``cache_read_price_per_1M``,
            ``cache_write_price_per_1M``, ``image_output_price_per_1M``,
            ``prompt_tiers``, ``fc``, ``emb``, ``gen``, ``thinking``,
            ``use_responses_api``, ``dec``.  A ``thinking``,
            cache/image-price or ``prompt_tiers`` value of ``None`` and a
            falsy ``use_responses_api`` / ``dec`` value remove their field.
        new_models: Each entry must carry at minimum ``name``,
            ``context_length``, ``input_price_per_1M``, ``output_price_per_1M``.
            Optional flags: ``fc`` (default True), ``emb`` (False),
            ``gen`` (True), ``dec`` (False), ``thinking``, ``needs_pricing``,
            ``priced_as``, the optional price fields
            (:data:`_REMOVABLE_PRICE_FIELDS`).  A ``needs_pricing`` entry
            is written with the comment ``"NEW: needs pricing"``, followed
            by ``" (priced as <priced_as>)"`` when its prices are that
            sibling's (:func:`_is_price_estimate`); an update clears the
            first once the entry has a price, the second only when the
            update itself sets ``input_price_per_1M``, and neither when
            it sets the ``comment`` itself (the mirror of an estimate,
            see :func:`_add_bedrock_candidates`).  A candidate
            whose name is in the catalog read under the lock was published
            by another updater meanwhile and is skipped.  A generated
            effort alias under a candidate's name gives way to it
            (:func:`_is_replaceable_alias`), whether it was published
            before the vendor listed the id or generated in this pass
            with the candidate's base: the name is the listed model's,
            and its entry does not inherit the alias's marker.
        deprecated: ``[{"name": str, "reason": str}]``; removed by name.
            An update that targets a deprecated name is skipped so the
            removal is not undone in the same run.  A model another
            updater republished meanwhile (other capabilities or prices
            than *current* holds) is kept unless its provider or kind is
            excluded (reason ``"excluded model"``): the listing that
            dropped it is older than the one that priced it.
        current: The catalog snapshot the updates were computed from.
            It seeds the entry of an update while the catalog file does
            not exist yet.  An update whose entry an existing catalog no
            longer holds is skipped: another updater retired the model
            meanwhile, and a stale update must not bring it back.  Where
            another updater published other capabilities
            (:data:`_CAPABILITY_FIELDS`) for the model meanwhile, the
            update's own capability changes are skipped: its verdicts are
            on the row that was probed (a Responses flag verified without
            tools must not reach the row that now calls them).  Likewise
            its price changes are skipped where another updater published
            other prices: half of one price sheet patched onto the other
            would be a sheet no vendor listed.  A mirror entry (a
            ``bedrock/`` id, an OpenRouter Claude or Gemini slug, a
            ``cc/`` key) copies its direct twin as this run planned to
            leave it.  Where the catalog holds that twin otherwise
            (republished and not retired here, or added by another
            updater: a candidate of this run, or a model *current* does
            not hold) or no longer holds it (another updater removed
            it), the mirror's update or candidate is skipped whole: the
            next run mirrors the twin that was published.
        dry_run: When True, print what would change and return without
            touching disk.
    """
    with _catalog_write(MODEL_INFO_PATH, dry_run) as progress:
        seeding = not MODEL_INFO_PATH.exists()
        data = _read_model_info_json(MODEL_INFO_PATH)
        published = {name: _capabilities(data, name) for name in data}
        published_prices = {name: _prices(entry) for name, entry in data.items()}
        published_windows = {name: entry.get("context_length") for name, entry in data.items()}
        # The published names that are a model's own (a candidate may replace the others).
        taken = {name for name, entry in data.items() if not _is_replaceable_alias(name, entry)}
        _normalize_thinking_splits(data)

        republished = {
            name
            for name in current.keys() & published.keys()
            if published[name] != _capabilities(current, name)
            or published_prices[name] != _prices(current[name])
            or published_windows[name] != current[name].get("context_length")
        }
        deprecated_names = {d["name"] for d in deprecated}
        before = len(data)
        for dep in deprecated:
            name = dep["name"]
            if dep.get("reason") != "excluded model" and name in republished:
                progress.append(f"    {name}: republished since it was listed as gone, kept")
                continue
            data.pop(name, None)
            _pop_generated_aliases(data, name)
        removed = before - len(data)
        # The models the catalog holds otherwise than this run planned on: republished and
        # still here, or added by another updater (under a candidate's name, or one the
        # snapshot does not hold); ``gone``: removed by another.
        moved = (
            (republished & data.keys())
            | (taken & {nm["name"] for nm in new_models})
            | (taken - current.keys())
        )
        gone = set() if seeding else current.keys() - published.keys() - deprecated_names

        applied = 0
        for upd in updates:  # pragma: no branch
            name = upd["name"]
            if name in deprecated_names or (name not in data and not seeding):
                continue
            if (twin := _moved_twin(name, moved | gone)) is not None:
                progress.append(f"    {name}: its twin {twin} changed meanwhile, update skipped")
                continue
            cur = current.get(name, {})
            entry = data.get(name) or _build_entry(
                ctx=cur.get("context_length", 0),
                inp=cur.get("input_price_per_1M", 0.0),
                out=cur.get("output_price_per_1M", 0.0),
                fc=cur.get("fc", True),
                emb=cur.get("emb", False),
                gen=cur.get("gen", True),
                thinking=cur.get("thinking"),
                use_responses_api=bool(cur.get("use_responses_api")),
                dec=cur.get("dec", False),
            )
            changes = upd["changes"]
            if (
                name in current
                and name in published
                and published[name] != _capabilities(current, name)
            ):
                progress.append(
                    f"    {name}: capabilities changed since they were probed, verdicts skipped"
                )
                changes = {f: v for f, v in changes.items() if f not in _CAPABILITY_FIELDS}
            if (
                name in current
                and name in published_prices
                and published_prices[name] != _prices(current[name])
            ):
                progress.append(
                    f"    {name}: prices changed since they were fetched, price changes skipped"
                )
                changes = {f: v for f, v in changes.items() if f not in _PRICE_FIELDS}
            for field, value in changes.items():  # pragma: no branch
                if field == "thinking" and value is None:  # pragma: no branch
                    entry.pop("thinking", None)
                elif field in ("use_responses_api", "dec") and not value:
                    entry.pop(field, None)
                elif field in _REMOVABLE_PRICE_FIELDS and value is None:
                    entry.pop(field, None)
                else:
                    entry[field] = value
            if "comment" not in changes and (
                (entry.get("comment") == _NEEDS_PRICING_COMMENT and entry["input_price_per_1M"] > 0)
                or (_is_price_estimate(entry) and changes.get("input_price_per_1M", 0) > 0)
            ):
                # The price is known now.  An estimate (a sibling's prices)
                # stays marked until an update brings the model's own; an
                # update that words the comment itself has the last word.
                entry["comment"] = "NEW"
            _write_entry_with_thinking_split(
                data,
                name,
                entry,
                remove_stale_siblings="thinking" in changes,
            )
            applied += 1

        added = 0
        for nm in new_models:  # pragma: no branch
            if nm["name"] in taken:
                # Another updater added the model while this run probed it:
                # its entry and aliases are newer than this candidate.
                continue
            if (twin := _moved_twin(nm["name"], moved | gone)) is not None:
                progress.append(f"    {nm['name']}: its twin {twin} changed meanwhile, not added")
                continue
            comment = "NEW"
            if nm.get("needs_pricing"):
                comment = _NEEDS_PRICING_COMMENT
                if nm.get("priced_as"):
                    comment = _estimate_comment(nm["priced_as"])
            entry = _build_entry(
                ctx=nm["context_length"],
                inp=nm["input_price_per_1M"],
                out=nm["output_price_per_1M"],
                fc=nm.get("fc", True),
                emb=nm.get("emb", False),
                gen=nm.get("gen", True),
                thinking=nm.get("thinking"),
                comment=comment,
                use_responses_api=nm.get("use_responses_api", False),
                dec=nm.get("dec", False),
            )
            entry.update(_cache_price_changes({}, nm))
            entry.update(_prompt_tier_changes({}, nm))
            if _is_replaceable_alias(nm["name"], data.get(nm["name"])):
                del data[nm["name"]]  # else the model's entry would take the alias's marker
            _write_entry_with_thinking_split(data, nm["name"], entry)
            added += 1

        progress.append(
            f"\n  Removed {removed} deprecated, applied {applied} updates, added {added} new"
        )
        if dry_run:
            progress.append("  (dry-run, no files modified)")
            return
        _write_model_info_json(MODEL_INFO_PATH, data)
        progress.append(f"  Written to {MODEL_INFO_PATH}")


# Runtime routing label (from model_info.get_model_provider) -> README
# category label. The README spells some labels differently: the Bedrock
# and CLI categories keep the backticked prefix of their table row. There
# is deliberately no "Unknown" entry: a catalog model that no provider
# routes must fail the sync loudly (KeyError) instead of being silently
# miscounted.
_PROVIDER_LABEL_TO_README_CATEGORY: dict[str, str] = {
    "OpenAI": "OpenAI",
    "Anthropic": "Anthropic",
    "Bedrock": "Amazon Bedrock (`bedrock/*`)",
    "Gemini": "Gemini",
    "OpenRouter": "OpenRouter",
    "Claude Code CLI": "Claude Code CLI (`cc/*`)",
    "Codex CLI": "Codex CLI (`codex/*`)",
}


def _readme_provider_category(model_name: str) -> str:
    """Return the README provider-category label for ``model_name``.

    Categories follow the provider that ROUTES the model, looked up from
    the single runtime routing table
    (:func:`kiss.core.models.model_info.get_model_provider`) rather than a
    duplicated prefix list, so any future routing change is reflected
    here automatically.

    Raises:
        KeyError: If no registered provider routes ``model_name``.
    """
    from kiss.core.models.model_info import get_model_provider

    return _PROVIDER_LABEL_TO_README_CATEGORY[get_model_provider(model_name)]


# Every label _readme_provider_category can return, i.e. every per-provider
# section of the README's "Full model list". sync_readme_catalog iterates
# this fixed tuple (not just the categories present in the catalog) so a
# category whose models were all removed is still synced to zero.
_README_CATEGORIES: tuple[str, ...] = tuple(_PROVIDER_LABEL_TO_README_CATEGORY.values())


def sync_catalog_docs() -> bool:
    """Sync ``README.md`` and ``MODELS.md`` with the bundled catalog.

    Runs :func:`sync_readme_catalog` on each of the two files that exists:
    the README carries only the catalog totals, ``MODELS.md`` the
    per-provider table and the full model lists. Returns ``True`` when
    either file was modified.

    The catalog lock is held from the catalog read to the last document
    write, so no updater changes the catalog in between and, of two
    syncs, the one that read the newer catalog publishes last.  The lock
    is not reentrant: callers release theirs first.
    """
    changed = False
    with _catalog_write(MODEL_INFO_PATH) as progress:
        for path in (README_PATH, MODELS_PATH):
            if path.exists():
                file_changed = sync_readme_catalog(path, MODEL_INFO_PATH)
                progress.append(f"  {path.name} updated: {file_changed} ({path})")
                changed = changed or file_changed
    return changed


def sync_readme_catalog(readme_path: Path, model_info_path: Path) -> bool:
    """Rewrite the catalog counts and lists in a Markdown file to match MODEL_INFO.json.

    Updates the catalog totals, capability counts, per-provider table
    counts, and — for every per-provider ``<details>`` block — both the
    ``<summary>`` count and the full sorted bullet list of model names, so
    the "Full model list" in ``MODELS.md`` can never drift from the
    catalog. All edits are targeted regex substitutions that leave the rest
    of the file untouched, so the same function serves ``README.md``, which
    only carries the totals. Returns ``True`` when the file was modified
    (replaced atomically).
    """
    from kiss.core.utils import atomic_write_text

    data: dict[str, dict[str, Any]] = json.loads(model_info_path.read_text(encoding="utf-8"))
    groups: dict[str, list[str]] = {}
    for name in data:
        category = _readme_provider_category(name)
        groups.setdefault(category, []).append(name)
    counts = {category: len(names) for category, names in groups.items()}
    total = sum(counts.values())
    cat_count = len(counts)
    generation = sum(1 for entry in data.values() if entry.get("gen"))
    function_calling = sum(1 for entry in data.values() if entry.get("fc"))
    embedding = sum(1 for entry in data.values() if entry.get("emb"))
    decisions = sum(1 for entry in data.values() if entry.get("dec"))

    text = readme_path.read_text(encoding="utf-8")
    original = text

    text = re.sub(
        r"(\| \*\*Models in bundled catalog\*\* \| )\d+ across \d+ provider categories",
        rf"\g<1>{total} across {cat_count} provider categories",
        text,
    )
    text = re.sub(
        r"(ships a catalog of \*\*)\d+( models\*\* across \*\*)\d+( provider categories\*\*)",
        rf"\g<1>{total}\g<2>{cat_count}\g<3>",
        text,
    )
    text = re.sub(
        r"- \*\*\d+\*\* generation-capable models",
        f"- **{generation}** generation-capable models",
        text,
    )
    text = re.sub(
        r"- \*\*\d+\*\* function-calling-capable models",
        f"- **{function_calling}** function-calling-capable models",
        text,
    )
    text = re.sub(
        r"- \*\*\d+\*\* embedding models",
        f"- **{embedding}** embedding models",
        text,
    )
    text = re.sub(
        r"- \*\*\d+\*\* decision models",
        f"- **{decisions}** decision models",
        text,
    )

    # Iterate over every known category (not just those present in the
    # catalog) so a category whose last model was removed still gets its
    # table count and list emptied instead of drifting.
    for category in _README_CATEGORIES:
        names = groups.get(category, [])
        count = len(names)
        table_pat = rf"(\| {re.escape(category)} \| )\d+( \|)"
        text = re.sub(table_pat, rf"\g<1>{count}\g<2>", text)
        # The table rows keep the backticks (``| Claude Code CLI (`cc/*`) | 3 |``)
        # but the collapsible-section headers strip them
        # (``<summary><strong>Claude Code CLI (cc/*) (3)</strong></summary>``).
        summary = category.replace("`", "")
        # Rewrite the whole <details> body: the <summary> count and the
        # full sorted bullet list of model names. The body is matched
        # line-by-line up to the closing </details> (never crossing it),
        # so empty, drifted, or malformed bodies are all regenerated.
        block_pat = (
            rf"<summary><strong>{re.escape(summary)} \(\d+\)</strong></summary>\n"
            rf"(?:(?!</details>)[^\n]*\n)*</details>"
        )
        bullets = "".join(f"- `{name}`\n" for name in sorted(names))
        body = f"\n{bullets}\n" if bullets else "\n"
        block = f"<summary><strong>{summary} ({count})</strong></summary>\n{body}</details>"
        text, block_hits = re.subn(block_pat, block.replace("\\", r"\\"), text)
        if block_hits == 0:
            # No <details> body found (e.g. trimmed README copies): still
            # keep the <summary> count in sync.
            details_pat = rf"(<summary><strong>{re.escape(summary)} \()\d+(\)</strong></summary>)"
            text = re.sub(details_pat, rf"\g<1>{count}\g<2>", text)

    if text == original:
        return False
    atomic_write_text(readme_path, text)
    return True


def _run_scrub_only(dry_run: bool = False) -> None:
    """Offline path: drop excluded entries and resync README.

    Reads ``MODEL_INFO.json`` directly (rather than going through
    ``get_current_model_info``) so the script can run without importing
    any provider backends, drops every entry :func:`_is_excluded_model`
    rejects (excluded providers, OpenAI ``-pro`` models), then writes the
    trimmed JSON and refreshes the README's catalog totals and per-provider
    model lists. Used to apply catalog-removal fixes (e.g. purging MiniMax's
    own names or ``o3-pro``) without requiring any vendor API keys.
    """
    print("=" * 60)
    print("Model Info Updater (scrub-only mode)")
    print("=" * 60)
    with _catalog_write(MODEL_INFO_PATH, dry_run) as progress:
        data = _read_model_info_json(MODEL_INFO_PATH)
        progress.append(f"\n[1/3] Loaded {len(data)} entries from {MODEL_INFO_PATH}")
        removed = [name for name in list(data) if _is_excluded_model(name)]
        progress.append(f"\n[2/3] {len(removed)} excluded entries to remove:")
        progress.extend(f"    {name}" for name in removed)
        if dry_run:
            progress.append("  (dry-run, no files modified)")
            return
        for name in removed:
            data.pop(name, None)
        _write_model_info_json(MODEL_INFO_PATH, data)
        progress.append(f"  Written to {MODEL_INFO_PATH}")
    if _writes_default_catalog():
        print("\n[3/3] Syncing README.md totals and MODELS.md model lists...")
        sync_catalog_docs()
    else:
        print("\n[3/3] Non-default catalog target: README.md and MODELS.md left untouched")
    print("\nDone!")


def _probe_new_models(new_models: list[dict], verbose: bool = False) -> list[dict]:
    """Live-probe every new candidate and keep those with a usable capability.

    Each candidate's ``gen`` / ``emb`` / ``fc`` / ``dec`` / ``thinking`` /
    ``use_responses_api`` flags are filled from
    :func:`test_model_capabilities`; a candidate flagged ``is_decisions``
    gets the decisions probe.  Mirror candidates (:data:`_MIRROR_PREFIXES`)
    are not probed: the subscription CLIs run on the user's plan and a
    ``bedrock/`` id runs the model its entry was copied from.
    Candidates that are neither generators nor embedders nor decisions
    models are dropped, and so is one the user's ``MY_MODELS.json`` defines
    too: it would be probed with the settings of that entry, as a known
    model would in the retest of :func:`main`, so it is left for the run
    that finds the entry gone.  A candidate listed under the name of a
    generated effort alias (:func:`_is_replaceable_alias`) is probed as
    the model the listing names: the alias leaves the loaded table of this
    process first, where it would send its base's id with the level.

    Args:
        new_models: Candidate dicts from :func:`compute_changes`; mutated
            in place with the probe results.
        verbose: Print one ``key=Y/N`` line per probed model.

    Returns:
        The candidates that passed (or were exempt from) probing.
    """
    from kiss.core.models.model_info import MODEL_INFO, _read_my_models

    user_defined = _read_my_models()
    for nm in new_models:
        if nm["name"].startswith(_MIRROR_PREFIXES):
            continue
        if nm["name"] in user_defined:
            print(f"    {nm['name']}: defined in MY_MODELS.json, not probed, not added")
            # Without a capability the candidate is dropped below.
            nm["gen"] = nm["emb"] = nm["dec"] = False
            continue
        loaded = MODEL_INFO.get(nm["name"])
        if loaded is not None and loaded.alias_of:
            del MODEL_INFO[nm["name"]]
        caps = test_model_capabilities(
            nm["name"], verbose=verbose, decisions=nm.get("is_decisions", False)
        )
        # A brand-new entry gets a capability only on a verified pass: an
        # inconclusive verdict (None / UNVERIFIED) is the conservative
        # default, so an unverifiable candidate is dropped and retried on
        # the next run rather than catalogued with guessed flags.
        nm["gen"] = bool(caps["gen"])
        nm["emb"] = bool(caps["emb"])
        nm["fc"] = bool(caps["fc"])
        nm["dec"] = bool(caps.get("dec"))
        nm["thinking"] = None if caps["thinking"] == UNVERIFIED else caps["thinking"]
        nm["use_responses_api"] = bool(caps.get("use_responses_api"))
    return _capable(new_models)


_MIRROR_PREFIXES: tuple[str, ...] = ("codex/", "cc/", "bedrock/")
"""Catalog namespaces whose candidates copy another entry's capabilities
instead of being live-probed: the Codex and Claude Code CLIs, and Bedrock
ids mirrored from their ``claude-*`` or ``gpt-*`` entry."""


def _candidate_pricing_note(candidate: dict) -> str:
    """Return the price part of a new model's line in the updater's report.

    Args:
        candidate: One new-model dict of :func:`compute_changes`.

    Returns:
        `` $<input>/<output>`` for a priced model, the same followed by
        the sibling it is priced as for an estimate
        (:func:`_sibling_price_estimate`), ``""`` for a model left at $0.
    """
    prices = f" ${candidate['input_price_per_1M']}/{candidate['output_price_per_1M']}"
    if not candidate.get("needs_pricing"):
        return prices
    if candidate.get("priced_as"):
        return f"{prices} as {candidate['priced_as']}, needs pricing"
    return ""


def _capable(new_models: list[dict]) -> list[dict]:
    """Return the mirror candidates and those with a capability (``gen``, ``emb`` or ``dec``)."""
    return [
        nm
        for nm in new_models
        if nm["name"].startswith(_MIRROR_PREFIXES) or nm["gen"] or nm["emb"] or nm["dec"]
    ]


def _assume_untested_capabilities(new_models: list[dict]) -> list[dict]:
    """Fill capability flags for ``--skip-test`` from the vendor listing alone.

    A candidate the listing marked ``is_embedding`` becomes an embedder,
    one marked ``is_decisions`` a decisions model, and a candidate the
    listing marked ``is_generation`` (Gemini's ``generateContent``) or
    left unmarked and neither of the two becomes a generator; only
    generators are assumed to call tools.  ``thinking`` stays unknown and
    the v2 transport flag stays off: both are only ever written after a
    live probe.  Mirror candidates (:data:`_MIRROR_PREFIXES`) already
    carry the flags of the entry they copy and are left alone.

    Args:
        new_models: Candidate dicts from :func:`compute_changes`; mutated
            in place.

    Returns:
        The candidates with at least one capability, as
        :func:`_probe_new_models` keeps only those that passed a probe.
    """
    for nm in new_models:
        if nm["name"].startswith(_MIRROR_PREFIXES):
            continue
        nm["dec"] = nm.get("is_decisions", False)
        nm["emb"] = nm.get("is_embedding", False)
        nm["gen"] = nm.get("is_generation", not nm["emb"] and not nm["dec"])
        nm["fc"] = nm["gen"]
        nm["thinking"] = None
        nm["use_responses_api"] = False
    return _capable(new_models)


def main() -> None:
    """Refresh the catalog from the vendor listings, as the command line asks.

    Loads the catalog, fetches every vendor's listing, retires the models
    the vendors dropped, probes the new ones (and, with ``--test-existing``,
    the existing ones), writes the result and, for the bundled catalog,
    re-syncs README.md and MODELS.md.  ``--scrub-only`` instead drops the
    excluded entries offline.  The module docstring lists the options.
    """
    parser = argparse.ArgumentParser(description="Update MODEL_INFO.json from vendor APIs")
    parser.add_argument(
        "--model-info",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Location of the MODEL_INFO.json catalog to read and update "
            f"(default: {DEFAULT_MODEL_INFO_PATH})"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Don't modify files",
    )
    parser.add_argument("--skip-test", action="store_true", help="Skip capability testing")
    parser.add_argument("--test-existing", action="store_true", help="Re-test existing models")
    parser.add_argument(
        "--scrub-only",
        action="store_true",
        help=(
            "Offline mode: skip vendor API fetches, drop catalog entries "
            "of permanently excluded providers and OpenAI -pro models, and resync "
            "README.md catalog totals and model lists. Requires no API keys."
        ),
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    if args.model_info is not None:
        args.model_info = args.model_info.expanduser()
        try:
            regular = stat.S_ISREG(args.model_info.stat().st_mode)
        except FileNotFoundError:  # a first write, or a replacement the reads wait out
            regular = True
        if not regular:  # every read refuses it (regular_only): say so before any work
            parser.error(f"--model-info {args.model_info} is not a regular file")
        # An explicit --model-info retargets the module-global write path
        # (left untouched otherwise, so a caller that pre-set the global
        # keeps its target).  The env override makes
        # kiss.core.models.model_info — imported lazily by the capability
        # probes — route each probe by the entry of the SAME catalog this
        # run updates; a target that does not exist yet falls back to the
        # bundled catalog inside model_info.
        global MODEL_INFO_PATH
        MODEL_INFO_PATH = Path(args.model_info).expanduser().resolve()
        os.environ["KISS_MODEL_INFO_PATH"] = str(MODEL_INFO_PATH)
        if (
            not args.dry_run
            and not _writes_default_catalog()
            and not MODEL_INFO_PATH.exists()
            and DEFAULT_MODEL_INFO_PATH.exists()
        ):
            # A brand-new non-default target starts as a copy of the
            # bundled catalog; without the seed, apply_updates_to_file
            # would begin from an empty table and publish a catalog
            # holding only the entries this very run happened to touch.
            # Under the target's lock, a concurrent writer that created
            # the target meanwhile is not overwritten by the seed.
            with _catalog_write(MODEL_INFO_PATH) as progress:
                if not MODEL_INFO_PATH.exists():
                    _write_model_info_json(
                        MODEL_INFO_PATH, _read_model_info_json(DEFAULT_MODEL_INFO_PATH)
                    )
                    progress.append(f"Seeded {MODEL_INFO_PATH} from {DEFAULT_MODEL_INFO_PATH}")

    if args.scrub_only:
        _run_scrub_only(dry_run=args.dry_run)
        return

    print("=" * 60)
    print("Model Info Updater")
    print("=" * 60)

    print("\n[1/6] Loading current MODEL_INFO...")
    current = get_current_model_info()
    print(f"  {len(current)} models loaded")

    print("\n[2/6] Fetching from vendor APIs...")
    openrouter_models = fetch_openrouter(verbose=args.verbose)
    for name in prefer_standard_endpoint_prices(openrouter_models):
        print(f"  {name}: listed at a regional surcharge, priced by its standard endpoint")
    gemini_models = fetch_gemini(verbose=args.verbose)
    anthropic_models = fetch_anthropic(verbose=args.verbose)
    openai_models = fetch_openai(verbose=args.verbose)
    codex_slugs = fetch_codex_supported_slugs(verbose=args.verbose)
    bedrock_models = fetch_bedrock(verbose=args.verbose)

    print("\n[3/6] Detecting deprecated models...")
    deprecated = find_deprecated_models(
        current,
        openrouter_models,
        anthropic_models,
        gemini_models,
        openai_models,
        codex_slugs=codex_slugs,
        bedrock=bedrock_models,
    )
    if deprecated:  # pragma: no branch
        print(f"\n  Deprecated models in MODEL_INFO ({len(deprecated)}):")
        for dep in deprecated:  # pragma: no branch
            print(f"    {dep['name']} ({dep['reason']})")
    else:
        print("  No deprecated models found")

    print("\n[4/6] Computing changes...")
    updates, new_models = compute_changes(
        current,
        openrouter_models,
        gemini_models,
        anthropic_models,
        openai_models,
        codex_slugs=codex_slugs,
        bedrock=bedrock_models,
    )

    if updates:  # pragma: no branch
        print(f"\n  Pricing/context updates ({len(updates)}):")
        for upd in updates:  # pragma: no branch
            changes_str = ", ".join(
                f"{k}: {current[upd['name']].get(k, '?')} -> {v}" for k, v in upd["changes"].items()
            )
            print(f"    {upd['name']}: {changes_str}")
    else:
        print("\n  No pricing/context updates needed")

    if new_models:  # pragma: no branch
        print(f"\n  New models discovered ({len(new_models)}):")
        for nm in new_models[:50]:  # pragma: no branch
            pricing = _candidate_pricing_note(nm)
            print(f"    {nm['name']} (ctx={nm['context_length']}{pricing}) [{nm['source']}]")
        if len(new_models) > 50:  # pragma: no branch
            print(f"    ... and {len(new_models) - 50} more")
    else:
        print("\n  No new models discovered")

    deprecated_names = {d["name"] for d in deprecated}

    on_disk = _read_model_info_json(MODEL_INFO_PATH)
    needs_thinking_normalization = _has_thinking_normalization_changes(on_disk)
    needs_context_cap = _has_context_cap_changes(on_disk)
    if (  # pragma: no branch
        not updates
        and not new_models
        and not deprecated
        and not args.test_existing
        and not needs_thinking_normalization
        and not needs_context_cap
    ):
        print("\nEverything is up to date!")
        return

    if new_models and not args.skip_test:  # pragma: no branch
        print(f"\n[5/6] Testing {len(new_models)} new models...")
        new_models = _probe_new_models(new_models, verbose=args.verbose)
        print(f"  {len(new_models)} models passed testing")
    elif new_models and args.skip_test:  # pragma: no branch
        print("\n[5/6] Skipping model testing (--skip-test)")
        new_models = _assume_untested_capabilities(new_models)
    else:
        print("\n[5/6] No new models to test")

    if args.test_existing:  # pragma: no branch
        print("\n  Re-testing existing models...")
        from kiss.core.models.model_info import MODEL_INFO, _read_my_models

        overridden = _read_my_models()
        update_by_name = {upd["name"]: upd for upd in updates}
        for name, cur in current.items():  # pragma: no branch
            if _alias_base_name(name, cur) is not None or name in deprecated_names:
                continue
            if name.startswith("bedrock/"):
                # A mirror of its claude-* or gpt-* twin: the twin's retest
                # reaches it through the Bedrock passes below.
                continue
            if name in overridden:
                # The probes would run with the settings of the user's
                # MY_MODELS.json entry: no verdict on the catalog's.
                print(f"    {name}: overridden in MY_MODELS.json, stored capabilities kept")
                continue
            loaded = MODEL_INFO.get(name)
            if (loaded is not None and loaded.alias_of is not None) or (
                cur.get("thinking"),
                bool(cur.get("use_responses_api")),
            ) != ((loaded.thinking, bool(loaded.use_responses_api)) if loaded else (None, False)):
                # The probes run at the default effort, on the route and under
                # the id of the table this process loaded.  That is not this
                # row (the catalog was replaced since, or the runtime reads
                # another one): a Responses flag verified at ``low`` is no
                # verdict on ``high``, and one verified for the model a loaded
                # alias stands for is none on the model now listed under the
                # alias's name.
                print(f"    {name}: loaded with other settings, stored capabilities kept")
                continue
            # The listing that names the model decides its probe, also after
            # a conclusive rejection cleared ``dec`` (the text probe cannot
            # reach a decisions model, so the flag could never come back);
            # the stored flag only for a model no listing names.
            listed = openrouter_models.get(name)
            decisions = bool(listed.get("decisions") if listed is not None else cur.get("dec"))
            caps = test_model_capabilities(name, verbose=args.verbose, decisions=decisions)
            # None (or UNVERIFIED for the level) means the probe never ran
            # or died on endpoint or credential trouble — a stored value
            # must survive an unexecuted probe.  Each capability is judged
            # by its own probe (OpenAI answers 403 to the generation probe
            # of an embedder); a decisions entry has just the one.
            if decisions and caps.get("dec") is None:
                print(f"    {name}: probe inconclusive, stored capabilities kept")
                continue
            flags_changed = [
                flag
                for flag in ("gen", "emb", "fc")
                if caps[flag] is not None and caps[flag] != cur[flag]
            ]
            stored_thinking = _stored_max_thinking_level(current, name, cur)
            # An OpenRouter Claude or Gemini slug's or a cc/ key's level
            # mirrors its direct twin (_sync_openrouter_claude_thinking,
            # _sync_openrouter_gemini_thinking and _sync_claude_code_thinking
            # below); its own probe is gated off and says nothing about the
            # ladder.
            thinking_changed = (
                caps["thinking"] != UNVERIFIED
                and caps["thinking"] != stored_thinking
                and not name.startswith(_MIRRORED_PREFIXES)
            )
            responses_verdict = caps.get("use_responses_api")
            if (
                responses_verdict is None
                and thinking_changed
                and _default_effort(name, caps["thinking"]) != cur.get("thinking")
            ):
                # The stored flag is a verdict at the stored default effort, and
                # this run reached none at the new one: the entry is written
                # without the flag, as in _set_mirror_thinking, and the next
                # retest or Responses scan decides it at the new level.
                responses_verdict = False
            responses_changed = responses_verdict is not None and bool(
                responses_verdict
            ) != bool(cur.get("use_responses_api"))
            dec_verdict = caps.get("dec")
            dec_changed = dec_verdict is not None and bool(dec_verdict) != bool(cur.get("dec"))
            if not (flags_changed or thinking_changed or responses_changed or dec_changed):
                if caps["gen"] is None:
                    print(f"    {name}: probe inconclusive, stored capabilities kept")
                continue
            existing = update_by_name.get(name)
            if existing is None:  # pragma: no branch
                existing = {"name": name, "changes": {}, "source": "retest"}
                updates.append(existing)
                update_by_name[name] = existing
            for flag in flags_changed:
                existing["changes"][flag] = caps[flag]
                print(f"    {name}: {flag} changed {cur[flag]} -> {caps[flag]}")
            if thinking_changed:  # pragma: no branch
                existing["changes"]["thinking"] = caps["thinking"]
                # The recorded maximum the verdict was compared with, not the
                # base entry's own level, which never exceeds ``high``.
                print(f"    {name}: thinking changed {stored_thinking!r} -> {caps['thinking']!r}")
            if responses_changed:
                existing["changes"]["use_responses_api"] = bool(responses_verdict)
                print(
                    f"    {name}: use_responses_api changed "
                    f"{bool(cur.get('use_responses_api'))} -> "
                    f"{bool(responses_verdict)}"
                )
            if dec_changed:
                existing["changes"]["dec"] = bool(caps.get("dec"))
                print(f"    {name}: dec changed {bool(cur.get('dec'))} -> {bool(caps.get('dec'))}")

    # Again, from the twins as the probes and retests left them, and as the
    # retirements leave them: a retired direct model and its aliases are
    # no twin for a mirror that is still listed.
    # An accepted candidate's name in the snapshot is the generated alias it replaces.
    replaced = {nm["name"] for nm in new_models}
    surviving = {
        name: entry
        for name, entry in current.items()
        if name not in deprecated_names
        and name not in replaced
        and _alias_base_name(name, entry) not in deprecated_names
    }
    listed = {name: row for name, row in bedrock_models.items() if name not in deprecated_names}
    if listed:
        _add_bedrock_candidates(listed, surviving, openrouter_models, updates, new_models)
        _sync_bedrock_thinking(listed, surviving, updates, new_models)
    _sync_openrouter_claude_thinking(surviving, updates, new_models)
    _sync_openrouter_gemini_thinking(surviving, updates, new_models)
    _sync_openrouter_listed_thinking(openrouter_models, surviving, updates, new_models)
    _sync_claude_code_thinking(surviving, updates, new_models)

    print("\n[6/6] Applying changes...")
    apply_updates_to_file(updates, new_models, deprecated, current, dry_run=args.dry_run)

    if not args.dry_run and _writes_default_catalog():
        print("\n  Syncing README.md totals and MODELS.md model lists...")
        sync_catalog_docs()

    print("\nDone!")


if __name__ == "__main__":
    main()

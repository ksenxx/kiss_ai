# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Model families, and the choice of a model of another family.

A *family* is the vendor that trained the model (``anthropic``,
``openai``, ``google``, ``deepseek``, ...), whatever route serves it: a
Claude model called directly, through Bedrock, OpenRouter or the Claude
Code CLI is one family.  A check that shares the executor's family shares
its blind spots: a same-model reviewer reads a sentence the way the
executor misread it and passes the misreading, while a content filter or
an output cap that stops one family's model stops its OpenRouter twin
too.  So a second opinion (:func:`other_family_model`) and a fail-over
(:func:`fallback_of_another_family`) come from another family, chosen
among the models the installation has credentials for.

A sub-agent is a different question: it is "the same model with less
context" only when it runs the caller's model at the caller's reasoning
effort (:func:`same_model_and_effort`), whatever the family.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

from kiss.core.config import DEFAULT_CONFIG
from kiss.core.context_compaction import CHARS_PER_TOKEN, OTHER_CHARS_PER_TOKEN
from kiss.core.models.model_info import (
    BEDROCK_PREFIX,
    MODEL_INFO,
    _configured_providers,
    _is_registered_endpoint_model,
    _loaded_model_info,
    _lookup_model_info,
    _match_openai_compatible_provider,
    _native_provider,
    _output_price,
    _read_my_models,
    _strip_provider_prefix,
    _strip_thinking_alias,
    _twin_key,
    bedrock_catalog_name,
    bedrock_claude_name,
    bedrock_model_id,
    bedrock_openai_name,
    custom_model_config,
    get_fallback_model,
    get_model_provider,
    is_known_model,
    registered_bedrock_model,
)

_FAMILY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("claude-", "anthropic"),
    ("cc/", "anthropic"),
    ("bedrock/", "anthropic"),
    ("gpt-", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("codex", "openai"),
    ("gemini-", "google"),
    ("deepseek", "deepseek"),
    ("moonshotai/", "moonshot"),
    ("qwen/", "qwen"),
    ("meta-llama/", "meta"),
    ("mistralai/", "mistral"),
    ("x-ai/", "xai"),
)
"""Name prefixes (lower-case) that name a family, checked in order."""

SECOND_OPINION_MODELS: tuple[str, ...] = (
    "gpt-6-astra",
    "claude-opus-5-5",
    "gemini-3.1-pro-preview",
    "openrouter/openai/gpt-6-astra",
    "openrouter/anthropic/claude-opus-5.5",
    "openrouter/google/gemini-3.1-pro-preview",
    "openrouter/deepseek/deepseek-v4-pro",
    "cc/opus",
    "codex/default",
    BEDROCK_PREFIX,
)
"""Strong models of each family, in the order a second opinion prefers them.

The bare :data:`BEDROCK_PREFIX` stands for the strongest ``bedrock/``
models the catalog registers, one of each family Bedrock serves, whose
ids depend on the AWS region (:func:`_strong_bedrock_models`).  It
and the two native routes before it come last: they answer only an
installation the earlier candidates leave without a second opinion.
"""


def family_of(model_name: str) -> str:
    """Return the family of *model_name*: the vendor that trained it.

    Args:
        model_name: A model name as the catalog spells it, with or
            without a route prefix (``openrouter/<vendor>/<model>``,
            ``bedrock/<id>``, ``cc/<alias>``).

    Returns:
        The family name (``"anthropic"``, ``"openai"``, ``"google"``,
        ``"deepseek"``, ...); for an unknown vendor the route's vendor
        segment, else the name up to its first ``-``.
    """
    name = model_name.strip().lower()
    if name.startswith("openrouter/"):
        name = name[len("openrouter/"):].lstrip("~")
    if bedrock_openai_name(name) is not None:
        return "openai"  # a GPT model on Bedrock; any other ``bedrock/`` id is a Claude model
    for prefix, family in _FAMILY_PREFIXES:
        if name.startswith(prefix):
            return family
    if "/" in name:
        return name.split("/", 1)[0]
    return name.split("-", 1)[0]


def chars_per_token(model_name: str) -> float:
    """Return how many characters of tool text one token of *model_name* holds.

    The harness sizes text from its length where no provider has counted it
    yet: a step's tool results, what a compaction would remove.  A Claude
    model counts a token per
    :data:`~kiss.core.context_compaction.CHARS_PER_TOKEN` characters on every
    route to it, the other families per
    :data:`~kiss.core.context_compaction.OTHER_CHARS_PER_TOKEN`.

    Args:
        model_name: A model name, with or without a route prefix.
    """
    if family_of(model_name) == "anthropic":
        return CHARS_PER_TOKEN
    return OTHER_CHARS_PER_TOKEN


def same_family(model_a: str, model_b: str) -> bool:
    """Return whether the two models are of the same family (see :func:`family_of`)."""
    return family_of(model_a) == family_of(model_b)


_OPENAI_COMPATIBLE = "OpenAI-compatible"
"""The route of a model the factory builds an OpenAI-compatible adapter for."""

_NATIVE_EFFORT: dict[str, tuple[str, tuple[str, ...]]] = {
    _OPENAI_COMPATIBLE: ("reasoning", ("effort",)),
    "Anthropic": ("output_config", ("effort",)),
    "Bedrock": ("output_config", ("effort",)),
    "Claude Code CLI": ("output_config", ("effort",)),
    "Gemini": (
        "thinking_config",
        ("thinking_level", "thinkingLevel", "thinking_budget", "thinkingBudget"),
    ),
}
"""Where an adapter reads the effort in its provider's own spelling.

Per route (:data:`_OPENAI_COMPATIBLE`, or a
:func:`~kiss.core.models.model_info._native_provider` label), the
``model_config`` key and the fields of its value, of which the first
one set is the effort.  Gemini's SDK takes a field under either
spelling of its name, and a thinking budget stands for a level.  The
Codex CLI, absent here, reads none.  Another provider's key means
nothing to an adapter.
"""


def _asked_effort(route: str, config: dict[str, Any]) -> str | None:
    """Return the effort *config* asks the adapter of *route* for, or ``None`` when it sets none.

    The portable ``reasoning_effort`` outranks the setting in the
    provider's own spelling (:data:`_NATIVE_EFFORT`), and a null value is
    no setting (to Gemini's adapter, neither is an empty one).  An
    OpenAI-compatible adapter, though, takes a key that is there for the
    caller's choice: with nothing but nulls it asks its provider for no
    effort, the provider's default (``""`` here), where another adapter
    falls back on the catalog's level.
    """
    key, fields = _NATIVE_EFFORT.get(route, ("", ()))
    native: Any = config.get(key)
    effort = config.get("reasoning_effort")
    if route == "Gemini":
        effort = effort or None
        if hasattr(native, "model_dump"):
            native = native.model_dump()  # the SDK's ``ThinkingConfig``, taken as well as a dict
    if not isinstance(native, dict):
        native = {}
    for field in fields:
        if effort is None:
            effort = native.get(field)
    if effort is not None:
        return str(getattr(effort, "value", effort))  # an SDK enum is its value
    null_key = "reasoning_effort" in config or "effort" in native
    return "" if route == _OPENAI_COMPATIBLE and null_key else None


_OWN_ENDPOINT = "MY_MODELS.json/"
"""What the id of a model with an endpoint of its own starts with (:func:`_model_and_effort`).

An id without its route holds no ``/``, so such a model equals only itself.
"""


def _model_and_effort(
    model_name: str,
    model_config: dict[str, Any] | None = None,
    registered: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Return *model_name* as its model id without the route, and its reasoning effort.

    The name is read in the order the model factory reads it
    (:func:`~kiss.core.models.model_info.model`): a redundant provider
    prefix comes off before the effort alias is looked up
    (``anthropic/claude-opus-5-5-max`` is ``claude-opus-5-5-max``), and a
    Bedrock model or inference-profile id is the Claude or GPT model
    behind it (``bedrock/us.anthropic.claude-opus-4-6-v1:0`` is
    ``claude-opus-4-6`` and ``bedrock/us.openai.gpt-6-astra`` is
    ``gpt-6-astra``; never the catalog key it is merely priced as,
    which for a model the catalog lists under Bedrock alone is another
    Bedrock id).  That model is the one of the id Bedrock is sent,
    which carries no effort suffix, an alias the catalog lists or not:
    ``bedrock/us.openai.gpt-5.4-high`` is ``gpt-5.4``, unless
    *model_config* names a gateway (``base_url``): that is sent the
    name as written, less only an alias the catalog lists for that
    very name, and is asked for that entry's effort, so a regional id
    the catalog does not list takes neither from the ``gpt-*`` or
    ``claude-*`` name behind it.  A
    ``MY_MODELS.json`` model with an endpoint of its own keeps the
    whole name it is registered under, letter for letter and behind
    :data:`_OWN_ENDPOINT`: that name is what its gateway serves,
    whatever bundled model or other registered name it resembles.

    The effort is the one the pair asks its provider for, read as the
    adapter the model factory builds for the name reads it: the one
    *model_config* sets (:func:`_asked_effort`), else the catalog
    entry's (``claude-fable-5-2`` runs at ``high``, as
    ``claude-fable-5-2-high`` does).  An ``-xhigh`` alias the catalog
    does not list runs at that level on the Codex CLI alone
    (``codex/gpt-6-astra-xhigh``): no other adapter reads the suffix, so
    ``cc/opus-xhigh`` is ``cc/opus``.  Gemini has no level above
    ``high`` and runs ``xhigh`` and ``max`` at it.

    Args:
        model_name: A model name as the catalog spells it.
        model_config: The model configuration it runs with, if any.
        registered: The registry as read by a caller that compares two
            models (:func:`~kiss.core.models.model_info._read_my_models`):
            one reading answers every question about both, so a Settings
            edit that lands meanwhile cannot make a model differ from
            itself.  Read here when omitted.
    """
    name = model_name.strip()
    config = model_config or {}
    if registered is None:
        registered = _read_my_models()
    own_endpoint = _is_registered_endpoint_model(name, registered)
    if not own_endpoint:
        name = _strip_provider_prefix(name)
    alias = name  # the name the catalog lists the effort under
    bedrock = not own_endpoint and name.startswith(BEDROCK_PREFIX)
    gateway = bedrock and "base_url" in config
    if bedrock and not gateway:
        # Bedrock is sent the id, which carries no effort suffix.
        sent = BEDROCK_PREFIX + bedrock_model_id(name)
        alias = bedrock_claude_name(name) or bedrock_openai_name(name) or name
        name = bedrock_claude_name(sent) or bedrock_openai_name(sent) or alias
    base = _strip_thinking_alias(name, registered)
    if gateway:
        # The gateway's adapter reads the alias and the level off the name as written.
        # Its module loads the OpenAI SDK: imported on this route only, under the lock.
        from kiss.core.models.model import import_provider_module

        adapter = import_provider_module("kiss.core.models.openai_compatible_model")
        thinking = adapter._model_thinking_level(name, registered)
        base = bedrock_claude_name(base) or bedrock_openai_name(base) or base
    else:
        info = _lookup_model_info(alias, registered)
        thinking = info.thinking if info else None
    # The factory's order: an endpoint of its own, an OpenAI-compatible vendor, a native route.
    if own_endpoint or "base_url" in config or _match_openai_compatible_provider(name):
        route = _OPENAI_COMPATIBLE
    else:
        route = _native_provider(name) or ""
    effort = _asked_effort(route, config)
    if effort is None:
        suffix = name[len(base):].lstrip("-") if route == "Codex CLI" else ""
        effort = thinking or suffix
    effort = effort.lower()
    if route == "Gemini" and effort in ("xhigh", "max"):
        effort = "high"
    if own_endpoint:
        return _OWN_ENDPOINT + base, effort
    return _twin_key(base.rsplit("/", 1)[-1]), effort


def same_model_and_effort(
    model_a: str,
    model_b: str,
    config_a: dict[str, Any] | None = None,
    config_b: dict[str, Any] | None = None,
) -> bool:
    """Return whether the two names are one model run at one reasoning effort.

    The route does not make a model another one
    (``openrouter/anthropic/claude-fable-5.2-max``,
    ``anthropic/claude-fable-5-2-max`` and
    ``bedrock/us.anthropic.claude-fable-5-2-v1:0-max`` are
    ``claude-fable-5-2-max``); the effort does (``claude-fable-5-2-max``
    and ``claude-fable-5-2-medium`` differ, as do two models of one
    family), and the effort a model configuration sets, as
    ``reasoning_effort`` or in the provider's own spelling, outranks the
    one the name stands for.  A CLI alias (``cc/opus``) is a
    name of its own and equals only itself, as does a ``MY_MODELS.json``
    model with an endpoint of its own.

    Args:
        model_a: A model name as the catalog spells it.
        model_b: Another.
        config_a: The model configuration *model_a* runs with, if any.
        config_b: The one *model_b* runs with, if any.
    """
    registered = _read_my_models()
    return _model_and_effort(model_a, config_a, registered) == _model_and_effort(
        model_b, config_b, registered
    )


EFFORT_LEVELS: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
"""The reasoning efforts the catalog names (``thinking``), in ascending order."""


def other_effort_model(
    model_name: str,
    model_config: dict[str, Any] | None = None,
    configured: dict[str, bool] | None = None,
) -> str | None:
    """Return the catalog's name for *model_name*'s model at another reasoning effort.

    The pin left to a caller with no other family configured
    (:func:`other_family_model`).  Of the catalog's effort aliases of the
    model (``claude-fable-5-2-medium`` for ``claude-fable-5-2``), it is
    the nearest effort below the caller's whose provider has a
    credential, else the nearest above; an effort off
    :data:`EFFORT_LEVELS` counts as above them all.  The caller's own
    name is never the pin: a sub-agent on it inherits the caller's
    configuration, and with it the caller's effort.

    Args:
        model_name: The caller's model.
        model_config: The model configuration it runs with, whose
            effort outranks the catalog's.
        configured: The providers' credentials as the caller's decision
            read them (:func:`_available`).

    Returns:
        The alias, or ``None`` when the catalog lists no other effort of
        the model or its provider has no credential.
    """
    name = _strip_provider_prefix(model_name.strip())
    base = _strip_thinking_alias(name)
    effort = _model_and_effort(model_name, model_config)[1]
    aliases = {
        info.thinking: alias
        for alias, info in MODEL_INFO.items()
        if info.alias_of == base and alias != name
    }
    rank = (*EFFORT_LEVELS, effort).index(effort)
    for level in (*reversed(EFFORT_LEVELS[:rank]), *EFFORT_LEVELS[rank + 1:]):
        if level in aliases and _available(aliases[level], configured):
            return aliases[level]
    return None


def _available(model_name: str, configured: dict[str, bool] | None = None) -> bool:
    """Whether *model_name* is in the catalog and its provider has a credential.

    Args:
        model_name: A model name as the catalog spells it.
        configured: The providers' credentials as read once by a caller
            that decides among several models
            (:func:`~kiss.core.models.model_info._configured_providers`,
            which searches for both CLIs and the AWS credentials on every
            call); read here when omitted.
    """
    if _lookup_model_info(model_name) is None:
        return False
    try:
        provider = get_model_provider(model_name)
    except Exception:
        return False
    if configured is None:
        configured = _configured_providers()
    return bool(configured.get(provider))


def other_family_model(model_name: str) -> str | None:
    """Return the strongest available model of a family other than *model_name*'s.

    Args:
        model_name: The model whose family to avoid.

    Returns:
        The first of :data:`SECOND_OPINION_MODELS` of another family whose
        provider is configured, or ``None`` when every configured model is
        of the same family.
    """
    family = family_of(model_name)
    return next((model for model in _strong_models() if family_of(model) != family), None)


def _strong_models(configured: dict[str, bool] | None = None) -> Iterator[str]:
    """Yield the :data:`SECOND_OPINION_MODELS` whose provider is configured, in their order.

    Args:
        configured: The providers' credentials as the caller's decision
            read them (:func:`_available`); read here, once, when omitted.
    """
    if configured is None:
        configured = _configured_providers()
    for candidate in SECOND_OPINION_MODELS:
        models = _strong_bedrock_models() if candidate == BEDROCK_PREFIX else (candidate,)
        for model in models:
            if _available(model, configured):
                yield model


def _strong_bedrock_models() -> Iterator[str]:
    """Yield the ``bedrock/`` models :data:`BEDROCK_PREFIX` stands for, the default one first.

    The default (:func:`~kiss.core.models.model_info.registered_bedrock_model`)
    is a Claude model wherever the registry has one, and Bedrock serves
    GPT models as well: a caller of the default's family is left the
    strongest registered model of the other one (:func:`_bedrock_rank`;
    an effort alias is no model of its own).  A registry without a
    ``bedrock/`` model yields the bare prefix, which is no model.
    """
    default = registered_bedrock_model(cheapest=False) or BEDROCK_PREFIX
    yield default
    registered = _read_my_models()
    others = [
        name
        for name, info in MODEL_INFO.items()
        if name.startswith(BEDROCK_PREFIX)
        and info.is_generation_supported
        and not info.alias_of
        and not same_family(name, default)
        and _loaded_model_info(name, registered) is not None
    ]
    yield from sorted(others, key=_bedrock_rank)[-1:]


def _bedrock_rank(name: str) -> tuple[float, float]:
    """Return what ranks the ``bedrock/`` id *name* among the ids of its family.

    The model of the highest list price is the strongest, as for a
    default the registry lacks the preferred model of, and the cheapest
    id of a model (its ``global.`` profile) is the one to call.
    """
    return _output_price(bedrock_catalog_name(name) or name), -_output_price(name)


def other_worker_model(
    model_name: str,
    model_config: dict[str, Any] | None = None,
    pin_config: dict[str, Any] | None = None,
) -> str | None:
    """Return a configured model that is another worker than *model_name* at its effort.

    The pin a refused same-model sub-task is told to pass.  It is the
    first of these that :func:`same_model_and_effort` tells apart from
    the caller under the configuration the sub-task would run it with:
    the strongest model of another family (:func:`other_family_model`),
    the caller's model at another effort (:func:`other_effort_model`),
    the strongest models of the caller's own family.  So an effort alias
    is not offered when *pin_config* sets the effort itself, which
    outranks the one a name stands for; a caller whose model has no
    effort alias is still given a model its own credential serves; and
    the caller's own model, under whose name a sub-task with no
    configuration of its own inherits the caller's, and with it the
    caller's effort, is no way out.

    Args:
        model_name: The caller's model.
        model_config: The model configuration the caller runs with.
        pin_config: The model configuration of the sub-task's own (the
            call's option, else its SEA's setting), which it runs any
            pin with.

    Returns:
        The model name, or ``None`` when nothing configured differs.
    """
    for candidate in _other_workers(model_name, model_config):
        config = model_config if pin_config is None and candidate == model_name else pin_config
        if not same_model_and_effort(model_name, candidate, model_config, config):
            return candidate
    return None


def _other_workers(model_name: str, model_config: dict[str, Any] | None) -> Iterator[str]:
    """Yield the pins :func:`other_worker_model` chooses among, the preferred one first.

    One reading of the providers' credentials and one pass over the
    strong models serve the whole choice, and each pin is worked out
    only when the ones before it were turned down.
    """
    family = family_of(model_name)
    configured = _configured_providers()
    strong = _strong_models(configured)
    own_family = []
    for model in strong:
        if family_of(model) != family:
            yield model
            break
        own_family.append(model)
    other_effort = other_effort_model(model_name, model_config, configured)
    if other_effort:
        yield other_effort
    yield from own_family
    yield from (model for model in strong if family_of(model) == family)


def fallback_of_another_family(model_name: str) -> str | None:
    """Return the fail-over model for *model_name*: another family when one is configured.

    The catalog's declared fallback (:func:`get_fallback_model`) is kept
    when it is already of another family; the same family's twin (an
    OpenRouter route of the same model) answers a provider outage but not
    a refusal, a content filter or an output cap, which the family's
    models share, so another family is preferred and the twin is the last
    resort.

    Args:
        model_name: The model that failed.

    Returns:
        A model name, or ``None`` when nothing else is configured.
    """
    declared = get_fallback_model(model_name)
    if declared and not same_family(declared, model_name):
        return declared
    return other_family_model(model_name) or declared


def _names_of_the_model(model_name: str) -> set[str]:
    """Return the names *model_name*'s model goes by, route and effort aside.

    Its own, and the one of the OpenRouter route the catalog names for
    it (``openrouter_fallback``), which may be spelled otherwise:
    ``gpt-4.1-2025-04-14`` is ``openrouter/openai/gpt-4.1``.
    """
    info = _lookup_model_info(_strip_thinking_alias(model_name))
    twin = info.openrouter_fallback if info is not None else None
    return {_model_and_effort(name)[0] for name in (model_name, twin) if name}


def own_endpoint(model_name: str) -> dict[str, Any] | None:
    """Return the endpoint configuration *model_name* has of its own, if any.

    That is what the task runner gives a task started on the model: the
    ``base_url``, key and headers of its ``MY_MODELS.json`` entry
    (:func:`custom_model_config`), else those of the settings' custom
    endpoint when *model_name* is that endpoint's model (the picker's
    ``custom/...`` row, which the registry prices).

    Args:
        model_name: A model name as the picker lists it.

    Returns:
        The ``model_config`` keys of the endpoint, or ``None`` when the
        model runs at its catalog provider.
    """
    own = custom_model_config(model_name)
    if own is not None:
        return own
    from kiss.core.user_config import build_model_config, get_custom_model_entry, load_config

    cfg = load_config()
    entry = get_custom_model_entry(cfg)
    if entry is not None and entry["name"] == model_name and is_known_model(model_name):
        return build_model_config(cfg)
    return None


def refusal_fallback_model(model_name: str) -> str | None:
    """Return the model the settings name for a request *model_name* refused, when it can run.

    A content filter, a safety refusal or a request the provider rejects
    as flagged is the vendor's policy, so the run continues on the model
    the user chose for that case: ``Config.refusal_fallback_model``, the
    Settings sheet's "Fallback model on a content-policy refusal" or, in
    a run of a project's chat, the project's own (read through the run's
    ``Config`` overlay).  It is no way out when it is the refusing model
    itself, by whatever route and at whatever effort, or when it cannot
    run an agent: its catalog or registry entry says it calls no tools,
    or it has neither an endpoint of its own (:func:`own_endpoint`) nor
    a provider with a credential (the picker lists neither kind).

    Args:
        model_name: The model that refused.

    Returns:
        The configured model, or ``None`` when the caller is left with
        the fail-over of every failure a family shares
        (:func:`fallback_of_another_family`).
    """
    configured = DEFAULT_CONFIG.refusal_fallback_model.strip()
    if not configured or _names_of_the_model(configured) & _names_of_the_model(model_name):
        return None
    info = _lookup_model_info(configured)
    if info is not None and not info.is_function_calling_supported:
        return None
    runs = _available(_strip_provider_prefix(configured)) or own_endpoint(configured) is not None
    return configured if runs else None


PIN_TASK_MODEL_ENV = "KISS_PIN_TASK_MODEL"
"""Environment switch of a daemon that measures one model per task tree (a
benchmark daemon, :mod:`kiss.benchmarks.terminal_bench.daemon`): set to a
value other than ``""``/``"0"``, every sub-task keeps its caller's model and
model configuration, ``set_model`` is refused and no agent fails over to
another model (:func:`task_model_pinned`)."""


def task_model_pinned() -> bool:
    """Whether this daemon pins every task tree to the model it was launched with.

    Benchmark daemons set :data:`PIN_TASK_MODEL_ENV` so the score of a run
    reflects the one model it names: an agent can neither hand a sub-task to
    another model nor switch its own, and a refusal or a provider error of
    that model is not handed to a fallback model either.
    """
    return os.environ.get(PIN_TASK_MODEL_ENV, "") not in ("", "0")


VISION_FAMILIES: frozenset[str] = frozenset({"anthropic", "openai", "google", "xai"})
"""Families whose current chat models accept image input (but for :data:`TEXT_ONLY_NAME_MARKS`)."""

TEXT_ONLY_NAME_MARKS: tuple[str, ...] = ("gpt-oss", "gemma-2-", "gpt-audio")
"""Name fragments of the models of a vision family that take no image.

The open-weight GPT-OSS models (``openrouter/openai/gpt-oss-120b`` and
its thinking aliases, ``gpt-oss-safeguard``) and Gemma 2 accept text only,
and ``gpt-audio`` text and audio: their providers declare no image
input (OpenRouter's model metadata, checked 2026-11-01).
"""

VISION_NAME_WORDS: frozenset[str] = frozenset({"vl", "vision", "omni", "image"})
"""Name segments (between ``/``, ``-``, ``_``, ``.`` or ``:``) that mark a vision model."""


def model_supports_images(model_name: str) -> bool:
    """Return whether *model_name* can see the images and PDFs a tool returns.

    Decided from the name alone: a model of a family whose chat models
    see images (:data:`VISION_FAMILIES`) unless its name marks it as
    text-only (:data:`TEXT_ONLY_NAME_MARKS`), or a name with a segment
    that marks a vision model (:data:`VISION_NAME_WORDS`, as in
    ``qwen/qwen3-vl-8b-instruct`` or ``clef-omni``).  Everything else
    (deepseek, moonshot, text qwen, meta, mistral, an unknown local
    model) is taken to be text-only: such a model is handed an image
    read as raw base64 it cannot use, so image-centred work fails on it
    where a model that sees succeeds.

    Args:
        model_name: A model name as the catalog spells it, with or
            without a route prefix.

    Returns:
        True when the model accepts image input.
    """
    name = model_name.lower()
    if any(mark in name for mark in TEXT_ONLY_NAME_MARKS):
        return False
    if family_of(model_name) in VISION_FAMILIES:
        return True
    for separator in "/-_.:":
        name = name.replace(separator, " ")
    return not VISION_NAME_WORDS.isdisjoint(name.split())

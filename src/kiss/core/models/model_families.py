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
from kiss.core.models.model import framework_flags_over, import_provider_module
from kiss.core.models.model_info import (
    _OPENAI_OPENROUTER_PREFIXES,
    BEDROCK_PREFIX,
    MODEL_INFO,
    ModelInfo,
    OpenAICompatibleProvider,
    _builds_responses_adapter,
    _callers_endpoint,
    _callers_entry,
    _configured_providers,
    _current_model_info,
    _entry_str,
    _guests_registry,
    _is_registered_endpoint_model,
    _lookup_model_info,
    _match_openai_compatible_provider,
    _native_provider,
    _read_my_models,
    _strip_provider_prefix,
    _strip_thinking_alias,
    _twin_key,
    bedrock_catalog_name,
    bedrock_claude_name,
    bedrock_model_id,
    bedrock_openai_name,
    claude_alias_level,
    custom_model_config,
    get_fallback_model,
    get_model_provider,
    is_known_model,
    openai_compatible_provider_for_base_url,
    registered_bedrock_model,
    run_effort,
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

_NATIVE_EFFORT: dict[str, str] = {
    _OPENAI_COMPATIBLE: "reasoning",
    "Anthropic": "output_config",
    "Bedrock": "output_config",
    "Claude Code CLI": "output_config",
}
"""Where an adapter reads the effort in its provider's own spelling.

Per route (:data:`_OPENAI_COMPATIBLE`, or a
:func:`~kiss.core.models.model_info._native_provider` label), the
``model_config`` key whose ``effort`` field it is.  Gemini's adapter,
absent here, says itself what its requests carry
(:func:`_gemini_effort`); the Codex CLI reads none.  Another provider's
key means nothing to an adapter.
"""


def _asked_effort(route: str, config: dict[str, Any]) -> str | None:
    """Return the effort *config* asks the adapter of *route* for, or ``None`` when it sets none.

    The portable ``reasoning_effort`` outranks the setting in the
    provider's own spelling (:data:`_NATIVE_EFFORT`), and a null value is
    no setting.  An OpenAI-compatible adapter, though, takes a key that
    is there for the caller's choice: with nothing but nulls it asks its
    provider for no effort, the provider's default (``""`` here), where
    another adapter falls back on the catalog's level.
    """
    native: Any = config.get(_NATIVE_EFFORT.get(route, ""))
    if not isinstance(native, dict):
        native = {}
    effort = config.get("reasoning_effort")
    if effort is None:
        effort = native.get("effort")
    if effort is not None:
        return str(effort)
    null_key = "reasoning_effort" in config or "effort" in native
    return "" if route == _OPENAI_COMPATIBLE and null_key else None


def _gemini_effort(
    name: str, info: ModelInfo | None, config: dict[str, Any], registered: dict[str, Any]
) -> str:
    """Return the thinking level a request of the Gemini model *name* carries, or its budget.

    Read off what the adapter itself says its requests carry
    (:func:`~kiss.core.models.gemini_model.sent_thinking_config`), where
    a thinking budget stands for a level.  ``""`` when they carry
    neither, and for a configuration the SDK refuses, whose requests
    fail.
    """
    gemini = import_provider_module("kiss.core.models.gemini_model")
    try:
        sent = gemini.sent_thinking_config(name, info, config, registered)
    except ValueError:
        return ""
    # An ``extra_body`` field the adapter did not write keeps the caller's spelling.
    for field in ("thinking_level", "thinkingLevel", "thinking_budget", "thinkingBudget"):
        if sent.get(field) is not None:
            return str(sent[field]).lower()
    return ""


def _endpoint(
    name: str, config: dict[str, Any]
) -> tuple[str, OpenAICompatibleProvider | None]:
    """Return the base URL the requests of an OpenAI-compatible model go to, and whose it is.

    The URL of *config*, else the one of the vendor the name *name* is
    built for; the vendor is the one the adapter takes the URL for
    (:func:`~kiss.core.models.model_info.openai_compatible_provider_for_base_url`).
    """
    vendor = _match_openai_compatible_provider(name)
    base_url = str(config.get("base_url") or (vendor.base_url if vendor else ""))
    return base_url, openai_compatible_provider_for_base_url(base_url)


def _endpoint_url(base_url: str) -> str:
    """Return *base_url* as an HTTP client reads it, so that one endpoint has one spelling.

    The scheme and the host are the same in either case, and the SDKs
    end a base URL with a ``/`` before they add the path of the API:
    ``HTTP://Host:8000/v1/`` is ``http://host:8000/v1``.
    """
    scheme, sep, rest = base_url.removesuffix("/").partition("://")
    host, slash, path = rest.partition("/")
    return f"{scheme.lower()}{sep}{host.lower()}{slash}{path}"


def _chat_tool_turn(
    name: str,
    registered: dict[str, Any],
    config: dict[str, Any],
    asks_effort: bool,
    verdicts: dict[tuple[str, str], bool | None],
) -> tuple[str, bool]:
    """Return the API a tool turn of the Chat adapter goes to, and whether it carries the effort.

    The adapter's own order (``generate_and_process_with_tools``): a
    DeepSeek R1 model is sent its tools as text, in a plain request; a
    turn that asks for an effort goes to the Responses API where the
    endpoint is declared to take it there (OpenAI's, unless
    ``use_responses_api`` says no); any other is a Chat Completions
    request, which leaves the effort out for an endpoint known to refuse
    it beside tools (declared so, or found so by an earlier turn).

    Args:
        name: The name the model factory builds the adapter with.
        registered: The registry as the caller read it.
        config: The model configuration of the run.
        asks_effort: Whether the run names an effort, a null one included.
        verdicts: What the caller has read so far of the endpoints'
            ``tools`` + effort verdicts, an unknown one included; the
            one read here is added.

    Returns:
        ``("responses" or "chat", whether the request carries the effort)``.
    """
    chat = import_provider_module("kiss.core.models.openai_compatible_model")
    api_model = chat._provider_model_name(name, registered)
    if api_model in chat.DEEPSEEK_REASONING_MODELS:
        return "chat", True
    base_url, endpoint = _endpoint(name, config)
    if (
        asks_effort
        and config.get("use_responses_api") is None
        and endpoint is not None
        and endpoint.delegate_tools_to_responses
    ):
        return "responses", True
    key = (base_url, chat.effort_verdict_model(api_model, config))
    if key not in verdicts:
        verdicts[key] = chat.OpenAICompatibleModel._tools_reasoning_effort_capability(key)
    return "chat", verdicts[key] is not False


def _effort_of(setting: Any) -> str:
    """Return the ``effort`` of a request's ``reasoning`` or ``output_config``, ``""`` for none."""
    return str((setting.get("effort") if isinstance(setting, dict) else None) or "").lower()


def _thinking_of(setting: Any) -> str:
    """Return how much thinking a request asks for beside its effort, ``""`` when it does not say.

    One spelling for the two parameters that say it, so that a budget
    is the same on every route: ``"off"`` (Anthropic's ``disabled``,
    OpenRouter's ``enabled: false``), the token budget
    (``budget_tokens``, ``max_tokens``), else what turns it on
    (Anthropic's ``type``, ``"on"`` for ``enabled: true``).

    Args:
        setting: The request's ``thinking`` parameter (Anthropic's API)
            or its ``reasoning`` one (the Responses API).
    """
    if not isinstance(setting, dict):
        return ""
    if setting.get("type") == "disabled" or setting.get("enabled") is False:
        return "off"
    budget = setting.get("budget_tokens", setting.get("max_tokens"))
    if budget is not None:
        return str(budget)
    return str(setting.get("type") or ("on" if setting.get("enabled") else ""))


def _claude_thinking(
    catalog_name: str, sent_model: str, config: dict[str, Any], body: dict[str, Any]
) -> str:
    """Return the thinking a run asks a Claude model for, ``""`` when it is that model's default.

    The request carries the ``thinking`` of *body*, else the adapter's
    (:func:`~kiss.core.models.anthropic_model.thinking_and_max_tokens`):
    the configured one, or the default budget, which a small
    ``max_tokens`` shrinks or leaves no room for.  The default is what
    the adapter sends the model the request names when nothing is
    configured, which another route to that model stands in for; a
    request without the parameter thinks as little as one that turns it
    off.

    Args:
        catalog_name: The ``claude-*`` catalog name the adapter is built for.
        sent_model: The model the request names.
        config: The model configuration of the run.
        body: Its ``extra_body``, whose ``thinking`` the request carries.
    """
    claude = import_provider_module("kiss.core.models.anthropic_model")
    off = {"type": "disabled"}
    written = claude.thinking_and_max_tokens(catalog_name, config)[0]
    asked = _thinking_of(body.get("thinking", written) or off)
    default = _thinking_of(claude.thinking_and_max_tokens(sent_model, {})[0] or off)
    return "" if asked == default else asked


def _level_run(base: str, effort: str, registered: dict[str, Any]) -> str:
    """Return the level *effort* is run at on a route that lowers a level the model lacks.

    The Claude Code CLI and OpenRouter's OpenAI models take every level
    and run one the model lacks at the highest it has below: ``xhigh``
    is ``high`` on ``cc/claude-opus-4-6`` and ``max`` is ``xhigh`` on
    ``openrouter/openai/gpt-5.5``.  The levels a model has are the ones
    the catalog lists for it (its own and its effort aliases'), as the
    caller reads them (``model_info._callers_entry``); a model it lists
    none for keeps the level asked.

    Args:
        base: The catalog name of the model, without an effort alias.
        effort: The level asked for.
        registered: The registry as the caller read it.
    """
    listed = {
        info.thinking
        for name in MODEL_INFO
        if (info := _callers_entry(name, registered)) is not None
        and base in (name, info.alias_of)
    }
    if effort in listed or effort not in EFFORT_LEVELS:
        return effort
    below = [level for level in EFFORT_LEVELS[: EFFORT_LEVELS.index(effort)] if level in listed]
    return below[-1] if below else effort


_OWN_ENDPOINT = "MY_MODELS.json/"
"""What the id of a model with an endpoint of its own starts with (:func:`_model_and_effort`).

An id without its route holds no ``/``, so such a model equals only itself.
"""


def _model_id(sent: str, own_endpoint: bool) -> str:
    """Return the id two routes to one model share, for the model id *sent* to the provider.

    Args:
        sent: The model id of the request, with or without its route.
        own_endpoint: Whether it goes to a ``MY_MODELS.json`` endpoint,
            which serves the id as it is spelled (:data:`_OWN_ENDPOINT`).
    """
    return _OWN_ENDPOINT + sent if own_endpoint else _twin_key(sent.rsplit("/", 1)[-1])


def _model_and_effort(
    model_name: str,
    model_config: dict[str, Any] | None = None,
    registered: dict[str, Any] | None = None,
    verdicts: dict[tuple[str, str], bool | None] | None = None,
) -> tuple[str, str, str]:
    """Return *model_name* as its model id without the route, its reasoning effort and its thinking.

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
    whatever bundled model or other registered name it resembles.  It
    has that endpoint in a run that goes there, by the launcher's rule
    (``launch_model_config``): one given no configuration, or nothing
    but framework flags; given a provider setting and no ``base_url``,
    the factory calls the provider its name stands for.  A generated
    effort alias of such a model runs on its base's endpoint and is
    that gateway's model too, for whoever's request goes there
    (:func:`~kiss.core.models.model_info._callers_endpoint`), while
    a registered name sent to another ``base_url`` (:func:`_endpoint_url`)
    is that gateway's, as any name sent there is.

    The effort is the one the tool turns of the run ask the provider
    for, read as the agent and the adapter the model factory builds for
    the name read it: the ``run_effort`` of *model_config* on a model
    that takes an effort
    (:func:`~kiss.core.models.model_info.run_effort`), else the one
    *model_config* sets (:func:`_asked_effort`), else the catalog
    entry's (``claude-fable-5-2`` runs at ``high``, as
    ``claude-fable-5-2-high`` does).  An ``-xhigh`` alias the catalog
    does not list runs at that level on the Codex CLI alone
    (``codex/gpt-6-astra-xhigh``): no other adapter reads the suffix, so
    ``cc/opus-xhigh`` is ``cc/opus``.  Gemini runs a ``reasoning_effort``
    of ``xhigh`` or ``max`` at the model's top level (``xhigh`` on
    ``gemini-4-neon``, ``high`` on ``gemini-3-flash-preview``) and a
    level of its own ``thinking_config`` as given, see
    :func:`~kiss.core.models.gemini_model.thinking_fields`.  A Chat
    Completions request with tools carries no effort to an endpoint
    that refuses the two together (:func:`_chat_tool_turn`).

    The thinking is what the run says of it beside the effort
    (:func:`_thinking_of`): Anthropic's ``thinking`` parameter where it
    is not the model's default (:func:`_claude_thinking`), and the
    ``max_tokens`` and ``enabled`` of a Responses request's
    ``reasoning``.  ``""`` when it says nothing: the default, which
    every route to a model stands for.

    All three are those of the request's body, into which the OpenAI
    and Anthropic SDKs merge ``extra_body`` of *model_config* last, key
    by key: its ``model``, and the field of the request's API that
    holds the effort (``reasoning`` of a Responses request,
    ``reasoning_effort`` of a Chat Completions one, ``output_config``
    and ``thinking`` of Anthropic's), stand for the adapter's.  A level
    the route lowers is the one it runs (:func:`_level_run`): Claude
    Code's, and OpenRouter's for the OpenAI model it is asked for, at
    whatever name and ``base_url`` the run reaches it (:func:`_endpoint`).

    What a provider does with a request once it is sent is not in the
    key: an endpoint that refuses the level (the Chat Completions
    adapter then sends the turn again without an effort, every time
    alike) or a Gemini model that refuses a thinking configuration, and
    what OpenRouter runs a Claude or Gemini model at when asked for a
    level the model lacks, which nobody measured.

    Args:
        model_name: A model name as the catalog spells it.
        model_config: The model configuration it runs with, if any.
        registered: The registry as read by a caller that compares two
            models (:func:`~kiss.core.models.model_info._read_my_models`):
            one reading answers every question about both, so a Settings
            edit that lands meanwhile cannot make a model differ from
            itself.  Read here when omitted.
        verdicts: The endpoints' ``tools`` + effort verdicts as that
            caller's comparison read them (:func:`_chat_tool_turn`),
            shared by its two sides for the same reason: a turn may
            learn one meanwhile.  Read here when omitted.
    """
    name = model_name.strip()
    if registered is None:
        registered = _read_my_models()
    own_config = custom_model_config(name, registered)
    config = (
        own_config if model_config is None else framework_flags_over(model_config, own_config)
    ) or {}
    # The factory's rule: a name registered with an endpoint stays as written in a run sent to one.
    kept = bool(config.get("base_url")) and _is_registered_endpoint_model(name, registered)
    if not kept:
        name = _strip_provider_prefix(name)
    built = name  # the name the factory builds the adapter with
    info = _lookup_model_info(built, registered)
    runs_on = _callers_endpoint(built, registered)
    sent_to = _endpoint_url(str(config.get("base_url") or ""))
    own_endpoint = runs_on is not None and sent_to == _endpoint_url(_entry_str(runs_on, "endpoint"))
    level = run_effort(info, config)
    if level:
        config = {**config, "reasoning_effort": level}  # as ``KISSAgent._turn_effort`` writes it
    alias = name  # the name the catalog lists the effort under
    bedrock = not kept and name.startswith(BEDROCK_PREFIX)
    gateway = bedrock and "base_url" in config
    if bedrock and not gateway:
        # Bedrock is sent the id, which carries no effort suffix.
        sent = BEDROCK_PREFIX + bedrock_model_id(name)
        alias = bedrock_claude_name(name) or bedrock_openai_name(name) or name
        name = bedrock_claude_name(sent) or bedrock_openai_name(sent) or alias
    base = _strip_thinking_alias(name, registered)
    if gateway:
        # The gateway's adapter reads the alias and the level off the name as written.
        adapter = import_provider_module("kiss.core.models.openai_compatible_model")
        thinking = adapter._model_thinking_level(name, registered)
        base = bedrock_claude_name(base) or bedrock_openai_name(base) or base
    else:
        entry = info if alias == built else _lookup_model_info(alias, registered)
        # An unlisted Claude alias runs at its suffix's level (claude_alias_level).
        thinking = (entry.thinking if entry else None) or claude_alias_level(alias, registered)
    # The factory's order: an endpoint of the run's, an OpenAI-compatible vendor, a native route.
    if "base_url" in config or _match_openai_compatible_provider(name):
        route = _OPENAI_COMPATIBLE
    else:
        route = _native_provider(name) or ""
    model = _model_id(base, own_endpoint)
    if route == "Gemini":
        return model, _gemini_effort(built, info, config, registered), ""
    asked = _asked_effort(route, config)
    effort = asked
    if effort is None:
        suffix = name[len(base):].lstrip("-") if route == "Codex CLI" else ""
        effort = thinking or suffix
    effort = effort.lower()
    # What the SDK merges into the body last stands for what the adapter wrote there.
    extra_body = config.get("extra_body")
    body: dict[str, Any] = extra_body if isinstance(extra_body, dict) else {}
    if route in ("Anthropic", "Bedrock"):
        effort = _effort_of(body.get("output_config", {"effort": effort}))
        sent_model = alias
        if "model" in body and not bedrock:  # Bedrock reads the model off the URL
            sent_model = str(body["model"])
            model = _model_id(sent_model, own_endpoint)
        return model, effort, _claude_thinking(alias, sent_model, config, body)
    if route != _OPENAI_COMPATIBLE:
        # A CLI: no request body, and Claude Code's lowers a level the model lacks.
        at = _level_run(base, effort, registered) if route == "Claude Code CLI" else effort
        return model, at, ""
    api, with_effort = "responses", True  # GPT on Bedrock speaks the Responses API
    if (gateway or not bedrock) and not _builds_responses_adapter(built, info, registered, config):
        api, with_effort = _chat_tool_turn(
            built,
            registered,
            config,
            asked is not None or bool(thinking),
            {} if verdicts is None else verdicts,
        )
    chat = import_provider_module("kiss.core.models.openai_compatible_model")
    sent_model = str(body.get("model", chat._provider_model_name(built, registered)))
    if "model" in body:
        model = _model_id(sent_model, own_endpoint)
    reasoning: Any = None  # a Chat Completions request has no such parameter
    if api == "responses":
        native = config.get("reasoning")
        written = {**(native if isinstance(native, dict) else {}), "effort": effort}
        reasoning = body.get("reasoning", written)
        effort = _effort_of(reasoning)
    else:
        effort = str(body.get("reasoning_effort", effort if with_effort else "") or "").lower()
    vendor = _endpoint(built, config)[1]
    listed = f"openrouter/{sent_model}"  # the catalog name of a model OpenRouter is asked for
    at_openrouter = vendor is not None and vendor.name == "openrouter"
    if at_openrouter and listed.startswith(_OPENAI_OPENROUTER_PREFIXES):
        effort = _level_run(listed, effort, registered)
    return model, effort, _thinking_of(reasoning)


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
    ``run_effort``, ``reasoning_effort`` or in the provider's own
    spelling, outranks the one the name stands for.  So does how much
    thinking it asks for beside the effort (Anthropic's ``thinking``
    budget, ``reasoning.max_tokens`` on OpenRouter), and what its
    ``extra_body`` puts in the request in their place
    (:func:`_model_and_effort`).  A CLI alias (``cc/opus``) is a
    name of its own and equals only itself, as does a ``MY_MODELS.json``
    model with an endpoint of its own.

    Args:
        model_a: A model name as the catalog spells it.
        model_b: Another.
        config_a: The model configuration *model_a* runs with, if any.
        config_b: The one *model_b* runs with, if any.
    """
    registered = _read_my_models()
    verdicts: dict[tuple[str, str], bool | None] = {}
    return _model_and_effort(model_a, config_a, registered, verdicts) == _model_and_effort(
        model_b, config_b, registered, verdicts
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
    registered = _guests_registry()
    aliases = {
        info.thinking: alias
        for alias in MODEL_INFO
        if (info := _callers_entry(alias, registered)) is not None
        and info.alias_of == base
        and alias != name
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
    ``bedrock/`` model yields the bare prefix, which is no model.  One
    reading of the registry picks and ranks them all.
    """
    registered = _read_my_models()
    default = registered_bedrock_model(cheapest=False, registered=registered) or BEDROCK_PREFIX
    yield default
    ranks: dict[str, tuple[float, float]] = {}
    for name in MODEL_INFO:
        if not name.startswith(BEDROCK_PREFIX) or same_family(name, default):
            continue
        info = _current_model_info(name, registered)
        if info is not None and info.is_generation_supported and not info.alias_of:
            ranks[name] = _bedrock_rank(name, info, registered)
    yield from sorted(ranks, key=ranks.__getitem__)[-1:]


def _bedrock_rank(name: str, info: ModelInfo, registered: dict[str, Any]) -> tuple[float, float]:
    """Return what ranks the ``bedrock/`` id *name* among the ids of its family.

    The model of the highest list price is the strongest, as for a
    default the registry lacks the preferred model of, and the cheapest
    id of a model (its ``global.`` profile) is the one to call.  Both
    prices are those of the registry *registered* as it is (an entry
    edited or given to another model since start ranks as it is now),
    and an id whose price-family entry is gone from it ranks by its own.

    Args:
        name: The ``bedrock/`` id.
        info: Its entry in *registered* (:func:`_current_model_info`).
        registered: The registry as the caller that ranks the ids read it.
    """
    family = bedrock_catalog_name(name, registered)
    measured = _current_model_info(family, registered) if family else None
    return ((measured or info).output_price_per_1M, -info.output_price_per_1M)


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

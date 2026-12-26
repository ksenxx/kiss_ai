# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for OpenAI GPT models on Amazon Bedrock (``bedrock/<OpenAI inference-profile id>``).

A ``bedrock/us.openai.gpt-6-astra`` name is the GPT model OpenAI's own API
calls ``gpt-6-astra``, served by Bedrock's runtime endpoint over the
Responses API.  The tests cover the name mapping, the factory route to
:class:`BedrockOpenAIModel`, the request it sends (endpoint, model id,
effort, bearer token or SigV4 signature), its pricing and catalog entries
(copies of the ``gpt-*`` twins at the profile's premium), the model picker
and Sorcar's ``set_model``.

The wire tests run the real OpenAI SDK against a local HTTP endpoint
(``AWS_BEDROCK_BASE_URL``), with no mocks; the one live test calls Bedrock
when AWS credentials are in the environment and is skipped otherwise.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from typing import Any

import openai
import pytest
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

from kiss.agents.sorcar.sorcar_agent import SorcarAgent, _model_family
from kiss.core import config as config_module
from kiss.core.kiss_error import KISSError
from kiss.core.models import model_info
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.core.models.bedrock_openai_model import (
    BASE_URL_ENV_VAR,
    BedrockOpenAIModel,
    runtime_base_url,
)
from kiss.core.models.model_families import family_of, same_model_and_effort
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.server.autocomplete import ranked_function_calling_models
from kiss.server.helpers import model_vendor
from kiss.tests.conftest import executor_of
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer
from kiss.tests.core.models.test_bedrock_claude import (
    _LIVE_AWS,
    _LIVE_CREDENTIALS,
    HANGING_HELPER_CASES,
    SH_HELPER,
    _reloaded_catalog,
    _set_aws,
    check_a_hanging_helper_ends,
    credential_helper,
)
from kiss.tests.core.models.test_openai_compatible_model2 import (
    _ECHO_TOOL_CHAT_SCHEMA,
    _echo,
    _text_response_json,
    _tool_call_stream_sse_body,
)

_ASTRA_ID = "us.openai.gpt-6-astra"
_ASTRA = "bedrock/" + _ASTRA_ID
_GLOBAL_ASTRA = "bedrock/global.openai.gpt-6-astra"
_CLAUDE = "bedrock/us.anthropic.claude-opus-4-6-v1"
_ARN = "arn:aws:bedrock:us-west-2:123456789012:inference-profile/" + _ASTRA_ID


def _reply(request: Request) -> Reply:
    """Answer a streamed request with an ``echo`` tool call, any other with the text ``ok``."""
    if request.body.get("stream"):
        return Reply(sse_chunks=[_tool_call_stream_sse_body(args_text='{"text":"hi"}')])
    return Reply(json_body=json.loads(_text_response_json()))


class _BusyOnce:
    """Responder: a 503 the SDK retries at once for the first request, :func:`_reply` after it."""

    def __init__(self) -> None:
        self.busy = True

    def __call__(self, request: Request) -> Reply:
        if not self.busy:
            return _reply(request)
        self.busy = False
        busy = {"error": {"message": "busy", "type": "server_error"}}
        return Reply(status=503, json_body=busy, headers={"retry-after-ms": "1"})


def _bedrock_endpoint(
    monkeypatch, responder: Callable[[Request], Reply] = _reply
) -> ScriptedOpenAIServer:
    """Start a local endpoint and make it the ``/openai/v1`` root of Bedrock's runtime."""
    server = ScriptedOpenAIServer(responder)
    monkeypatch.setenv(BASE_URL_ENV_VAR, server.base_url.removesuffix("/v1") + "/openai/v1")
    return server


def _text_turn(name: str) -> str:
    """Build *name* through the factory and run one text turn; return the answer."""
    adapter = model_info.model(name)
    adapter.initialize("Say ok.")
    return adapter.generate()[0]


# --------------------------------------------------------------------------
# Names, routing and labels
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "gpt", "wire_id", "factor"),
    [
        (_ASTRA, "gpt-6-astra", _ASTRA_ID, 1.1),
        (_ASTRA + "-xhigh", "gpt-6-astra-xhigh", _ASTRA_ID, 1.1),
        (
            "bedrock/global.openai.gpt-5.6-sol-high",
            "gpt-5.6-sol-high",
            "global.openai.gpt-5.6-sol",
            1.0,
        ),
        ("bedrock/openai.gpt-6-luna", "gpt-6-luna", "openai.gpt-6-luna", 1.1),
        ("bedrock/" + _ARN, "gpt-6-astra", _ARN, 1.1),
        # ``-max`` ends real OpenAI names, so it is not an effort suffix here.
        (
            "bedrock/us.openai.gpt-5.1-codex-max",
            "gpt-5.1-codex-max",
            "us.openai.gpt-5.1-codex-max",
            1.1,
        ),
    ],
)
def test_gpt_name_wire_id_and_premium(name: str, gpt: str, wire_id: str, factor: float) -> None:
    """The ``gpt-*`` name, the id sent to Bedrock and the profile's price factor of a name."""
    assert model_info.bedrock_openai_name(name) == gpt
    assert model_info.bedrock_claude_name(name) is None
    assert model_info.bedrock_model_id(name) == wire_id
    assert model_info.bedrock_price_factor(name) == factor


@pytest.mark.parametrize(
    "name",
    [
        "gpt-6-astra",
        "openrouter/openai/gpt-6-astra",
        _CLAUDE,
        "bedrock/amazon.nova-pro-v1:0",
        "bedrock/us.openai.gpt-oss-120b-1:0",  # open weights: no Responses API, no gpt-* twin
    ],
)
def test_other_names_are_not_bedrock_gpt_names(name: str) -> None:
    """Only a ``bedrock/`` name whose id is a closed-weight OpenAI GPT id maps to a GPT name."""
    assert model_info.bedrock_openai_name(name) is None


def test_factory_routes_gpt_ids_to_the_bedrock_openai_adapter(monkeypatch) -> None:
    """A GPT id gets the Bedrock OpenAI adapter; Claude ids and direct GPT names keep theirs."""
    monkeypatch.delenv(BASE_URL_ENV_VAR, raising=False)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENAI_API_KEY", "openai-key")
    _set_aws(monkeypatch, AWS_BEARER_TOKEN_BEDROCK="bearer-from-config", AWS_REGION="eu-west-1")
    adapter = model_info.model(_ASTRA + "-xhigh")
    assert type(adapter) is BedrockOpenAIModel
    assert adapter.bedrock is True
    assert adapter.api_key == "bearer-from-config"
    assert adapter._api_model_name == _ASTRA_ID
    assert adapter.base_url == "https://bedrock-runtime.eu-west-1.amazonaws.com/openai/v1"
    assert isinstance(model_info.model(_CLAUDE), AnthropicModel)
    direct = model_info.model("gpt-6-astra")
    assert isinstance(direct, OpenAICompatibleModel2)
    assert not isinstance(direct, BedrockOpenAIModel)
    assert direct.base_url == "https://api.openai.com/v1"


def test_labels_family_and_effort_identity() -> None:
    """Routed and shown as Bedrock, but the OpenAI family and the same model as its twin."""
    assert model_info.get_model_provider(_ASTRA) == "Bedrock"
    assert model_vendor(_ASTRA) == model_vendor(_CLAUDE) == ("Bedrock", 1)
    assert (_model_family(_ASTRA), _model_family(_CLAUDE)) == ("openai", "anthropic")
    assert (family_of(_ASTRA), family_of(_CLAUDE)) == ("openai", "anthropic")
    assert same_model_and_effort(_ASTRA + "-xhigh", "gpt-6-astra-xhigh")
    assert same_model_and_effort(_ASTRA, _GLOBAL_ASTRA)
    assert not same_model_and_effort(_ASTRA, "gpt-6-astra-xhigh")
    assert not same_model_and_effort(_ASTRA, "bedrock/us.openai.gpt-6-sol")


# --------------------------------------------------------------------------
# Wire requests through the real SDK against a local Bedrock endpoint
# --------------------------------------------------------------------------


def test_bearer_token_turn(monkeypatch) -> None:
    """The Responses path of the runtime endpoint, the profile id as model, the key as Bearer."""
    _set_aws(monkeypatch, AWS_BEARER_TOKEN_BEDROCK="bedrock-key", AWS_REGION="us-west-2")
    with _bedrock_endpoint(monkeypatch) as server:
        assert _text_turn(_ASTRA) == "ok"
        request = server.requests[-1]
    assert request.path == "/openai/v1/responses"
    assert request.headers["authorization"] == "Bearer bedrock-key"
    assert request.body["model"] == _ASTRA_ID


@pytest.mark.parametrize(
    ("name", "wire_id", "effort", "context"),
    [
        (_ASTRA, _ASTRA_ID, "high", "current_turn"),
        (_ASTRA + "-xhigh", _ASTRA_ID, "xhigh", "current_turn"),
        # Profiles the catalog does not list run at the level of their gpt-* model.
        ("bedrock/eu.openai.gpt-6-astra", "eu.openai.gpt-6-astra", "high", "current_turn"),
        ("bedrock/eu.openai.gpt-6-astra-low", "eu.openai.gpt-6-astra", "low", "current_turn"),
        ("bedrock/" + _ARN, _ARN, "high", "current_turn"),
        # Models older than GPT-5.6 take no ``reasoning.context``, on Bedrock as at OpenAI.
        ("bedrock/us.openai.gpt-5.5", "us.openai.gpt-5.5", "high", None),
        ("bedrock/us.openai.gpt-5.4", "us.openai.gpt-5.4", None, None),
    ],
)
def test_effort_and_reasoning_context_on_the_wire(
    monkeypatch, name: str, wire_id: str, effort: str | None, context: str | None
) -> None:
    """The request carries the name's effort and its ``gpt-*`` model's keep-K reasoning policy.

    The effort is the catalog's, sent under the id without its suffix;
    with ``reasoning_keep_turns`` set, a GPT-5.6-or-later model renders
    the current turn's reasoning only, as the same model does at OpenAI.
    """
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "reasoning_keep_turns", 2)
    _set_aws(monkeypatch, AWS_BEARER_TOKEN_BEDROCK="bedrock-key")
    with _bedrock_endpoint(monkeypatch) as server:
        _text_turn(name)
        body = server.requests[-1].body
    assert body["model"] == wire_id
    reasoning = body.get("reasoning") or {}
    assert (reasoning.get("effort"), reasoning.get("context")) == (effort, context)


def _signature_bedrock_expects(request: Request, url: str, credentials: Credentials) -> str:
    """Sign *request* as it was received, the way Bedrock verifies it; return the signature.

    The signed headers (the ``Host`` among them), the date and the region
    are read from the request itself; the payload hash is of the bytes
    that arrived.
    """
    authorization = request.headers["authorization"]
    signed_names = authorization.split("SignedHeaders=")[1].split(",")[0].split(";")
    received = AWSRequest(
        method="POST",
        url=url,
        data=request.raw,
        headers={name: request.headers[name] for name in signed_names},
    )
    received.context["timestamp"] = request.headers["x-amz-date"]
    region = authorization.split("/")[2]
    signer = SigV4Auth(credentials, "bedrock", region)
    return str(
        signer.signature(
            signer.string_to_sign(received, signer.canonical_request(received)), received
        )
    )


def test_sigv4_tool_turn_with_key_pair(monkeypatch) -> None:
    """Without a Bedrock API key the request is signed for ``bedrock`` in the region.

    The streamed turn sends function tools next to a reasoning effort,
    the pair Bedrock's Chat Completions refuses, and the signature is the
    one Bedrock computes over the request it receives: the ``Host`` signed
    is the request's own, which a caller behind a proxy sets apart from
    the URL's.
    """
    token = "session-token"
    pair = Credentials("AKIATESTKEY", "test-secret", token)
    _set_aws(
        monkeypatch,
        AWS_ACCESS_KEY_ID=pair.access_key,
        AWS_SECRET_ACCESS_KEY=pair.secret_key,
        AWS_SESSION_TOKEN=token,
        AWS_REGION="ap-northeast-1",
    )
    tokens: list[str] = []
    host = "bedrock-runtime.ap-northeast-1.amazonaws.com"
    with _bedrock_endpoint(monkeypatch) as server:
        adapter = model_info.model(
            _ASTRA, model_config={"extra_headers": {"Host": host}}, token_callback=tokens.append
        )
        adapter.initialize("Echo hi.")
        calls, _content, _response = adapter.generate_and_process_with_tools(
            function_map={"echo": _echo}, tools_schema=_ECHO_TOOL_CHAT_SCHEMA
        )
        request = server.requests[-1]
        url = server.base_url.removesuffix("/v1") + request.path
    assert calls == [{"id": "call_xyz", "name": "echo", "arguments": {"text": "hi"}}]
    assert request.body["tools"][0]["name"] == "echo"
    assert request.body["reasoning"]["effort"] == "high"
    authorization = request.headers["authorization"]
    assert authorization.startswith("AWS4-HMAC-SHA256 Credential=AKIATESTKEY/")
    assert "/ap-northeast-1/bedrock/aws4_request" in authorization
    assert request.headers["x-amz-security-token"] == "session-token"
    assert request.headers["host"] == host
    assert authorization.endswith("Signature=" + _signature_bedrock_expects(request, url, pair))


def test_ambient_credentials_sign_every_attempt_and_send_once_makes_one(monkeypatch) -> None:
    """Without configured keys the AWS credential chain's sign each attempt of a retried turn.

    The chain finds the environment's key pair.  The endpoint is busy
    once: the SDK's second attempt carries a valid signature of its own,
    and a model that sends once (``Model.send_once``) makes no second one.
    """
    chain = Credentials("AKIAAMBIENT", "ambient-secret")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", chain.access_key)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", chain.secret_key)
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    _set_aws(monkeypatch, AWS_REGION="us-east-2")
    with _bedrock_endpoint(monkeypatch, _BusyOnce()) as server:
        assert _text_turn(_ASTRA) == "ok"
        attempts = list(server.requests)
        url = server.base_url.removesuffix("/v1") + attempts[0].path
    assert len(attempts) == 2
    for request in attempts:
        authorization = request.headers["authorization"]
        assert authorization.startswith("AWS4-HMAC-SHA256 Credential=AKIAAMBIENT/")
        assert "/us-east-2/bedrock/aws4_request" in authorization
        assert authorization.endswith(
            "Signature=" + _signature_bedrock_expects(request, url, chain)
        )
    with _bedrock_endpoint(monkeypatch, _BusyOnce()) as server:
        adapter = model_info.model(_ASTRA)
        adapter.initialize("Say ok.")
        adapter.send_once = True
        with pytest.raises(openai.InternalServerError):
            adapter.generate()
        assert len(server.requests) == 1


def test_no_credentials_is_reported_before_any_request(monkeypatch) -> None:
    """Neither an API key nor a key pair nor an ambient source: the turn says what to set."""
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")  # no instance-metadata lookup
    _set_aws(monkeypatch)
    with _bedrock_endpoint(monkeypatch) as server:
        with pytest.raises(KISSError, match="No AWS credentials for Amazon Bedrock"):
            _text_turn(_ASTRA)
        assert server.requests == []


@SH_HELPER
@HANGING_HELPER_CASES
def test_a_credential_helper_that_hangs_is_ended(
    answers: int, expires_in: float, stopped: bool, monkeypatch, tmp_path
) -> None:
    """A profile's ``credential_process`` command that prints no credentials is ended.

    At its deadline or at the task's Stop, wherever botocore waited for
    it without a timeout: asked for the first credentials while the
    client is built, on the task's thread, and for new ones while a
    request is signed, on the thread that sends it.
    """
    log = credential_helper(monkeypatch, tmp_path, answers, expires_in)
    with _bedrock_endpoint(monkeypatch) as server:
        turn = functools.partial(_text_turn, _ASTRA)
        check_a_hanging_helper_ends(turn, log, answers, stopped, monkeypatch)
        assert server.requests == []


def test_endpoint_follows_the_region_and_the_client_its_credentials(monkeypatch) -> None:
    """The runtime endpoint of AWS_REGION (us-east-1 when unset); one client per credentials."""
    monkeypatch.delenv(BASE_URL_ENV_VAR, raising=False)
    assert runtime_base_url("us-west-2") == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1"
    _set_aws(monkeypatch, AWS_ACCESS_KEY_ID="AKIA1", AWS_SECRET_ACCESS_KEY="s1")
    adapter = BedrockOpenAIModel(_ASTRA, api_key="")
    adapter.initialize("one")
    first = adapter.client
    assert str(first.base_url) == "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/"
    adapter.initialize("two")
    assert adapter.client is first
    _set_aws(
        monkeypatch,
        AWS_ACCESS_KEY_ID="AKIA2",
        AWS_SECRET_ACCESS_KEY="s2",
        AWS_REGION="eu-central-1",
    )
    adapter.initialize("three")
    assert adapter.client is not first
    assert adapter.base_url == "https://bedrock-runtime.eu-central-1.amazonaws.com/openai/v1"
    monkeypatch.setenv(BASE_URL_ENV_VAR, "https://vpce.example/openai/v1")
    assert runtime_base_url("us-west-2") == "https://vpce.example/openai/v1"


# --------------------------------------------------------------------------
# Prices, catalog entries and the model picker
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [(100_000, 10_000, 50_000, 20_000), (300_000, 10_000, 0, 0)])
def test_profile_bills_the_gpt_rates_at_its_premium(tokens: tuple[int, int, int, int]) -> None:
    """A ``global.`` profile bills as OpenAI does, a geographic one 10% more.

    Input, output, cache reads and cache writes alike, below and above the
    long-context threshold, for a listed profile and for one the catalog
    does not list.
    """
    direct = model_info.calculate_cost("gpt-6-astra", *tokens)
    assert direct > 0
    assert model_info.calculate_cost(_GLOBAL_ASTRA, *tokens) == direct
    for geographic in (_ASTRA, "bedrock/eu.openai.gpt-6-astra"):
        assert model_info.calculate_cost(geographic, *tokens) == pytest.approx(1.1 * direct)


def test_catalog_entries_are_copies_of_their_gpt_twins() -> None:
    """Every Bedrock GPT entry has its twin's context, flags, effort ladder and scaled prices.

    The ladder stops at ``xhigh``: the twin's ``max`` is unverified on Bedrock, and an id
    that ends in ``-max`` is no model the catalog describes.
    """
    catalog = model_info.MODEL_INFO
    entries = {name: gpt for name in catalog if (gpt := model_info.bedrock_openai_name(name))}
    assert {_ASTRA, _GLOBAL_ASTRA, _ASTRA + "-xhigh"} <= entries.keys()
    prices = (
        "input_price_per_1M",
        "output_price_per_1M",
        "cache_read_price_per_1M",
        "cache_write_price_per_1M",
    )
    copied = (
        "context_length",
        "thinking",
        "is_function_calling_supported",
        "is_generation_supported",
        "is_embedding_supported",
    )
    for name, gpt in entries.items():
        entry, twin = catalog[name], catalog[gpt]
        factor = model_info.bedrock_price_factor(name)
        for field in copied:
            assert getattr(entry, field) == getattr(twin, field), (name, field)
        for field in prices:
            twin_price = getattr(twin, field)
            if twin_price is None:
                # No cache-write fee (GPT-5.5, GPT-5.4): none on Bedrock either,
                # a written token costs the profile's input rate.
                assert field == "cache_write_price_per_1M", (name, field)
                assert getattr(entry, field) is None, name
                continue
            assert getattr(entry, field) == pytest.approx(twin_price * factor), name
        # An alias points at the Bedrock base whose twin is the twin's base.
        base = entry.alias_of and model_info.bedrock_openai_name(entry.alias_of)
        assert base == twin.alias_of, name
    twin_aliases = {gpt for gpt in catalog if catalog[gpt].alias_of == "gpt-6-astra"}
    assert "gpt-6-astra-max" in twin_aliases
    bedrock_aliases = {entries[n] for n in entries if catalog[n].alias_of == _ASTRA}
    assert bedrock_aliases == twin_aliases - {"gpt-6-astra-max"}
    assert model_info.bedrock_catalog_name(_ASTRA + "-max") is None
    assert model_info.bedrock_catalog_name(_ASTRA + "-xhigh") == "gpt-6-astra-xhigh"


def test_custom_models_entry_of_an_unlisted_profile_is_priced_once(monkeypatch, tmp_path) -> None:
    """A GPT profile of another geography saved under Custom Models (name only) joins the catalog.

    The entry copies its ``gpt-*`` twin at the geographic premium, and the
    catalog of the next start bills it once: the stored prices carry it.
    """
    name = "bedrock/eu.openai.gpt-6-astra"
    assert name not in model_info.MODEL_INFO
    usage = (100_000, 10_000, 50_000, 20_000)
    resolved_by_name = model_info.calculate_cost(name, *usage)
    monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", tmp_path / "MY_MODELS.json")
    assert model_info.save_custom_model(name) is None
    entry = json.loads((tmp_path / "MY_MODELS.json").read_text())[name]
    assert (entry["input_price_per_1M"], entry["output_price_per_1M"]) == (11.0, 55.0)
    assert entry["thinking"] == "high"
    monkeypatch.setitem(model_info.MODEL_INFO, name, _reloaded_catalog()[name])
    assert model_info.calculate_cost(name, *usage) == pytest.approx(resolved_by_name)
    _set_aws(monkeypatch, AWS_BEARER_TOKEN_BEDROCK="bearer")
    assert name in ranked_function_calling_models()
    assert type(model_info.model(name)) is BedrockOpenAIModel


def test_picker_lists_gpt_models_in_the_bedrock_group(monkeypatch) -> None:
    """With Bedrock credentials the GPT profiles are offered, in the one Bedrock group."""
    _set_aws(monkeypatch, AWS_BEARER_TOKEN_BEDROCK="bearer")
    ranked = ranked_function_calling_models()
    # Luna and the 6.2 models were hidden while their twins were flagged without tools.
    offered = {
        _ASTRA,
        _GLOBAL_ASTRA,
        "bedrock/us.openai.gpt-6-luna",
        "bedrock/global.openai.gpt-6.2-sol",
    }
    assert offered <= set(ranked)
    vendors = [model_vendor(name)[0] for name in ranked]
    assert all(vendors[ranked.index(name)] == "Bedrock" for name in offered)
    headers = [vendor for i, vendor in enumerate(vendors) if i == 0 or vendors[i - 1] != vendor]
    assert len(headers) == len(set(headers)), headers


# --------------------------------------------------------------------------
# Sorcar's set_model
# --------------------------------------------------------------------------


def test_set_model_keeps_the_bedrock_endpoint_to_bedrock_gpt_models(monkeypatch) -> None:
    """A switch from or to a Bedrock GPT model gives each model its own endpoint and key.

    The adapter has a ``base_url`` like every OpenAI-compatible one, but it
    is not a custom endpoint: carried to ``gpt-6-astra`` it would send
    OpenAI's model name, with the Bedrock key, to Bedrock.
    """
    monkeypatch.delenv(BASE_URL_ENV_VAR, raising=False)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENAI_API_KEY", "openai-token")
    _set_aws(monkeypatch, AWS_BEARER_TOKEN_BEDROCK="bedrock-token", AWS_REGION="us-west-2")
    runtime_url = "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1"
    agent: Any = SorcarAgent("test-bedrock-gpt-switch")
    agent._use_web_tools = False
    set_model = next(t for t in agent._get_tools() if callable(t) and t.__name__ == "set_model")
    executor = executor_of(agent)
    executor.model = model_info.model(_ASTRA)
    executor.model_name = _ASTRA
    executor.model.initialize("hi")

    set_model("gpt-6-astra")
    live = executor.model
    assert isinstance(live, OpenAICompatibleModel2)
    assert not isinstance(live, BedrockOpenAIModel)
    assert (live.base_url, live.api_key) == ("https://api.openai.com/v1", "openai-token")

    set_model(_GLOBAL_ASTRA + "-xhigh")
    live = executor.model
    assert type(live) is BedrockOpenAIModel
    assert (live.base_url, live.api_key, live.client.api_key) == (
        runtime_url,
        "bedrock-token",
        "bedrock-token",
    )
    assert "base_url" not in (agent.model_config or {})

    set_model(_CLAUDE)
    live = executor.model
    assert isinstance(live, AnthropicModel) and live.bedrock is True
    assert live.api_key == "bedrock-token"


# --------------------------------------------------------------------------
# Live
# --------------------------------------------------------------------------


@pytest.mark.live_api
@pytest.mark.skipif(not _LIVE_CREDENTIALS, reason="no Bedrock credentials in the environment")
def test_live_bedrock_gpt_tool_turn(monkeypatch) -> None:
    """One real tool-calling turn on Bedrock's GPT-6 Luna cross-region profile.

    Credentials that are not authorized for the model (403) and a region
    that does not serve the ``us.`` profile (404) cannot exercise the live
    path any more than missing credentials can, so the test skips there.
    """
    _set_aws(monkeypatch, **_LIVE_AWS)
    monkeypatch.delenv(BASE_URL_ENV_VAR, raising=False)
    adapter = model_info.model("bedrock/us.openai.gpt-6-luna")
    assert type(adapter) is BedrockOpenAIModel
    adapter.initialize("Call the echo tool with the text 'pong'.")
    try:
        calls, _content, _response = adapter.generate_and_process_with_tools(
            function_map={"echo": _echo}, tools_schema=_ECHO_TOOL_CHAT_SCHEMA
        )
    except (openai.PermissionDeniedError, openai.NotFoundError) as exc:
        pytest.skip(f"Bedrock does not serve this model to these credentials: {exc}")
    assert [(call["name"], call["arguments"]) for call in calls] == [("echo", {"text": "pong"})]

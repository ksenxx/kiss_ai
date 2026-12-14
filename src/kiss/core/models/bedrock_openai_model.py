# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""OpenAI GPT models on Amazon Bedrock (``bedrock/<OpenAI inference-profile id>``).

Bedrock's runtime endpoint serves OpenAI's Responses API under
``/openai/v1``
(https://docs.aws.amazon.com/bedrock/latest/userguide/inference-responses-api.html),
so the adapter is the Responses transport
(:class:`~kiss.core.models.openai_compatible_model2.OpenAICompatibleModel2`)
pointed at that endpoint with Bedrock's credentials: a Bedrock API key as
the bearer token, else SigV4 signatures made with the AWS access key pair
or with boto3's default credential chain, exactly as a Claude model on
Bedrock authenticates.  The endpoint serves Chat Completions too, but
refuses function tools next to a reasoning effort there, which every
agent step sends.

The OpenAI SDK's own Bedrock client (``openai.BedrockOpenAI``) signs for
the ``bedrock-mantle`` endpoint, which takes neither the ``bedrock``
signing service nor the cross-region inference-profile ids
(``us.openai.gpt-6-astra``, ``global.openai.gpt-6-astra``) the listed GPT
models are called by, so the requests are signed here.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from botocore.session import Session
from openai import OpenAI

from kiss.core import user_config
from kiss.core.kiss_error import KISSError
from kiss.core.locked import locked_call
from kiss.core.models.anthropic_model import _bedrock_credentials
from kiss.core.models.model import ThinkingCallback, TokenCallback
from kiss.core.models.model_info import (
    bedrock_model_id,
    bedrock_openai_name,
    bedrock_rebill_for_region,
)
from kiss.core.models.openai_compatible_model import (
    _CLIENT_TIMEOUT,
    _MAX_RETRIES,
    _model_thinking_level,
)
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.core.models.stream_abort import make_pool_abortable

BASE_URL_ENV_VAR = "AWS_BEDROCK_BASE_URL"
"""Environment variable naming another ``/openai/v1`` root of the runtime
endpoint (a VPC or FIPS endpoint, a proxy): the variable the OpenAI SDK's
Bedrock client reads, as the Claude route follows the Anthropic SDK's
``ANTHROPIC_BEDROCK_BASE_URL``."""

_SIGNING_SERVICE = "bedrock"
"""The SigV4 service name of the runtime endpoint."""

_SIGNED_HEADERS = ("host", "content-type")
"""The request headers signed besides the ``x-amz-*`` ones the signer adds:
the host as the request carries it (a ``Host`` header of the caller's, for
an endpoint reached through a proxy, is not the URL's) and the content
type.  The ones a proxy may rewrite stay out of the signature."""

_SIGV4_API_KEY = "aws-sigv4"
"""The API key of a signing client.  The SDK builds no request without a
key; the bearer header it makes of this one is replaced by the signature."""


def runtime_base_url(region: str) -> str:
    """Return the root of the OpenAI-compatible API of Bedrock's runtime endpoint.

    Args:
        region: The AWS region whose endpoint is called.

    Returns:
        :data:`BASE_URL_ENV_VAR`'s value when set, else
        ``https://bedrock-runtime.<region>.amazonaws.com/openai/v1``.
    """
    return (
        os.environ.get(BASE_URL_ENV_VAR)
        or f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"
    )


def _signing_credentials(access_key: str, secret_key: str, session_token: str) -> Any:
    """Return the botocore credentials the requests are signed with.

    The configured access key pair, else what boto3's default chain finds
    (the environment, ``~/.aws``, an ``aws login`` or SSO session, a
    role); the chain's credentials renew themselves when they are frozen
    for a signature.

    Args:
        access_key: The configured ``AWS_ACCESS_KEY_ID``, or ``""``.
        secret_key: The configured ``AWS_SECRET_ACCESS_KEY``, or ``""``.
        session_token: The configured ``AWS_SESSION_TOKEN``, or ``""``.

    Raises:
        KISSError: When neither source holds credentials.
    """
    if access_key and secret_key:
        return Credentials(access_key, secret_key, session_token or None)
    credentials = Session().get_credentials()
    if credentials is None:
        raise KISSError(
            "No AWS credentials for Amazon Bedrock: set AWS_BEARER_TOKEN_BEDROCK, or "
            "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, or configure the AWS credential chain."
        )
    return credentials


class _SigV4OpenAI(OpenAI):
    """The OpenAI SDK client, signing every request for Amazon Bedrock with SigV4."""

    def __init__(self, *, aws_credentials: Any, aws_region: str, **kwargs: Any) -> None:
        """Build the client.

        Args:
            aws_credentials: The botocore credentials to sign with
                (:func:`_signing_credentials`).
            aws_region: The region the signature is scoped to.
            **kwargs: The ``OpenAI`` client options, without ``api_key``.
        """
        super().__init__(api_key=_SIGV4_API_KEY, **kwargs)
        self._aws_credentials = aws_credentials
        self._aws_region = aws_region

    def _prepare_request(self, request: httpx.Request) -> None:
        """Replace the SDK's bearer header with the SigV4 signature of *request*.

        The SDK calls this for every attempt, so a retry is signed afresh:
        with its own date and, once the chain renewed them, the new
        credentials.
        """
        signed = AWSRequest(
            method=request.method,
            url=str(request.url),
            data=request.read(),
            headers={
                name: request.headers[name] for name in _SIGNED_HEADERS if name in request.headers
            },
        )
        credentials = self._aws_credentials.get_frozen_credentials()
        SigV4Auth(credentials, _SIGNING_SERVICE, self._aws_region).add_auth(signed)
        request.headers.update(dict(signed.headers))


class BedrockOpenAIModel(OpenAICompatibleModel2):
    """An OpenAI GPT model served by Amazon Bedrock, over the Responses API."""

    bedrock = True
    """The adapter talks to Amazon Bedrock with Bedrock's credentials (as
    ``AnthropicModel.bedrock``): its endpoint follows from its own name and
    the AWS region, so no other model inherits it."""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        model_config: dict[str, Any] | None = None,
        token_callback: TokenCallback | None = None,
        thinking_callback: ThinkingCallback | None = None,
    ):
        """Initialize a Bedrock OpenAI model.

        Args:
            model_name: ``bedrock/<OpenAI inference-profile id>``, with or
                without an effort alias suffix
                (``bedrock/us.openai.gpt-6-astra-xhigh``).
            api_key: The Bedrock API key (``AWS_BEARER_TOKEN_BEDROCK``), or
                ``""`` to sign with the AWS credentials.
            model_config: Optional model parameters, as for
                :class:`OpenAICompatibleModel2`.
            token_callback: Called with each streamed text token.
            thinking_callback: Called with ``True`` when a reasoning block
                starts and ``False`` when it ends.
        """
        settings = locked_call(user_config._config_lock, _bedrock_credentials)
        super().__init__(
            model_name,
            runtime_base_url(settings[3]),
            api_key,
            model_config=model_config,
            token_callback=token_callback,
            thinking_callback=thinking_callback,
        )
        self._api_model_name = bedrock_model_id(model_name)
        self._aws_settings = settings

    def _catalog_thinking_level(self, registered: dict[str, Any] | None = None) -> str | None:
        """Return the catalog's reasoning effort: this id's entry's, else its ``gpt-*`` model's.

        An inference-profile id the catalog does not list (another
        geography's) is the same OpenAI model, so it runs at that model's
        level, as an unlisted Claude id runs at its ``claude-*`` entry's.
        """
        return _model_thinking_level(self.model_name, registered) or _model_thinking_level(
            bedrock_openai_name(self.model_name) or "", registered
        )

    def _ensure_client(self) -> None:
        """Build the SDK client once per endpoint, credentials and headers.

        The AWS settings are read once per call, under the key store's
        lock (a save must not tear the fields), and the client is built
        from that very reading, as the Claude adapter builds its Bedrock
        client: a region or key pair saved between two runs reaches the
        next one, and its client is never kept under the other's reuse key.
        The model's prices follow that region too (an in-region id costs
        more in AWS GovCloud).
        """
        self._aws_settings = locked_call(user_config._config_lock, _bedrock_credentials)
        bedrock_rebill_for_region(self, self._aws_settings[3])
        self.base_url = runtime_base_url(self._aws_settings[3])
        extra_headers = self.model_config.get("extra_headers") or {}
        headers = tuple(sorted(extra_headers.items()))
        self._reuse_client(
            (self.base_url, self.api_key, headers, self.send_once, self._aws_settings),
            self._build_client,
        )

    def _build_client(self) -> OpenAI:
        """Return a new SDK client for the endpoint and credentials last read.

        A Bedrock API key is the client's bearer token; without one the
        client signs each request (:class:`_SigV4OpenAI`).  Its pool can be
        aborted and a client for requests sent once goes without the SDK's
        retry, as in :meth:`OpenAICompatibleBase._build_client`.
        """
        access_key, secret_key, session_token, region = self._aws_settings
        options: dict[str, Any] = {
            "base_url": self.base_url,
            "timeout": _CLIENT_TIMEOUT,
            "max_retries": 0 if self.send_once else _MAX_RETRIES,
            "default_headers": self.model_config.get("extra_headers") or {},
        }
        client: OpenAI
        if self.api_key:
            client = OpenAI(api_key=self.api_key, **options)
        else:
            client = _SigV4OpenAI(
                aws_credentials=_signing_credentials(access_key, secret_key, session_token),
                aws_region=region,
                **options,
            )
        make_pool_abortable(client._client)
        return client

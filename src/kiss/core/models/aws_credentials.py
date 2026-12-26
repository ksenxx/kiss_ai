# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""The AWS credentials the Bedrock adapters sign their requests with.

The configured key pair, else boto3's default credential chain, read
through a botocore session of the adapters' own whose providers run a
profile's ``credential_process`` command with a deadline and the task's
Stop (:class:`_CredentialHelper`).  Only these sessions are changed:
botocore's classes, and every other session of the process, keep
running the command as botocore does.
"""

import functools
import os
import shlex
import subprocess
from typing import Any

from botocore.credentials import (
    AssumeRoleProvider,
    Credentials,
    ProcessProvider,
    ProfileProviderBuilder,
)
from botocore.session import Session

from kiss.core import stop_signal
from kiss.core.kiss_error import KISSError
from kiss.core.models.stream_abort import stop_error
from kiss.core.processes import run_process_group

_CREDENTIAL_HELPER_SECONDS = 120.0
"""Seconds the ``credential_process`` command of an AWS profile may take to
print credentials.  One that reads a cache or exchanges a token answers at
once; this leaves a person the time to finish a login the command opens."""


def _raise_if_stopped() -> None:
    """Raise the user-stop error once the calling thread's task was stopped."""
    if stop_signal.stop_requested():
        raise stop_error()


class _CredentialHelper:
    """botocore's ``Popen`` of a profile's ``credential_process`` command, with a deadline.

    botocore starts the command with ``subprocess.Popen`` and waits for
    its output without a timeout, on the thread that signs the request:
    a command that waits for a login held a task there for good, past
    the request's deadlines and its Stop, which only cut the connection
    pool.  This runs it instead
    (:func:`kiss.core.processes.run_process_group`): in a process group
    of its own, which is ended at :data:`_CREDENTIAL_HELPER_SECONDS` or
    at the Stop of the task whose thread waits for it.  Its stdin is the
    caller's, as botocore leaves it, for a command that asks there.
    """

    def __init__(self, args: list[str], **_pipes: object) -> None:
        """Take the command line; the two output pipes botocore asks for are captured anyway."""
        self._args = args
        self.returncode: int | None = None

    def communicate(self) -> tuple[bytes, bytes]:
        """Run the command to its end and return what it wrote to stdout and to stderr.

        Raises:
            KISSError: The command did not exit in time; the error names it.
            KeyboardInterrupt: The task was stopped meanwhile.
            OSError: The command could not be started.
        """
        try:
            done = run_process_group(
                self._args,
                _CREDENTIAL_HELPER_SECONDS,
                between_slices=_raise_if_stopped,
                stdin=None,
            )
        except subprocess.TimeoutExpired:
            raise KISSError(
                f"The AWS credential_process command `{shlex.join(self._args)}` printed no "
                f"credentials within {_CREDENTIAL_HELPER_SECONDS:g}s and was ended. Run it "
                "in a terminal to see what it waits for."
            ) from None
        self.returncode = done.returncode
        return done.stdout.encode(), done.stderr.encode()


class _BoundedProfileProviderBuilder(ProfileProviderBuilder):
    """botocore's builder of a profile's providers, its ``credential_process`` one bounded.

    The role provider builds the providers of a role's source profile
    with it, at the first resolution and at each renewal.
    """

    def _create_process_provider(self, profile_name: str) -> ProcessProvider:
        """Return *profile_name*'s ``credential_process`` provider.

        Its command is run as a :class:`_CredentialHelper`.
        """
        provider = super()._create_process_provider(profile_name)
        provider._popen = _CredentialHelper  # pyright: ignore[reportAttributeAccessIssue]
        return provider


def _bounded_session(region: str) -> Session:
    """Return a new botocore session running ``credential_process`` as a :class:`_CredentialHelper`.

    botocore builds the chain's providers without a ``popen`` of the
    caller's: the session's own are given one once they are built,
    for the profile's command and for the commands of a role's source
    profiles alike.  The session is in *region*, as the Anthropic SDK's
    is: a role is assumed through that region's STS endpoint (a
    GovCloud role through GovCloud's, not the global one).
    """
    session = Session()
    session.set_config_variable("region", region)
    for provider in session.get_component("credential_provider").providers:
        if isinstance(provider, ProcessProvider):
            provider._popen = _CredentialHelper  # pyright: ignore[reportAttributeAccessIssue]
        elif isinstance(provider, AssumeRoleProvider):
            provider._profile_provider_builder = _BoundedProfileProviderBuilder(session)
    return session


def signing_credentials(access_key: str, secret_key: str, session_token: str, region: str) -> Any:
    """Return the botocore credentials a Bedrock request is signed with.

    The configured access key pair, else what boto3's default chain finds
    (the environment, ``~/.aws``, an ``aws login`` or SSO session, a
    role); the chain's credentials renew themselves when they are frozen
    for a signature.  A profile's ``credential_process`` command is run
    with a deadline, here and at each renewal (:func:`_bounded_session`).

    Args:
        access_key: The configured ``AWS_ACCESS_KEY_ID``, or ``""``.
        secret_key: The configured ``AWS_SECRET_ACCESS_KEY``, or ``""``.
        session_token: The configured ``AWS_SESSION_TOKEN``, or ``""``.
        region: The configured Bedrock region.

    Raises:
        KISSError: When neither source holds credentials, or the
            profile's ``credential_process`` command printed none in time.
    """
    if access_key and secret_key:
        return Credentials(access_key, secret_key, session_token or None)
    aws_environment = tuple(
        sorted(item for item in os.environ.items() if item[0].startswith("AWS_"))
    )
    return _chain_credentials(region, aws_environment)


@functools.lru_cache(maxsize=16)
def _chain_credentials(region: str, aws_environment: tuple[tuple[str, str], ...]) -> Any:
    """Return the default chain's credentials in *region*, read once per region and environment.

    As the Anthropic SDK keeps one boto3 session per region and profile:
    every client and its copies (the send-once requests, the cache
    keep-alive) sign with them, a ``credential_process`` command runs
    once, and again only when its credentials are renewed.  The chain is
    read again when an ``AWS_*`` variable it reads (the profile, the
    config files, the keys) is changed: *aws_environment* holds them.
    A failed read is not kept.

    Raises:
        KISSError: When the chain holds no credentials.
    """
    credentials = _bounded_session(region).get_credentials()
    if credentials is None:
        raise KISSError(
            "No AWS credentials for Amazon Bedrock: set AWS_BEARER_TOKEN_BEDROCK, or "
            "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, or configure the AWS credential chain."
        )
    return credentials

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Which API keys and custom models of this machine the calling code may use.

On a machine of one user the answer is: all of them, and the functions
here say so.  A machine may have guests (:mod:`kiss.core.user_context`);
the model calls the daemon makes for a guest then use the guest's own
key of a provider, else the machine's key only where the machine's owner
shared that provider with the guest, and the owner's custom models only
where they were shared.  That is decided by the private module
``multiuser.model_access``, which answers these calls where it is
installed (:func:`kiss.core.singularity.takes_over`).

The released code asks here wherever it reads a key or gives a model call
its endpoint: :class:`kiss.core.config.Config` for a key field read in a
guest context, the model factory before it builds an adapter, the custom
models' configurations, the model lists, and the few places that read a
key or an address from the environment themselves (:func:`environment_key`,
:func:`environment_redirect`).

This module imports :mod:`kiss.core.singularity` alone, which imports
nothing of the library, so :mod:`kiss.core.config` may import it.
"""

from __future__ import annotations

import os
from typing import Any

from kiss.core import singularity


@singularity.takes_over("multiuser.model_access")
def usable_api_key(name: str, value: str) -> str:
    """Return the key of the variable *name* that whoever is current may use.

    Args:
        name: A key field of :class:`kiss.core.config.Config`, which is
            the environment variable of the same name
            (``OPENAI_API_KEY``).
        value: The machine's value of it.

    Returns:
        *value* on a machine of one user.  For a guest: the guest's own
        key, else *value* where the owner shared the provider with the
        guest, else ``""``.
    """
    return value


def environment_key(name: str) -> str:
    """Return the key that the environment variable *name* holds for whoever is current.

    For code that reads a key from ``os.environ`` itself instead of the
    configuration: the environment is the machine's, and a guest is given
    of it what :func:`usable_api_key` allows.

    Args:
        name: The environment variable (``OPENAI_API_KEY``).

    Returns:
        The key, ``""`` when there is none for the caller.
    """
    return usable_api_key(name, os.environ.get(name, ""))


def environment_redirect(provider: str, name: str) -> str:
    """Return the address that the environment variable *name* sends *provider*'s requests to.

    For code that reads such a variable (``OPENAI_BASE_URL``) from
    ``os.environ`` itself.  The environment is the machine's, so the
    address holds for the calls made with the machine's key of
    *provider* (:func:`machine_credentials_usable`).  A guest who has a
    key of their own for *provider* is answered ``""``: that key is
    sent to the provider's own host alone, never to an address the
    machine's owner chose.

    Args:
        provider: The provider's label, lower-cased (``"openai"``).
        name: The environment variable (``OPENAI_BASE_URL``).

    Returns:
        The address, stripped; ``""`` when the variable is not set or
        is not for the caller's calls.
    """
    if not machine_credentials_usable(provider):
        return ""
    return os.environ.get(name, "").strip()


@singularity.takes_over("multiuser.model_access")
def custom_model_usable(name: str) -> bool:
    """Report whether whoever is current may run, and is offered, the custom model *name*.

    Args:
        name: The name the model is listed under: its key in
            ``MY_MODELS.json``, or ``custom/<last part of the address>``
            for the custom endpoint of the settings.

    Returns:
        True on a machine of one user; for a guest, whether the owner
        shared the model with them.
    """
    return True


@singularity.takes_over("multiuser.model_access")
def machine_credentials_usable(provider: str) -> bool:
    """Report whether whoever is current may use what the machine holds for *provider*.

    What is in no key store: the AWS credential chain of the daemon's
    OS account (a profile, a role), the login of a command-line model,
    an address the daemon's environment sends the provider's requests
    to (:func:`environment_redirect`).

    Args:
        provider: The provider's label, lower-cased (``"bedrock"``,
            ``"claude code cli"``).

    Returns:
        True on a machine of one user; for a guest, whether the owner
        shared the provider and the guest has no credentials of their
        own for it.  Never for a command-line model.
    """
    return True


@singularity.takes_over("multiuser.model_access")
def model_refusal(model_name: str, model_config: dict[str, Any] | None) -> str:
    """Return why whoever is current may not have a model call on *model_name*.

    Asked before an adapter is built, so that an SDK handed no key never
    falls back to what the daemon's environment holds.

    Args:
        model_name: The model the call is for.
        model_config: The configuration the adapter would be built with.

    Returns:
        ``""`` when the call may be made, always so on a machine of one
        user; else the reason, for the user to read.
    """
    return ""

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shared sign-in tools and prompt for the Google Workspace agents.

Every Google agent (Gmail, Calendar, Drive, Docs, Sheets, Chat) signs in
the same way: ``authenticate_<service>()`` opens Google's consent page
in the user's own browser, the page is approved there, and
``finish_<service>_auth()`` stores the tokens Google issued (see
:mod:`._google_oauth`).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from kiss.agents.third_party_agents._device_auth import connect_prompt
from kiss.agents.third_party_agents._google_oauth import (
    clear_connection,
    connection_status,
    finish_connect,
    google_client,
    is_connected,
    start_connect,
)


def bad_segment(value: str, name: str) -> str | None:
    """Reject *value* if it cannot safely form a single URL path segment.

    Values containing a path separator or a ``..`` sequence could
    traverse out of the intended API endpoint, so they are refused up
    front (defense in depth on top of ``quote(value, safe="")``).

    Args:
        value: Caller-supplied identifier destined for a URL path segment.
        name: Parameter name used in the error message.

    Returns:
        An ``{"ok": false, "error": ...}`` JSON string if *value* is
        unsafe, otherwise None.
    """
    if "/" in value or "\\" in value or ".." in value:
        return json.dumps(
            {"ok": False, "error": f"invalid {name}: must not contain path separators or '..'"}
        )
    return None


def google_auth_prompt(service: str, label: str) -> str:
    """Build the Authentication section of a Google agent's system prompt.

    Args:
        service: KISS service name (used in the tool names).
        label: Human-readable service label.

    Returns:
        The Connect-style section of
        :func:`~kiss.agents.third_party_agents._device_auth.connect_prompt`,
        with the OAuth client as the prerequisite.
    """
    return connect_prompt(
        service,
        label,
        f"authenticate_{service}() with no arguments",
        "Google signs the user in through an OAuth client of type 'Desktop app', "
        "one for all six Google connectors: when none is configured yet, the call "
        "answers status 'client_required' with the steps that create one, after "
        f"which you call authenticate_{service}(client_id='...', client_secret='...').",
    )


def make_google_auth_tools(
    agent: Any,
    service: str,
    label: str,
    on_connected: Callable[[], bool],
    on_cleared: Callable[[], None] | None = None,
    status: Callable[[], str] | None = None,
) -> list:
    """Build the Google sign-in tool set for a Google Workspace agent.

    Args:
        agent: The channel agent; its ``_is_authenticated()`` reports
            whether *service* has a stored sign-in, and its backend's
            ``_connection_info`` why a first API call failed.
        service: KISS service name (e.g. ``"google_calendar"``), also
            used in the generated tool names.
        label: Human-readable service label (e.g. ``"Google Calendar"``).
        on_connected: Called without arguments after a sign-in is stored
            to wire the agent's backend (its ``connect()``); a False
            result turns the finish answer into an error.
        on_cleared: Called after the sign-in is cleared so the agent can
            drop other credentials it holds. Optional.
        status: The agent's own ``connection_status`` hook, for an agent
            that a credential other than the Google sign-in can
            authenticate (Google Chat's bot key). Optional; the status
            of the sign-in by default.

    Returns:
        ``check_<service>_auth``, ``authenticate_<service>``,
        ``clear_<service>_auth`` and ``finish_<service>_auth``.
    """

    def check_auth() -> str:
        if agent._is_authenticated():
            # A sign-in is stored; ask whether Google still accepts it, so
            # an expired one is not worked against for several steps
            # before the first API error.
            state = status() if status is not None else connection_status(service)
            if state != "EXPIRED":
                return json.dumps({"ok": True, "message": f"{label} is connected."})
            return (
                f"Google no longer accepts the stored {label} sign-in (its refresh "
                f"token expired or the access was removed): call authenticate_{service}() "
                f"to sign in again, then finish_{service}_auth(). Do not try other "
                f"{label} tools first."
            )
        missing_client = "" if all(google_client()) else (
            " No Google OAuth client is configured yet: the call answers with the "
            "steps that create one."
        )
        return (
            f"Not authenticated with {label}. Call authenticate_{service}() to start "
            "the Google sign-in in the user's own browser, then "
            f"finish_{service}_auth().{missing_client}"
        )

    def authenticate(client_id: str = "", client_secret: str = "") -> str:
        return json.dumps(start_connect(service, label, client_id.strip(), client_secret.strip()))

    def finish_auth() -> str:
        result = finish_connect(service, label)
        if result.get("ok") and not on_connected():
            result = {
                "ok": False,
                "error": f"{label} is signed in but its first API call failed: "
                f"{agent._backend._connection_info}",
            }
        return json.dumps(result)

    def clear_auth() -> str:
        signed_in = is_connected(service)
        clear_connection(service)
        if on_cleared is not None:
            on_cleared()
        message = f"{label} connection cleared on this machine."
        if signed_in:
            message += (
                " Google still lists the access, which every Google connector signed "
                "in with the same client shares: the user removes it at "
                "https://myaccount.google.com/permissions."
            )
        return message

    check_auth.__name__ = f"check_{service}_auth"
    check_auth.__doc__ = (
        f"Check whether {label} is signed in to Google.\n\n"
        "Returns:\n"
        "    Connection status, or instructions for how to connect."
    )
    authenticate.__name__ = f"authenticate_{service}"
    authenticate.__doc__ = (
        f"Start the Google sign-in for {label}.\n\n"
        "Opens Google's consent page (authorization code with PKCE, only the\n"
        f"scopes {label} needs) in the user's own browser (their Chrome through\n"
        "the extension, else their default browser, else the Browser tab on\n"
        "every KISS surface) and waits for Google's redirect on\n"
        "http://localhost:53682/callback. Follow the returned 'instructions': in\n"
        "the user's Chrome and in the Browser tab you pick the account and press\n"
        "Continue / Allow yourself (go_to_url of the returned verification_uri\n"
        "puts you on that Browser tab), elsewhere the user does; then call\n"
        f"finish_{service}_auth().\n\n"
        "Args:\n"
        "    client_id: Client ID of a Google OAuth client of type 'Desktop app'\n"
        "        to save first, shared by all six Google connectors. Optional;\n"
        "        only needed when none is configured.\n"
        "    client_secret: That client's secret; required with client_id.\n\n"
        "Returns:\n"
        "    JSON with status 'consent_required', the verification_uri and\n"
        "    instructions; status 'client_required' with the steps that create\n"
        "    an OAuth client; or {\"ok\": false, \"error\": ...}."
    )
    finish_auth.__name__ = f"finish_{service}_auth"
    finish_auth.__doc__ = (
        f"Complete the {label} sign-in started by authenticate_{service}().\n\n"
        "The tokens Google issued are stored in the Muse vault when Muse-auth is\n"
        "enabled (the daemon refreshes them), otherwise in a 0600 file.\n\n"
        "Returns:\n"
        "    JSON with ok true once connected, status 'pending' while the\n"
        "    consent page is not finished, or an error."
    )
    clear_auth.__name__ = f"clear_{service}_auth"
    clear_auth.__doc__ = (
        f"Disconnect {label} on this machine: delete its stored Google sign-in.\n\n"
        "The other Google connectors stay connected. Nothing is revoked at\n"
        "Google, where one revocation would cancel them all.\n\n"
        "Returns:\n"
        "    Status message."
    )
    return [check_auth, authenticate, clear_auth, finish_auth]

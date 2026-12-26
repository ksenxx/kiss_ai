# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Matrix Agent — channel agent with Matrix protocol tools.

Provides authenticated access to Matrix via matrix-nio. Stores credentials
in ``$KISS_HOME/third_party_agents/matrix/config.json``.

Sign-in works the way the Muse app connects a service when the homeserver
offers the Matrix OAuth 2.0 API (matrix.org and every homeserver backed
by Matrix Authentication Service): ``authenticate_matrix(homeserver_url)``
discovers the authorization server, registers this client dynamically,
and starts the device authorisation grant; the user approves in their own
browser and ``finish_matrix_auth()`` collects the short-lived access token
plus its refresh token, which the backend renews by itself.  Homeservers
without the OAuth API still take a hand-supplied access token.

Usage::

    agent = MatrixAgent()
    agent.run(prompt_template="Send 'Hello!' to #general:matrix.org")
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import hashlib
import json
import logging
import secrets
import sys
import threading
import time
import urllib.parse
import urllib.request
import weakref
from collections.abc import Callable, Coroutine
from itertools import batched
from operator import itemgetter, methodcaller
from pathlib import Path
from typing import Any

import requests

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    dump_bounded,
    save_refreshed_tokens,
)
from kiss.agents.third_party_agents._device_auth import (
    DEVICE_CODE_GRANT,
    FOLLOW_ITS_INSTRUCTIONS,
    ConsentSession,
    DeviceFlowProvider,
    DeviceFlowSession,
    TokenGrant,
    connect_prompt,
    consent_pending,
    consent_required,
)
from kiss.agents.third_party_agents.muse_auth import bounded_http
from kiss.core import guard_proxy
from kiss.core.brand import PRODUCT_NAME
from kiss.core.config import kiss_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.tool_interrupt import call_without_injection

logger = logging.getLogger(__name__)

_MATRIX_DIR = kiss_home() / "third_party_agents" / "matrix"
_config = ChannelConfig(
    _MATRIX_DIR,
    (
        "homeserver_url",
        "access_token",
    ),
)


# Client metadata registered with the homeserver's authorization server
# (Matrix spec, "Client registration").  ``client_uri`` must be https and
# is the common base of every other URI; the client is public
# (``token_endpoint_auth_method: none``) and uses only the device and
# refresh grants, so no redirect URI is registered.
_CLIENT_METADATA: dict[str, Any] = {
    "client_name": PRODUCT_NAME,
    "client_uri": "https://kisssorcar.github.io/",
    "application_type": "native",
    "token_endpoint_auth_method": "none",
    "grant_types": [DEVICE_CODE_GRANT, "refresh_token"],
    "response_types": [],
}
_DEVICE_ID_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_HTTP_TIMEOUT = 30.0
# Refresh this long before the announced expiry so a token about to
# expire mid-request is never used.
_REFRESH_SKEW = 60.0


class MatrixSea(ChannelSea):
    """The ``/matrix`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/matrix help``."""
        return (
            "Sends and reads messages in Matrix rooms through matrix-nio, signing in with the "
            "homeserver's OAuth 2.0 device grant or a hand-supplied access token; use it as "
            'run_agent(agent="matrix", task="...") or the `kiss-matrix` CLI '
            "(`-t <task>` for one task, `--channel <room>` for a poll tick)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Matrix channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + MatrixAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + MatrixAgent.channel_system_prompt


def _discover_oauth(homeserver_url: str) -> dict[str, Any] | None:
    """Fetch the homeserver's OAuth 2.0 authorization server metadata.

    ``GET /_matrix/client/v1/auth_metadata`` (RFC 8414 metadata) tells
    whether the homeserver supports the OAuth 2.0 API and, if so, where
    the registration, device authorization, token and revocation
    endpoints live.

    Args:
        homeserver_url: The homeserver base URL (no trailing slash).

    Returns:
        The metadata dict when the homeserver supports the device
        authorisation grant, or ``None`` when it does not offer the
        OAuth 2.0 API at all (HTTP 404).

    Raises:
        RuntimeError: When the metadata cannot be fetched, is malformed,
            or lacks the device grant / dynamic registration.
    """
    with bounded_http.session_within(_HTTP_TIMEOUT) as session:
        resp = session.get(
            f"{homeserver_url}/_matrix/client/v1/auth_metadata",
            headers={"Accept": "application/json"},
            timeout=_HTTP_TIMEOUT,
            allow_redirects=False,
        )
    if resp.status_code == 404:
        return None
    try:
        data = resp.json() if resp.content else {}
    except ValueError:
        data = {}
    if resp.status_code != 200 or not isinstance(data, dict):
        raise RuntimeError(f"auth metadata request failed (HTTP {resp.status_code})")
    required = ("token_endpoint", "device_authorization_endpoint", "registration_endpoint")
    missing = [key for key in required if not _secure_endpoint(str(data.get(key) or ""))]
    if missing:
        raise RuntimeError(
            "the homeserver's OAuth 2.0 metadata lacks an https "
            + ", ".join(missing)
            + "; pass an access_token instead"
        )
    if DEVICE_CODE_GRANT not in (data.get("grant_types_supported") or []):
        raise RuntimeError(
            "the homeserver's authorization server does not offer the device "
            "authorisation grant; pass an access_token instead"
        )
    # Tokens are only ever POSTed to an https revocation endpoint; an
    # insecure or missing one simply disables revocation on clear.
    if not _secure_endpoint(str(data.get("revocation_endpoint") or "")):
        data["revocation_endpoint"] = ""
    return data


def _secure_endpoint(url: str) -> bool:
    """Return whether *url* may receive tokens: https, or loopback (tests)."""
    from kiss.agents.third_party_agents.muse_auth._common import is_loopback_host

    parts = urllib.parse.urlsplit(url)
    if not parts.hostname:
        return False
    if parts.scheme == "https":
        return True
    return parts.scheme == "http" and is_loopback_host(parts.hostname)


def _register_client(registration_endpoint: str) -> str:
    """Register this client dynamically and return its ``client_id``.

    Args:
        registration_endpoint: The authorization server's registration
            endpoint from the metadata.

    Returns:
        The allocated public client ID.

    Raises:
        RuntimeError: When the server refuses the registration.
    """
    with bounded_http.session_within(_HTTP_TIMEOUT) as session:
        resp = session.post(
            registration_endpoint,
            json=_CLIENT_METADATA,
            headers={"Accept": "application/json"},
            timeout=_HTTP_TIMEOUT,
            allow_redirects=False,
        )
    try:
        data = resp.json() if resp.content else {}
    except ValueError:
        data = {}
    client_id = data.get("client_id") if isinstance(data, dict) else None
    if resp.status_code not in (200, 201) or not client_id:
        code = data.get("error") if isinstance(data, dict) else None
        detail = code if isinstance(code, str) else f"HTTP {resp.status_code}"
        raise RuntimeError(f"client registration refused ({detail})")
    return str(client_id)


def _new_device_id() -> str:
    """Return a fresh 10-character device ID from RFC 3986 unreserved chars."""
    return "".join(secrets.choice(_DEVICE_ID_ALPHABET) for _ in range(10))


def _whoami(homeserver_url: str, access_token: str) -> tuple[dict[str, Any] | None, str]:
    """Validate an access token with a direct ``/account/whoami`` read.

    Args:
        homeserver_url: The homeserver base URL.
        access_token: The token to validate.

    Returns:
        ``(answer, "")`` with the decoded whoami object on success, or
        ``(None, error)`` where *error* never contains the token.
    """
    try:
        with bounded_http.session_within(_HTTP_TIMEOUT) as session:
            resp = session.get(
                f"{homeserver_url}/_matrix/client/v3/account/whoami",
                headers={"Authorization": f"Bearer {access_token}"},
                timeout=_HTTP_TIMEOUT,
                allow_redirects=False,
            )
    except Exception as e:
        return None, f"{type(e).__name__} while validating the token"
    try:
        data = resp.json() if resp.content else {}
    except ValueError:
        data = {}
    if resp.status_code != 200 or not isinstance(data, dict) or not data.get("user_id"):
        code = data.get("errcode") if isinstance(data, dict) else None
        return None, str(code) if isinstance(code, str) else f"HTTP {resp.status_code}"
    return data, ""


def _refresh_grant(cfg: dict[str, str]) -> dict[str, str]:
    """Run the refresh token grant for an OAuth-issued Matrix session.

    Matrix spec, "Refresh token grant": network failures and 5xx answers
    leave the session intact (retry later with the old refresh token);
    a 4xx answer means the session was logged out.

    Args:
        cfg: The stored config with ``token_url``, ``oauth_client_id``
            and ``refresh_token``.

    Returns:
        The config updates (``access_token``, ``refresh_token`` when
        rotated, ``expires_at``), or ``{}`` when the refresh must be
        retried later.

    Raises:
        RuntimeError: When the authorization server rejected the
            refresh token (the session is logged out).
    """
    form = {
        "grant_type": "refresh_token",
        "refresh_token": cfg["refresh_token"],
        "client_id": cfg["oauth_client_id"],
    }
    try:
        with bounded_http.session_within(_HTTP_TIMEOUT) as session:
            resp = session.post(
                cfg["token_url"],
                data=form,
                headers={"Accept": "application/json"},
                timeout=_HTTP_TIMEOUT,
                allow_redirects=False,
            )
    except (requests.RequestException, RuntimeError):  # RuntimeError: no thread for the deadline
        return {}
    if resp.status_code >= 500:
        return {}
    try:
        data = resp.json() if resp.content else {}
    except ValueError:
        data = {}
    if not isinstance(data, dict) or not data.get("access_token") or resp.status_code != 200:
        code = data.get("error") if isinstance(data, dict) else None
        detail = code if isinstance(code, str) else f"HTTP {resp.status_code}"
        raise RuntimeError(
            f"the Matrix session was logged out ({detail}); run authenticate_matrix() again"
        )
    grant = TokenGrant.from_response(data)
    updates = {
        "access_token": grant.access_token,
        "expires_at": str(grant.acquired_at + (grant.expires_in or 3600.0)),
    }
    if grant.refresh_token:
        updates["refresh_token"] = grant.refresh_token
    return updates


def _revoke(cfg: dict[str, str]) -> bool:
    """Revoke an OAuth-issued session (RFC 7009), best effort.

    Args:
        cfg: The stored config with ``revocation_url``, ``access_token``
            and ``oauth_client_id``.

    Returns:
        True when the server confirmed the revocation.
    """
    try:
        with bounded_http.session_within(_HTTP_TIMEOUT) as session:
            resp = session.post(
                cfg["revocation_url"],
                data={
                    "token": cfg["access_token"],
                    "token_type_hint": "access_token",
                    "client_id": cfg.get("oauth_client_id", ""),
                },
                timeout=_HTTP_TIMEOUT,
                allow_redirects=False,
            )
    except Exception:
        return False
    return resp.status_code == 200


def _client_from_config(cfg: dict[str, str]) -> Any:
    """Build a matrix-nio ``AsyncClient`` from a stored config.

    nio's own retry is turned off (``max_limit_exceeded=0``,
    ``max_timeouts=0``): by default it retries a 429 or a failed
    connection forever, so a rate-limited send blocked until
    :meth:`MatrixChannelBackend._run` timed out and kept retrying in the
    background.  A 429 now comes back as nio's error response and a
    failed connection raises; the channel runner's retry owns retries.
    """
    from nio import AsyncClient, AsyncClientConfig

    client = AsyncClient(
        cfg["homeserver_url"],
        config=AsyncClientConfig(max_limit_exceeded=0, max_timeouts=0),
    )
    client.access_token = cfg["access_token"]
    if cfg.get("device_id"):
        client.device_id = cfg["device_id"]
    if cfg.get("user_id"):
        client.user_id = cfg["user_id"]
    return client


def _raise_on_error(resp: Any, action: str) -> Any:
    """Raise ``RuntimeError`` when *resp* is a matrix-nio error response.

    nio reports a refused request (a rate limit, an auth failure, a room
    the bot may not act in) by *returning* an ``ErrorResponse`` rather
    than raising, and a 429 comes back that way at once because
    :func:`_client_from_config` disables nio's internal retry.
    ``send_message`` checks here so the shared ``ChannelRunner`` does not
    count a refused reply as delivered and drop it from its at-least-once
    ledger; the LLM-facing tools check here so they answer ``"ok": false``
    instead of a success that never happened.  A response only exists
    when nio could be imported to build the client, so the import cannot
    fail here.

    Args:
        resp: Response object returned by an ``AsyncClient`` request.
        action: What was attempted (``"send to !room:server"``), for the message.

    Returns:
        *resp* unchanged when it is not an error response.

    Raises:
        RuntimeError: If *resp* is an error response; the message is
            ``"Matrix <action> failed: <status_code> <message>"``, with
            ``unknown`` for a missing status code.
    """
    from nio import ErrorResponse

    if isinstance(resp, ErrorResponse):
        status = resp.status_code or "unknown"
        raise RuntimeError(f"Matrix {action} failed: {status} {resp.message}".rstrip())
    return resp


def _refuses_since_token(resp: Any) -> bool:
    """Return whether a failed sync means the homeserver refused its ``since`` token.

    Homeservers refuse an unknown or malformed token with HTTP 400
    (Synapse: ``M_UNKNOWN`` "Invalid stream token"; Dendrite:
    ``M_INVALID_PARAM``), and the token is the only part of a ``/sync``
    request that changes between ticks.  Any other failure says nothing
    about the token: a rate limit (``M_LIMIT_EXCEEDED``, nio's own test
    for one, even on a 400), a proxy's 408 timeout, an auth or permission
    error, a 5xx.

    Args:
        resp: The error response nio returned for the sync.

    Returns:
        True when re-syncing without the token is the way forward.
    """
    status = getattr(getattr(resp, "transport_response", None), "status", 0)
    return status == 400 and getattr(resp, "status_code", None) != "M_LIMIT_EXCEEDED"


async def _full_sync(client: Any) -> Any:
    """Sync *client* without a ``since`` token and return nio's response.

    nio's ``sync(since=None)`` sends the client's cached ``next_batch``
    (or the store's ``loaded_sync_token``), which is the token the
    homeserver has just refused once the client has synced: both are
    cleared first, on the loop that owns the client.
    """
    client.next_batch = ""
    client.loaded_sync_token = ""
    return await client.sync(timeout=0)


# Most rooms whose history is read in one run (one request each), and the fewest of a room's
# newest events that request asks for: messages share the page with reactions and state events.
_MAX_RECENT_ROOMS = 40
_RECENT_ROOM_EVENTS = 100

type _RoomState = dict[tuple[str, str, str], dict[str, Any]]


async def _room_state(
    client: Any,
    room_id: str,
    event_type: str,
    state_key: str,
    cache: _RoomState,
) -> dict[str, Any]:
    """Return the content of a state event of a room, read once per event.

    Args:
        client: The backend's ``AsyncClient``.
        room_id: The room whose state is read.
        event_type: The event type, e.g. ``"m.room.name"``.
        state_key: The state key: a user id for ``m.room.member``, else ``""``.
        cache: Contents already read, by these three keys; the answer is added to it.

    Returns:
        The event's content; ``{}`` when the room has no such event, and
        the homeserver's error body when it refuses the lookup.
    """
    key = (room_id, event_type, state_key)
    if key not in cache:
        resp = await client.room_get_state_event(room_id, event_type, state_key)
        cache[key] = getattr(resp, "content", {})
    return cache[key]


async def _room_label(client: Any, room_id: str, cache: _RoomState) -> str:
    """Name a room: its name, else its canonical alias, else an empty string.

    Args:
        client: The backend's ``AsyncClient``.
        room_id: The room to name.
        cache: The state already read (see :func:`_room_state`).
    """
    name = await _room_state(client, room_id, "m.room.name", "", cache)
    if name.get("name"):
        return str(name["name"])
    alias = await _room_state(client, room_id, "m.room.canonical_alias", "", cache)
    return str(alias.get("alias") or "")


async def _member_name(client: Any, room_id: str, user_id: str, cache: _RoomState) -> str:
    """Return a member's room-specific display name, falling back to their Matrix id."""
    member = await _room_state(client, room_id, "m.room.member", user_id, cache)
    return str(member.get("displayname") or user_id)


async def _account_id(client: Any) -> str:
    """Look up the account once when a hand-supplied token came without a user id."""
    if not client.user_id:
        _raise_on_error(await client.whoami(), "account lookup")
    return str(client.user_id)


async def _room_events(client: Any, room_id: str, limit: int) -> list[Any]:
    """Read the newest events first, without syncing or acknowledging them."""
    history = await client.room_messages(room_id, limit=limit)
    events: list[Any] = _raise_on_error(history, f"history of {room_id}").chunk
    return events


async def _room_texts(client: Any, room_id: str, limit: int) -> list[Any]:
    """Keep text, emote and notice events from one page shared with non-message events."""
    from nio import RoomMessageFormatted

    events = await _room_events(client, room_id, max(limit, _RECENT_ROOM_EVENTS))
    return [e for e in events if isinstance(e, RoomMessageFormatted) and e.body.strip()]


async def _recent_room_messages(client: Any, since: float, limit: int) -> list[dict[str, Any]]:
    """Read the newest text messages of the rooms the signed-in user has joined.

    ``/joined_rooms`` names the rooms (the first :data:`_MAX_RECENT_ROOMS`
    are read) and one ``/rooms/{roomId}/messages`` request per room
    returns its newest events (as many as *limit*, and
    :data:`_RECENT_ROOM_EVENTS` at least); the API takes no time window,
    so older events are dropped here.  Text, notice and emote messages
    count; membership and other state events, reactions, media,
    redacted and undecryptable events are left out.  The room state
    then names the rooms (:func:`_room_label`) and the senders of the
    newest *limit* messages.  Every request is a ``GET`` and none is a
    ``/sync``, so no sync token moves and no read receipt is sent.

    Args:
        client: The backend's ``AsyncClient``.
        since: Epoch seconds from which messages are wanted.
        limit: Most messages to return.

    Returns:
        ``{"time", "sender", "where", "text", "mine"}`` dicts, newest first.

    Raises:
        RuntimeError: The homeserver refused the room list, a room's
            history or, for a config that stores no user id, the lookup
            of the account the token belongs to (see :func:`_raise_on_error`).
    """
    rooms = _raise_on_error(await client.joined_rooms(), "room list").rooms
    me = await _account_id(client)
    found: list[tuple[int, str, Any]] = []
    for room_id in rooms[:_MAX_RECENT_ROOMS]:
        for event in await _room_texts(client, room_id, limit):
            if event.server_timestamp >= since * 1000:
                found.append((event.server_timestamp, room_id, event))
    found.sort(key=itemgetter(0), reverse=True)
    state: _RoomState = {}
    messages: list[dict[str, Any]] = []
    for timestamp, room_id, event in found[:limit]:
        messages.append(
            {
                "time": timestamp / 1000,
                "sender": await _member_name(client, room_id, event.sender, state),
                "where": await _room_label(client, room_id, state) or "direct message",
                "text": event.body,
                "mine": event.sender == me,
            }
        )
    return messages


async def _room_encrypted(client: Any, room_id: str) -> bool:
    """Only an absent encryption event makes it safe for a token-only client to send text."""
    resp = await client.room_get_state_event(room_id, "m.room.encryption")
    if getattr(resp, "status_code", None) == "M_NOT_FOUND":
        return False
    # nio returns a state event's non-404 errors as its content.
    action = f"encryption check for {room_id}"
    state = _raise_on_error(resp, action).content
    if code := state.get("errcode"):
        raise RuntimeError(f"Matrix {action} failed: {code} {state.get('error', '')}".rstrip())
    return True


async def _chat_room_name(client: Any, room_id: str, peer: str) -> tuple[str, str]:
    """Return the title and kind, using the other members when a room has no name."""
    if peer:
        return await _member_name(client, room_id, peer, {}), "direct"
    if name := await _room_label(client, room_id, {}):
        return name, "channel"
    joined = _raise_on_error(await client.joined_members(room_id), f"member list of {room_id}")
    names = [m.display_name or m.user_id for m in joined.members if m.user_id != client.user_id]
    return ", ".join(names) or room_id, "direct" if len(names) == 1 else "group"


async def _chat_rooms(client: Any, rooms: list[str], limit: int) -> list[dict[str, Any]]:
    """Rank joined rooms by their last event, then look up only the titles needed for chat."""
    me = await _account_id(client)
    direct = await client.list_direct_rooms()
    peers: dict[str, str] = {}
    # An account which has never marked a room direct has no m.direct record.
    if getattr(direct, "status_code", None) != "M_NOT_FOUND":
        by_user = _raise_on_error(direct, "direct room list").rooms
        peers = {room: user for user, ids in by_user.items() for room in ids}

    # /joined_rooms has no activity order. Fetch one event per room in small batches.
    activity: list[tuple[float, str]] = []
    for batch in batched(rooms, 8):
        pages = await asyncio.gather(*(_room_events(client, room, 1) for room in batch))
        for room, events in zip(batch, pages, strict=True):
            timestamp = getattr(events[0], "server_timestamp", 0) if events else 0
            activity.append((timestamp / 1000, room))
    activity.sort(key=itemgetter(0), reverse=True)
    conversations: list[dict[str, Any]] = []
    for when, room in activity:
        if len(conversations) >= limit:
            break
        if await _room_encrypted(client, room):
            continue
        name, kind = await _chat_room_name(client, room, peers.get(room, ""))
        conversations.append(
            {"id": room, "name": name, "kind": kind, "where": me.partition(":")[2], "time": when}
        )
    return conversations


async def _chat_history(client: Any, room_id: str, limit: int) -> list[dict[str, Any]]:
    """Take the newest text events in a room and name their senders in reading order."""
    me = await _account_id(client)
    events = await _room_texts(client, room_id, limit)
    state: _RoomState = {}
    return [
        {
            "id": event.event_id,
            "time": event.server_timestamp / 1000,
            "sender": await _member_name(client, room_id, event.sender, state),
            "text": event.body,
            "mine": event.sender == me,
        }
        for event in reversed(events[:limit])
    ]


async def _chat_sender(client: Any, room_id: str) -> str:
    """Check encryption and resolve the sender before sending so no lookup can fail after it."""
    if await _room_encrypted(client, room_id):
        raise RuntimeError("Use a Matrix client with your encryption keys for this encrypted room.")
    return await _member_name(client, room_id, await _account_id(client), {})


async def _unless_cancelled(
    coro: Coroutine[Any, Any, Any], future: concurrent.futures.Future[Any]
) -> Any:
    """Await *coro*, or close it unstarted if the caller already cancelled *future*.

    This is the task's first step, so nothing runs between the check and
    the start of *coro*: a cancel landing any time before it (even after
    the task was created, when the cancel would queue behind this step)
    keeps *coro* from ever starting.

    Args:
        coro: The coroutine to run.
        future: The caller's handle on its outcome.

    Returns:
        The result of *coro*, or None when it was closed unstarted.
    """
    if future.cancelled():
        coro.close()
        return None
    return await coro


def _start_on_loop(coro: Coroutine[Any, Any, Any], future: concurrent.futures.Future[Any]) -> None:
    """Start *coro* as a task of the running loop, its outcome mirrored into *future*.

    Called on the loop thread by :meth:`MatrixChannelBackend._run`, which
    created *future* before scheduling this call: a caller that gave up
    before the task's first step (a timeout, or a Stop raised while
    scheduling) has cancelled *future*, so *coro* is closed unstarted
    (see :func:`_unless_cancelled`).  A later cancel of *future* cancels
    the task.

    The loop runs this call in the context of the thread that asked for
    it, not in the loop thread's, and the task keeps the context it is
    created in.  So a guest's task (:mod:`kiss.core.user_context`) is
    created inside :func:`kiss.core.guard_proxy.guarded_for_guest`: every
    connection it makes, whatever homeserver the guest named, is to a
    public address, also when the caller itself was not guarded.

    Args:
        coro: The coroutine to run.
        future: The caller's handle on its outcome.
    """
    with guard_proxy.guarded_for_guest():
        task = asyncio.ensure_future(_unless_cancelled(coro, future))
    _callers[task] = future
    task.add_done_callback(functools.partial(_copy_task_outcome, coro, future))
    future.add_done_callback(functools.partial(_cancel_task, task))


def _copy_task_outcome(
    coro: Coroutine[Any, Any, Any],
    future: concurrent.futures.Future[Any],
    task: asyncio.Future[Any],
) -> None:
    """Copy the finished *task*'s result, exception or cancellation into *future*.

    *coro* is closed: a task cancelled before its first step (its loop
    was stopping) never started it.
    """
    coro.close()
    _callers.pop(task, None)
    if task.cancelled():
        future.cancel()
        return
    if not future.set_running_or_notify_cancel():
        return
    exc = task.exception()
    if exc is None:
        future.set_result(task.result())
    else:
        future.set_exception(exc)


def _cancel_task(task: asyncio.Future[Any], future: concurrent.futures.Future[Any]) -> None:
    """Cancel *task* on its loop once the caller cancelled *future* (runs on any thread)."""
    if future.cancelled():
        task.get_loop().call_soon_threadsafe(task.cancel)


# The longest a stopping loop waits for its client to close, and then for
# the requests it cancelled to end: together less than the wait of
# :func:`_retire` for the loop's thread.
_DRAIN_SECONDS = 4.0

# The caller's handle of every request task that has not ended, for the
# loop that stops (:func:`_run_loop`) to settle.
_callers: dict[asyncio.Future[Any], concurrent.futures.Future[Any]] = {}


def _run_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Run *loop* until it is stopped, then end what still runs on it and close it.

    The body of a backend's loop thread.  A request still in flight when
    the loop stops is cancelled, and its caller hears of it at once: not
    after its timeout, and not after the request has cleaned up, which
    may take as long as it likes.  What was scheduled while the loop
    made its last round is run first: the outcome of a request that
    ended in that round goes to its caller, and a request handed over in
    it is started, to be cancelled with the others.  The cancelled
    requests get ``_DRAIN_SECONDS`` to end; the loop is closed then,
    whatever is left on it.
    """
    loop.run_forever()
    deadline = loop.time() + _DRAIN_SECONDS
    while True:
        loop.run_until_complete(asyncio.sleep(0))
        tasks = asyncio.all_tasks(loop)
        for task in tasks:
            caller = _callers.pop(task, None)
            if caller is None:
                task.cancel()
            else:
                caller.cancel()  # which cancels the task (_cancel_task)
        if not tasks or loop.time() >= deadline:
            break
        loop.run_until_complete(asyncio.wait(tasks, timeout=deadline - loop.time()))
    loop.close()


async def _close_and_stop(client: Any) -> None:
    """Close the HTTP session of *client* (``None``: no client) and stop the loop this runs on.

    A close that has not ended after ``_DRAIN_SECONDS`` is left to the
    stopped loop, which cancels it.
    """
    try:
        if client is not None:
            await asyncio.wait([asyncio.ensure_future(client.close())], timeout=_DRAIN_SECONDS)
    finally:
        asyncio.get_running_loop().stop()


def _stop_loop(loop: asyncio.AbstractEventLoop, client: Any) -> None:
    """Have *loop* close *client* and stop; returns at once, on any thread.

    Also the finalizer of the backend the loop belongs to (see
    :meth:`MatrixChannelBackend._ensure_loop`): the tools of a ``/matrix``
    run are dropped without :meth:`MatrixChannelBackend.disconnect`, and
    their loop thread would otherwise run for the rest of the process.
    """
    loop.call_soon_threadsafe(loop.create_task, _close_and_stop(client))


def _retire(taken: tuple[asyncio.AbstractEventLoop, threading.Thread, Any] | None) -> None:
    """Stop a loop taken from its backend, with the client it served, and wait for its thread."""
    if taken is not None:
        loop, thread, client = taken
        _stop_loop(loop, client)
        thread.join(timeout=10)


def _renew(cfg: dict[str, str]) -> dict[str, str] | None:
    """Renew the tokens of the session stored as *cfg*.

    The tokens go only into a config that still holds the refresh token
    the grant was made with (:func:`save_refreshed_tokens`): a clear, a
    new sign-in or the deletion of the account that landed while the
    grant was in flight wins, and the tokens minted for the abandoned
    session are revoked instead of bringing it back.

    Returns:
        The config that is stored now: the session's with its renewed
        tokens, or what a sign-in or another renewal stored meanwhile;
        ``None`` when the renewal must be retried later or no sign-in is
        stored any more.

    Raises:
        RuntimeError: The authorization server logged the session out.
    """
    try:
        updates = _refresh_grant(cfg)
    except RuntimeError:
        # Two backends of the account redeemed the refresh token at once
        # and the server granted the other one: the session lives on
        # under the tokens that one stored.
        stored = _config.load() or {}
        if stored.get("refresh_token") in (None, cfg["refresh_token"]):
            raise
        return stored
    if not updates:
        return None
    saved = save_refreshed_tokens(_config.path, cfg["refresh_token"], updates)
    if saved is not None and saved.get("access_token") == updates["access_token"]:
        return saved
    if cfg.get("revocation_url"):
        _revoke({**cfg, "access_token": updates["access_token"]})
    return saved


def _names_another_session(cfg: dict[str, str], client: Any) -> bool:
    """Return True unless *cfg* names the homeserver, user and device that *client* does.

    A user or device that only one of the two names is another one: a
    client made from a hand-written config that named none is not the
    client of the sign-in that replaced that config.
    """
    return cfg.get("homeserver_url") != client.homeserver or any(
        cfg.get(key, "") != (getattr(client, key) or "") for key in ("user_id", "device_id")
    )


def _renewal_gate() -> Path:
    """Return the lock file on which the renewals of the bound account take turns.

    A file, so that the backends of the account take turns in whichever
    process they run (a gateway beside an agent's tools), and one outside
    the folder of the account, which the deletion of the account removes.
    """
    account = hashlib.sha256(str(_config.path).encode()).hexdigest()[:16]
    return kiss_home() / "locks" / f"matrix-renewal-{account}.lock"


# The gap a limited sync leaves is read from the room's history in pages
# of _GAP_PAGE_EVENTS events: at most _GAP_PAGES of them, in at most
# _GAP_SECONDS, so that a homeserver whose history never ends cannot
# hold a poll (and the tick lock of its gateway) for good.
_GAP_PAGE_EVENTS = 100
_GAP_PAGES = 500
_GAP_SECONDS = 300.0


class MatrixChannelBackend(ToolMethodBackend):
    """Channel backend for Matrix via matrix-nio."""

    def __init__(self) -> None:
        self._client: Any = None
        self._next_batch: str = ""
        self._connection_info: str = ""
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._loop_finalizer: weakref.finalize[..., Any] | None = None
        # Held to make the loop, to hand it a request and to take it
        # away: a request goes to the loop of the backend, never to one
        # that is being stopped, and two first requests make one loop.
        self._loop_lock = threading.Lock()

    def refresh_if_needed(self) -> None:
        """Renew an OAuth-issued access token shortly before it expires.

        No-op for hand-supplied (legacy) tokens, which carry no refresh
        token.  The rotated refresh token is persisted at once so a
        lost answer cannot strand the session.  A token that another
        backend of the account renewed (a gateway beside an agent's
        tools) replaces the one the client holds, which that renewal
        made invalid; a client is never moved to the homeserver, user or
        device of a later sign-in.  The backends of an account, in every
        process that has one, renew one at a time (:func:`_renewal_gate`)
        and look at the stored token after their wait: redeemed by two
        at once, the refresh token was refused to one of them, which
        took that for a logout while the other had not stored its answer
        yet.

        Raises:
            RuntimeError: When the authorization server logged the
                session out (a 4xx refusal).
        """
        with exclusive_file_lock(_renewal_gate()):
            cfg = _config.load() or {}
            # Read once: a sign-out on another thread sets it to None meanwhile.
            client = self._client
            if not cfg.get("refresh_token") or client is None:
                return
            try:
                expires_at = float(cfg.get("expires_at") or 0.0)
            except ValueError:
                expires_at = 0.0
            stored: dict[str, str] | None = cfg
            if time.time() >= expires_at - _REFRESH_SKEW:
                stored = _renew(cfg)
            if stored and not _names_another_session(stored, client):
                client.access_token = stored["access_token"]

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        """Lazily start (and reuse) the persistent background event loop.

        nio's ``AsyncClient`` caches its aiohttp session on the event loop
        of the first request, so every coroutine must run on ONE loop that
        stays alive as long as the client is the backend's: until
        :meth:`disconnect`, or until the backend is dropped without one
        (the finalizer registered here).  The caller holds
        ``_loop_lock`` and calls this through ``call_without_injection``:
        a Stop raised between the thread's start and the recording of
        its loop would leave a loop running that nothing stops.
        """
        if self._loop is None:
            loop = asyncio.new_event_loop()
            thread = threading.Thread(
                target=_run_loop, args=(loop,), name="matrix-loop", daemon=True
            )
            thread.start()
            self._loop = loop
            self._loop_thread = thread
            self._loop_finalizer = weakref.finalize(self, _stop_loop, loop, self._client)
        return self._loop

    def _run(
        self,
        request: Coroutine[Any, Any, Any] | Callable[[Any], Coroutine[Any, Any, Any]],
        timeout: float = 120.0,
    ) -> Any:
        """Run *request* on the persistent background loop and return its result.

        *request* makes the coroutine to run from the backend's client
        (``methodcaller("whoami")``), or is a coroutine that uses no
        client.  The client is read and the coroutine made under
        ``_loop_lock``, with the loop of that client at hand: a coroutine
        made from ``self._client`` before the call was that of a client
        another thread had signed out or replaced meanwhile, and it was
        sent all the same, on the loop of the new client.

        A call that times out (or is stopped) cancels the coroutine, so a
        send the caller reports as failed cannot still deliver later.
        The future exists before the coroutine is handed to the loop, so
        a Stop landing while it is being scheduled cancels it as well
        (see :func:`_start_on_loop`).

        Raises:
            PermissionError: A guest's connection to a local or private
                address was refused; the message says why.
            RuntimeError: The backend has no client, or the loop was
                stopped under the request: another thread signed out,
                signed in anew or disconnected.
        """
        try:
            self.refresh_if_needed()
        except RuntimeError:
            if not callable(request):
                request.close()
            raise
        future: concurrent.futures.Future[Any] = concurrent.futures.Future()
        try:
            with self._loop_lock:
                if callable(request):
                    if self._client is None:
                        raise RuntimeError("Matrix client not connected")
                    request = request(self._client)
                loop = call_without_injection(self._ensure_loop)
                loop.call_soon_threadsafe(_start_on_loop, request, future)
            return future.result(timeout=timeout)
        except concurrent.futures.CancelledError:
            raise RuntimeError("the Matrix client was closed during the request") from None
        except BaseException as e:
            future.cancel()
            # aiohttp reports a connection the guard refused as "Cannot
            # connect to host ... [None]"; the error it was raised from
            # is the sentence that says why.
            if isinstance(e.__cause__, PermissionError) and e.__cause__.errno is None:
                raise e.__cause__ from None
            raise

    def connect(self) -> bool:
        """Authenticate with Matrix using stored config and validate the token."""
        cfg = _config.load()
        if not cfg:  # pragma: no branch
            self._connection_info = "No Matrix config found."
            return False
        try:
            self._use_client(_client_from_config(cfg))
            resp = self._run(methodcaller("whoami"))
            user_id = getattr(resp, "user_id", "")
            if user_id:
                if not self._client.user_id:  # pragma: no branch
                    self._client.user_id = user_id
                self._connection_info = f"Connected to {cfg['homeserver_url']} as {user_id}"
                return True
            self._connection_info = f"Matrix auth failed: {resp}"
        except Exception as e:
            self._connection_info = f"Matrix connection failed: {e}"
        # The caller disconnects only a backend that connected.
        self.disconnect()
        return False

    def disconnect(self) -> None:
        """Close the Matrix client session and stop the background loop.

        The loop closes the session itself, without the token renewal a
        request starts with: a renewal the authorization server refuses
        must not leave the session open.  The client stays the backend's,
        so ``_loop_lock`` is held until its loop has stopped: a request
        of another thread would otherwise start a second loop for the
        client whose session the first one is still closing.
        """
        with self._loop_lock:
            _retire(self._take_loop())

    def _use_client(self, client: Any) -> None:
        """Make *client* the backend's client (``None``: signed out).

        The client it replaces is closed and its loop stopped; *client*
        gets a loop of its own with its first request.  The loop is
        taken from the backend and the client replaced in one step for
        the requests of other threads, and the loop is stopped after it:
        a request started meanwhile is for *client*, on a new loop.
        """
        with self._loop_lock:
            taken = self._take_loop()
            self._client = client
        _retire(taken)

    def _take_loop(self) -> tuple[asyncio.AbstractEventLoop, threading.Thread, Any] | None:
        """Take the loop from the backend, for :func:`_retire`; the caller holds ``_loop_lock``.

        Returns:
            The loop, its thread and the client it served; ``None`` when
            the backend has no loop.
        """
        loop, thread, finalizer = self._loop, self._loop_thread, self._loop_finalizer
        if loop is None or thread is None or finalizer is None:
            return None
        self._loop = self._loop_thread = self._loop_finalizer = None
        finalizer.detach()
        return loop, thread, self._client

    def find_channel(self, name: str) -> str | None:
        """Resolve a room alias (#room:server) to its room ID.

        Args:
            name: Room ID (!room:server) or alias (#room:server).

        Returns:
            The room ID, or ``None`` if *name* is empty or unresolvable.
        """
        if not name:
            return None
        if not name.startswith("#") or not self._client:
            return name
        try:
            resp = self._run(methodcaller("room_resolve_alias", name))
            room_id = getattr(resp, "room_id", "")
            return str(room_id) if room_id else None
        except Exception:
            return None

    def join_channel(self, channel_id: str) -> None:
        """Join a Matrix room."""
        if self._client:  # pragma: no branch
            self._run(methodcaller("join", channel_id))

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll for new Matrix messages via sync.

        The runner's persisted cursor (*oldest*, a ``next_batch`` sync
        token) takes precedence over the in-memory ``_next_batch``,
        which is empty in each fresh cron-tick process — syncing with
        ``since=None`` there would re-deliver recent room timelines on
        every tick.

        When the homeserver refuses a supplied ``since`` token (a 400
        error response other than a rate limit, e.g. a stale or
        invalidated token), the sync is retried ONCE with
        ``since=None``: the runner's nonempty-cursor guard would
        otherwise retain the refused token forever, permanently
        bricking the poll.  Any other failed sync (a 429, a proxy's 408,
        a 401/403, a 5xx), or a failed full-sync retry, makes the tick a transient no-op
        (``([], oldest)``): adopting a fresh cursor then would skip
        every message after the kept one.
        """
        if not self._client:  # pragma: no branch
            return [], oldest
        try:
            from nio import RoomMessageText

            since = oldest if oldest not in ("", "0") else (self._next_batch or None)
            resp = self._run(methodcaller("sync", since=since, timeout=0))
            if not hasattr(resp, "next_batch"):
                if since is None or not _refuses_since_token(resp):
                    return [], oldest
                logger.warning(
                    "Matrix sync rejected since-token %r; retrying with a full sync",
                    since,
                )
                since = None
                resp = self._run(_full_sync)
                if not hasattr(resp, "next_batch"):
                    return [], oldest
            events: list[Any] = []
            if channel_id and hasattr(resp, "rooms"):  # pragma: no branch
                room = resp.rooms.join.get(channel_id)
                if room:  # pragma: no branch
                    events = list(room.timeline.events)
                    if since and room.timeline.limited and room.timeline.prev_batch:
                        gap = self._gap_events(channel_id, room.timeline.prev_batch, since)
                        events = gap + events
            self._next_batch = resp.next_batch
            messages: dict[str, dict[str, Any]] = {}  # by event id: a page boundary repeats
            for event in events:
                if isinstance(event, RoomMessageText):  # pragma: no branch
                    messages[event.event_id] = {
                        "ts": str(event.server_timestamp),
                        "user": event.sender,
                        "text": event.body,
                        "event_id": event.event_id,
                    }
            return list(messages.values()), self._next_batch
        except Exception:
            return [], oldest

    def _gap_events(self, room_id: str, start: str, end: str) -> list[Any]:
        """Read the events of *room_id* between the sync tokens *end* and *start*, oldest first.

        A sync that has more new events of a room than it sends marks the
        room's timeline ``limited``.  The events between the previous
        sync position (*end*) and the first event it did send (*start*,
        the timeline's ``prev_batch``) are read here from the room's
        history, newest page first, to the last page: the cursor moves
        past the whole gap, so the part of it left unread would never be
        delivered.  The last page is the one that names no further page
        (an empty page may name one) or, on an older homeserver, names
        itself.  A first sync is limited on purpose and reads no
        history.

        Raises:
            RuntimeError: The homeserver refused a page, named a page it
                had served before (a history that turns back is not at
                its end), or the gap has more pages than ``_GAP_PAGES``
                or takes longer than ``_GAP_SECONDS``; the caller keeps
                its cursor, so the next poll reads the gap again.
        """
        events: list[Any] = []
        asked: set[str] = set()
        deadline = time.monotonic() + _GAP_SECONDS
        while start:
            if start in asked or len(asked) == _GAP_PAGES or time.monotonic() > deadline:
                raise RuntimeError(
                    f"history of {room_id}: no end of the gap after {len(asked)} pages"
                )
            asked.add(start)
            page = _raise_on_error(
                self._run(
                    methodcaller(
                        "room_messages", room_id, start=start, end=end, limit=_GAP_PAGE_EVENTS
                    )
                ),
                f"history of {room_id}",
            )
            events.extend(page.chunk)
            if page.end == start:
                break
            start = page.end
        events.reverse()
        return events

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a Matrix text message.

        Raises:
            RuntimeError: If no client is connected, or if the homeserver
                rejects the send (nio returns an error response such as
                ``RoomSendError`` instead of raising; a 429 included, since
                the client disables nio's internal retry), so the channel
                runner's at-least-once delivery ledger does not count the
                reply as delivered and can redeliver it.
        """
        if not self._client:
            raise RuntimeError("Matrix client not connected")
        self._room_send(channel_id, "m.text", text)

    def _room_send(self, room_id: str, msgtype: str, text: str) -> Any:
        """Send *text* to *room_id* as an ``m.room.message`` of *msgtype*.

        Returns:
            nio's ``RoomSendResponse``.

        Raises:
            RuntimeError: If the homeserver refused the send (see
                :func:`_raise_on_error`).
        """
        resp = self._run(
            methodcaller(
                "room_send",
                room_id,
                message_type="m.room.message",
                content={"msgtype": msgtype, "body": text},
            )
        )
        return _raise_on_error(resp, f"send to {room_id}")

    def send_typing(self, channel_id: str, thread_ts: str = "") -> None:
        """Send a Hermes-style typing indicator to a Matrix room.

        Issues ``PUT /_matrix/client/v3/rooms/{roomId}/typing/{userId}``
        with body ``{"typing": true, "timeout": 15000}`` against the
        backend's configured homeserver, authenticating with the stored
        access token. Best-effort: any transport or server error is
        logged and swallowed, never raised. If the backend has no client
        or no stored user id, this returns without doing anything.

        Args:
            channel_id: Matrix room ID (!room:server) to show typing in.
            thread_ts: Unused; present for channel-backend signature parity.
        """
        del thread_ts
        client = self._client
        if client is None:
            return
        user_id = str(getattr(client, "user_id", "") or "")
        if not user_id:
            return
        try:
            homeserver = str(getattr(client, "homeserver", "") or "").rstrip("/")
            access_token = str(getattr(client, "access_token", "") or "")
            url = (
                f"{homeserver}/_matrix/client/v3/rooms/"
                f"{urllib.parse.quote(channel_id, safe='')}/typing/"
                f"{urllib.parse.quote(user_id, safe='')}"
            )
            body = json.dumps({"typing": True, "timeout": 15000}).encode("utf-8")
            request = urllib.request.Request(
                url,
                data=body,
                method="PUT",
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(request, timeout=10):
                pass
        except Exception as e:
            logging.getLogger(__name__).debug("Matrix typing indicator failed: %s", e)

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Check if message is from the bot."""
        if self._client and hasattr(self._client, "user_id"):  # pragma: no branch
            return bool(msg.get("user", "") == self._client.user_id)
        return False

    def recent_messages(self, since: float, limit: int) -> list[dict[str, Any]]:
        """List the newest text messages of the rooms the signed-in user has joined.

        Reads only, through the room history rather than ``/sync``: the
        poller's sync token (``next_batch``) stays where it is and
        nothing is marked as read (see :func:`_recent_room_messages`).

        Args:
            since: Epoch seconds from which messages are wanted.
            limit: Most messages to return.

        Returns:
            ``{"time", "sender", "where", "text", "mine"}`` dicts (see
            :mod:`kiss.agents.third_party_agents.recent_messages`).

        Raises:
            RuntimeError: No client is connected (no sign-in is stored,
                or matrix-nio is not installed), or the homeserver
                refused a request.
        """
        if not self._client:
            raise RuntimeError("Matrix client not connected")
        messages: list[dict[str, Any]] = self._run(
            functools.partial(_recent_room_messages, since=since, limit=limit)
        )
        return messages

    def chat_conversations(self, limit: int) -> list[dict[str, Any]]:
        """List up to *limit* joined, unencrypted rooms, most recently active first.

        Each conversation has the room id, name, kind, the account's Matrix
        server (``where``) and the latest event time in epoch seconds, or
        zero for an empty room. No sync or read receipt is sent.

        Raises:
            RuntimeError: The homeserver refused a room or account lookup.
        """
        rooms = self._joined_rooms()
        conversations: list[dict[str, Any]] = self._run(
            functools.partial(_chat_rooms, rooms=rooms, limit=limit)
        )
        return conversations

    def chat_messages(self, conversation: str, limit: int) -> list[dict[str, Any]]:
        """Read the newest *limit* text messages in room *conversation*, oldest first.

        Each message has the event id, time in epoch seconds, sender, text
        and whether it is the user's own. Reading history does not advance
        a sync token or mark anything as read.

        Raises:
            RuntimeError: The homeserver refused the account or history lookup.
        """
        messages: list[dict[str, Any]] = self._run(
            functools.partial(_chat_history, room_id=conversation, limit=limit)
        )
        return messages

    def chat_send(self, conversation: str, text: str) -> dict[str, Any] | None:
        """Send *text* once to room *conversation* as the signed-in Matrix user.

        Return the message as in :meth:`chat_messages`. Matrix confirms
        the event id but gives no timestamp, so the time is zero.

        Raises:
            RuntimeError: The room is encrypted or the homeserver refused a request.
        """
        sender = self._run(functools.partial(_chat_sender, room_id=conversation))
        sent = self._room_send(conversation, "m.text", text)
        return {"id": sent.event_id, "time": 0.0, "sender": sender, "text": text, "mine": True}

    def _joined_rooms(self) -> list[str]:
        """Return the ids of the joined rooms.

        Raises:
            RuntimeError: The homeserver refused the request.
        """
        resp = _raise_on_error(self._run(methodcaller("joined_rooms")), "room list")
        return list(getattr(resp, "rooms", []))

    def list_rooms(self) -> str:
        """List joined Matrix rooms.

        Returns:
            JSON string with room list (id, name, topic).
        """
        if not self._client:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not connected"})
        try:
            return dump_bounded({"ok": True, "rooms": [{"id": r} for r in self._joined_rooms()]})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def join_room(self, room_id_or_alias: str) -> str:
        """Join a Matrix room.

        Args:
            room_id_or_alias: Room ID (!room:server.org) or alias (#room:server.org).

        Returns:
            JSON string with ok status and room id.
        """
        if not self._client:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not connected"})
        try:
            resp = _raise_on_error(
                self._run(methodcaller("join", room_id_or_alias)), f"join of {room_id_or_alias}"
            )
            return json.dumps({"ok": True, "room_id": getattr(resp, "room_id", room_id_or_alias)})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def leave_room(self, room_id: str) -> str:
        """Leave a Matrix room.

        Args:
            room_id: Room ID to leave.

        Returns:
            JSON string with ok status.
        """
        if not self._client:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not connected"})
        try:
            _raise_on_error(self._run(methodcaller("room_leave", room_id)), f"leave of {room_id}")
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_text_message(self, room_id: str, text: str) -> str:
        """Send a text message to a Matrix room.

        Args:
            room_id: Room ID.
            text: Message text.

        Returns:
            JSON string with ok status and event id.
        """
        if not self._client:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not connected"})
        try:
            resp = self._room_send(room_id, "m.text", text)
            return json.dumps({"ok": True, "event_id": getattr(resp, "event_id", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_notice(self, room_id: str, text: str) -> str:
        """Send a notice (bot message) to a Matrix room.

        Args:
            room_id: Room ID.
            text: Notice text.

        Returns:
            JSON string with ok status and event id.
        """
        if not self._client:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not connected"})
        try:
            resp = self._room_send(room_id, "m.notice", text)
            return json.dumps({"ok": True, "event_id": getattr(resp, "event_id", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_room_members(self, room_id: str) -> str:
        """Get members of a Matrix room.

        Args:
            room_id: Room ID.

        Returns:
            JSON string with member list.
        """
        if not self._client:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not connected"})
        try:
            resp = _raise_on_error(
                self._run(methodcaller("joined_members", room_id)), f"member list of {room_id}"
            )
            members = [
                {"user_id": m.user_id, "display_name": m.display_name or ""}
                for m in getattr(resp, "members", [])
            ]
            return dump_bounded({"ok": True, "members": members})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def invite_user(self, room_id: str, user_id: str) -> str:
        """Invite a user to a Matrix room.

        Args:
            room_id: Room ID.
            user_id: User ID to invite (@user:server.org).

        Returns:
            JSON string with ok status.
        """
        if not self._client:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not connected"})
        try:
            _raise_on_error(
                self._run(methodcaller("room_invite", room_id, user_id)),
                f"invite of {user_id} to {room_id}",
            )
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def kick_user(self, room_id: str, user_id: str, reason: str = "") -> str:
        """Kick a user from a Matrix room.

        Args:
            room_id: Room ID.
            user_id: User ID to kick.
            reason: Optional reason for kick.

        Returns:
            JSON string with ok status.
        """
        if not self._client:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not connected"})
        try:
            _raise_on_error(
                self._run(methodcaller("room_kick", room_id, user_id, reason=reason)),
                f"kick of {user_id} from {room_id}",
            )
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def create_room(
        self,
        name: str = "",
        topic: str = "",
        is_public: bool = False,
        alias: str = "",
    ) -> str:
        """Create a new Matrix room.

        Args:
            name: Room display name.
            topic: Room topic.
            is_public: Whether the room is publicly joinable. Default: False.
            alias: Optional local alias (without server part).

        Returns:
            JSON string with room id.
        """
        if not self._client:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not connected"})
        try:
            from nio import RoomVisibility

            created = methodcaller(
                "room_create",
                name=name,
                topic=topic,
                is_direct=False,
                visibility=RoomVisibility.public if is_public else RoomVisibility.private,
                alias=alias or None,
            )
            resp = _raise_on_error(self._run(created), "room creation")
            return json.dumps({"ok": True, "room_id": getattr(resp, "room_id", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_profile(self, user_id: str) -> str:
        """Get a Matrix user's profile.

        Args:
            user_id: User ID (@user:server.org).

        Returns:
            JSON string with display name and avatar.
        """
        if not self._client:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not connected"})
        try:
            resp = _raise_on_error(
                self._run(methodcaller("get_profile", user_id)), f"profile lookup of {user_id}"
            )
            return json.dumps(
                {
                    "ok": True,
                    "display_name": getattr(resp, "displayname", ""),
                    "avatar_url": getattr(resp, "avatar_url", ""),
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class MatrixAgent(BaseChannelAgent):
    """Channel agent with Matrix protocol tools."""

    channel_system_prompt = connect_prompt(
        "matrix",
        "Matrix",
        "authenticate_matrix(homeserver_url=...) without an access_token",
        "It works on homeservers with the Matrix OAuth 2.0 API (matrix.org and any "
        "server backed by Matrix Authentication Service); the tool says so when the "
        "homeserver lacks it, in which case the user may hand you an access token for "
        "authenticate_matrix(homeserver_url=..., access_token=...).",
    ).lstrip()

    def __init__(self) -> None:
        super().__init__("Matrix Agent")
        self._backend = MatrixChannelBackend()
        cfg = _config.load()
        if cfg:  # pragma: no branch
            try:
                self._backend._client = _client_from_config(cfg)
            except Exception:
                pass

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        return self._backend._client is not None

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_matrix_auth() -> str:
            """Check if Matrix credentials are configured and valid.

            Returns:
                Authentication status or instructions.
            """
            if agent._backend._client is None:  # pragma: no branch
                return (
                    "Not authenticated with Matrix. Call "
                    "authenticate_matrix(homeserver_url=...) (e.g. https://matrix.org) "
                    "to sign in the way the Muse app connects: it opens a sign-in page "
                    f"where the access is approved; {FOLLOW_ITS_INSTRUCTIONS}; then call "
                    "finish_matrix_auth(). Never ask for the user's Matrix password or "
                    "2FA code. Only when the homeserver lacks the OAuth 2.0 API (the "
                    "tool says so) may the user hand you an access token (Element > All "
                    "Settings > Help & About > 'Access Token') for "
                    "authenticate_matrix(homeserver_url=..., access_token=...)."
                )
            try:
                # Counted on the room list itself: the text ``list_rooms``
                # returns is shortened to what a tool result holds.
                return json.dumps({"ok": True, "room_count": len(agent._backend._joined_rooms())})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_matrix(
            homeserver_url: str,
            access_token: str = "",
            device_id: str = "",
            user_id: str = "",
        ) -> str:
            """Connect Matrix by browser sign-in or with an access token.

            Without ``access_token`` this uses the homeserver's OAuth 2.0
            API: the authorization server is discovered, this client is
            registered as a public client, and the device authorisation
            grant starts.  The answer is ``consent_required`` with a
            verification URL (and code) and ``instructions`` saying who
            completes the page: you, when it opened in the user's own
            Chrome or in the Browser tab, else the user (ask_user_question);
            then call finish_matrix_auth().  With ``access_token`` the token is
            stored directly (needed for homeservers without the OAuth
            2.0 API).

            Args:
                homeserver_url: Matrix homeserver URL (e.g. "https://matrix.org").
                access_token: Optional access token from Element or the login API.
                device_id: Optional device ID (browser sign-in allocates one).
                user_id: Optional user ID (@user:server.org).

            Returns:
                A consent_required JSON answer, an authentication result,
                or an error message.
            """
            from kiss.agents.third_party_agents.muse_auth._common import valid_http_url

            homeserver_url = homeserver_url.strip().rstrip("/")
            if not homeserver_url:  # pragma: no branch
                return "homeserver_url cannot be empty."
            if not valid_http_url(homeserver_url):
                return json.dumps(
                    {"ok": False, "error": f"{homeserver_url!r} is not a valid http(s):// URL."}
                )
            if access_token.strip():
                # A hand-supplied token supersedes any browser sign-in
                # still pending.
                ConsentSession.cancel_active("matrix")
                try:
                    cfg = {
                        "homeserver_url": homeserver_url,
                        "access_token": access_token.strip(),
                        "device_id": device_id.strip(),
                        "user_id": user_id.strip(),
                    }
                    agent._backend._use_client(_client_from_config(cfg))
                    _config.save(cfg)
                    return json.dumps(
                        {
                            "ok": True,
                            "message": "Matrix credentials saved.",
                            "homeserver": homeserver_url,
                        }
                    )
                except Exception as e:
                    return json.dumps({"ok": False, "error": str(e)})
            try:
                metadata = _discover_oauth(homeserver_url)
                if metadata is None:
                    return json.dumps(
                        {
                            "ok": False,
                            "error": f"{homeserver_url} does not offer the Matrix OAuth 2.0 "
                            "API, so there is no browser sign-in. Ask the user for an "
                            "access token (Element > All Settings > Help & About > "
                            "'Access Token') and call authenticate_matrix(homeserver_url"
                            "=..., access_token=...).",
                        }
                    )
                # Matrix spec: a new client registration at the start
                # of each authorisation flow (servers de-duplicate
                # identical metadata).
                client_id = _register_client(str(metadata["registration_endpoint"]))
                new_device_id = device_id.strip() or _new_device_id()
                session = DeviceFlowSession(
                    "matrix",
                    DeviceFlowProvider(
                        device_url=str(metadata["device_authorization_endpoint"]),
                        token_url=str(metadata["token_endpoint"]),
                    ),
                    client_id,
                    f"urn:matrix:client:api:* urn:matrix:client:device:{new_device_id}",
                )
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})
            session.options = {
                "homeserver_url": homeserver_url,
                "device_id": new_device_id,
                "revocation_url": str(metadata.get("revocation_endpoint") or ""),
            }
            session.register()
            return json.dumps(consent_required("matrix", "Matrix", session))

        def finish_matrix_auth() -> str:
            """Complete a browser sign-in started by authenticate_matrix().

            Call once the sign-in is approved (by you in the user's
            Chrome or in the Browser tab, else when the user reports it);
            the access token is validated with ``/account/whoami`` and
            stored together with its refresh token, which the agent uses
            to renew the short-lived access token by itself.

            Returns:
                The authentication result, a pending status while the
                user has not approved yet, or an error message.
            """
            session, status = ConsentSession.finish("matrix")
            if status == "pending":
                return json.dumps(consent_pending())
            if not isinstance(session, DeviceFlowSession) or session.result is None:
                return json.dumps({"ok": False, "error": f"Matrix sign-in failed: {status}"})
            grant = TokenGrant.from_session(session)
            if not grant.refresh_token:
                return json.dumps(
                    {
                        "ok": False,
                        "error": "The homeserver issued no refresh token; its short-lived "
                        "access token could not be kept alive. Sign in again.",
                    }
                )
            homeserver_url = str(session.options["homeserver_url"])
            who, error = _whoami(homeserver_url, grant.access_token)
            if who is None:
                return json.dumps(
                    {"ok": False, "error": f"the homeserver rejected the new token: {error}"}
                )
            cfg = {
                "homeserver_url": homeserver_url,
                "access_token": grant.access_token,
                "device_id": str(who.get("device_id") or session.options["device_id"]),
                "user_id": str(who["user_id"]),
                "refresh_token": grant.refresh_token,
                "expires_at": str(grant.acquired_at + (grant.expires_in or 3600.0)),
                "token_url": session.provider.token_url,
                "oauth_client_id": session.client_id,
                "revocation_url": str(session.options["revocation_url"]),
            }
            try:
                _config.save(cfg)
            except Exception as e:
                return json.dumps({"ok": False, "error": f"failed to store the session: {e}"})
            answer: dict[str, Any] = {
                "ok": True,
                "message": "Matrix connected.",
                "homeserver": homeserver_url,
                "user_id": cfg["user_id"],
                "device_id": cfg["device_id"],
            }
            try:
                agent._backend._use_client(_client_from_config(cfg))
            except ImportError:
                # matrix-nio is an optional dependency; the session is
                # stored and picked up once it is installed.
                answer["warning"] = (
                    "matrix-nio is not installed (pip install matrix-nio); the "
                    "session is stored and will be used once it is available."
                )
            return json.dumps(answer)

        def clear_matrix_auth() -> str:
            """Clear the stored Matrix credentials.

            An OAuth-issued session is revoked on the authorization
            server first (RFC 7009), so the device disappears from the
            user's session list.

            Returns:
                Status message.
            """
            ConsentSession.cancel_active("matrix")
            cfg = _config.load() or {}
            revoked = bool(cfg.get("revocation_url") and cfg.get("refresh_token")) and _revoke(cfg)
            _config.clear()
            agent._backend._use_client(None)
            if revoked:
                return "Matrix authentication cleared; the session was revoked."
            return "Matrix authentication cleared."

        return [check_matrix_auth, authenticate_matrix, finish_matrix_auth, clear_matrix_auth]


def _make_backend() -> MatrixChannelBackend:
    """Create a backend for channel poll mode; the caller's ``connect()`` builds its client."""
    if not _config.load():
        print("Not authenticated. Run: kiss-matrix -t 'authenticate'")
        sys.exit(1)
    return MatrixChannelBackend()


def main() -> None:
    """Run the MatrixAgent from the command line with chat persistence."""
    channel_main(
        MatrixAgent,
        "kiss-matrix",
        channel_name="Matrix",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

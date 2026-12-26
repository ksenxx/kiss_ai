# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Slack Agent — channel agent with Slack API tools.

Provides authenticated access to a Slack workspace with multi-turn
chat-session persistence.  The user connects by signing in to Slack in
their own browser and clicking Allow on the KISS-owned Slack app
(OAuth 2.0 authorization code + PKCE with a loopback redirect, no
client secret).  Slack only grants USER scopes to a localhost redirect,
so the agent acts with a rotating user token (``xoxp-``, about 12
hours) plus a refresh token.  In Muse-auth mode (the default) the pair
lives in the Muse vault and the daemon refreshes it; in legacy mode it
is stored in ``$KISS_HOME/third_party_agents/slack/<workspace>/token.json``
and refreshed in-process.  The agent exposes a focused set of Slack
Web API tools for messaging, channels, users, reactions, and search.

Usage::

    agent = SlackAgent()
    agent.run(prompt_template="List all public channels in my workspace")
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from operator import itemgetter
from pathlib import Path
from typing import Any

import requests
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.sorcar.channel_workspace import active_workspace, use_workspace
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ToolMethodBackend,
    channel_main,
    clear_json_config,
    config_file_lock,
    dump_bounded,
    forgetting_channel_state,
    load_json_config,
    save_json_config,
    save_refreshed_tokens,
    state_changes,
    write_private_file,
)
from kiss.agents.third_party_agents._device_auth import (
    FOLLOW_ITS_INSTRUCTIONS,
    ConsentSession,
    LoopbackPkceSession,
    PkceProvider,
    TokenGrant,
    connect_prompt,
    consent_pending,
    consent_required,
)
from kiss.agents.third_party_agents._oauth_apps import (
    LOOPBACK_REDIRECT_URI,
    missing_client_id_error,
    oauth_client_id,
)
from kiss.agents.third_party_agents.muse_auth.client import MuseAuthError
from kiss.core import guest
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

# The channel's name: the gateway's state files are in a folder named for it.
_CHANNEL_NAME = "Slack"


class SlackSea(ChannelSea):
    """The ``/slack`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/slack help``."""
        return (
            "Messages, channels, users, reactions and search in a Slack workspace the user "
            "authorizes once in the browser (OAuth user token, refreshed automatically); use it "
            "with `run_agent(agent=\"slack\", task=...)` or the `kiss-slack -t \"<task>\"` CLI "
            "(`kiss-slack --channel <channel>` polls a channel and answers new messages, "
            "`--workspace <name>` selects among several signed-in workspaces)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Slack channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the token
        persisted under ``$KISS_HOME`` and returns its authentication and
        backend tools.  The workspace is the one the run entered
        (:func:`~kiss.agents.sorcar.channel_workspace.active_workspace`:
        the ``KISS_CHANNEL_WORKSPACE`` environment variable the launcher
        sets while the owner's task runs, a guest's own choice for a
        guest's), defaulting to ``"default"``.
        """
        return tools + SlackAgent(workspace=active_workspace())._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + SlackAgent.channel_system_prompt


def _call_with_retry(fn: Any, what: str, *, backoff: float = 1.0) -> Any:
    """Call a Slack API function, retrying transient network errors.

    Retries up to 3 times on ``OSError`` (e.g. SSL handshake timeouts,
    connection resets) or ``MuseAuthError`` (Muse-mode boundary
    transport failures, which replace urllib's ``OSError`` family)
    with exponential backoff.  Sentinel policy denials are ordinary
    Slack API error responses, not transport errors, so they are never
    retried here.

    Args:
        fn: Zero-argument callable performing the API request.
        what: Human-readable label for the warning log (e.g.
            ``"messages"`` or ``"thread replies"``).
        backoff: Base of the sleep between attempts, in seconds; attempt
            ``n`` sleeps ``backoff * 2**n``.

    Returns:
        The API response.

    Raises:
        OSError: When all 3 attempts fail.
        MuseAuthError: When all 3 attempts fail at the Muse boundary.
    """
    last_err: OSError | MuseAuthError | None = None
    for attempt in range(3):  # pragma: no branch
        try:
            return fn()
        except (OSError, MuseAuthError) as e:
            last_err = e
            if attempt < 2:  # pragma: no branch
                logger.warning(
                    "Network error polling %s (attempt %d/3): %s", what, attempt + 1, e
                )
                time.sleep(backoff * 2**attempt)
    raise last_err  # type: ignore[misc]


def _advance_cursor(messages: list[dict[str, Any]], oldest: str) -> str:
    """Return the poll cursor advanced past the newest message.

    Args:
        messages: Polled messages (each with a ``ts`` field).
        oldest: The current cursor.

    Returns:
        One microsecond past the newest message timestamp at or after
        *oldest*, or *oldest* unchanged when no message is newer.  It is
        the earliest timestamp a later message can have, so the next
        poll asks for it inclusively.
    """
    new_oldest = oldest
    for msg in messages:  # pragma: no branch
        ts = _slack_ts(msg)
        if ts >= float(new_oldest):  # pragma: no branch
            new_oldest = f"{ts + 0.000001:.6f}"
    return new_oldest


def _slack_ts(message: dict[str, Any]) -> float:
    """Return the timestamp of a Slack *message* as a number (0 when it has none)."""
    return float(message.get("ts", "0"))


def _history_page(client: WebClient, **kwargs: Any) -> Any:
    """Fetch one ``conversations.history`` page, retrying transient network errors."""
    return _call_with_retry(partial(client.conversations_history, **kwargs), "messages")


def _replies_page(client: WebClient, **kwargs: Any) -> Any:
    """Fetch one ``conversations.replies`` page, retrying transient network errors."""
    return _call_with_retry(partial(client.conversations_replies, **kwargs), "thread replies")


def _pages(call: Callable[..., Any], **kwargs: Any) -> Iterator[Any]:
    """Yield every page of a cursor-paginated Slack listing.

    Args:
        call: The Web API method, called once per page.
        **kwargs: Its arguments; ``cursor`` is added from the second page on.

    Yields:
        Each response, until one names no next cursor.

    Raises:
        RuntimeError: When Slack names a cursor it has named before: the
            listing makes no progress and would never end.
    """
    seen: set[str] = set()
    while True:
        resp = call(**kwargs)
        yield resp
        cursor = (resp.get("response_metadata") or {}).get("next_cursor", "")
        if not cursor:
            return
        if cursor in seen:
            raise RuntimeError(f"Slack pagination repeats the cursor {cursor!r}")
        seen.add(cursor)
        kwargs["cursor"] = cursor


def _goes_on(page: Any) -> bool:
    """Whether a Slack *page* says another follows it: by ``has_more`` or by naming a cursor."""
    return bool(page.get("has_more") or (page.get("response_metadata") or {}).get("next_cursor"))


def _conversation_label(channel: dict[str, Any]) -> str:
    """Name the conversation of a search match: ``#name``, a direct message or a group chat.

    Args:
        channel: The ``channel`` object of a ``search.messages`` match.
    """
    if channel.get("is_im"):
        return "direct message"
    if channel.get("is_mpim"):
        return "group chat"
    return f"#{channel.get('name', '')}"


def _conversation_time(channel: dict[str, Any]) -> float:
    """Use the latest message's timestamp, else Slack's millisecond update time, if given."""
    return _slack_ts(channel.get("latest") or {}) or float(channel.get("updated") or 0) / 1000


def _channel_event(message: dict[str, Any]) -> bool:
    """Whether a Slack message describes a join, leave or other change to the conversation."""
    return str(message.get("subtype", "")).startswith(("channel_", "group_"))


def _chat_message(message: dict[str, Any], sender: str, mine: bool) -> dict[str, Any]:
    """Keep Slack's exact timestamp as the message id as well as its time in seconds."""
    return {
        "id": message.get("ts", ""),
        "time": _slack_ts(message),
        "sender": sender,
        "text": message.get("text") or "",
        "mine": mine,
    }


def _searched_messages(
    client: WebClient, me: str, since: float, limit: int
) -> list[dict[str, Any]]:
    """Search the newest messages of every conversation a user token can see.

    One ``search.messages`` call covers the user's public and private
    channels, group chats and direct messages.  Slack's ``after:`` takes
    a day in the user's time zone, so the search starts two days before
    *since*; the caller drops what is older
    (:func:`kiss.agents.third_party_agents.recent_messages.channel_messages`).

    Args:
        client: The Web API client of a user token.
        me: The user's Slack id.
        since: Epoch seconds from which messages are wanted.
        limit: Most messages to return (Slack serves 100 per call).

    Returns:
        ``{"time", "sender", "where", "text", "mine"}`` dicts, newest first.
    """
    day = time.strftime("%Y-%m-%d", time.gmtime(since - 2 * 86400))
    resp = _call_with_retry(
        partial(
            client.search_messages,
            query=f"after:{day}",
            count=min(limit, 100),
            sort="timestamp",
            sort_dir="desc",
        ),
        "recent messages",
    )
    matches: list[dict[str, Any]] = (resp.get("messages") or {}).get("matches") or []
    return [
        {
            "time": float(match.get("ts") or 0.0),
            "sender": match.get("username") or match.get("user") or "",
            "where": _conversation_label(match.get("channel") or {}),
            "text": match.get("text") or "",
            "mine": match.get("user") == me,
        }
        for match in matches
    ]


# Most conversations a bot token's history is read from in one run (one request each).
_MAX_HISTORY_CONVERSATIONS = 40

# Most pages a gateway poll reads to reach its cursor: the next polls read on in a larger backlog.
_MAX_HISTORY_PAGES = 100

# Fewest messages asked of each conversation: a gateway bot answers one request with
# several messages of its own, which must not push the request off the page.
_MIN_HISTORY_PAGE = 200

# Slack's errors for a history it refuses for that conversation alone: since the conversation
# was listed, the bot left it or it was deleted.
_CONVERSATION_GONE = ("not_in_channel", "channel_not_found")


def _history_messages(
    client: WebClient, me: str, since: float, limit: int
) -> list[dict[str, Any]]:
    """Read the newest messages of the conversations a bot token is in.

    ``users.conversations`` names them (channels the bot was invited to,
    group chats, direct messages with the bot; the first
    :data:`_MAX_HISTORY_CONVERSATIONS`), ``conversations.history`` reads
    each since *since* (one page: the newest :data:`_MIN_HISTORY_PAGE`
    messages at least), and ``users.info`` names the senders of the
    messages returned.  A conversation whose history Slack refuses for
    that conversation alone (:data:`_CONVERSATION_GONE`) is skipped; any
    other refusal raises.  Joins, leaves and renames are left out.  Other
    people's newest messages take *limit* first; the bot's own, of
    which a gateway chat holds several per request, fill what is left.

    Args:
        client: The Web API client of a bot token.
        me: The bot's Slack user id.
        since: Epoch seconds from which messages are wanted.
        limit: Most messages to return (Slack serves 999 of a
            conversation per call).

    Returns:
        ``{"time", "sender", "where", "text", "mine"}`` dicts, newest first.
    """
    conversations: list[dict[str, Any]] = client.users_conversations(
        types="public_channel,private_channel,mpim,im",
        exclude_archived=True,
        limit=_MAX_HISTORY_CONVERSATIONS,
    ).get("channels", [])
    found: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for conversation in conversations:
        try:
            history = _call_with_retry(
                partial(
                    client.conversations_history,
                    channel=conversation["id"],
                    oldest=f"{since:.6f}",
                    limit=min(max(limit, _MIN_HISTORY_PAGE), 999),
                ),
                "recent messages",
            )
        except SlackApiError as e:
            if e.response.get("error") not in _CONVERSATION_GONE:
                raise
            continue
        for msg in history.get("messages", []):
            if not _channel_event(msg):
                found.append((float(msg.get("ts") or 0.0), conversation, msg))
    found.sort(key=itemgetter(0), reverse=True)
    others = [entry for entry in found if entry[2].get("user", "") != me][:limit]
    own = [entry for entry in found if entry[2].get("user", "") == me][: limit - len(others)]
    names: dict[str, str] = {}
    return [
        {
            "time": ts,
            "sender": _user_name(client, msg.get("user", ""), names) or msg.get("username", ""),
            "where": _conversation_label(conversation),
            "text": msg.get("text") or "",
            "mine": msg.get("user", "") == me,
        }
        for ts, conversation, msg in sorted(others + own, key=itemgetter(0), reverse=True)
    ]


def _user_name(client: WebClient, user: str, names: dict[str, str]) -> str:
    """Return the name of the Slack user with id *user*.

    Args:
        client: The Web API client.
        user: A user id; ``""`` for a message no user wrote (an integration's).
        names: Names already looked up, by id; the answer is added to it.

    Returns:
        The user's real name, else the handle, else the id when Slack
        does not tell; ``""`` for no user.
    """
    if user and user not in names:
        try:
            info = client.users_info(user=user).get("user") or {}
            names[user] = info.get("real_name") or info.get("name") or user
        except SlackApiError:
            names[user] = user
    return names.get(user, "")


def _slack_dir() -> Path:
    """Return the Slack token directory, ``$KISS_HOME/third_party_agents/slack``.

    Resolved lazily on every call (like ``ChannelConfig.path``) so a
    ``KISS_HOME`` set after import, or a process that re-executes this
    module as a SEA, never reads the developer's real tokens.
    """
    return kiss_home() / "third_party_agents" / "slack"


# User-token scopes the Slack tools need.  Slack grants only user
# scopes to a localhost redirect, so the KISS app requests these as
# ``user_scope`` and the agent acts as the signed-in user.
_USER_SCOPES = ",".join(
    [
        "chat:write",  # chat.postMessage / update / delete
        "channels:read",  # conversations.list / info
        "channels:history",  # conversations.history / replies
        "channels:write",  # conversations.join / create / invite / setTopic
        "groups:read",
        "groups:history",
        "groups:write",
        "im:read",
        "im:history",
        "mpim:read",
        "mpim:history",
        "users:read",  # users.list / info
        "users:read.email",  # email field of users.info
        "reactions:write",  # reactions.add
        "search:read",  # search.messages
        "files:write",  # files_upload_v2
    ]
)

# Refresh a legacy-mode access token this many seconds before it expires.
_REFRESH_MARGIN = 300.0


def _slack_base() -> str:
    """Return the Slack origin used for sign-in and API calls.

    Returns:
        ``$KISS_SLACK_BASE_URL`` without a trailing slash (tests point it
        at a local server), else ``https://slack.com``.
    """
    return (os.environ.get("KISS_SLACK_BASE_URL", "").strip() or "https://slack.com").rstrip("/")


def _token_url() -> str:
    """Return Slack's ``oauth.v2.access`` endpoint (code exchange and refresh)."""
    return f"{_slack_base()}/api/oauth.v2.access"


def _token_path(workspace: str = "default") -> Path:
    """Return the path to the stored Slack token file for a workspace.

    Args:
        workspace: Workspace identifier used to key the token storage.
            Defaults to ``"default"``.

    Returns:
        Path to ``$KISS_HOME/third_party_agents/slack/{workspace}/token.json``.

    Raises:
        ValueError: A guest (:mod:`kiss.core.guest`) named a workspace
            that is not one folder name: the path would leave the
            guest's own Slack folder for another user's token.
    """
    if guest.active() and (workspace in ("", ".", "..") or Path(workspace).name != workspace):
        raise ValueError(f"{workspace!r} is not a Slack workspace name: use one folder name")
    return _slack_dir() / workspace / "token.json"


def _migrate_legacy_token() -> None:
    """Migrate a legacy token file to the workspace-keyed path.

    Moves ``$KISS_HOME/third_party_agents/slack/token.json`` to
    ``$KISS_HOME/third_party_agents/slack/default/token.json`` if the legacy file
    exists and the new location does not.  The move is made under the
    lock of the new file, which its writers take: of two readers one
    moves the file and the other finds it moved, and a token saved
    meanwhile is not replaced by the legacy one.
    """
    legacy = _slack_dir() / "token.json"
    if not legacy.is_file():
        return
    dest = _token_path("default")
    with config_file_lock(dest):  # makes the folder of ``dest``
        if legacy.is_file() and not dest.exists():
            legacy.rename(dest)


def _load_config(workspace: str = "default") -> dict[str, str] | None:
    """Load a workspace's stored Slack token file.

    Args:
        workspace: Workspace identifier. Defaults to ``"default"``.

    Returns:
        The stored dict (``access_token`` plus, for a rotating token,
        ``refresh_token``, ``expires_at`` and ``client_id``), or None
        when missing or invalid.
    """
    if workspace == "default":
        _migrate_legacy_token()
    return load_json_config(_token_path(workspace), ("access_token",))


def _save_token(
    token: str,
    workspace: str = "default",
    refresh_token: str = "",
    expires_at: float = 0.0,
    client_id: str = "",
) -> None:
    """Save a Slack token to disk with restricted permissions.

    Args:
        token: The access token string (e.g. ``xoxp-...``).
        workspace: Workspace identifier. Defaults to ``"default"``.
        refresh_token: Refresh token of a rotating token, or ``""``.
        expires_at: Wall-clock expiry of *token* (0 when it never expires).
        client_id: Public client ID the refresh grant is sent with.
    """
    cfg = {"access_token": token.strip()}
    if refresh_token:
        cfg.update(refresh_token=refresh_token, expires_at=str(expires_at), client_id=client_id)
    save_json_config(_token_path(workspace), cfg)


def _refresh_legacy_token(workspace: str, cfg: dict[str, str]) -> dict[str, str]:
    """Rotate a legacy-mode token with the refresh-token grant and save it.

    A guest's request reads nothing of the daemon's environment: the
    proxy named there is the owner's, with the owner's login for it.

    Slack may answer after the workspace was removed
    (:func:`_remove_workspace`) or signed in anew.  The new token is
    saved only over the one it was rotated from
    (:func:`~kiss.agents.third_party_agents._channel_agent_utils.save_refreshed_tokens`),
    so it does not bring a removed workspace back.

    Args:
        workspace: Workspace identifier.
        cfg: The stored token dict (must carry ``refresh_token``).

    Returns:
        The token dict as it is stored now: the updated one, or the
        one another refresh or sign-in stored meanwhile.

    Raises:
        SlackApiError: When Slack refuses the refresh or is unreachable,
            or the workspace was signed out meanwhile.
    """
    form = {
        "grant_type": "refresh_token",
        "refresh_token": cfg["refresh_token"],
        "client_id": cfg.get("client_id", ""),
    }
    try:
        with requests.Session() as session:
            session.trust_env = not guest.active()
            data = session.post(_token_url(), data=form, timeout=30).json()
    except (requests.RequestException, ValueError) as e:
        raise SlackApiError(f"Slack token refresh failed: {type(e).__name__}", None) from None
    if not isinstance(data, dict) or not data.get("ok") or not data.get("access_token"):
        error = data.get("error", "") if isinstance(data, dict) else ""
        raise SlackApiError(f"Slack token refresh failed: {error or 'no token'}", None)
    grant = TokenGrant.from_response(data)
    tokens = {
        "access_token": grant.access_token,
        "refresh_token": grant.refresh_token or cfg["refresh_token"],
        "expires_at": str(grant.acquired_at + (grant.expires_in or 3600.0)),
    }
    stored = save_refreshed_tokens(_token_path(workspace), cfg["refresh_token"], tokens)
    if stored is None:
        raise SlackApiError(
            f"Slack token refresh failed: workspace {workspace!r} was signed out meanwhile", None
        )
    return stored


class _RefreshingWebClient(WebClient):
    """Legacy-mode WebClient that rotates its user token before it expires."""

    def __init__(self, workspace: str, cfg: dict[str, str], base_url: str) -> None:
        super().__init__(token=cfg["access_token"], base_url=base_url, retry_handlers=[])
        self._workspace = workspace
        self._cfg = cfg
        self._refresh_lock = threading.Lock()

    def api_call(self, *args: Any, **kwargs: Any) -> Any:
        """Refresh the token when it is about to expire, then call Slack.

        Args:
            *args: Positional arguments of :meth:`WebClient.api_call`.
            **kwargs: Keyword arguments of :meth:`WebClient.api_call`.

        Returns:
            The Slack response.
        """
        with self._refresh_lock:
            expires_at = float(self._cfg.get("expires_at") or 0)
            if self._cfg.get("refresh_token") and expires_at - _REFRESH_MARGIN < time.time():
                # Another client (or process) may have rotated the token
                # already: a consumed refresh token is refused, so start
                # from what is on disk.
                stored = _load_config(self._workspace) or self._cfg
                if float(stored.get("expires_at") or 0) - _REFRESH_MARGIN < time.time():
                    stored = _refresh_legacy_token(self._workspace, stored)
                self._cfg = stored
                self.token = self._cfg["access_token"]
        return super().api_call(*args, **kwargs)


def _api_base() -> str:
    """Return the Slack Web API base URL (``<origin>/api/``)."""
    return f"{_slack_base()}/api/"


def _legacy_client(workspace: str, base_url: str = "") -> WebClient | None:
    """Build a legacy-mode client from the workspace's token file.

    Args:
        workspace: Workspace identifier.
        base_url: Slack Web API base URL; ``""`` means :func:`_api_base`.

    Returns:
        A client that refreshes a rotating token in-process, or None
        when no token is stored.
    """
    cfg = _load_config(workspace)
    if cfg is None:
        return None
    return _RefreshingWebClient(workspace, cfg, base_url or _api_base())


def _muse_service(workspace: str = "default") -> str:
    """Return the Muse vault service name for a Slack workspace.

    The default workspace enrolls as ``slack``; other workspaces get a
    deterministic ``slack-<slug>-<hash>`` name.  The 64-bit digest of
    the exact workspace label disambiguates workspaces whose names
    collide after lowercasing/sanitizing (a 32-bit digest admits
    practical birthday collisions that would hand one workspace the
    other's token).

    Args:
        workspace: Workspace identifier used to key the token storage.

    Returns:
        A valid Muse service name.
    """
    if workspace == "default":
        return "slack"
    slug = re.sub(r"[^a-z0-9_-]", "-", workspace.lower())[:40]
    digest = hashlib.sha256(workspace.encode()).hexdigest()[:16]
    return f"slack-{slug}-{digest}"


def _legacy_vault_credential(cfg: dict[str, str]) -> dict[str, Any]:
    """Map a token file onto the Muse vault credential it migrates to.

    Args:
        cfg: The stored token dict.

    Returns:
        An ``oauth2_refresh_token`` credential for a rotating token
        (the daemon keeps refreshing it), else a plain ``bearer``.
    """
    if not cfg.get("refresh_token"):
        return {"kind": "bearer", "token": cfg["access_token"]}
    return {
        "kind": "oauth2_refresh_token",
        "token_url": _token_url(),
        "client_id": cfg.get("client_id", ""),
        "access_token": cfg["access_token"],
        "refresh_token": cfg["refresh_token"],
        "expires_at": float(cfg.get("expires_at") or 0),
    }


def _muse_web_client(workspace: str, base_url: str = "") -> WebClient | None:
    """Build a Muse-boundary WebClient for *workspace*.

    Vault-first: mints a surrogate for the workspace's enrolled
    credential, migrating a legacy on-disk token into the vault when no
    enrollment exists yet.  The returned client only ever holds the
    surrogate; the daemon swaps in (and refreshes) the real token at
    the network boundary.

    Args:
        workspace: Workspace identifier used to key the token storage.
        base_url: Slack Web API base URL; ``""`` means :func:`_api_base`
            (tests point this at an emulated API).

    Returns:
        A connected-capable client, or None when neither the vault nor
        the legacy token file has a credential.
    """
    from kiss.agents.third_party_agents.muse_auth.client import (
        mint_surrogate,
        store_credentials,
        vault_has_credentials,
    )
    from kiss.agents.third_party_agents.muse_auth.slack_transport import MuseWebClient

    service = _muse_service(workspace)
    handle = mint_surrogate(service)
    if handle is None:
        # One-time migration: the token file is only read when the
        # vault has no enrollment yet, and deleted once enrolled.  The
        # removal of the workspace comes before the read or after the
        # enrollment (``state_changes``): a token read before it is
        # never enrolled after it.
        with state_changes():
            cfg = _load_config(workspace)
            if cfg is None or vault_has_credentials(service):
                return None
            store_credentials(service, _legacy_vault_credential(cfg), [])
            handle = mint_surrogate(service)
            if handle is None:
                return None
            _clear_token(workspace)
    return MuseWebClient(service, handle.token, base_url=base_url or _api_base())


class _SignIn(LoopbackPkceSession):
    """A browser sign-in and the generation of its workspace's sign-in that it started."""

    generation = ""


def _generation_path(workspace: str) -> Path:
    """Return the file naming the latest change of *workspace*'s stored sign-in.

    It sits beside the workspace's folder, not in it, so its lock file
    outlives a removal of the workspace (:func:`_remove_workspace`).
    The removal changes it and deletes it at its end, under that lock:
    no file is no sign-in's generation either.

    Args:
        workspace: Workspace identifier (checked as :func:`_token_path` does).
    """
    folder = _token_path(workspace).parent
    return folder.with_name(f"{folder.name}.sign_in")


@contextlib.contextmanager
def _workspace_change(workspace: str, started: str | None = None) -> Iterator[str]:
    """Serialize one change of *workspace*'s stored sign-in, in any thread or process.

    A browser sign-in that starts, one that is stored, a clear and a
    removal of the workspace each run whole under the lock of the
    workspace's generation file and write a new generation into it.  So
    a sign-in that is past its handoff when a clear, a removal or a
    newer sign-in comes finds another generation than the one it
    started and is not stored: it would bring back what the user
    cleared, or replace the sign-in the user started last.  No request
    to Slack is made under the lock.

    Args:
        workspace: Workspace identifier.
        started: The generation a browser sign-in started at; ``None``
            for a change that needs no such check.

    Yields:
        The new generation.

    Raises:
        RuntimeError: When the generation is no longer *started*.
    """
    path = _generation_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    with config_file_lock(path):
        try:
            current = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            current = ""
        if started is not None and current != started:
            raise RuntimeError(
                "the Slack sign-in was cleared or replaced meanwhile; "
                "run authenticate_slack again"
            )
        generation = secrets.token_hex(8)
        write_private_file(path, generation)
        yield generation


def _clear_token(workspace: str = "default") -> None:
    """Delete the stored Slack token for a workspace.

    Args:
        workspace: Workspace identifier. Defaults to ``"default"``.
    """
    clear_json_config(_token_path(workspace))


def _make_client(workspace: str, base_url: str = "") -> WebClient | None:
    """Build the Slack client for *workspace* in the active auth mode.

    Args:
        workspace: Workspace identifier.
        base_url: Slack Web API base URL; ``""`` means :func:`_api_base`.

    Returns:
        A Muse-boundary client (Muse-auth mode) or an in-process
        refreshing client (legacy mode), or None when no credential is
        stored.
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

    if muse_auth_enabled():
        return _muse_web_client(workspace, base_url)
    return _legacy_client(workspace, base_url)


class SlackChannelBackend(ToolMethodBackend):
    """Slack channel backend.

    Provides channel monitoring and message sending for the channel
    poller and interactive agent.
    """

    def __init__(self, workspace: str = "default") -> None:
        self._client_obj: WebClient | None = None
        self._lazy_muse: bool = False
        self._wire_lock = threading.Lock()
        self._bot_user_id: str = ""
        self._connection_info: str = ""
        self._workspace = workspace
        self._api_base_url: str = _api_base()

    def _wire_deferred(self) -> None:
        """Build the client :class:`SlackAgent` deferred, once, before the first request.

        The agent sets ``_lazy_muse`` instead of building the client at
        construction, so building it for its tool list (``sea lint``,
        ``sea docs``, run start) touches no daemon.  Concurrent first
        requests wait on the lock and share the one client (and its
        vault surrogate); with no credential the client stays None and
        no request leaves.
        """
        if self._client_obj is not None or not self._lazy_muse:
            return
        with self._wire_lock:
            if self._client_obj is None:
                self._client_obj = _make_client(self._workspace, self._api_base_url)

    @property
    def _client(self) -> WebClient | None:
        """The Slack Web API client, built on first use when deferred; None without a credential."""
        self._wire_deferred()
        return self._client_obj

    @_client.setter
    def _client(self, client: WebClient | None) -> None:
        self._client_obj = client

    def connect(self) -> bool:
        """Authenticate with Slack using the stored user token.

        Uses the workspace set at construction time to load the
        appropriate credential (see :func:`_make_client`).  In Muse-auth
        mode (the default) the real token lives in the Muse vault; this
        process only holds a surrogate and every Web API call is
        executed at the daemon boundary.

        Returns:
            True on success, False on failure.
        """
        client = _make_client(self._workspace, self._api_base_url)
        if client is None:
            self._connection_info = (
                f"No Slack credential for workspace {self._workspace!r}. Sign in first: "
                f"kiss-slack --workspace {self._workspace} -t 'authenticate'"
            )
            return False
        self._client = client
        try:
            auth = self._client.auth_test()
            self._bot_user_id = auth.get("user_id", "")
            self._connection_info = (
                f"Authenticated as {auth.get('user', '')} in {auth.get('team', '')}"
            )
            return True
        except SlackApiError as e:
            self._connection_info = f"Slack auth failed: {e}"
            return False

    def find_channel(self, name: str) -> str | None:
        """Find a Slack channel ID by name or ID.

        A *name* that is already a Slack conversation ID (``C…``, ``G…``
        or ``D…``, e.g. ``C0AKYSNLB7W``) is verified via
        ``conversations.info`` and returned directly, so private channels
        and DMs — which name lookup cannot list without extra scopes — can
        be addressed by ID.  If verification fails the value is treated as
        a plain name and the public and private channel lists visible to
        the token are searched.

        Args:
            name: Channel name without '#', or a conversation ID.

        Returns:
            Channel ID string, or None if not found.
        """
        assert self._client is not None
        if re.fullmatch(r"[CGD][A-Z0-9]{8,}", name):
            try:
                self._client.conversations_info(channel=name)
                return name
            except SlackApiError:
                pass
        for resp in _pages(
            self._client.conversations_list, types="public_channel,private_channel", limit=200
        ):
            for ch in resp.get("channels", []):
                if ch.get("name") == name:
                    return str(ch["id"])
        return None

    def find_user(self, username: str) -> str | None:
        """Find a Slack user ID by display name or username.

        A *username* that is already a Slack user ID (``U…`` or ``W…``)
        is returned unchanged, avoiding a full ``users.list``
        pagination (rate-limited on large workspaces).

        Args:
            username: Slack username (without @), or a user ID.

        Returns:
            User ID string, or None if not found.
        """
        assert self._client is not None
        if re.fullmatch(r"[UW][A-Z0-9]{7,}", username):
            return username
        for resp in _pages(self._client.users_list, limit=200):
            for u in resp.get("members", []):
                name_match = u.get("name") == username
                real_match = str(u.get("real_name", "")).lower() == username.lower()
                if name_match or real_match:
                    return str(u["id"])
        return None

    def join_channel(self, channel_id: str) -> None:
        """Join a Slack channel (bot needs to be a member to read/post).

        Args:
            channel_id: Channel ID to join.
        """
        assert self._client is not None
        try:
            self._client.conversations_join(channel=channel_id)
        except SlackApiError:
            pass

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll a Slack channel for new messages.

        Slack serves the history newest first, a page at a time.  From
        the initial cursor ``"0"`` the first page is the answer: the
        recent messages of the channel.  From a later cursor the pages
        down to it are read, each one below the oldest message of the
        page before, and the *oldest* ``limit`` messages are returned
        with a cursor just past them, so a backlog of more than one
        batch is handed on in order by the next polls instead of being
        skipped.

        A backlog of more than ``_MAX_HISTORY_PAGES`` pages is not read
        to its end by one poll.  That poll returns no message and the
        cursor ``"<cursor>/<timestamp>"``: the timestamp below which it
        has not read yet.  The next polls read on from there down to the
        cursor, hand on what is below the timestamp, oldest first, and
        then start again from above it: nothing is skipped and nothing
        is handed on before an older message.

        Each page is retried up to 3 times on transient network errors
        (e.g. SSL handshake timeouts, connection resets) with
        exponential backoff.

        Args:
            channel_id: Channel ID to poll.
            oldest: A cursor this method returned, or ``"0"``: only
                messages at or after its timestamp are returned.
            limit: Maximum number of messages to return.

        Returns:
            Tuple of (messages sorted oldest-first, updated cursor).
        """
        client = self._client
        assert client is not None
        since, _, below = oldest.partition("/")
        asked: dict[str, Any] = {
            "channel": channel_id,
            "oldest": since,
            "inclusive": True,
            "limit": limit,
        }
        if below:
            asked["latest"] = below
        messages: list[dict[str, Any]] = []
        for _ in range(_MAX_HISTORY_PAGES):
            page = _history_page(client, **asked)
            rows = page.get("messages", [])
            messages += rows
            if float(since) <= 0 or not rows or not _goes_on(page):
                break
            asked["latest"] = f"{min(map(_slack_ts, rows)) - 0.000001:.6f}"
        else:
            logger.warning(
                "More than %d pages of unread Slack messages in %s: the next poll reads on",
                _MAX_HISTORY_PAGES,
                channel_id,
            )
            return [], f"{since}/{asked['latest']}"
        messages.sort(key=_slack_ts)
        batch = messages[:limit]
        if not below:
            return batch, _advance_cursor(batch, since)
        if len(messages) > limit:
            return batch, f"{_advance_cursor(batch, since)}/{below}"
        # Nothing is left below the timestamp: the next poll starts just above it.
        return batch, f"{float(below) + 0.000001:.6f}"

    def poll_thread_messages(
        self, channel_id: str, thread_ts: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll a Slack thread for new replies since *oldest*.

        Used by the poller to detect user replies within active threads.
        The parent message itself is excluded from the results.  Slack
        serves a thread oldest first, a page at a time, and a page may
        hold fewer messages than were asked for: the pages are followed
        until ``limit`` replies are read or Slack says none follows, so
        only the end of the thread makes the result shorter than
        ``limit``.  A page that says more follow (``has_more``) without
        naming the next one is continued just after its last reply.

        Each page is retried up to 3 times on transient network errors
        with exponential backoff (same strategy as ``poll_messages``).

        Args:
            channel_id: Channel ID containing the thread.
            thread_ts: Timestamp of the parent message (thread root).
            oldest: Only return messages at or after this timestamp (a
                cursor this method returned, or ``"0"``).
            limit: Maximum number of messages to return.

        Returns:
            Tuple of (reply messages sorted oldest-first, updated oldest
            timestamp).

        Raises:
            RuntimeError: When Slack names a page it has named before,
                or says more replies follow a page that holds none.
        """
        client = self._client
        assert client is not None
        replies: list[dict[str, Any]] = []
        since = oldest
        while True:
            pages = _pages(
                partial(_replies_page, client),
                channel=channel_id,
                ts=thread_ts,
                oldest=since,
                inclusive=True,
                limit=limit,
            )
            page: dict[str, Any] = {}
            rows: list[dict[str, Any]] = []
            for page in pages:
                rows = [m for m in page.get("messages", []) if m.get("ts") != thread_ts]
                replies += rows
                if len(replies) >= limit:
                    break
            if len(replies) >= limit or not page.get("has_more"):
                break
            if not rows:
                raise RuntimeError("Slack says a thread goes on after a page without a reply")
            since = f"{max(map(_slack_ts, rows)) + 0.000001:.6f}"
        replies.sort(key=_slack_ts)
        del replies[limit:]
        return replies, _advance_cursor(replies, oldest)

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a message to a Slack channel, optionally in a thread.

        Args:
            channel_id: Channel ID to post to.
            text: Message text (supports Slack mrkdwn formatting).
            thread_ts: If non-empty, reply in this thread.
        """
        assert self._client is not None
        kwargs: dict[str, Any] = {"channel": channel_id, "text": text}
        if thread_ts:
            kwargs["thread_ts"] = thread_ts
        self._client.chat_postMessage(**kwargs)

    def disconnect(self) -> None:
        """Release Slack backend state before stop or reconnect."""
        self._client = None
        self._bot_user_id = ""

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Check if a message was sent by the bot itself.

        Args:
            msg: Message dict from poll_messages.

        Returns:
            True if the message is from the bot.
        """
        return bool(msg.get("bot_id")) or msg.get("user", "") == self._bot_user_id

    def strip_bot_mention(self, text: str) -> str:
        """Remove bot mention markers from message text.

        Args:
            text: Raw message text.

        Returns:
            Cleaned text with bot mentions removed.
        """
        if self._bot_user_id:
            return text.replace(f"<@{self._bot_user_id}>", "").strip()
        return text

    def recent_messages(self, since: float, limit: int) -> list[dict[str, Any]]:
        """List the newest messages of the conversations the signed-in identity is in.

        Reads only: nothing is marked as read.  A user token searches
        all of the user's conversations in one call
        (:func:`_searched_messages`); a bot token, which Slack does not
        let search, reads the history of each conversation the bot is
        in (:func:`_history_messages`).

        Args:
            since: Epoch seconds from which messages are wanted.
            limit: Most messages to return.

        Returns:
            ``{"time", "sender", "where", "text", "mine"}`` dicts (see
            :mod:`kiss.agents.third_party_agents.recent_messages`).

        Raises:
            RuntimeError: No Slack credential is stored.
            SlackApiError: Slack refused a request (a conversation that
                a bot may no longer read is skipped instead).
        """
        client = self._client
        if client is None:
            raise RuntimeError("no Slack credential is stored")
        auth = client.auth_test()
        me = auth.get("user_id", "")
        if auth.get("bot_id"):
            return _history_messages(client, me, since, limit)
        return _searched_messages(client, me, since, limit)

    @contextmanager
    def _chat_client(self) -> Iterator[tuple[WebClient, str, str]]:
        """Yield the client, Slack user id and team; report refusals without HTTP details."""
        client = self._client
        if client is None:
            raise RuntimeError("no Slack credential is stored")
        try:
            auth = client.auth_test()
            yield client, auth.get("user_id", ""), auth.get("team", "")
        except SlackApiError as exc:
            error = exc.response.get("error") or "request failed"
            raise RuntimeError(f"Slack said: {error}") from exc

    def chat_conversations(self, limit: int) -> list[dict[str, Any]]:
        """List the signed-in user's channels, group chats and direct messages.

        Args:
            limit: Most conversations to return across all pages.

        Returns:
            Conversation ids, names, kinds, workspace and activity times, newest first.

        Raises:
            RuntimeError: No credential is stored or Slack refused the listing.
        """
        with self._chat_client() as (client, _, team):
            pages = _pages(
                client.users_conversations,
                types="public_channel,private_channel,mpim,im",
                exclude_archived=True,
                limit=200,
            )
            channels = [ch for page in pages for ch in page.get("channels", [])]
            channels.sort(key=_conversation_time, reverse=True)
            names: dict[str, str] = {}
            rows = []
            for ch in channels[:limit]:
                name = _conversation_label(ch)
                if ch.get("is_im"):
                    kind = "direct"
                    name = _user_name(client, ch.get("user", ""), names) or name
                elif ch.get("is_mpim"):
                    kind = "group"
                    name = ch.get("name") or name
                else:
                    kind = "channel"
                rows.append(
                    {
                        "id": ch["id"],
                        "name": name,
                        "kind": kind,
                        "where": team,
                        "time": _conversation_time(ch),
                    }
                )
            return rows

    def chat_messages(self, conversation: str, limit: int) -> list[dict[str, Any]]:
        """Read the newest messages without marking them read or advancing the poller.

        Args:
            conversation: Slack conversation id from :meth:`chat_conversations`.
            limit: Most text messages to return.

        Returns:
            Messages with sender names and whether the signed-in user wrote them, oldest first.

        Raises:
            RuntimeError: No credential is stored or Slack refused the history.
        """
        with self._chat_client() as (client, me, _):
            messages: list[dict[str, Any]] = []
            for page in _pages(
                partial(_history_page, client), channel=conversation, limit=min(limit, 999)
            ):
                messages.extend(
                    msg
                    for msg in page.get("messages", [])
                    if msg.get("text") and not _channel_event(msg)
                )
                if len(messages) >= limit:
                    break
            names: dict[str, str] = {}
            rows = []
            for msg in sorted(messages[:limit], key=_slack_ts):
                user = msg.get("user", "")
                sender = _user_name(client, user, names) or msg.get("username", "")
                rows.append(_chat_message(msg, sender, user == me))
            return rows

    def chat_send(self, conversation: str, text: str) -> dict[str, Any] | None:
        """Post one message as the signed-in user, without retrying the write.

        Args:
            conversation: Slack conversation id from :meth:`chat_conversations`.
            text: Message to send.

        Returns:
            The message as in :meth:`chat_messages`, or None if Slack gave no timestamp.

        Raises:
            RuntimeError: No credential is stored or Slack refused the post.
        """
        with self._chat_client() as (client, me, _):
            sender = _user_name(client, me, {})
            sent = client.chat_postMessage(channel=conversation, text=text)
            message = {"ts": sent.get("ts"), "text": text, **(sent.get("message") or {})}
            if not message.get("ts"):
                return None
            return _chat_message(message, sender, True)

    def list_channels(
        self, types: str = "public_channel", limit: int = 200, cursor: str = ""
    ) -> str:
        """List channels in the Slack workspace.

        Args:
            types: Comma-separated channel types. Options:
                public_channel, private_channel, mpim, im.
                Default: "public_channel".
            limit: Maximum number of channels to return (1-1000).
                Default: 200.
            cursor: Pagination cursor for next page of results.
                Pass the value from the previous response's
                response_metadata.next_cursor.

        Returns:
            JSON string with channel list (id, name, purpose, num_members)
            and pagination cursor.
        """
        assert self._client is not None
        try:
            kwargs: dict[str, Any] = {"types": types, "limit": min(limit, 1000)}
            if cursor:  # pragma: no branch
                kwargs["cursor"] = cursor
            resp = self._client.conversations_list(**kwargs)
            raw_channels: list[dict[str, Any]] = resp.get("channels", [])
            channels = [
                {
                    "id": ch["id"],
                    "name": ch.get("name", ""),
                    "is_private": ch.get("is_private", False),
                    "purpose": ch.get("purpose", {}).get("value", ""),
                    "num_members": ch.get("num_members", 0),
                }
                for ch in raw_channels
            ]
            result: dict[str, Any] = {"ok": True, "channels": channels}
            next_cursor = (resp.get("response_metadata") or {}).get("next_cursor", "")
            if next_cursor:  # pragma: no branch
                result["next_cursor"] = next_cursor
            return dump_bounded(result)
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def read_messages(
        self,
        channel: str,
        limit: int = 20,
        cursor: str = "",
        oldest: str = "",
        newest: str = "",
    ) -> str:
        """Read messages from a Slack channel.

        Args:
            channel: Channel ID (e.g. "C01234567").
            limit: Number of messages to return (1-1000). Default: 20.
            cursor: Pagination cursor for next page.
            oldest: Only messages after this Unix timestamp.
            newest: Only messages before this Unix timestamp.

        Returns:
            JSON string with messages (user, text, ts, thread_ts)
            and pagination cursor.
        """
        assert self._client is not None
        try:
            kwargs: dict[str, Any] = {"channel": channel, "limit": min(limit, 1000)}
            if cursor:  # pragma: no branch
                kwargs["cursor"] = cursor
            if oldest:  # pragma: no branch
                kwargs["oldest"] = oldest
            if newest:  # pragma: no branch
                kwargs["latest"] = newest
            resp = self._client.conversations_history(**kwargs)
            raw_msgs: list[dict[str, Any]] = resp.get("messages", [])
            messages = [
                {
                    "user": msg.get("user", ""),
                    "text": msg.get("text", ""),
                    "ts": msg.get("ts", ""),
                    "thread_ts": msg.get("thread_ts", ""),
                    "reply_count": msg.get("reply_count", 0),
                }
                for msg in raw_msgs
            ]
            result: dict[str, Any] = {"ok": True, "messages": messages}
            next_cursor = (resp.get("response_metadata") or {}).get("next_cursor", "")
            if next_cursor:  # pragma: no branch
                result["next_cursor"] = next_cursor
            return dump_bounded(result)
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def read_thread(self, channel: str, thread_ts: str, limit: int = 50, cursor: str = "") -> str:
        """Read replies in a message thread.

        Args:
            channel: Channel ID where the thread lives.
            thread_ts: Timestamp of the parent message.
            limit: Number of replies to return (1-1000). Default: 50.
            cursor: Pagination cursor for next page.

        Returns:
            JSON string with thread messages and pagination cursor.
        """
        assert self._client is not None
        try:
            kwargs: dict[str, Any] = {
                "channel": channel,
                "ts": thread_ts,
                "limit": min(limit, 1000),
            }
            if cursor:  # pragma: no branch
                kwargs["cursor"] = cursor
            resp = self._client.conversations_replies(**kwargs)
            raw_msgs: list[dict[str, Any]] = resp.get("messages", [])
            messages = [
                {
                    "user": msg.get("user", ""),
                    "text": msg.get("text", ""),
                    "ts": msg.get("ts", ""),
                }
                for msg in raw_msgs
            ]
            result: dict[str, Any] = {"ok": True, "messages": messages}
            next_cursor = (resp.get("response_metadata") or {}).get("next_cursor", "")
            if next_cursor:  # pragma: no branch
                result["next_cursor"] = next_cursor
            return dump_bounded(result)
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def post_message(self, channel: str, text: str, thread_ts: str = "", blocks: str = "") -> str:
        """Send a message to a Slack channel.

        Args:
            channel: Channel ID or name (e.g. "C01234567" or "#general").
            text: Message text (supports Slack mrkdwn formatting).
            thread_ts: Optional parent message timestamp to reply in a thread.
            blocks: Optional JSON string of Block Kit blocks for rich
                formatting. If provided, text becomes the fallback.

        Returns:
            JSON string with ok status and the message timestamp (ts).
        """
        assert self._client is not None
        try:
            kwargs: dict[str, Any] = {"channel": channel, "text": text}
            if thread_ts:  # pragma: no branch
                kwargs["thread_ts"] = thread_ts
            if blocks:  # pragma: no branch
                kwargs["blocks"] = json.loads(blocks)
            resp = self._client.chat_postMessage(**kwargs)
            return json.dumps(
                {"ok": True, "ts": resp.get("ts", ""), "channel": resp.get("channel", "")}
            )
        except json.JSONDecodeError as e:
            return json.dumps({"ok": False, "error": f"blocks is not valid JSON: {e}"})
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def update_message(self, channel: str, ts: str, text: str, blocks: str = "") -> str:
        """Update an existing message in a Slack channel.

        Args:
            channel: Channel ID where the message is.
            ts: Timestamp of the message to update.
            text: New message text.
            blocks: Optional JSON string of Block Kit blocks.

        Returns:
            JSON string with ok status and updated timestamp.
        """
        assert self._client is not None
        try:
            kwargs: dict[str, Any] = {"channel": channel, "ts": ts, "text": text}
            if blocks:  # pragma: no branch
                kwargs["blocks"] = json.loads(blocks)
            resp = self._client.chat_update(**kwargs)
            return json.dumps({"ok": True, "ts": resp.get("ts", "")})
        except json.JSONDecodeError as e:
            return json.dumps({"ok": False, "error": f"blocks is not valid JSON: {e}"})
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def delete_message(self, channel: str, ts: str) -> str:
        """Delete a message from a Slack channel.

        Args:
            channel: Channel ID where the message is.
            ts: Timestamp of the message to delete.

        Returns:
            JSON string with ok status.
        """
        assert self._client is not None
        try:
            self._client.chat_delete(channel=channel, ts=ts)
            return json.dumps({"ok": True})
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_users(self, limit: int = 200, cursor: str = "") -> str:
        """List users in the Slack workspace.

        Args:
            limit: Maximum number of users to return (1-1000). Default: 200.
            cursor: Pagination cursor for next page.

        Returns:
            JSON string with user list (id, name, real_name, is_bot)
            and pagination cursor.
        """
        assert self._client is not None
        try:
            kwargs: dict[str, Any] = {"limit": min(limit, 1000)}
            if cursor:  # pragma: no branch
                kwargs["cursor"] = cursor
            resp = self._client.users_list(**kwargs)
            raw_members: list[dict[str, Any]] = resp.get("members", [])
            users = [
                {
                    "id": u["id"],
                    "name": u.get("name", ""),
                    "real_name": u.get("real_name", ""),
                    "is_bot": u.get("is_bot", False),
                    "is_admin": u.get("is_admin", False),
                }
                for u in raw_members
            ]
            result: dict[str, Any] = {"ok": True, "users": users}
            next_cursor = (resp.get("response_metadata") or {}).get("next_cursor", "")
            if next_cursor:  # pragma: no branch
                result["next_cursor"] = next_cursor
            return dump_bounded(result)
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_user_info(self, user: str) -> str:
        """Get detailed information about a Slack user.

        Args:
            user: User ID (e.g. "U01234567").

        Returns:
            JSON string with user profile details.
        """
        assert self._client is not None
        try:
            resp = self._client.users_info(user=user)
            u: dict[str, Any] = resp.get("user", {})
            profile: dict[str, Any] = u.get("profile", {})
            return json.dumps(
                {
                    "ok": True,
                    "user": {
                        "id": u.get("id", ""),
                        "name": u.get("name", ""),
                        "real_name": u.get("real_name", ""),
                        "display_name": profile.get("display_name", ""),
                        "email": profile.get("email", ""),
                        "title": profile.get("title", ""),
                        "is_bot": u.get("is_bot", False),
                        "is_admin": u.get("is_admin", False),
                        "tz": u.get("tz", ""),
                    },
                },
                indent=2,
            )
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def create_channel(self, name: str, is_private: bool = False) -> str:
        """Create a new Slack channel.

        Args:
            name: Channel name (lowercase, no spaces, max 80 chars).
                Use hyphens instead of spaces.
            is_private: If True, create a private channel. Default: False.

        Returns:
            JSON string with the new channel's id and name.
        """
        assert self._client is not None
        try:
            resp = self._client.conversations_create(name=name, is_private=is_private)
            ch: dict[str, Any] = resp.get("channel", {})
            return json.dumps(
                {
                    "ok": True,
                    "channel": {"id": ch.get("id", ""), "name": ch.get("name", "")},
                }
            )
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def invite_to_channel(self, channel: str, users: str) -> str:
        """Invite users to a Slack channel.

        Args:
            channel: Channel ID to invite users to.
            users: Comma-separated list of user IDs to invite.

        Returns:
            JSON string with ok status.
        """
        assert self._client is not None
        try:
            self._client.conversations_invite(channel=channel, users=users)
            return json.dumps({"ok": True})
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def add_reaction(self, channel: str, timestamp: str, name: str) -> str:
        """Add an emoji reaction to a message.

        Args:
            channel: Channel ID where the message is.
            timestamp: Timestamp of the message to react to.
            name: Emoji name without colons (e.g. "thumbsup", "heart").

        Returns:
            JSON string with ok status.
        """
        assert self._client is not None
        try:
            self._client.reactions_add(channel=channel, timestamp=timestamp, name=name)
            return json.dumps({"ok": True})
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def search_messages(self, query: str, count: int = 20, sort: str = "timestamp") -> str:
        """Search for messages across the workspace.

        Note: Requires a user token with search:read scope
        (granted by the KISS Slack app sign-in).

        Args:
            query: Search query string (supports Slack search modifiers
                like "in:#channel", "from:@user", "has:link").
            count: Number of results to return (1-100). Default: 20.
            sort: Sort order — "timestamp" (default) or "score".

        Returns:
            JSON string with matching messages.
        """
        assert self._client is not None
        try:
            resp = self._client.search_messages(query=query, count=min(count, 100), sort=sort)
            msg_data: dict[str, Any] = resp.get("messages", {})
            matches: list[dict[str, Any]] = msg_data.get("matches", [])
            results = [
                {
                    "text": m.get("text", ""),
                    "user": m.get("user", ""),
                    "ts": m.get("ts", ""),
                    "channel": m.get("channel", {}).get("name", ""),
                    "permalink": m.get("permalink", ""),
                }
                for m in matches
            ]
            return dump_bounded({"ok": True, "messages": results})
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def set_channel_topic(self, channel: str, topic: str) -> str:
        """Set the topic for a Slack channel.

        Args:
            channel: Channel ID.
            topic: New topic text.

        Returns:
            JSON string with ok status.
        """
        assert self._client is not None
        try:
            self._client.conversations_setTopic(channel=channel, topic=topic)
            return json.dumps({"ok": True})
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def upload_file(
        self, channels: str, content: str, filename: str, title: str = "",
    ) -> str:
        """Upload text content as a file to Slack channels.

        Args:
            channels: Comma-separated channel IDs to share the file in.
            content: Text content of the file.
            filename: Name for the file (e.g. "report.txt").
            title: Optional title for the file.

        Returns:
            JSON string with ok status and file id.
        """
        assert self._client is not None
        try:
            channel_list = [c.strip() for c in channels.split(",") if c.strip()]
            resp = self._client.files_upload_v2(
                channels=channel_list,
                content=content,
                filename=filename,
                title=title or filename,
            )
            file_data: dict[str, Any] = resp.get("file", {})
            return json.dumps({"ok": True, "file_id": file_data.get("id", "")})
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_channel_info(self, channel: str) -> str:
        """Get detailed information about a Slack channel.

        Args:
            channel: Channel ID (e.g. "C01234567").

        Returns:
            JSON string with channel details (name, topic, purpose,
            num_members, created, creator).
        """
        assert self._client is not None
        try:
            resp = self._client.conversations_info(channel=channel)
            ch: dict[str, Any] = resp.get("channel", {})
            return json.dumps(
                {
                    "ok": True,
                    "channel": {
                        "id": ch.get("id", ""),
                        "name": ch.get("name", ""),
                        "topic": ch.get("topic", {}).get("value", ""),
                        "purpose": ch.get("purpose", {}).get("value", ""),
                        "num_members": ch.get("num_members", 0),
                        "is_private": ch.get("is_private", False),
                        "created": ch.get("created", 0),
                        "creator": ch.get("creator", ""),
                    },
                },
                indent=2,
            )
        except SlackApiError as e:
            return json.dumps({"ok": False, "error": str(e)})


class SlackAgent(BaseChannelAgent):
    """Channel agent with Slack workspace tools.

    Tasks run on the kiss-web daemon's agent (which supplies bash,
    file editing, and browser automation) with authenticated Slack API tools for
    messaging, channel management, user lookup, reactions, search,
    and file uploads.

    The agent picks up a stored credential on initialization.  If there
    is none, ``authenticate_slack()`` starts a browser sign-in to the
    KISS-owned Slack app and ``finish_slack_auth()`` stores the result.

    Example::

        agent = SlackAgent()
        result = agent.run(
            prompt_template="Send 'Hello!' to #general",
        )
    """

    channel_system_prompt = connect_prompt(
        "slack",
        "Slack",
        "authenticate_slack()",
        "It takes no arguments and needs no Slack app of the user's own: the "
        "user approves KISS's Slack app, and the agent then acts as that user "
        "(messages are posted under their name).",
    )

    def __init__(self, workspace: str = "default") -> None:
        super().__init__("Slack Agent", workspace=workspace)
        self._backend = SlackChannelBackend(workspace=workspace)
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Muse-auth mode: the client holds only a vault surrogate,
            # minted on first use (see SlackChannelBackend._client); the
            # real token never enters this process once migrated.
            self._backend._lazy_muse = True
            return
        self._backend._client = _legacy_client(workspace, self._backend._api_base_url)

    def _is_authenticated(self) -> bool:
        """Return True if a Slack client is built, or a credential is in the vault or token file."""
        backend = self._backend
        if backend._client_obj is not None:
            return True
        if not backend._lazy_muse:
            return False
        from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

        return (
            vault_has_credentials(_muse_service(self.workspace))
            or _load_config(self.workspace) is not None
        )

    def _get_auth_tools(self) -> list:
        """Return Slack authentication tool functions."""
        agent = self

        def check_slack_auth() -> str:
            """Check if a Slack credential is configured and valid.

            Tests the stored token against the Slack API (auth.test).

            Returns:
                Authentication status with workspace and user info, or
                instructions for how to authenticate.
            """
            if agent._backend._client is None:
                return (
                    "Not authenticated with Slack. Call authenticate_slack() to "
                    "start the browser sign-in to KISS's Slack app (its page asks for "
                    f"the workspace and for Allow) and {FOLLOW_ITS_INSTRUCTIONS}; then "
                    "call finish_slack_auth(). Never ask for the user's Slack password "
                    "or 2FA code."
                )
            try:
                resp = agent._backend._client.auth_test()
                return json.dumps(
                    {
                        "ok": True,
                        "team": resp.get("team", ""),
                        "user": resp.get("user", ""),
                        "user_id": resp.get("user_id", ""),
                        "url": resp.get("url", ""),
                    }
                )
            except (SlackApiError, MuseAuthError) as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_slack() -> str:
            """Start the browser sign-in to the KISS-owned Slack app.

            Opens Slack's authorization page (user scopes only, PKCE, no
            client secret) in the user's own browser (their Chrome
            through the extension, else their default browser, else the
            Browser tab on every KISS surface) and waits for Slack's
            redirect on http://localhost:53682/callback.  Follow the
            returned ``instructions``: in the user's Chrome and in the
            Browser tab you pick the workspace and press Allow yourself
            (go_to_url of the returned URL puts you on that Browser
            tab), elsewhere the user does; then call
            finish_slack_auth().  The credential is stored under the
            current workspace (set via ``--workspace``).

            Returns:
                JSON with ``status: consent_required``, the sign-in URL
                and instructions, or an error.
            """
            client_id = oauth_client_id("slack")
            if not client_id:
                return json.dumps(
                    {"ok": False, "error": missing_client_id_error("slack", "Slack")}
                )
            provider = PkceProvider(f"{_slack_base()}/oauth/v2/authorize", _token_url())
            try:
                session = _SignIn(
                    "slack",
                    provider,
                    client_id,
                    LOOPBACK_REDIRECT_URI,
                    {"user_scope": _USER_SCOPES},
                )
            except OSError as e:
                return json.dumps(
                    {"ok": False, "error": f"Could not start the Slack sign-in: {e}"}
                )
            with _workspace_change(agent.workspace) as generation:
                session.generation = generation
                session.register()
            return json.dumps(consent_required("slack", "Slack", session))

        def finish_slack_auth() -> str:
            """Complete the sign-in started by authenticate_slack().

            Call once Allow is clicked (by you in the user's Chrome or in
            the Browser tab, else when the user reports it).  The
            user token Slack issued is validated with auth.test and
            stored: in the Muse vault when Muse-auth is enabled (the
            daemon refreshes the rotating token with the public client
            ID), otherwise in the workspace's token file (refreshed
            in-process before it expires).

            Returns:
                The validation result, a pending status while the user
                has not approved yet, or an error message.
            """
            session, status = ConsentSession.finish("slack")
            if status == "pending":
                return json.dumps(consent_pending())
            if not isinstance(session, _SignIn):
                return json.dumps({"ok": False, "error": f"Slack sign-in failed: {status}"})
            # Slack nests the user token under ``authed_user``.
            authed_user = (session.result or {}).get("authed_user") or {}
            grant = TokenGrant.from_response(authed_user, acquired_at=session.result_at)
            if not grant.access_token:
                return json.dumps(
                    {"ok": False, "error": "Slack returned no user token for this sign-in."}
                )
            return _store_grant(
                agent, grant, session.client_id, session.provider.token_url, session.generation
            )

        def clear_slack_auth() -> str:
            """Clear the stored Slack credential for the current workspace.

            Returns:
                Status message.
            """
            ConsentSession.cancel_active("slack")
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            with _workspace_change(agent.workspace):
                _clear_token(workspace=agent.workspace)
                agent._backend._client = None
                if muse_auth_enabled():
                    from kiss.agents.third_party_agents.muse_auth.client import (
                        clear_credentials,
                    )

                    clear_credentials(_muse_service(agent.workspace))
            return "Slack authentication cleared."

        return [check_slack_auth, authenticate_slack, finish_slack_auth, clear_slack_auth]


def _store_grant(
    agent: SlackAgent, grant: TokenGrant, client_id: str, token_url: str, started: str
) -> str:
    """Validate a signed-in user token and store it for the agent's workspace.

    The token is checked with auth.test before anything is stored, so a
    rejected sign-in leaves the credential in use untouched.  The store
    and the client it publishes run under :func:`_workspace_change`, and
    only while the generation the sign-in *started* is the current one.

    Args:
        agent: The Slack agent whose workspace receives the credential.
        grant: The user token (and refresh token) Slack issued.
        client_id: Public client ID the refresh grant is sent with.
        token_url: Slack's ``oauth.v2.access`` endpoint.
        started: The generation the browser sign-in started at.

    Returns:
        JSON with the team and user on success, else the error.
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

    base_url = agent._backend._api_base_url
    try:
        resp = WebClient(
            token=grant.access_token, base_url=base_url, retry_handlers=[]
        ).auth_test()
    except (SlackApiError, OSError) as e:
        return json.dumps({"ok": False, "error": f"Token validation failed: {e}"})
    info = grant.vault_credential(token_url, client_id)
    workspace = agent.workspace
    try:
        with _workspace_change(workspace, started):
            if muse_auth_enabled():
                from kiss.agents.third_party_agents.muse_auth.client import (
                    clear_credentials,
                    store_credentials,
                )

                service = _muse_service(workspace)
                clear_credentials(service)
                store_credentials(service, info, [])
                # Non-secret marker so --list-workspaces can discover a
                # workspace whose only credential lives in the vault.
                _token_path(workspace).parent.mkdir(parents=True, exist_ok=True)
                where = "the Muse vault"
            else:
                _save_token(
                    grant.access_token,
                    workspace,
                    refresh_token=grant.refresh_token,
                    expires_at=float(info.get("expires_at", 0.0)),
                    client_id=client_id,
                )
                where = str(_token_path(workspace))
            agent._backend._client = _make_client(workspace, base_url)
    except RuntimeError as e:
        return json.dumps({"ok": False, "error": str(e)})
    return json.dumps(
        {
            "ok": True,
            "message": f"Signed in to Slack; the user token is stored in {where}.",
            "team": resp.get("team", ""),
            "user": resp.get("user", ""),
            "workspace": workspace,
        }
    )


def _workspace_vault_file(workspace: str) -> Path:
    """Return the Muse vault file backing a workspace's credential.

    Checked directly on disk so vault-awareness does not spin up the
    daemon when nothing is enrolled.

    Args:
        workspace: Workspace identifier.

    Returns:
        Path to ``$KISS_HOME/muse_auth/vault/<service>.json``.
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_dir

    return muse_auth_dir() / "vault" / f"{_muse_service(workspace)}.json"


def _remove_workspace(workspace: str) -> bool:
    """Remove a workspace's token directory, Muse vault credential and gateway state.

    Removes the entire ``$KISS_HOME/third_party_agents/slack/{workspace}/``
    directory (token file plus any other workspace-specific files) and,
    when the workspace is enrolled in the Muse vault, clears that
    credential too so deletion leaves nothing mintable behind.  The
    state of the workspace's gateways (their pending replies, approved
    senders and cursors) goes as well, also what an earlier deletion
    left of it, so a workspace added again under the same name starts
    from nothing; the state files of the other workspaces, which are in
    the same folder, stay
    (:func:`~kiss.agents.third_party_agents._channel_agent_utils.forgetting_channel_state`).
    Where a lock file of that state cannot be removed (on Windows the
    one that a tick under way holds open), nothing is removed.  The
    token directory and the vault credential go first, so a gateway
    that is started meanwhile finds no sign-in; the state goes after
    them.  The three go as one step for the workspace's gateways
    (:func:`~kiss.agents.third_party_agents._channel_agent_utils.state_changes`):
    a tick starts before the deletion or after it.  A sign-in of the
    workspace that is under way in this process is cancelled at the
    end: finished later, it would bring the workspace back.
    The Connectors panel's disconnect of a workspace, ``default`` too,
    is this deletion
    (:func:`~kiss.agents.third_party_agents.auth_status.forget_account`).

    Args:
        workspace: Workspace identifier to delete.

    Returns:
        ``False`` when the workspace has neither a directory nor a
        vault credential.
    """
    ws_dir = _slack_dir() / workspace
    vault_file = _workspace_vault_file(workspace)
    found = ws_dir.is_dir() or vault_file.exists()
    others = {entry.name for entry in _slack_dir().glob("*/")} | {"default"}
    with (
        state_changes(),
        _workspace_change(workspace),  # a sign-in past its handoff then stores nothing
        forgetting_channel_state(_CHANNEL_NAME, workspace, others - {workspace}),
    ):
        if ws_dir.is_dir():
            shutil.rmtree(ws_dir)
        if vault_file.exists():
            from kiss.agents.third_party_agents.muse_auth.client import clear_credentials

            clear_credentials(_muse_service(workspace))
        _generation_path(workspace).unlink(missing_ok=True)  # nothing of the workspace is left
    with use_workspace(workspace):  # the sign-in is the one of the account it was started for
        ConsentSession.cancel_active("slack")
    return found


def _delete_workspace(workspace: str) -> None:
    """Handle ``--delete-workspace WS``: remove the workspace and say so.

    Args:
        workspace: Workspace identifier to delete (:func:`_remove_workspace`).
    """
    if not _remove_workspace(workspace):
        print(f"Workspace {workspace!r} not found.")
        sys.exit(1)
    print(f"Workspace {workspace!r} deleted.")


def accounts() -> list[str]:
    """Return the names of the Slack workspaces that hold a credential.

    Scans ``$KISS_HOME/third_party_agents/slack/`` for workspace
    subdirectories containing a ``token.json`` file or enrolled in the
    Muse vault, in name order.  The ``default`` workspace may exist
    only as a Muse vault enrollment (its plaintext token file is
    deleted after migration); it then comes first.  The token files
    are not read and the tokens not validated.  The recent-messages
    collector (:mod:`kiss.agents.third_party_agents.recent_messages`)
    reads each of these workspaces.

    Returns:
        The workspace names, e.g. ``["default", "learningsystems"]``.
    """
    workspaces: list[str] = []
    slack_dir = _slack_dir()
    if slack_dir.is_dir():
        for entry in sorted(slack_dir.iterdir()):
            has_token = (entry / "token.json").is_file()
            if entry.is_dir() and (has_token or _workspace_vault_file(entry.name).exists()):
                workspaces.append(entry.name)
    if "default" not in workspaces and _workspace_vault_file("default").exists():
        workspaces.insert(0, "default")
    return workspaces


def _list_workspaces() -> None:
    """Display all authenticated Slack workspaces and their token status.

    Lists the workspaces :func:`accounts` finds: those with a
    ``token.json`` file and those whose credential lives only in the
    Muse vault.  Vault-backed workspaces print a ``✓ vault`` status (the
    plaintext is gone, so no direct validation happens here); plaintext
    tokens are validated against the Slack API with the workspace name,
    status, team name, and signed-in user.
    """
    workspaces = accounts()
    if not workspaces:
        print("No workspaces found.")
        return
    print(f"{'Workspace':<20} {'Status':<12} {'Team':<20} {'User'}")
    print("-" * 72)
    for ws in workspaces:
        if _workspace_vault_file(ws).exists():
            print(f"{ws:<20} {'✓ vault':<12} {'-':<20} -")
            continue
        client = _legacy_client(ws)
        if client is None:
            print(f"{ws:<20} {'no token':<12} {'-':<20} -")
            continue
        try:
            resp = client.auth_test()
            team = str(resp.get("team", ""))
            user = str(resp.get("user", ""))
            print(f"{ws:<20} {'✓ valid':<12} {team:<20} {user}")
        except SlackApiError:
            print(f"{ws:<20} {'✗ invalid':<12} {'-':<20} -")
        except Exception:
            print(f"{ws:<20} {'✗ error':<12} {'-':<20} -")


def _make_backend(workspace: str = "default") -> SlackChannelBackend:
    """Create a configured backend for channel poll mode.

    Args:
        workspace: Workspace identifier for token lookup.
    """
    backend = SlackChannelBackend(workspace=workspace)
    backend._client = _make_client(workspace, backend._api_base_url)
    if backend._client is None:
        print(
            f"Not authenticated for workspace {workspace!r}. "
            f"Run: kiss-slack --workspace {workspace} -t 'authenticate'"
        )
        sys.exit(1)
    return backend

def main() -> None:
    """Run the SlackAgent from the command line with chat persistence."""
    if "--list-workspaces" in sys.argv:
        _list_workspaces()
        return
    if "--delete-workspace" in sys.argv:
        idx = sys.argv.index("--delete-workspace")
        if idx + 1 >= len(sys.argv):
            print("Usage: kiss-slack --delete-workspace <workspace>")
            sys.exit(1)
        _delete_workspace(sys.argv[idx + 1])
        return
    channel_main(
        SlackAgent,
        "kiss-slack",
        channel_name=_CHANNEL_NAME,
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

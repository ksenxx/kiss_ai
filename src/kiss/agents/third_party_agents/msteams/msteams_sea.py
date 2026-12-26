# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Microsoft Teams Agent — channel agent with MS Teams Graph API tools.

Provides authenticated access to Microsoft Teams through Microsoft Graph.
Connects like the Muse app: ``authenticate_msteams()`` starts the
Microsoft identity platform device code flow for the KISS-owned
multi-tenant public app (``oauth_client_id("msteams")``, overridable
with ``$KISS_MSTEAMS_CLIENT_ID``) against the ``organizations`` tenant
(or a given single tenant) and hands back
``https://microsoft.com/devicelogin`` plus a short code; the user signs
in and clicks Accept in their own browser and ``finish_msteams_auth()``
stores the delegated token pair in the Muse vault, whose daemon
refreshes it (no client secret exists).  Every Graph call acts as the
signed-in user.  Stores non-secret metadata (``tenant_id``, optional
``bot_id``) in ``$KISS_HOME/third_party_agents/msteams/config.json``.

Usage::

    agent = MSTeamsAgent()
    agent.run(prompt_template="List all teams I'm a member of")
"""

from __future__ import annotations

import html
import json
import math
import os
import re
import sys
import threading
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from itertools import chain, islice
from operator import itemgetter
from typing import Any
from urllib.parse import quote

import requests

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    clear_enrollment,
    dump_bounded,
    enroll_credential,
)
from kiss.agents.third_party_agents._device_auth import (
    FOLLOW_ITS_INSTRUCTIONS,
    ConsentSession,
    DeviceFlowProvider,
    DeviceFlowSession,
    TokenGrant,
    connect_prompt,
    consent_pending,
    consent_required,
)
from kiss.agents.third_party_agents._oauth_apps import (
    missing_client_id_error,
    oauth_client_id,
)
from kiss.core import user_context
from kiss.core.config import kiss_home

_MSTEAMS_DIR = kiss_home() / "third_party_agents" / "msteams"
_config = ChannelConfig(_MSTEAMS_DIR, ("tenant_id",))
_GRAPH_BASE = "https://graph.microsoft.com/v1.0"
_DEFAULT_LOGIN_BASE = "https://login.microsoftonline.com"
# The KISS app is multi-tenant: ``organizations`` lets a work or school
# account from any directory sign in.
_DEFAULT_TENANT = "organizations"
# Delegated Graph permissions the device code sign-in asks the user to
# consent to; ``offline_access`` yields the refresh token the daemon
# uses to renew the one-hour access token.
_DEFAULT_DELEGATED_SCOPES = (
    "offline_access User.Read Team.ReadBasic.All Channel.ReadBasic.All "
    "ChannelMessage.Read.All ChannelMessage.Send Chat.ReadWrite TeamMember.Read.All"
)
_MUSE_REQUIRED = (
    "MS Teams sign-in stores a refreshable delegated token in the Muse vault, "
    "which is disabled (KISS_MUSE_AUTH=0); enable Muse-auth to connect."
)
_MUSE_IS_THE_OWNERS = (
    "MS Teams sign-in stores a refreshable delegated token in the Muse vault, "
    "which belongs to the owner of this machine: MS Teams is not available to "
    "a guest in this version."
)


def _muse_required() -> str:
    """Return why MS Teams cannot connect while Muse-auth is off for the caller."""
    return _MUSE_REQUIRED if user_context.current() is None else _MUSE_IS_THE_OWNERS


_NOT_AUTHENTICATED = (
    "Not authenticated with MS Teams. Call authenticate_msteams() to sign in the "
    "way the Muse app connects: it opens https://microsoft.com/devicelogin, where "
    "a short code is entered, a work or school account signs in and Accept is "
    f"pressed; {FOLLOW_ITS_INSTRUCTIONS}; then call "
    "finish_msteams_auth(). Never ask for the user's Microsoft password or 2FA code."
)

# Azure tenant IDs are GUIDs or verified domains (contoso.onmicrosoft.com):
# one URL path segment.  Rejecting anything else keeps the composed token
# URL's host and path shape fixed (no `/`, `?`, `#`, or whitespace).
_TENANT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}")


class MsteamsSea(ChannelSea):
    """The ``/msteams`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/msteams help``."""
        return (
            "Lists teams, channels, chats and members and reads or posts channel and chat "
            "messages in Microsoft Teams through Microsoft Graph as the user signed in with the "
            'device code flow; use it with `run_agent(agent="msteams", task="...")` or the '
            "`kiss-msteams -t '...'` CLI."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Microsoft Teams channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + MSTeamsAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + MSTeamsAgent.channel_system_prompt


def _login_base() -> str:
    """Return the Azure AD login base URL, resolved per call.

    ``MSTEAMS_LOGIN_BASE`` lets tests point the daemon-side token
    exchange at a loopback token endpoint (the Muse daemon only
    accepts the real pinned host or loopback).

    Returns:
        The login base URL without a trailing slash.
    """
    return os.environ.get("MSTEAMS_LOGIN_BASE", "") or _DEFAULT_LOGIN_BASE


def _device_provider(tenant_id: str) -> DeviceFlowProvider:
    """Return the tenant's device-code endpoints under :func:`_login_base`.

    Args:
        tenant_id: Azure tenant ID or alias (validated by the caller).

    Returns:
        The provider with ``/oauth2/v2.0/devicecode`` and
        ``/oauth2/v2.0/token`` for the tenant.
    """
    base = f"{_login_base()}/{tenant_id}/oauth2/v2.0"
    return DeviceFlowProvider(device_url=f"{base}/devicecode", token_url=f"{base}/token")


def _raw_config() -> dict[str, Any]:
    """Return the config metadata parsed WITHOUT type coercion.

    Returns:
        The parsed config dict, or ``{}`` when missing or not an object.
    """
    try:
        data = json.loads(_config.path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _sender_field(msg: dict[str, Any], field: str) -> str:
    """Return ``msg.from.user.<field>``, or ``""`` when there is no user sender.

    Graph sends ``"from": null`` for system events and ``"user": null``
    for messages posted by an app, so neither level can be assumed.

    Args:
        msg: A Graph ``chatMessage`` object.
        field: The user identity field (``"id"``, ``"displayName"``).

    Returns:
        The field's value, or ``""``.
    """
    user = (msg.get("from") or {}).get("user") or {}
    return str(user.get(field) or "")


# Most chats, and most team channels, that one ``recent_messages`` call reads.
_MAX_RECENT_CONVERSATIONS = 20
# Messages asked of a conversation per request, the most Graph serves at once (the events
# and deleted messages that are left out must not use up the page), and the most pages
# read of one conversation.
_RECENT_PAGE = 50
_MAX_RECENT_PAGES = 3
# A poll that has not reached its cursor after _POLL_PAGES pages or _POLL_SECONDS gives
# up, so that a listing that never ends cannot hold a gateway's tick for good.
_POLL_PAGES = 500
_POLL_SECONDS = 300.0
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _epoch(graph_time: str | None) -> float:
    """Return a Graph timestamp (``2026-12-07T10:15:30.123Z``) as epoch seconds, 0.0 for none."""
    return datetime.fromisoformat(graph_time).timestamp() if graph_time else 0.0


def _creation(post: dict[str, Any]) -> tuple[float, str]:
    """Return when a ``chatMessage`` was created (epoch seconds) and its id: the order of a poll."""
    return _epoch(post.get("createdDateTime")), post.get("id", "")


def _thread(post: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a ``chatMessage`` and the replies Graph sent with it (a chat message has none)."""
    return [post, *(post.get("replies") or [])]


def _last_change(post: dict[str, Any]) -> float:
    """Return when a ``chatMessage``, or a reply to it, last changed, in epoch seconds.

    ``inf`` when Graph left replies to it for a further request
    (``replies@odata.nextLink``): one of those may have changed last.
    """
    if "replies@odata.nextLink" in post:
        return math.inf
    return max(_epoch(msg.get("lastModifiedDateTime")) for msg in _thread(post))


def _graph_reason(result: dict[str, Any]) -> str:
    """Return Graph's explanation or the local sign-in or policy refusal."""
    error = result.get("error", result)
    if isinstance(error, dict):
        error = error.get("message") or error.get("code") or "Request refused."
    return str(error)[:300]


def _chat_path(conversation: str) -> str:
    """Return the messages endpoint for a chat id or a ``team/channel`` pair."""
    parts = conversation.split("/")
    if len(parts) > 2 or any(part in ("", ".", "..") for part in parts):
        raise ValueError("Invalid MS Teams conversation.")
    ids = [quote(part, safe=":@") for part in parts]
    if len(ids) == 1:
        return f"/me/chats/{ids[0]}/messages"
    return f"/teams/{ids[0]}/channels/{ids[1]}/messages"


def _chat_message(msg: dict[str, Any], me: str | None = None) -> dict[str, Any]:
    """Map a Graph ``chatMessage`` to the chat page, keeping plain text's line breaks.

    The sender is the user or app that posted. With no *me* this is the
    message Graph just returned from our own POST.
    """
    sender = msg.get("from") or {}
    user = sender.get("user") or {}
    body = msg.get("body") or {}
    text = str(body.get("content") or "")
    if body.get("contentType") == "html":
        text = " ".join(html.unescape(_HTML_TAG_RE.sub(" ", text)).split())
    return {
        "id": msg.get("id") or "",
        "time": _epoch(msg.get("createdDateTime")),
        "sender": (user or sender.get("application") or {}).get("displayName") or "",
        "text": ": ".join(part for part in (msg.get("subject"), text.strip()) if part),
        "mine": me is None or user.get("id") == me,
    }


class MSTeamsChannelBackend(ToolMethodBackend):
    """Channel backend for Microsoft Teams via Graph API."""

    def __init__(self, graph_base: str = _GRAPH_BASE) -> None:
        self._bot_id: str = ""
        self._access_token: str = ""
        self._connection_info: str = ""
        self._graph_base: str = graph_base
        self._http: Any = requests
        self._lazy_muse: bool = False
        self._wire_lock = threading.Lock()

    def _wire_muse(self) -> bool:
        """Acquire an MS Teams surrogate and wire the boundary session.

        The delegated token pair lives in the Muse vault (stored by
        ``finish_msteams_auth``); this process only holds a surrogate
        and the daemon refreshes the access token at the boundary.  No
        network round trip happens here.

        Returns:
            True when the backend holds a surrogate and boundary session.
        """
        from kiss.agents.third_party_agents.muse_auth.client import (
            MuseBoundarySession,
            mint_surrogate,
        )

        handle = mint_surrogate("msteams")
        if handle is None:
            self._connection_info = "No MS Teams credential in the Muse vault."
            return False
        self._bot_id = str(_raw_config().get("bot_id") or "")
        self._http = MuseBoundarySession("msteams")
        # Published last: a request that sees the token set sees the
        # boundary session too (see ``_wire_deferred``).
        self._access_token = handle.token
        return True

    def _muse_probe(self) -> tuple[bool, str]:
        """Prove the daemon can use this credential for a Graph read.

        See :func:`_graph_probe`.

        Returns:
            ``(ok, message)``.
        """
        return _graph_probe("msteams", self._access_token, self._graph_base)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._access_token}", "Content-Type": "application/json"}

    def _wire_deferred(self) -> dict[str, Any] | None:
        """Run the Muse wiring :class:`MSTeamsAgent` deferred, once, before the first request.

        The agent sets ``_lazy_muse`` instead of wiring at construction,
        so building it for its tool list (``sea lint``, ``sea docs``,
        run start) touches no daemon.  Concurrent first requests wait on
        the lock and share the one surrogate; :meth:`_wire_muse`
        publishes ``_access_token`` last, so a request that sees it set
        sees the whole wired state.

        Returns:
            None once the backend holds a surrogate (or needs none), or
            the ``{"ok": false, "error": ...}`` reply to return when no
            MS Teams credential can be wired.
        """
        if not self._lazy_muse or self._access_token:
            return None
        with self._wire_lock:
            if self._access_token or self._wire_muse():
                return None
        return {"ok": False, "error": self._connection_info}

    def _get(self, path: str, params: dict | None = None) -> dict[str, Any]:  # type: ignore[type-arg]
        if (unwired := self._wire_deferred()) is not None:
            return unwired
        resp = self._http.get(
            f"{self._graph_base}{path}", headers=self._headers(), params=params, timeout=30
        )
        result: dict[str, Any] = resp.json()
        # Mark HTTP errors so tools can surface Sentinel denials and
        # Graph failures.
        if resp.status_code >= 400:
            result["ok"] = False
        return result

    def _post(self, path: str, body: dict | None = None) -> dict[str, Any]:  # type: ignore[type-arg]
        if (unwired := self._wire_deferred()) is not None:
            return unwired
        resp = self._http.post(
            f"{self._graph_base}{path}", headers=self._headers(), json=body, timeout=30
        )
        result: dict[str, Any] = resp.json() if resp.content else {"ok": True}
        if resp.status_code >= 400:
            result["ok"] = False
        return result

    def _read(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET *path* like :meth:`_get`, raising when the request is refused.

        Args:
            path: Graph path below the base URL.
            params: Query parameters.

        Returns:
            Graph's JSON answer.

        Raises:
            RuntimeError: No MS Teams credential could be wired, or the
                answer has an HTTP error status.
        """
        result = self._get(path, params)
        if result.get("ok") is False:
            raise RuntimeError(f"MS Teams GET {path}: {_graph_reason(result)}")
        return result

    def connect(self) -> bool:
        """Wire the vault credential and validate it with one Graph read.

        Returns:
            True when the stored delegated token pair works.
        """
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled
        from kiss.agents.third_party_agents.muse_auth.client import MuseAuthError

        if not muse_auth_enabled():
            self._connection_info = _muse_required()
            return False
        try:
            if not self._wire_muse():
                return False
        except MuseAuthError as e:
            self._connection_info = f"MS Teams auth failed: {e}"
            return False
        ok, message = self._muse_probe()
        self._connection_info = message if ok else f"MS Teams auth failed: {message}"
        return ok

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Return the channel's posts created after the cursor *oldest*, oldest first.

        Graph has no time filter and no ordering for a channel: it lists
        the posts by the latest activity in their threads, newest first
        (:meth:`_recent_channels`).  The pages are read as Graph links
        them until one ends with a thread that last changed no later
        than the cursor (every thread after it is older still) or the
        listing ends: a poll that stopped earlier would move the cursor
        past the posts of the pages it left unread.  Without a cursor
        only the first page is read, so a gateway starts at the newest
        posts.  Of the posts created after the cursor the oldest *limit*
        are returned, with those created at the same instant as the last
        of them, and the cursor moves to that instant: a backlog is
        drained over the following polls, and an old post that was
        edited or replied to since is not returned again.

        Args:
            channel_id: ``<team id>:<channel id>``.
            oldest: Creation time of the last post already returned, as
                Graph wrote it; ``"0"`` or empty for none.
            limit: Most posts to return.

        Returns:
            The posts as message dicts, system events left out, and the
            new cursor.

        Raises:
            RuntimeError: Graph refused a request, which is not an
                empty channel, or linked a next page that cannot be
                read (not under the Graph base, read already, or past
                the ``_POLL_PAGES`` pages and ``_POLL_SECONDS`` of a
                poll): the cursor stays where it is.
        """
        team_id, _, chan_id = channel_id.partition(":")
        if not team_id or not chan_id:
            return [], oldest
        since = 0.0 if oldest in ("", "0") else _epoch(oldest)
        path = f"/teams/{team_id}/channels/{chan_id}/messages"
        params: dict[str, Any] | None = {
            "$top": _RECENT_PAGE if since else min(limit, _RECENT_PAGE),
            "$expand": "replies",
        }
        posts: dict[str, dict[str, Any]] = {}
        followed: set[str] = set()
        deadline = time.monotonic() + _POLL_SECONDS
        while True:
            page = self._read(path, params)
            rows = page["value"]
            posts.update((row.get("id", ""), row) for row in rows)
            link = page.get("@odata.nextLink", "")
            if not since or not link or (rows and _last_change(rows[-1]) <= since):
                break
            if (
                link in followed
                or not link.startswith(f"{self._graph_base}/")
                or len(followed) == _POLL_PAGES
                or time.monotonic() > deadline
            ):
                raise RuntimeError(f"MS Teams GET {path}: cannot read the next page {link[:300]}")
            followed.add(link)
            path, params = link.removeprefix(self._graph_base), None
        new = sorted((post for post in posts.values() if _creation(post)[0] > since), key=_creation)
        end = limit
        while 0 < end < len(new) and _creation(new[end])[0] == _creation(new[end - 1])[0]:
            end += 1
        batch = new[:end]
        messages = [
            {
                "ts": post.get("id", ""),
                "thread_ts": post.get("id", ""),
                "user": _sender_field(post, "id"),
                "text": post.get("body", {}).get("content", ""),
                "id": post.get("id", ""),
                "last_modified": post.get("lastModifiedDateTime", ""),
            }
            for post in batch
            if post.get("messageType", "message") == "message"  # a system event: nobody to answer
        ]
        return messages, batch[-1]["createdDateTime"] if batch else oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Post *text* to a Teams channel, or as a reply in the thread *thread_ts*.

        Args:
            channel_id: ``<team id>:<channel id>``.
            text: The HTML body.
            thread_ts: Id of the post to reply to; empty for a new post.

        Raises:
            ValueError: *channel_id* is not ``<team id>:<channel id>``.
            RuntimeError: Graph refused the post: the caller retries and
                keeps the reply instead of counting it delivered.
        """
        team_id, _, chan_id = channel_id.partition(":")
        if not team_id or not chan_id:
            raise ValueError(f"MS Teams destination {channel_id!r} is not '<team id>:<channel id>'")
        path = f"/teams/{team_id}/channels/{chan_id}/messages"
        if thread_ts:
            path += f"/{thread_ts}/replies"
        result = self._post(path, {"body": {"content": text, "contentType": "html"}})
        if result.get("ok") is False:
            raise RuntimeError(f"MS Teams POST {path}: {str(result.get('error', result))[:300]}")

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Check if a message is from the bot."""
        return bool(msg.get("user", "") == self._bot_id)

    def recent_messages(self, since: float, limit: int) -> list[dict[str, Any]]:
        """List the newest messages of the signed-in user's chats and team channels.

        Reads only, with GET requests: nothing is marked as read and
        nothing is sent.  Each chat with a message since *since*
        (:meth:`_recent_chats`) and each of the first channels of the
        joined teams (:meth:`_recent_channels`) is read a page of
        :data:`_RECENT_PAGE` messages at a time, whatever *limit* is
        (:meth:`_conversation`).  System events, deleted messages and
        messages without text are left out.

        Args:
            since: Epoch seconds from which messages are wanted.
            limit: Most messages to return.

        Returns:
            ``{"time", "sender", "where", "text", "mine"}`` dicts, newest
            first (see :mod:`kiss.agents.third_party_agents.recent_messages`).

        Raises:
            RuntimeError: No MS Teams credential is stored, or Graph
                refused a request.
        """
        me = self._read("/me")["id"]
        found: list[dict[str, Any]] = []
        for path, params, where in self._recent_chats(since) + self._recent_channels():
            for message in self._conversation(path, params, me, since, limit):
                del message["id"]
                message["where"] = where
                message["text"] = " ".join(message["text"].split())
                found.append(message)
        found.sort(key=itemgetter("time"), reverse=True)
        return found[:limit]

    def _conversation(
        self,
        path: str,
        params: dict[str, Any] | None,
        me: str,
        since: float,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Read the messages of the window from the first pages of one chat or channel.

        Graph lists a conversation by its latest changes, so an old
        message that was edited or reacted to, and an old channel post
        somebody replied to, come before newer messages and can fill a
        page.  The next page (``@odata.nextLink``, requested as Graph
        gives it) is therefore read too, :data:`_MAX_RECENT_PAGES` pages
        at most.  Whatever a next page holds changed, and so was
        written, no later than the last entry of the page before it
        changed (:func:`_last_change`): the reading stops when that
        change is older than *since*, when *limit* of the messages
        found are as new as it, or when a page is empty or gives no
        link into Graph.

        Args:
            path: Graph path of the conversation's messages.
            params: Query parameters of its first page.
            me: The Graph id of the signed-in user.
            since: Epoch seconds from which messages are wanted.
            limit: Most messages the caller keeps of all conversations.

        Returns:
            The messages written since *since* as :func:`_chat_message`
            reports them, the replies Graph sent with a channel post
            among them, without system events, deleted messages and
            messages without text.

        Raises:
            RuntimeError: Graph refused a request.
        """
        found: list[dict[str, Any]] = []
        for _ in range(_MAX_RECENT_PAGES):
            page = self._read(path, params)
            rows = page["value"]
            for msg in chain.from_iterable(map(_thread, rows)):
                if msg.get("messageType", "message") != "message" or msg.get("deletedDateTime"):
                    continue  # a system event, a deleted message
                message = _chat_message(msg, me)
                if message["time"] >= since and message["text"]:
                    found.append(message)
            link = page.get("@odata.nextLink", "")
            if not rows or not link.startswith(f"{self._graph_base}/"):
                break
            oldest = _last_change(rows[-1])
            if oldest < since or sum(message["time"] >= oldest for message in found) >= limit:
                break
            path, params = link.removeprefix(self._graph_base), None
        return found

    def _chats(self, limit: int, expand: str) -> list[dict[str, Any]]:
        """List up to *limit* chats in last-message order, following Graph's own page links."""
        page = self._read(
            "/me/chats",
            {
                "$top": min(limit, _RECENT_PAGE),
                "$expand": expand,
                "$orderby": "lastMessagePreview/createdDateTime desc",
            },
        )
        chats: list[dict[str, Any]] = []
        while page["value"]:
            chats.extend(page["value"])
            link = page.get("@odata.nextLink", "")
            if len(chats) >= limit or not link.startswith(f"{self._graph_base}/"):
                break
            page = self._read(link.removeprefix(self._graph_base))
        return chats[:limit]

    def _recent_chats(self, since: float) -> list[tuple[str, dict[str, Any], str]]:
        """Return the request that reads each chat with a message since *since*.

        Graph lists the chats newest message first, each with a preview
        of that message, so a quiet chat costs no request: of the first
        :data:`_MAX_RECENT_CONVERSATIONS` chats, those whose preview is
        inside the window are read, filtered to the messages that
        changed since the whole second before *since* (Graph's ``gt`` is
        strict, and a message written at *since* is wanted).

        Args:
            since: Epoch seconds from which messages are wanted.

        Returns:
            ``(path, query parameters, name of the chat)`` per chat; a
            chat without a topic is a ``direct message`` or a ``group chat``.
        """
        chats = self._chats(_MAX_RECENT_CONVERSATIONS, "lastMessagePreview")
        second_before = datetime.fromtimestamp(math.ceil(since) - 1, UTC)
        changed = second_before.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        # Graph ignores a $filter whose property is not the $orderby one.
        query = {
            "$top": _RECENT_PAGE,
            "$orderby": "lastModifiedDateTime desc",
            "$filter": f"lastModifiedDateTime gt {changed}",
        }
        return [
            (
                f"/me/chats/{chat['id']}/messages",
                query,
                chat.get("topic")
                or ("direct message" if chat.get("chatType") == "oneOnOne" else "group chat"),
            )
            for chat in chats
            if _epoch((chat.get("lastMessagePreview") or {}).get("createdDateTime")) >= since
        ]

    def _joined_channels(
        self, params: dict[str, str] | None = None
    ) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
        """Yield each joined team and channel, skipping archived ones."""
        for team in self._read("/me/joinedTeams")["value"]:
            if team.get("isArchived"):
                continue
            listed = self._read(f"/teams/{team['id']}/channels", params)
            for channel in listed["value"]:
                if not channel.get("isArchived"):
                    yield team, channel

    def _recent_channels(self) -> list[tuple[str, dict[str, Any], str]]:
        """Return the request that reads each of the first channels of the joined teams.

        Graph has no time filter for a channel and lists its posts by
        the latest activity in their threads, so a channel is read from
        its first page on, for the first :data:`_MAX_RECENT_CONVERSATIONS`
        channels of the teams that are not archived.  ``$expand=replies``
        makes Graph send the replies to a post with it; the replies it
        leaves for a further request are not read.

        Returns:
            ``(path, query parameters, "<team> / <channel>")`` per channel.
        """
        channels = self._joined_channels({"$select": "id,displayName"})
        return [
            (
                f"/teams/{team['id']}/channels/{channel['id']}/messages",
                {"$top": _RECENT_PAGE, "$expand": "replies"},
                f"{team.get('displayName', '')} / {channel.get('displayName', '')}",
            )
            for team, channel in islice(channels, _MAX_RECENT_CONVERSATIONS)
        ]

    def chat_conversations(self, limit: int) -> list[dict[str, Any]]:
        """List up to *limit* of the signed-in user's chats and joined team channels.

        Chats are named for their topic or the other members. Graph gives
        no last activity in its channel list, so channels follow the dated
        chats. Only GETs are made, without marking anything read.

        Args:
            limit: Maximum number of conversations to return.

        Returns:
            Conversation ids, names, kinds, teams and activity times in
            epoch seconds, most recently active first.

        Raises:
            RuntimeError: Graph or the sign-in service refused a request.
        """
        if limit <= 0:
            return []
        me = self._read("/me")["id"]
        found: list[dict[str, Any]] = []
        for chat in self._chats(limit, "members,lastMessagePreview"):
            direct = chat.get("chatType") == "oneOnOne"
            others = ", ".join(
                member["displayName"]
                for member in chat.get("members") or []
                if member.get("userId") != me and member.get("displayName")
            )
            name = chat.get("topic") or others or ("direct message" if direct else "group chat")
            preview = chat.get("lastMessagePreview") or {}
            activity = preview.get("createdDateTime") or chat.get("lastUpdatedDateTime")
            found.append(
                {
                    "id": chat["id"],
                    "name": name,
                    "kind": "direct" if direct else "group",
                    "where": "",
                    "time": _epoch(activity),
                }
            )
        for team, channel in islice(self._joined_channels(), limit - len(found)):
            found.append(
                {
                    "id": f"{team['id']}/{channel['id']}",
                    "name": channel.get("displayName") or channel["id"],
                    "kind": "channel",
                    "where": team.get("displayName") or "",
                    "time": 0.0,
                }
            )
        return sorted(found, key=itemgetter("time"), reverse=True)

    def chat_messages(self, conversation: str, limit: int) -> list[dict[str, Any]]:
        """Read the newest messages in a chat or channel without moving a read or poll cursor.

        Args:
            conversation: A chat id or ``team/channel`` from :meth:`chat_conversations`.
            limit: Maximum number of messages, including channel replies.

        Returns:
            Messages oldest first, with ids, epoch times, senders, text
            and whether the signed-in user wrote each one.

        Raises:
            ValueError: The conversation id is malformed.
            RuntimeError: Graph or the sign-in service refused a request.
        """
        if limit <= 0:
            return []
        path = _chat_path(conversation)
        params: dict[str, Any] = {"$top": _RECENT_PAGE}
        if "/" in conversation:
            params["$expand"] = "replies"
        else:
            params["$orderby"] = "lastModifiedDateTime desc"
        messages = self._conversation(path, params, self._read("/me")["id"], 0.0, limit)
        return sorted(messages, key=itemgetter("time"))[-limit:]

    def chat_send(self, conversation: str, text: str) -> dict[str, Any] | None:
        """Send one plain-text message as the signed-in user with exactly one POST.

        Args:
            conversation: A chat id or ``team/channel`` from :meth:`chat_conversations`.
            text: The message to send, not HTML.

        Returns:
            The sent message as in :meth:`chat_messages`, or ``None``
            if Graph accepted the post without returning a message.

        Raises:
            ValueError: The conversation id is malformed.
            RuntimeError: Graph or the sign-in service refused the post.
        """
        path = _chat_path(conversation)
        result = self._post(path, {"body": {"content": text, "contentType": "text"}})
        if result.get("ok") is False:
            raise RuntimeError(f"MS Teams: {_graph_reason(result)}")
        return _chat_message(result) if result.get("body") else None

    def list_teams(self, limit: int = 20) -> str:
        """List Microsoft Teams the bot/user is a member of.

        Args:
            limit: Maximum teams to return. Default: 20.

        Returns:
            JSON string with team list (id, displayName, description).
        """
        try:
            result = self._get("/me/joinedTeams", params={"$top": limit})
            if result.get("ok") is False:
                return json.dumps({"ok": False, "error": str(result.get("error", result))[:500]})
            teams = [
                {"id": t.get("id", ""), "name": t.get("displayName", "")}
                for t in result.get("value", [])
            ]
            return dump_bounded({"ok": True, "teams": teams})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_team(self, team_id: str) -> str:
        """Get details about a Microsoft Team.

        Args:
            team_id: Team ID.

        Returns:
            JSON string with team details.
        """
        try:
            result = self._get(f"/teams/{team_id}")
            return dump_bounded({"ok": True, **result})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_channels(self, team_id: str) -> str:
        """List channels in a Microsoft Team.

        Args:
            team_id: Team ID.

        Returns:
            JSON string with channel list (id, displayName, membershipType).
        """
        try:
            result = self._get(f"/teams/{team_id}/channels")
            if result.get("ok") is False:
                return json.dumps({"ok": False, "error": str(result.get("error", result))[:500]})
            channels = [
                {
                    "id": c.get("id", ""),
                    "name": c.get("displayName", ""),
                    "type": c.get("membershipType", ""),
                    "description": c.get("description", ""),
                }
                for c in result.get("value", [])
            ]
            return dump_bounded({"ok": True, "channels": channels})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_channel_messages(self, team_id: str, channel_id: str, top: int = 20) -> str:
        """List messages in a Teams channel.

        Args:
            team_id: Team ID.
            channel_id: Channel ID.
            top: Maximum messages to return. Default: 20.

        Returns:
            JSON string with message list.
        """
        try:
            result = self._get(
                f"/teams/{team_id}/channels/{channel_id}/messages",
                params={"$top": top},
            )
            if result.get("ok") is False:
                return json.dumps({"ok": False, "error": str(result.get("error", result))[:500]})
            messages = [
                {
                    "id": m.get("id", ""),
                    "from": _sender_field(m, "displayName"),
                    "body": m.get("body", {}).get("content", ""),
                    "created": m.get("createdDateTime", ""),
                }
                for m in result.get("value", [])
            ]
            return dump_bounded({"ok": True, "messages": messages})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def post_channel_message(
        self, team_id: str, channel_id: str, content: str, content_type: str = "html"
    ) -> str:
        """Post a message to a Teams channel.

        Args:
            team_id: Team ID.
            channel_id: Channel ID.
            content: Message content.
            content_type: "html" or "text". Default: "html".

        Returns:
            JSON string with ok status and message id.
        """
        try:
            result = self._post(
                f"/teams/{team_id}/channels/{channel_id}/messages",
                {"body": {"content": content, "contentType": content_type}},
            )
            if result.get("ok") is False:
                return json.dumps({"ok": False, "error": str(result.get("error", result))[:500]})
            return json.dumps({"ok": True, "id": result.get("id", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def reply_to_message(self, team_id: str, channel_id: str, message_id: str, content: str) -> str:
        """Reply to a Teams channel message.

        Args:
            team_id: Team ID.
            channel_id: Channel ID.
            message_id: Parent message ID.
            content: Reply content.

        Returns:
            JSON string with ok status and reply id.
        """
        try:
            result = self._post(
                f"/teams/{team_id}/channels/{channel_id}/messages/{message_id}/replies",
                {"body": {"content": content, "contentType": "html"}},
            )
            if result.get("ok") is False:
                return json.dumps({"ok": False, "error": str(result.get("error", result))[:500]})
            return json.dumps({"ok": True, "id": result.get("id", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_chats(self, top: int = 20) -> str:
        """List chats for the authenticated user.

        Args:
            top: Maximum chats to return. Default: 20.

        Returns:
            JSON string with chat list.
        """
        try:
            result = self._get("/me/chats", params={"$top": top})
            if result.get("ok") is False:
                return json.dumps({"ok": False, "error": str(result.get("error", result))[:500]})
            chats = [
                {"id": c.get("id", ""), "topic": c.get("topic", ""), "type": c.get("chatType", "")}
                for c in result.get("value", [])
            ]
            return dump_bounded({"ok": True, "chats": chats})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def post_chat_message(self, chat_id: str, content: str, content_type: str = "text") -> str:
        """Post a message to a Teams chat.

        Args:
            chat_id: Chat ID.
            content: Message content.
            content_type: "text" or "html". Default: "text".

        Returns:
            JSON string with ok status and message id.
        """
        try:
            result = self._post(
                f"/me/chats/{chat_id}/messages",
                {"body": {"content": content, "contentType": content_type}},
            )
            if result.get("ok") is False:
                return json.dumps({"ok": False, "error": str(result.get("error", result))[:500]})
            return json.dumps({"ok": True, "id": result.get("id", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_team_members(self, team_id: str, top: int = 50) -> str:
        """List members of a Microsoft Team.

        Args:
            team_id: Team ID.
            top: Maximum members to return. Default: 50.

        Returns:
            JSON string with member list.
        """
        try:
            result = self._get(f"/teams/{team_id}/members", params={"$top": top})
            if result.get("ok") is False:
                return json.dumps({"ok": False, "error": str(result.get("error", result))[:500]})
            members = [
                {
                    "id": m.get("id", ""),
                    "display_name": m.get("displayName", ""),
                    "email": m.get("email", ""),
                    "roles": m.get("roles", []),
                }
                for m in result.get("value", [])
            ]
            return dump_bounded({"ok": True, "members": members})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


def _graph_probe(service: str, surrogate: str, graph_base: str) -> tuple[bool, str]:
    """Run one Graph read through the boundary to validate a credential.

    The token pair lives only in the vault, so one small Graph read
    flows through the audited boundary (the daemon refreshes an expired
    access token first).  A real Graph response — even a 403 for a
    missing permission — proves the credential works, but a 401 means
    Graph rejected the token itself; a failed refresh or a Sentinel
    denial reports its reason.

    Args:
        service: Vault service the surrogate is bound to (``"msteams"``
            or the scratch ``"msteams-pending"``).
        surrogate: The surrogate bearer to present.
        graph_base: Graph API base URL.

    Returns:
        ``(ok, message)``.
    """
    from kiss.agents.third_party_agents.muse_auth.client import (
        MuseAuthError,
        MuseBoundarySession,
    )

    try:
        resp = MuseBoundarySession(service).get(
            f"{graph_base}/teams",
            headers={"Authorization": f"Bearer {surrogate}"},
            params={"$top": 1},
            timeout=30,
        )
    except MuseAuthError as e:
        return False, str(e)
    try:
        data = resp.json() if resp.content else {}
    except ValueError:
        data = {}
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict) and error.get("status") == "MUSE_AUTH_DENIED":
        return False, str(error.get("message", "denied by Muse-auth policy"))
    if resp.status_code == 401:
        # Graph documents 401 as missing/invalid authentication.
        return False, "Microsoft Graph rejected the acquired token (HTTP 401)"
    # Any other answer (including a 5xx outage) arrived with a token
    # Graph accepted; a failed refresh surfaces as a MuseAuthError above.
    return True, "Authenticated with Microsoft Teams (Muse-auth)"


def _probe_candidate_credentials(backend: MSTeamsChannelBackend, info: dict[str, str]) -> str:
    """Validate a candidate token pair without touching the live entry.

    The candidate is enrolled under the scratch service
    ``msteams-pending`` (which inherits the Graph host allowlist and
    the pinned token-endpoint list), one probe read exercises it
    through the daemon, and the scratch entry is removed again — so
    a rejected rotation can never destroy an existing working
    ``msteams`` vault credential.

    Args:
        backend: The agent's MS Teams backend (supplies the Graph base).
        info: The candidate ``oauth2_refresh_token`` payload.

    Returns:
        ``""`` on success, else the failure detail.
    """
    import contextlib
    import secrets

    from kiss.agents.third_party_agents.muse_auth.client import (
        clear_credentials,
        mint_surrogate,
        store_credentials,
    )

    # A per-attempt unique scratch service (``msteams-pending-<hex>``)
    # so two concurrent validations can never probe or clear each
    # other's candidate; it resolves to ``msteams`` for host, token
    # endpoint, and policy inheritance via service_root.
    scratch = f"msteams-pending-{secrets.token_hex(8)}"
    store_credentials(scratch, info, [])
    try:
        handle = mint_surrogate(scratch)
        if handle is None:  # pragma: no cover - defense in depth
            return "could not mint a scratch validation surrogate"
        ok, message = _graph_probe(scratch, handle.token, backend._graph_base)
        return "" if ok else message
    finally:
        with contextlib.suppress(Exception):
            clear_credentials(scratch)


def _muse_authenticate(
    backend: MSTeamsChannelBackend,
    tenant_id: str,
    info: dict[str, Any],
    bot_id: str,
) -> str:
    """Enroll an MS Teams token pair into the Muse vault and validate it.

    *info* is the ``oauth2_refresh_token`` pair a device code sign-in
    produced.  The candidate is validated FIRST, against a
    scratch ``-pending`` enrollment, so a rejected credential mutates
    nothing — neither the config nor an existing working vault
    credential.  Only proven credentials replace the live enrollment:
    the non-secret ``tenant_id``/``bot_id`` metadata is
    written to ``config.json``, and the secret material goes straight
    into the vault, never to disk outside it.  The two are one
    enrollment (:func:`enroll_credential`): a competing sign-in or clear
    lands whole before or after it, and a store that did not land puts
    the previous metadata back.  The vault is never cleared, because
    whichever credential it holds at that point (the untouched old one
    or the just-validated new one) is worth keeping; once the
    enrollment is committed, a backend that cannot be wired is reported
    and the enrollment stays.

    Args:
        backend: The agent's MS Teams backend to (re)wire.
        tenant_id: Tenant the user signed in to (already validated).
        info: The vault ``authorized_user_info`` payload.
        bot_id: Optional bot user ID kept as config metadata.

    Returns:
        JSON string with the validation result.
    """
    try:
        failure = _probe_candidate_credentials(backend, info)
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})
    if failure:
        return json.dumps({"ok": False, "error": failure})
    meta = {"tenant_id": tenant_id}
    if bot_id:
        meta["bot_id"] = bot_id
    try:
        enroll_credential(_config.path, meta, "msteams", info)
        wired = backend._wire_muse()
    except Exception as e:
        backend._access_token = ""
        backend._http = requests
        return json.dumps({"ok": False, "error": str(e)})
    if not wired:  # pragma: no cover - the credential was just stored
        return json.dumps({"ok": False, "error": backend._connection_info})
    backend._connection_info = "Authenticated with Microsoft Teams (Muse-auth)"
    return json.dumps({"ok": True, "message": "MS Teams credentials saved (Muse-auth)."})


class MSTeamsAgent(BaseChannelAgent):
    """Channel agent with Microsoft Teams Graph API tools."""

    channel_system_prompt = connect_prompt(
        "msteams",
        "Microsoft Teams",
        "authenticate_msteams()",
        "It uses the KISS Microsoft Entra app, so no app has to be registered and "
        "its page only asks for a work or school account and for Accept; Graph "
        "calls then act as that user. Pass tenant_id=... only to restrict sign-in "
        "to one directory.",
    ).lstrip()

    def __init__(self) -> None:
        super().__init__("MS Teams Agent")
        self._backend = MSTeamsChannelBackend()
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if not muse_auth_enabled():
            return
        # The backend wires its vault surrogate and boundary session on
        # the first request, so building the tool list (``sea lint``,
        # ``sea docs``, run start) touches no daemon.
        self._backend._lazy_muse = True

    def _is_authenticated(self) -> bool:
        """Return True if the backend holds a vault surrogate or the vault has a credential."""
        backend = self._backend
        if backend._access_token:
            return True
        if not backend._lazy_muse:
            return False
        from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

        return vault_has_credentials("msteams")

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_msteams_auth() -> str:
            """Check if MS Teams is connected and the credential works.

            Returns:
                Authentication status or instructions.
            """
            backend = agent._backend
            if backend._wire_deferred() is not None or not backend._access_token:
                return _NOT_AUTHENTICATED
            ok, message = backend._muse_probe()
            if ok:
                return json.dumps({"ok": True, "message": "MS Teams authenticated (Muse-auth)."})
            return json.dumps({"ok": False, "error": message})

        def authenticate_msteams(tenant_id: str = "", bot_id: str = "", scopes: str = "") -> str:
            """Connect MS Teams by browser sign-in (device code flow).

            Starts the Microsoft identity platform device code flow with
            the KISS-owned multi-tenant app ($KISS_MSTEAMS_CLIENT_ID
            overrides its client ID) and returns a ``consent_required``
            answer whose ``instructions`` say who enters the code and
            consents on the page: you, when it opened in the user's own
            Chrome or in the Browser tab, else the user (ask_user_question);
            then call finish_msteams_auth().  The resulting delegated Graph
            token acts as the signed-in user.

            Args:
                tenant_id: Optional Azure tenant (GUID or verified domain)
                    to restrict sign-in to one directory; default
                    "organizations" accepts any work or school account.
                bot_id: Optional user ID whose messages poll mode ignores.
                scopes: Space-separated delegated scopes (default covers
                    teams, channels, chats and members, plus
                    offline_access for refresh).

            Returns:
                A consent_required JSON answer or an error message.
            """
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            if not muse_auth_enabled():
                return json.dumps({"ok": False, "error": _muse_required()})
            client_id = oauth_client_id("msteams")
            if not client_id:
                return json.dumps(
                    {"ok": False, "error": missing_client_id_error("msteams", "Microsoft Teams")}
                )
            tenant_id = tenant_id.strip() or _DEFAULT_TENANT
            if not _TENANT_ID_RE.fullmatch(tenant_id):
                return json.dumps(
                    {
                        "ok": False,
                        "error": "tenant_id must be a GUID or verified domain "
                        "(letters, digits, '.', '_', '-').",
                    }
                )
            try:
                session = DeviceFlowSession(
                    "msteams",
                    _device_provider(tenant_id),
                    client_id,
                    scopes.strip() or _DEFAULT_DELEGATED_SCOPES,
                )
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})
            # The metadata the finish step needs rides on the session; the
            # stored configuration is untouched until the sign-in lands.
            session.options["tenant_id"] = tenant_id
            session.options["bot_id"] = bot_id.strip()
            session.register()
            return json.dumps(consent_required("msteams", "Microsoft Teams", session))

        def finish_msteams_auth() -> str:
            """Complete a browser sign-in started by authenticate_msteams().

            Call once the code is entered and consent given (by you in the
            user's Chrome or in the Browser tab, else when the user reports
            it); the delegated token pair is validated with a Graph
            read through the Muse boundary and stored in the vault, where
            the daemon refreshes it with the public client ID.

            Returns:
                The validation result, a pending status while the user has
                not consented yet, or an error message.
            """
            session, status = ConsentSession.finish("msteams")
            if status == "pending":
                return json.dumps(consent_pending())
            if not isinstance(session, DeviceFlowSession) or session.result is None:
                return json.dumps({"ok": False, "error": f"MS Teams sign-in failed: {status}"})
            grant = TokenGrant.from_session(session)
            tenant_id = str(session.options.get("tenant_id") or "")
            if not grant.refresh_token:
                return json.dumps(
                    {
                        "ok": False,
                        "error": "Microsoft issued no refresh token; include "
                        "offline_access in the scopes and sign in again.",
                    }
                )
            info = grant.vault_credential(
                session.provider.token_url, session.client_id, refresh_scope=session.scope
            )
            return _muse_authenticate(
                agent._backend,
                tenant_id,
                info,
                str(session.options.get("bot_id") or ""),
            )

        def clear_msteams_auth() -> str:
            """Clear the stored MS Teams credentials.

            Returns:
                Status message.
            """
            ConsentSession.cancel_active("msteams")
            # One clear: a sign-in lands whole before it or whole after.
            clear_enrollment(_config.path, "msteams")
            agent._backend._access_token = ""
            agent._backend._http = requests
            return "MS Teams authentication cleared."

        return [check_msteams_auth, authenticate_msteams, finish_msteams_auth, clear_msteams_auth]


def _make_backend() -> MSTeamsChannelBackend:
    """Create a backend for channel poll mode.

    Only the stored sign-in is checked here.  The caller's ``connect()``
    wires the Muse boundary, once: wired here too, every tick minted a
    surrogate that ``connect()`` replaced.
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled
    from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

    if muse_auth_enabled() and vault_has_credentials("msteams"):
        return MSTeamsChannelBackend()
    print("Not authenticated. Run: kiss-msteams -t 'authenticate'")
    sys.exit(1)


def main() -> None:
    """Run the MSTeamsAgent from the command line with chat persistence."""
    channel_main(
        MSTeamsAgent,
        "kiss-msteams",
        channel_name="MS Teams",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

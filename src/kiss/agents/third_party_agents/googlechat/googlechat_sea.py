# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Google Chat Agent — channel agent with Google Chat API tools.

Provides access to Google Chat as the user, who signs in to Google
directly (see :mod:`._google_oauth`), or as a Chat bot with a service
account stored at
``$KISS_HOME/third_party_agents/googlechat/service_account.json``.
Google serves the Chat API to Google Workspace accounts only, and its
calls that create, update or delete only to a Cloud project in which a
Chat app is configured.

Usage::

    agent = GoogleChatAgent()
    agent.run(prompt_template="List all spaces I'm a member of")
"""

from __future__ import annotations

import json
import math
import re
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from itertools import islice
from operator import itemgetter
from pathlib import Path
from typing import Any

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents import channel_accounts
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ToolMethodBackend,
    channel_main,
    dump_bounded,
    write_private_file,
)
from kiss.agents.third_party_agents._google_oauth import GoogleHttp, is_connected
from kiss.agents.third_party_agents._google_oauth import (
    connection_status as google_connection_status,
)
from kiss.agents.third_party_agents._google_workspace_utils import (
    google_auth_prompt,
    make_google_auth_tools,
)
from kiss.core import guest
from kiss.core.browser_handoff import portal_handoff
from kiss.core.config import kiss_home

_SERVICE = "googlechat"
# Where the Chat app of the OAuth client's project is configured.
_CHAT_APP_PAGE = "https://console.cloud.google.com/apis/api/chat.googleapis.com/hangouts-chat"
# The ``opener`` of a key file the agent names: ``os.open`` for the owner; a
# guest's file (:mod:`kiss.core.guest`) is one the guest may read.
_open_for_user = partial(guest.open_file, work_dir="")


def connection_status() -> str:
    """Return the connection status of this service (the cron pre-flight hook).

    A stored service-account key (``service_account.json``, the Chat-bot
    path) that parses wins, as it does in ``_load_service``: ``"ACTIVE"``
    without a network call.  Otherwise the status of the user's Google
    sign-in: ``""`` when not connected, ``"ACTIVE"``, ``"EXPIRED"`` when
    Google refused the stored refresh token, or ``"UNKNOWN"`` when the
    check failed.
    """
    if _service_account_credentials(_stored_key()) is not None:
        return "ACTIVE"
    return google_connection_status(_SERVICE)


# Scopes of the service-account (Chat bot) credentials; the user sign-in
# asks for the ones in ``_google_oauth.SCOPES``.
_SCOPES = [
    "https://www.googleapis.com/auth/chat.messages",
    "https://www.googleapis.com/auth/chat.spaces",
    "https://www.googleapis.com/auth/chat.memberships",
]


class GooglechatSea(ChannelSea):
    """The ``/googlechat`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/googlechat help``."""
        return (
            "Lists, gets and creates Google Chat spaces, lists their members, and reads, posts, "
            "edits and deletes messages as the user signed in to Google or as a Chat bot "
            'with a service account; use `run_agent(agent="googlechat", task="...")` or the '
            "`kiss-gchat -t '...'` CLI."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Google Chat channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials recorded under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + GoogleChatAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + GoogleChatAgent.channel_system_prompt


def _write_failed(error: Exception) -> str:
    """Answer a create, update or delete that Google Chat refused.

    Chat refuses every write of a project without a configured Chat app
    ("Google Chat app not found"): its configuration page is then opened
    for the user (:func:`~kiss.core.browser_handoff.portal_handoff`).

    Args:
        error: What the call raised.

    Returns:
        JSON with ``ok`` false and the error; for a missing Chat app
        also the ``instructions`` for its opened configuration page.
    """
    answer: dict[str, Any] = {"ok": False, "error": str(error)}
    if "Chat app not found" in answer["error"]:
        answer["instructions"] = (
            "Configure the Chat app on its page (a name, an avatar URL and a "
            "description), then repeat the call. " + portal_handoff(_CHAT_APP_PAGE)
        )
    return json.dumps(answer)


def _gchat_dir() -> Path:
    """Return the Google Chat credential directory, honoring ``KISS_HOME``.

    Returns:
        Path to ``$KISS_HOME/third_party_agents/googlechat`` (defaults to
        ``$KISS_HOME/third_party_agents/googlechat``).
    """
    return kiss_home() / "third_party_agents" / "googlechat"


def _service_account_path() -> Path:
    """Return the path to the service account JSON file of the bound account.

    Returns:
        The file in :func:`_gchat_dir` for the account ``default``, in
        its ``accounts/<account>/`` folder for another one
        (:func:`channel_accounts.path`).
    """
    return channel_accounts.path(_gchat_dir(), "service_account.json")


def _stored_key() -> str:
    """Return the text of the stored service account JSON file, ``""`` when none can be read."""
    try:
        return _service_account_path().read_text(encoding="utf-8")
    except (OSError, ValueError):
        return ""


def _named_key(sa_file: Path) -> str:
    """Return the text of a service account JSON file the agent names, ``""`` when unreadable.

    Raises:
        guest.Refused: A guest named a file the guest may not read.
    """
    try:
        with open(sa_file, encoding="utf-8", opener=_open_for_user) as key_file:
            return key_file.read()
    except (OSError, ValueError):
        return ""


def _service_account_credentials(key: str) -> Any:
    """Parse the text of a service-account key into credentials, without a network call.

    Args:
        key: Text of a service account JSON file.

    Returns:
        ``google.oauth2.service_account.Credentials``, or None when
        *key* is empty or not a service-account key.
    """
    try:
        from google.oauth2 import service_account

        return service_account.Credentials.from_service_account_info(
            json.loads(key), scopes=_SCOPES
        )
    except Exception:
        return None


def _load_service(key: str = "") -> Any:
    """Load a Google Chat API service from a service account or the user's sign-in.

    A service account (Chat bot) wins when its key parses;
    otherwise the stored Google sign-in is used.

    Args:
        key: Text of a service account JSON file. If empty, the stored
            ``service_account.json`` is used when present.

    Returns:
        Google Chat API service resource, or None on failure.
    """
    from googleapiclient.discovery import build

    creds = _service_account_credentials(key or _stored_key())
    if creds is not None:
        try:
            return build("chat", "v1", credentials=creds)
        except Exception:
            pass

    if key or not is_connected(_SERVICE):
        return None
    return build("chat", "v1", http=GoogleHttp(_SERVICE), static_discovery=True)


# Most spaces whose messages are read in one run, and the fewest messages asked of each:
# the messages without text that are left out must not use up the page.
_MAX_RECENT_SPACES = 40
_MIN_RECENT_PAGE = 100
# Most pages of one listing that are read (one request each): Chat may answer with fewer
# entries than asked for and the token of the next page.
_MAX_LIST_PAGES = 5
# Start of the custom ID of every message this connector creates: a poll knows them by it.
_OWN_ID_PREFIX = "client-kiss-"
# The resource name of a space, as Chat's API takes it.
_SPACE_NAME = re.compile(r"spaces/[\w-]+")


def _pages(collection: Any, request: Any, key: str) -> Iterator[tuple[list[dict[str, Any]], bool]]:
    """Yield the pages of a ``list`` call of the Chat API, each read when it is asked for.

    Args:
        collection: The resource *request* comes from (``spaces()`` or
            ``spaces().messages()``).
        request: Its ``list`` request for the first page.
        key: The name of the entries in an answer (``"spaces"`` or
            ``"messages"``).

    Yields:
        The entries of a page, in the order Chat lists them, and
        whether Chat has a page after it.
    """
    while request is not None:
        answer = request.execute()
        request = collection.list_next(request, answer)
        yield answer.get(key, []), request is not None


def _listed(collection: Any, request: Any, key: str) -> Iterator[dict[str, Any]]:
    """Yield the entries of the first :data:`_MAX_LIST_PAGES` pages of a ``list`` call.

    The next page is asked for only when the caller wants more entries
    than the pages so far hold.  The arguments are those of :func:`_pages`.
    """
    for page, _ in islice(_pages(collection, request, key), _MAX_LIST_PAGES):
        yield from page


def _text(msg: dict[str, Any]) -> str:
    """Return what *msg* says, stripped: its text, else the description of its cards."""
    return str(msg.get("text") or "").strip() or str(msg.get("fallbackText") or "").strip()


def _epoch(timestamp: str) -> float:
    """Return the epoch seconds of *timestamp* (RFC 3339, as Chat writes it), 0.0 for ``""``."""
    return datetime.fromisoformat(timestamp).timestamp() if timestamp else 0.0


def _last_active(space: dict[str, Any]) -> float:
    """Sort key: when the last message of *space* was sent, 0.0 when Chat does not say."""
    return _epoch(space.get("lastActiveTime", ""))


def _space_label(space: dict[str, Any]) -> str:
    """Return a readable name for *space*, an entry of ``spaces.list``."""
    if space.get("spaceType") == "DIRECT_MESSAGE":
        return "direct message"
    return str(space.get("displayName") or "group chat")


def _listed_spaces(spaces: Any) -> list[dict[str, Any]]:
    """Read the signed-in identity's spaces, following Chat's next-page tokens."""
    return list(_listed(spaces, spaces.list(pageSize=1000), "spaces"))


def _user_label(user: dict[str, Any]) -> str:
    """Return the user's display name, or resource name when the profile is not visible."""
    return str(user.get("displayName") or user.get("name", ""))


def _member_names(spaces: Any, space: str) -> dict[str, str]:
    """Map each member's resource name (``users/...``) to the name shown in a chat."""
    memberships = spaces.members().list(parent=space).execute().get("memberships", [])
    users = (membership.get("member", {}) for membership in memberships)
    return {user["name"]: _user_label(user) for user in users if user.get("name")}


def _own_user(spaces: Any, listed: list[dict[str, Any]]) -> str:
    """Return the resource name (``users/...``) of the signed-in user, ``""`` when unknown.

    No Chat API call that the sign-in's scopes cover names its caller.
    A direct message has two members, the caller and one other, so the
    one member that two direct messages share is the caller.

    Args:
        spaces: The ``spaces()`` resource of the Chat service.
        listed: The caller's spaces, as ``spaces.list`` returns them.

    Returns:
        The user's resource name; ``""`` with fewer than two direct
        messages, and for a Chat bot, whose own membership Chat does
        not list.
    """
    direct = [space["name"] for space in listed if space.get("spaceType") == "DIRECT_MESSAGE"]
    if len(direct) < 2:
        return ""
    shared = _member_names(spaces, direct[0]).keys() & _member_names(spaces, direct[1]).keys()
    return shared.pop() if len(shared) == 1 else ""


def _chat_message(msg: dict[str, Any], mine: bool) -> dict[str, Any]:
    """Return a listed or newly created message in the Meetings chat format."""
    return {
        "id": msg.get("name", ""),
        "time": _epoch(msg.get("createTime", "")),
        "sender": _user_label(msg.get("sender", {})),
        "text": _text(msg),
        "mine": mine,
    }


class GoogleChatChannelBackend(ToolMethodBackend):
    """Channel backend for Google Chat API.

    A result of more than 8,000 characters is cut inside its values and
    says ``"truncated": true`` (:func:`dump_bounded`).
    """

    def __init__(self) -> None:
        self._service: Any = None
        self._prepared = False  # the factory loaded _service for the first connect()
        self._connection_info: str = ""

    def connect(self) -> bool:
        """Authenticate with Google Chat; the connect after the factory keeps its service."""
        service = self._service if self._prepared else _load_service()
        self._prepared = False
        if not service:  # pragma: no branch
            self._connection_info = "No Google Chat credentials found."
            return False
        self._service = service
        self._connection_info = "Authenticated with Google Chat"
        return True

    def find_channel(self, name: str) -> str | None:
        """Find a Google Chat space by display name; a resource name (``spaces/<ID>``) is the space.

        Raises:
            RuntimeError: When no space on the pages searched has the
                name and Chat lists more: the space was not looked at,
                which is not the same as there being none.
            googleapiclient.errors.HttpError: When Chat refuses the
                listing; a failed listing is a failed tick, not a missing
                space.
        """
        if not self._service:  # pragma: no branch
            return None
        if _SPACE_NAME.fullmatch(name):
            return name
        spaces = self._service.spaces()
        more = False
        pages = _pages(spaces, spaces.list(pageSize=100), "spaces")
        for page, more in islice(pages, _MAX_LIST_PAGES):
            for space in page:
                if space.get("displayName") == name:
                    return str(space["name"])
        if more:
            raise RuntimeError(
                f"Google Chat lists more spaces than the {_MAX_LIST_PAGES} pages searched, "
                f"none of which is named {name!r}"
            )
        return None

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Return whether this connector created *msg*: a reply of the gateway or a tool's post.

        Answered, each reply of the gateway started the next task.

        Args:
            msg: Message dict from :meth:`poll_messages`.
        """
        return bool(msg.get("own"))

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Return the next page of the messages of a space after the cursor *oldest*, oldest first.

        The cursor is the creation time of the last message returned,
        and Chat's filter on it is strict.  While Chat has a further
        page, the cursor names it as well (``"<time> <time the listing
        started after> <page token>"``) and the next poll reads on
        there: a message created at the same time as the last one of a
        page is not left behind the cursor.  A poll asks for
        :data:`_MAX_LIST_PAGES` pages at most, the ones that hold
        nothing included.  When Chat refuses the page token, the
        listing starts again after the last message returned.
        A message this connector created is marked ``own``.

        Raises:
            googleapiclient.errors.HttpError: Chat refused the listing;
                the runner counts a failed tick and keeps its cursor.
        """
        from googleapiclient.errors import HttpError

        if not self._service or not channel_id:  # pragma: no branch
            return [], oldest
        last, _, listing = oldest.partition(" ")
        after, _, token = listing.partition(" ")
        history = self._service.spaces().messages()
        page: list[dict[str, Any]] = []
        for _ in range(_MAX_LIST_PAGES):
            kwargs: dict[str, Any] = {
                "parent": channel_id,
                "pageSize": limit,
                "orderBy": "createTime asc",
            }
            if token:
                kwargs["pageToken"] = token
            else:
                after = last
            if after and after != "0":
                kwargs["filter"] = f'createTime > "{after}"'
            try:
                answer = history.list(**kwargs).execute()
            except HttpError as error:
                if not token or error.status_code != 400:
                    raise
                token = ""  # Chat no longer knows the page
                continue
            page, token = answer.get("messages", []), answer.get("nextPageToken", "")
            if page or not token:
                break
        messages = [
            {
                "ts": msg.get("createTime", ""),
                "user": msg.get("sender", {}).get("name", ""),
                "text": msg.get("text", ""),
                "name": msg.get("name", ""),
                "thread": msg.get("thread", {}).get("name", ""),
                "thread_ts": msg.get("thread", {}).get("name", ""),
                "own": msg.get("clientAssignedMessageId", "").startswith(_OWN_ID_PREFIX),
            }
            for msg in page
        ]
        if messages:
            last = messages[-1]["ts"]
        return messages, f"{last} {after} {token}" if token else last

    def _create(self, space: str, text: str, thread: str) -> dict[str, Any]:
        """Create a message in *space* and return it as Chat stored it.

        Its custom ID starts with :data:`_OWN_ID_PREFIX`, by which
        :meth:`poll_messages` knows it as this connector's own.  For a
        *thread* (a resource name, else a thread key of this app) Chat
        is asked to reply there or fail: given the thread alone, it
        starts a new one.
        """
        body: dict[str, Any] = {"text": text}
        options = {"messageId": _OWN_ID_PREFIX + uuid.uuid4().hex}
        if thread:
            body["thread"] = {"name" if thread.startswith("spaces/") else "threadKey": thread}
            options["messageReplyOption"] = "REPLY_MESSAGE_OR_FAIL"
        created: dict[str, Any] = (
            self._service.spaces().messages().create(parent=space, body=body, **options).execute()
        )
        return created

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a Google Chat message, as a reply in the thread *thread_ts* when one is named."""
        if not self._service:  # pragma: no branch
            return
        self._create(channel_id, text, thread_ts)

    def recent_messages(self, since: float, limit: int) -> list[dict[str, Any]]:
        """List the newest messages of the spaces the signed-in identity is a member of.

        Reads only, with GET requests: nothing is marked as read.
        ``spaces.list`` names the spaces.  Those whose last message is
        older than *since* are left out, and of the rest the
        :data:`_MAX_RECENT_SPACES` most recently active (one without
        the time of its last message counts as least active) are read
        with ``spaces.messages.list``, newest message first, until a
        space gave *limit* messages with a text.  Chat may answer a
        listing with a part of what was asked for and the token of the
        next page, which is followed (:func:`_listed`).  Chat lists
        neither deleted messages nor join and leave announcements; a
        message whose text and description of its cards are both blank
        is left out.  Chat's time filter is strict and is given whole
        seconds, so it is asked from the whole second before *since*: a
        message of that second may come back with the others.

        Args:
            since: Epoch seconds from which messages are wanted.
            limit: Most messages to return.

        Returns:
            ``{"time", "sender", "where", "text", "mine"}`` dicts, newest
            first (see :mod:`kiss.agents.third_party_agents.recent_messages`).
            ``mine`` is false for every message when :func:`_own_user`
            cannot tell who the user is.

        Raises:
            RuntimeError: Google Chat is not connected.
            googleapiclient.errors.HttpError: Google Chat refused a request.
        """
        if self._service is None:
            raise RuntimeError("Google Chat is not connected")
        spaces = self._service.spaces()
        listed = _listed_spaces(spaces)
        me = _own_user(spaces, listed)
        active = [
            space
            for space in listed
            if "lastActiveTime" not in space or _last_active(space) >= since
        ]
        active.sort(key=_last_active, reverse=True)
        # Chat's filter is strict (>): from the second before *since* it keeps a message sent at it.
        after = datetime.fromtimestamp(math.ceil(since) - 1, UTC).isoformat()
        history = spaces.messages()
        messages = []
        for space in active[:_MAX_RECENT_SPACES]:
            where = _space_label(space)
            request = history.list(
                parent=space["name"],
                pageSize=max(limit, _MIN_RECENT_PAGE),
                filter=f'createTime > "{after}"',
                orderBy="createTime desc",
            )
            for msg in islice(filter(_text, _listed(history, request, "messages")), limit):
                sender = msg.get("sender", {})
                messages.append(
                    {
                        "time": _epoch(msg.get("createTime", "")),
                        "sender": _user_label(sender),
                        "where": where,
                        "text": _text(msg),
                        "mine": me != "" and sender.get("name") == me,
                    }
                )
        messages.sort(key=itemgetter("time"), reverse=True)
        return messages[:limit]

    @contextmanager
    def _chat_spaces(self, conversation: str | None = None) -> Iterator[Any]:
        """Use the signed-in service and show the reason for a refusal, not the request URL."""
        from googleapiclient.errors import HttpError

        if conversation is not None and not _SPACE_NAME.fullmatch(conversation):
            raise ValueError("Invalid Google Chat space name")
        if self._service is None:
            self.connect()
        if self._service is None:
            raise RuntimeError("Google Chat is not connected")
        try:
            yield self._service.spaces()
        except HttpError as error:
            raise RuntimeError(f"Google Chat: {error.reason}") from error

    def chat_conversations(self, limit: int) -> list[dict[str, Any]]:
        """List up to *limit* of the user's spaces, most recently active first.

        Unnamed direct and group chats show their participants. Only
        spaces in the result need a membership lookup. The space's
        resource name is its conversation ID for reads and sends.

        Raises:
            RuntimeError: Google Chat is not connected or refused a read.
        """
        kinds = {"DIRECT_MESSAGE": "direct", "GROUP_CHAT": "group"}
        with self._chat_spaces() as spaces:
            listed = _listed_spaces(spaces)
            listed.sort(key=_last_active, reverse=True)
            conversations = []
            for space in listed[:limit]:
                name = space.get("displayName")
                if not name:
                    members = _member_names(spaces, space["name"])
                    name = ", ".join(members.values()) or space["name"]
                conversations.append({
                    "id": space["name"],
                    "name": name,
                    "kind": kinds.get(space.get("spaceType", ""), "channel"),
                    "where": "",
                    "time": _last_active(space),
                })
            return conversations

    def chat_messages(self, conversation: str, limit: int) -> list[dict[str, Any]]:
        """Read the newest *limit* texts of *conversation*, oldest first, without marking read.

        The conversation is a space resource name. As in :meth:`recent_messages`,
        ``mine`` is false when the caller cannot be identified from two direct chats.

        Raises:
            ValueError: The conversation is not a space resource name.
            RuntimeError: Google Chat is not connected or refused a read.
        """
        with self._chat_spaces(conversation) as spaces:
            me = _own_user(spaces, _listed_spaces(spaces))
            history = spaces.messages()
            request = history.list(parent=conversation, pageSize=limit, orderBy="createTime desc")
            messages = []
            for msg in islice(filter(_text, _listed(history, request, "messages")), limit):
                mine = me != "" and msg.get("sender", {}).get("name") == me
                messages.append(_chat_message(msg, mine))
            messages.reverse()
            return messages

    def chat_send(self, conversation: str, text: str) -> dict[str, Any] | None:
        """Post *text* once to the space named *conversation* as the signed-in identity.

        Return the created message as in :meth:`chat_messages`, marked as
        the user's own, or ``None`` if Chat returned no message.

        Raises:
            ValueError: The conversation is not a space resource name.
            RuntimeError: Google Chat is not connected or refused the write.
        """
        with self._chat_spaces(conversation):
            created = self._create(conversation, text, "")
            return _chat_message(created, mine=True) if created else None

    def list_spaces(self, page_size: int = 20, page_token: str = "") -> str:
        """List Google Chat spaces (rooms and DMs).

        Args:
            page_size: Maximum spaces to return. Default: 20.
            page_token: Pagination token from a previous response.

        Returns:
            JSON string with space list (name, displayName, type).
        """
        assert self._service is not None
        try:
            kwargs: dict[str, Any] = {"pageSize": page_size}
            if page_token:  # pragma: no branch
                kwargs["pageToken"] = page_token
            resp = self._service.spaces().list(**kwargs).execute()
            spaces = [
                {
                    "name": s.get("name", ""),
                    "display_name": s.get("displayName", ""),
                    "type": s.get("type", ""),
                }
                for s in resp.get("spaces", [])
            ]
            result: dict[str, Any] = {"ok": True, "spaces": spaces}
            if resp.get("nextPageToken"):  # pragma: no branch
                result["next_page_token"] = resp["nextPageToken"]
            return dump_bounded(result)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_space(self, space_name: str) -> str:
        """Get information about a Google Chat space.

        Args:
            space_name: Space resource name (e.g. "spaces/ABCDEF").

        Returns:
            JSON string with space details.
        """
        assert self._service is not None
        try:
            space = self._service.spaces().get(name=space_name).execute()
            return dump_bounded({"ok": True, "space": space})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_members(self, space_name: str, page_size: int = 20, page_token: str = "") -> str:
        """List members of a Google Chat space.

        Args:
            space_name: Space resource name.
            page_size: Maximum members to return. Default: 20.
            page_token: Pagination token.

        Returns:
            JSON string with member list.
        """
        assert self._service is not None
        try:
            kwargs: dict[str, Any] = {"parent": space_name, "pageSize": page_size}
            if page_token:  # pragma: no branch
                kwargs["pageToken"] = page_token
            resp = self._service.spaces().members().list(**kwargs).execute()
            members = resp.get("memberships", [])
            result: dict[str, Any] = {"ok": True, "members": members}
            if resp.get("nextPageToken"):  # pragma: no branch
                result["next_page_token"] = resp["nextPageToken"]
            return dump_bounded(result)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_messages(
        self,
        space_name: str,
        page_size: int = 20,
        page_token: str = "",
        filter: str = "",
    ) -> str:
        """List messages in a Google Chat space.

        Args:
            space_name: Space resource name (e.g. "spaces/ABCDEF").
            page_size: Maximum messages to return. Default: 20.
            page_token: Pagination token.
            filter: Optional filter (e.g. 'createTime > "2024-01-01T00:00:00Z"').

        Returns:
            JSON string with message list.
        """
        assert self._service is not None
        try:
            kwargs: dict[str, Any] = {
                "parent": space_name,
                "pageSize": page_size,
                "orderBy": "createTime desc",
            }
            if page_token:  # pragma: no branch
                kwargs["pageToken"] = page_token
            if filter:  # pragma: no branch
                kwargs["filter"] = filter
            resp = self._service.spaces().messages().list(**kwargs).execute()
            messages = [
                {
                    "name": m.get("name", ""),
                    "text": m.get("text", ""),
                    "sender": m.get("sender", {}).get("displayName", ""),
                    "create_time": m.get("createTime", ""),
                    "thread": m.get("thread", {}).get("name", ""),
                }
                for m in resp.get("messages", [])
            ]
            result: dict[str, Any] = {"ok": True, "messages": messages}
            if resp.get("nextPageToken"):  # pragma: no branch
                result["next_page_token"] = resp["nextPageToken"]
            return dump_bounded(result)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_message(self, message_name: str) -> str:
        """Get a specific Google Chat message.

        Args:
            message_name: Message resource name (e.g. "spaces/X/messages/Y").

        Returns:
            JSON string with message details.
        """
        assert self._service is not None
        try:
            msg = self._service.spaces().messages().get(name=message_name).execute()
            return dump_bounded({"ok": True, "message": msg})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def post_message(self, space_name: str, text: str, thread_key: str = "") -> str:
        """Send a message to a Google Chat space.

        Args:
            space_name: Space resource name (e.g. "spaces/ABCDEF").
            text: Message text.
            thread_key: Optional thread to reply in: its resource name
                ("spaces/X/threads/Y", as list_messages returns it) or a
                thread key of this app. Empty starts a new thread.

        Returns:
            JSON string with ok status and message name.
        """
        assert self._service is not None
        try:
            msg = self._create(space_name, text, thread_key)
            return json.dumps(
                {
                    "ok": True,
                    "name": msg.get("name", ""),
                    "create_time": msg.get("createTime", ""),
                }
            )
        except Exception as e:
            return _write_failed(e)

    def update_message(self, message_name: str, text: str) -> str:
        """Update an existing Google Chat message.

        Args:
            message_name: Message resource name.
            text: New message text.

        Returns:
            JSON string with ok status.
        """
        assert self._service is not None
        try:
            self._service.spaces().messages().update(
                name=message_name,
                body={"text": text},
                updateMask="text",
            ).execute()
            return json.dumps({"ok": True})
        except Exception as e:
            return _write_failed(e)

    def delete_message(self, message_name: str) -> str:
        """Delete a Google Chat message.

        Args:
            message_name: Message resource name.

        Returns:
            JSON string with ok status.
        """
        assert self._service is not None
        try:
            self._service.spaces().messages().delete(name=message_name).execute()
            return json.dumps({"ok": True})
        except Exception as e:
            return _write_failed(e)

    def create_space(self, display_name: str, space_type: str = "SPACE") -> str:
        """Create a new Google Chat space.

        Args:
            display_name: Space display name.
            space_type: Space type ("SPACE" or "GROUP_CHAT"). Default: "SPACE".

        Returns:
            JSON string with space name and display name.
        """
        assert self._service is not None
        try:
            space = (
                self._service.spaces()
                .create(
                    body={
                        "displayName": display_name,
                        "spaceType": space_type,
                    }
                )
                .execute()
            )
            return json.dumps(
                {
                    "ok": True,
                    "name": space.get("name", ""),
                    "display_name": space.get("displayName", ""),
                }
            )
        except Exception as e:
            return _write_failed(e)


class GoogleChatAgent(BaseChannelAgent):
    """Channel agent with Google Chat API tools.

    Example::

        agent = GoogleChatAgent()
        result = agent.run(prompt_template="List all spaces")
    """

    channel_system_prompt = google_auth_prompt(_SERVICE, "Google Chat") + (
        " Google serves the Chat API to Google Workspace accounts only (a personal "
        "Gmail account is refused). Reading needs nothing more; a call that creates, "
        "updates or deletes (sending a message is one) also needs a Chat app "
        "configured in the project of the OAuth client: give the app a name, an "
        f"avatar URL and a description at {_CHAT_APP_PAGE} (a write refused for a "
        "missing Chat app opens that page for you). "
        "To act as a Chat bot instead, call authenticate_googlechat_service_account() "
        "with the path of the bot's service account JSON key."
    )

    def __init__(self) -> None:
        super().__init__("Google Chat Agent")
        self._backend = GoogleChatChannelBackend()
        service = _load_service()
        if service:  # pragma: no branch
            self._backend._service = service

    def _is_authenticated(self) -> bool:
        """Return True if a service account is loaded or a Google sign-in is stored."""
        return self._backend._service is not None or is_connected(_SERVICE)

    def _forget_service_account(self) -> None:
        """Drop the loaded Chat service and delete the stored service-account key."""
        self._backend._service = None
        _service_account_path().unlink(missing_ok=True)

    def _get_auth_tools(self) -> list:
        """Return the Google sign-in tools plus the service-account tool."""
        agent = self

        def authenticate_googlechat_service_account(service_account_json_path: str = "") -> str:
            """Authenticate Google Chat as a Chat bot with a service account key.

            A key outside the default location is copied there so later
            runs find it.

            Args:
                service_account_json_path: Path to the service account JSON
                    key. If empty, the default service_account.json is used.

            Returns:
                JSON with ok status, or an error message.
            """
            stored = _service_account_path()
            source = Path(service_account_json_path) if service_account_json_path else stored
            try:
                # Read once: the key that is checked is the key that is stored.
                key = _named_key(source) if service_account_json_path else _stored_key()
            except guest.Refused as e:
                return json.dumps({"ok": False, "error": str(e)})
            service = _load_service(key) if key else None
            if service is None:
                return json.dumps({
                    "ok": False,
                    "error": f"Could not load a service account key from {source}.",
                })
            if source.resolve() != stored.resolve():
                write_private_file(stored, key)
            agent._backend._service = service
            return json.dumps({"ok": True, "message": "Google Chat service account loaded."})

        return [
            *make_google_auth_tools(
                self,
                _SERVICE,
                "Google Chat",
                self._backend.connect,
                self._forget_service_account,
                connection_status,
            ),
            authenticate_googlechat_service_account,
        ]


def _make_backend() -> GoogleChatChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = GoogleChatChannelBackend()
    service = _load_service()
    if not service:  # pragma: no branch
        print("Not authenticated. Run: kiss-gchat -t 'authenticate'")
        sys.exit(1)
    backend._service = service
    backend._prepared = True
    return backend


def main() -> None:
    """Run the GoogleChatAgent from the command line with chat persistence."""
    channel_main(
        GoogleChatAgent,
        "kiss-gchat",
        channel_name="Google Chat",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

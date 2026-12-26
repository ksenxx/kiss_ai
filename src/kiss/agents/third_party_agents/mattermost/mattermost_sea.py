# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Mattermost Agent — channel agent with Mattermost REST API tools.

Provides authenticated access to Mattermost via a personal access token.
Stores config in ``$KISS_HOME/third_party_agents/mattermost/config.json``.

Usage::

    agent = MattermostAgent()
    agent.run(prompt_template="List all channels in the team")
"""

from __future__ import annotations

import itertools
import json
import logging
import re
import sys
import threading
import time
from operator import itemgetter
from typing import Any

import requests

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    clear_enrollment,
    config_file_lock,
    dump_bounded,
    enroll_credential,
    probe_credential,
    state_changes,
    write_private_file,
)
from kiss.core.brand import HOME_DIR
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

_MATTERMOST_DIR = kiss_home() / "third_party_agents" / "mattermost"
_config = ChannelConfig(
    _MATTERMOST_DIR,
    (
        "url",
        "token",
    ),
)


class MattermostSea(ChannelSea):
    """The ``/mattermost`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/mattermost help``."""
        return (
            "Channel agent for Mattermost that lists teams, channels and users and reads, posts "
            "and manages messages through the REST API with a personal access token stored under "
            f"~/{HOME_DIR}/third_party_agents/mattermost; use "
            "`run_agent(agent=\"mattermost\", task=...)` or the `kiss-mattermost` CLI."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Mattermost channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + MattermostAgent()._get_tools()


def _base_url_from_config(cfg: dict[str, Any]) -> str:
    """Compose the server base URL from Mattermost config fields.

    Args:
        cfg: Parsed ``config.json`` contents (``url``, and optional
            ``scheme``/``port``).

    Returns:
        ``scheme://url:port``, or ``""`` when the config has no usable
        ``url``/``scheme``/``port``.  Non-string JSON values for
        ``url``/``scheme`` (and boolean ``port``) are malformed configs,
        not defaults: ``true`` must not become the hostname ``"True"``.
    """
    host = cfg.get("url")
    if not isinstance(host, str) or not host:
        return ""
    scheme = cfg.get("scheme")
    if scheme in (None, ""):
        scheme = "https"
    elif not isinstance(scheme, str) or scheme not in ("http", "https"):
        return ""
    raw_port = cfg.get("port")
    if raw_port in (None, ""):
        port = 443
    elif isinstance(raw_port, bool) or not isinstance(raw_port, int | str):
        # bool is an int subtype (true must not become port 1), and
        # floats/other JSON types are malformed rather than truncatable
        # (443.9 must not silently become 443).
        return ""
    else:
        try:
            port = int(raw_port)
        except ValueError:
            return ""
    return f"{scheme}://{host}:{port}"


def _muse_sign_in_stored() -> bool:
    """Return True when a server URL plus a vault (or not yet migrated) token is stored."""
    from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

    cfg = _config.load_metadata() or {}
    return bool(_base_url_from_config(cfg)) and (
        vault_has_credentials("mattermost") or bool(cfg.get("token"))
    )


def _migrate_legacy_token() -> dict[str, Any]:
    """Return config.json's settings, after moving a legacy plaintext ``token`` into the vault.

    The read, the store and the rewrite without the token are one step
    for every other writer of the config (``config_file_lock``): a save,
    an enrollment or a clear lands whole before the read (and is what
    gets migrated) or whole after the rewrite (and survives it).  The
    token was read first and scrubbed from whatever the file held later,
    so a config saved in between lost its own token and settings.

    The look whether there is a config and the making of its lock file
    are one step for the deletion of the account (``state_changes``): a
    lock file made after the deletion brought the account's folder back.

    A config whose server URL is not valid is left as it is: its token
    must not be enrolled for a host Sentinel can never match, nor
    scrubbed.  Every other setting is written back as stored, a number
    as a number.

    Returns:
        The settings as stored (the token included when there was one);
        empty when there is no readable config.
    """
    from kiss.agents.third_party_agents.muse_auth._common import (
        insecure_origin_hosts,
        origin_hosts,
        valid_http_url,
    )
    from kiss.agents.third_party_agents.muse_auth.client import store_credentials

    with state_changes():
        # Nothing is made for an account without a config, not its lock file either.
        if not _config.path.exists():
            return {}
        with config_file_lock(_config.path):
            try:
                cfg = json.loads(_config.path.read_text())
            except (OSError, ValueError, RecursionError):
                cfg = None
            if not isinstance(cfg, dict):
                return {}
            base = _base_url_from_config(cfg)
            token = cfg.get("token")
            if token and isinstance(token, str) and valid_http_url(base):
                store_credentials(
                    "mattermost",
                    {"kind": "bearer", "token": token},
                    [],
                    hosts=origin_hosts(base),
                    insecure_hosts=insecure_origin_hosts(base),
                )
                kept = {key: value for key, value in cfg.items() if key != "token"}
                # The raw primitive: the lock is held, and it is not reentrant.
                write_private_file(_config.path, json.dumps(kept, indent=2))
    return cfg


def _creation(post: dict[str, Any]) -> tuple[int, str]:
    """Return when a post was created (epoch milliseconds) and its id: the order of a poll."""
    return int(post.get("create_at") or 0), str(post.get("id", ""))


# Most channels whose posts are read in one run (one request each), and the posts asked of
# each, the most the server puts on a page: the system posts and the posts without text
# that are left out must not use up the page.
_MAX_HISTORY_CHANNELS = 40
_HISTORY_PAGE = 200

# A poll that has not reached its cursor after _POLL_PAGES pages or _POLL_SECONDS gives
# up, so that a channel whose history never ends cannot hold a gateway's tick for good.
_POLL_PAGES = 500
_POLL_SECONDS = 300.0


def _oldest_after(since: int, posts: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Return the oldest *limit* of *posts* created after *since*, each once, oldest first.

    The posts created in the same millisecond as the last of them come
    with it: the cursor of a poll is a millisecond, and would pass them.
    """
    after = {post["id"]: post for post in posts if _creation(post)[0] > since}
    new = sorted(after.values(), key=_creation)
    end = limit
    while 0 < end < len(new) and _creation(new[end])[0] == _creation(new[end - 1])[0]:
        end += 1
    return new[:end]


def _anchor(posts: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the post of a page (newest first) to ask the server for the posts before.

    The server lists the posts created before the millisecond of the
    post it is given.  Given the last post of the page it would leave out
    the posts of that millisecond the page had no room for, so it is
    given the post before those of the last millisecond, and lists them
    again.  (A page of one millisecond has no such post: its last is it.)
    """
    last = _creation(posts[-1])[0]
    return next((post for post in reversed(posts) if _creation(post)[0] > last), posts[-1])


def _active_channels(
    driver: Any, since_ms: int, limit: int = _MAX_HISTORY_CHANNELS
) -> list[dict[str, Any]]:
    """List the user's channels active since *since_ms*, including empty ones for zero.

    The channel list of a team holds the team's public and private
    channels the user is a member of and, in every team again, the
    user's direct and group channels, so a channel is kept once.  The
    lists are asked team by team: a user on no team has no channel here.

    Args:
        driver: The Mattermost driver.
        since_ms: Epoch milliseconds from which posts are wanted.
        limit: Most channels to return. The default bounds the recent-post scan.

    Returns:
        Channel objects with their team's name, the most recently active first.
    """
    channels: dict[str, dict[str, Any]] = {}
    for team in driver.teams.get_user_teams("me"):
        team_name = team.get("display_name") or team.get("name") or team["id"]
        for channel in driver.channels.get_channels_for_user("me", team["id"]):
            last = channel.get("last_post_at") or 0
            if last >= since_ms:
                channels[channel["id"]] = {**channel, "last_post_at": last, "team_name": team_name}
    active = sorted(channels.values(), key=itemgetter("last_post_at"), reverse=True)
    return active[: max(0, limit)]


def _channel_label(channel: dict[str, Any]) -> str:
    """Name a channel: its display name, a direct message or a group chat.

    Args:
        channel: A channel object of the REST API.
    """
    if channel.get("type") == "D":
        return "direct message"
    if channel.get("type") == "G":
        return "group chat"
    return str(channel.get("display_name") or channel.get("name", ""))


def _display_name(user: dict[str, Any]) -> str:
    """Return the full name of a user object of the REST API, else the username."""
    full_name = f"{user.get('first_name', '')} {user.get('last_name', '')}".strip()
    return full_name or user.get("username", "")


def _user_name(driver: Any, user_id: str, names: dict[str, str]) -> str:
    """Return the name of the Mattermost user with id *user_id*.

    Args:
        driver: The Mattermost driver.
        user_id: A user id.
        names: Names already looked up, by id; the answer is added to it.
    """
    if user_id not in names:
        names[user_id] = _display_name(driver.users.get_user(user_id))
    return names[user_id]


def _text_posts(driver: Any, channel_id: str) -> list[dict[str, Any]]:
    """Return the newest page of posts, newest first, excluding system and textless posts."""
    page = driver.posts.get_posts_for_channel(channel_id, params={"per_page": _HISTORY_PAGE})
    posts = []
    for post_id in page["order"]:
        post = page["posts"][post_id]
        if (post.get("message") or "").strip() and not post.get("type", "").startswith("system_"):
            posts.append(post)
    return posts


def _post_fields(
    driver: Any, post: dict[str, Any], my_id: str, names: dict[str, str]
) -> dict[str, Any]:
    """Name the sender of a post for both readers, respecting a webhook's own identity."""
    props = post.get("props") or {}
    webhook = props.get("from_webhook") == "true"
    sender = props.get("override_username") if webhook else ""
    return {
        "time": _creation(post)[0] / 1000,
        "sender": sender or _user_name(driver, post["user_id"], names),
        "text": post["message"],
        "mine": post["user_id"] == my_id and not webhook,
    }


class _MuseMattermostDriver:
    """Minimal ``mattermostdriver``-compatible client for Muse-auth mode.

    Implements exactly the endpoint methods the backend uses, executing
    every call at the Muse daemon boundary with a surrogate bearer (the
    daemon swaps in the real personal access token).  The real
    ``mattermostdriver`` groups endpoints into namespaces
    (``driver.users.get_user``, ``driver.posts.create_post``, ...); the
    method names this backend uses are unique across those namespaces,
    so one object serves as every namespace.
    """

    def __init__(self, base_url: str, surrogate: str) -> None:
        from kiss.agents.third_party_agents.muse_auth.client import MuseBoundarySession

        self._api_base = base_url.rstrip("/") + "/api/v4"
        self._surrogate = surrogate
        self._session = MuseBoundarySession("mattermost")
        self.users = self
        self.teams = self
        self.channels = self
        self.posts = self
        self.reactions = self

    def _call(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
    ) -> Any:
        """Execute one REST call at the boundary, raising on HTTP errors.

        Args:
            method: HTTP method.
            path: API path under ``/api/v4``.
            params: Optional query parameters.
            json_body: Optional JSON body.

        Returns:
            The decoded JSON response (``{}`` for empty bodies).

        Raises:
            RuntimeError: On any HTTP error status (mirroring the real
                driver, which raises on non-2xx responses).
        """
        resp = self._session.request(
            method,
            f"{self._api_base}{path}",
            headers={"Authorization": f"Bearer {self._surrogate}"},
            params=params,
            json=json_body,
            timeout=30,
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Mattermost API {method} {path} failed: "
                f"HTTP {resp.status_code} {resp.text[:300]}"
            )
        return resp.json() if resp.content else {}

    def get_user(self, user_id: str) -> Any:
        """Return one user by ID or username (``"me"`` for the bot)."""
        return self._call("GET", f"/users/{user_id}")

    def get_users(self, params: dict[str, Any] | None = None) -> Any:
        """Return a page of users, honoring the driver's filter params."""
        return self._call("GET", "/users", params=params)

    def get_teams(self) -> Any:
        """Return the teams visible to the authenticated user."""
        return self._call("GET", "/teams")

    def get_user_teams(self, user_id: str) -> Any:
        """Return the teams a user is a member of."""
        return self._call("GET", f"/users/{user_id}/teams")

    def get_channels_for_user(
        self, user_id: str, team_id: str, params: dict[str, Any] | None = None
    ) -> Any:
        """Return a user's channels in one team."""
        return self._call("GET", f"/users/{user_id}/teams/{team_id}/channels", params=params)

    def get_channel(self, channel_id: str) -> Any:
        """Return one channel by ID."""
        return self._call("GET", f"/channels/{channel_id}")

    def create_direct_message_channel(self, options: Any) -> Any:
        """Create (or fetch) the DM channel between two user IDs."""
        return self._call("POST", "/channels/direct", json_body=options)

    def get_posts_for_channel(
        self, channel_id: str, params: dict[str, Any] | None = None
    ) -> Any:
        """Return a channel's posts page (``page``/``per_page``/``before`` params)."""
        return self._call("GET", f"/channels/{channel_id}/posts", params=params)

    def create_post(self, options: Any) -> Any:
        """Create a post from a driver-style options dict."""
        return self._call("POST", "/posts", json_body=options)

    def delete_post(self, post_id: str) -> Any:
        """Delete one post by ID."""
        return self._call("DELETE", f"/posts/{post_id}")

    def create_reaction(self, options: Any) -> Any:
        """Add a reaction from a driver-style options dict."""
        return self._call("POST", "/reactions", json_body=options)


class MattermostChannelBackend(ToolMethodBackend):
    """Channel backend for Mattermost REST API."""

    def __init__(self, base_url: str = "", token: str = "") -> None:
        """Initialize the backend.

        Args:
            base_url: Optional server base URL (e.g. ``https://mm.example.com:443``)
                used for direct REST calls such as the typing indicator.  When
                empty, it is derived from the stored config on :meth:`connect`.
            token: Optional personal access token for direct REST calls.
        """
        self._driver_obj: Any = None
        self._lazy_muse: bool = False
        self._wire_lock = threading.Lock()
        self._last_post_time: int = 0
        self._connection_info: str = ""
        self._base_url: str = base_url.rstrip("/")
        self._token: str = token
        self._http: Any = requests
        # The id of the signed-in user, whose own posts are not answered.
        self._bot_user_id: str = ""

    def _wire_deferred(self) -> None:
        """Run the Muse wiring :class:`MattermostAgent` deferred, once, before the first request.

        The agent sets ``_lazy_muse`` instead of wiring at construction,
        so building it for its tool list (``sea lint``, ``sea docs``,
        run start) touches no daemon.  Concurrent first requests wait on
        the lock and share the one surrogate; :meth:`_wire_muse`
        publishes ``_driver`` last, so a request that sees it set sees
        the boundary transport too.  Direct REST calls (typing) call
        this before touching ``_http``.

        Raises:
            MuseAuthError: When no Mattermost credential can be wired,
                so no request leaves on the direct transport without one.
        """
        if self._driver_obj is not None or not self._lazy_muse:
            return
        with self._wire_lock:
            if self._driver_obj is None and not self._wire_muse():
                from kiss.agents.third_party_agents.muse_auth.client import MuseAuthError

                raise MuseAuthError(self._connection_info)

    @property
    def _driver(self) -> Any:
        """The Mattermost driver (wired on first use when deferred)."""
        self._wire_deferred()
        return self._driver_obj

    @_driver.setter
    def _driver(self, driver: Any) -> None:
        self._driver_obj = driver

    def _wire_muse(self) -> bool:
        """Acquire a Mattermost surrogate and wire the boundary driver.

        A ``token`` still in the legacy config is the newest user intent
        (initial migration, or a rotation done while Muse was off): it
        is enrolled as a bearer credential bound to the configured
        server origin (flagged as a consent-scoped insecure host when
        the scheme is plain ``http``), and scrubbed from ``config.json``
        only after the vault holds it.  No network round trip happens
        here.

        Returns:
            True when the backend holds a surrogate and boundary driver.
        """
        from kiss.agents.third_party_agents.muse_auth._common import valid_http_url
        from kiss.agents.third_party_agents.muse_auth.client import (
            MuseBoundarySession,
            mint_surrogate,
        )

        base = _base_url_from_config(_migrate_legacy_token())
        if not base:
            self._connection_info = "No Mattermost config found."
            return False
        if not valid_http_url(base):
            self._connection_info = (
                f"Mattermost server URL {base!r} is not a valid http(s):// URL; "
                "fix config.json and reconnect."
            )
            return False
        handle = mint_surrogate("mattermost")
        if handle is None:
            self._connection_info = "No Mattermost credential in the Muse vault or config."
            return False
        self._base_url = base
        self._token = handle.token
        self._http = MuseBoundarySession("mattermost")
        # Published last (see ``_wire_deferred``).
        self._driver = _MuseMattermostDriver(base, handle.token)
        return True

    def connect(self) -> bool:
        """Authenticate with Mattermost using stored config."""
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Vault-first surrogate wiring; validation below runs the
            # /users/me read through the daemon boundary (audited).
            if not self._wire_muse():
                return False
            try:
                self._signed_in(self._driver.users.get_user("me"))
                return True
            except Exception as e:
                self._connection_info = f"Mattermost connection failed: {e}"
                return False
        cfg = _config.load()
        if not cfg:  # pragma: no branch
            self._connection_info = "No Mattermost config found."
            return False
        try:
            scheme = cfg.get("scheme", "https")
            port = int(cfg.get("port", 443))
            self._base_url = f"{scheme}://{cfg['url']}:{port}"
            self._token = cfg["token"]
            from mattermostdriver import Driver

            self._driver = Driver(
                {
                    "url": cfg["url"],
                    "token": cfg["token"],
                    "port": port,
                    "scheme": scheme,
                }
            )
            self._driver.login()
            self._signed_in(self._driver.users.get_user("me"))
            return True
        except Exception as e:
            self._connection_info = f"Mattermost connection failed: {e}"
            return False

    def _signed_in(self, me: dict[str, Any]) -> None:
        """Record the signed-in user *me* (``/users/me``) and start the poll clock."""
        self._bot_user_id = str(me.get("id") or "")
        self._connection_info = f"Authenticated as {me.get('username', '')}"
        self._last_post_time = int(time.time() * 1000)

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Return whether *msg* was posted by the signed-in user.

        The gateway's own replies come back from the next poll like any
        other post: answered, each reply started the next task.

        Args:
            msg: Message dict from :meth:`poll_messages`.
        """
        return bool(self._bot_user_id) and msg.get("user") == self._bot_user_id

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Return the channel's posts created after the cursor *oldest*, oldest first.

        The channel is read a page at a time, the newest posts first,
        down to a page that holds a post no newer than the cursor or is
        the last one: a poll that read less would move the cursor past
        the posts it had not read.  Each page is asked for as the posts
        before one of the page read last (:func:`_anchor`), not by its
        number: a post deleted or added meanwhile moves the numbered
        pages, and a post with them from one page to another that is
        not read.  (The server's ``since`` answer is no use here: of a
        long list of changed posts it holds only a part and does not say
        so.)  Of the posts created after the cursor the oldest *limit*
        are returned with those created in the same millisecond as the
        last one; the cursor moves to that millisecond, so a backlog is
        drained over the following polls and the cursor never moves
        back.  Without a cursor (``"0"``) only the newest *limit* posts
        are read, so a gateway starts at them and not at the first post
        of the channel.

        Args:
            channel_id: Channel ID.
            oldest: ``create_at`` of the last post already returned, in
                milliseconds; ``"0"`` for none, empty for the time of the
                connect.
            limit: Most posts to return.

        Returns:
            The posts as message dicts and the new cursor; nothing and
            the same cursor when the request fails, the server lists
            posts that are not older than asked for, or the cursor is
            not reached within ``_POLL_PAGES`` pages and
            ``_POLL_SECONDS``.
        """
        if not self._driver or not channel_id:  # pragma: no branch
            return [], oldest
        try:
            since = int(oldest) if oldest else self._last_post_time
            params: dict[str, Any] = {
                "per_page": _HISTORY_PAGE if since else min(limit, _HISTORY_PAGE)
            }
            before = sys.maxsize  # the posts of the page asked for were created before this
            deadline = time.monotonic() + _POLL_SECONDS
            batch: list[dict[str, Any]] = []
            for page in itertools.count(1):
                listed = self._driver.posts.get_posts_for_channel(channel_id, params=params)
                posts = [listed["posts"][post_id] for post_id in listed["order"]]
                if posts and _creation(posts[0])[0] >= before:
                    raise RuntimeError(f"Mattermost page {page} of {channel_id} is no older")
                batch = _oldest_after(since, [*posts, *batch], limit)
                if not since or len(posts) < params["per_page"] or _creation(posts[-1])[0] <= since:
                    break
                if page == _POLL_PAGES or time.monotonic() > deadline:
                    raise RuntimeError(f"Mattermost {channel_id}: no cursor after {page} pages")
                anchor = _anchor(posts)
                before = _creation(anchor)[0]
                params = {"per_page": _HISTORY_PAGE, "before": anchor["id"]}
            if not batch:
                return [], oldest
            self._last_post_time = _creation(batch[-1])[0]
            messages = [
                {
                    "ts": str(post.get("create_at", "")),
                    "thread_ts": post.get("root_id") or post.get("id", ""),
                    "user": post.get("user_id", ""),
                    "text": post.get("message", ""),
                    "id": post.get("id", ""),
                }
                for post in batch
            ]
            return messages, str(self._last_post_time)
        except Exception:
            logger.warning("Mattermost poll of %s failed", channel_id, exc_info=True)
            return [], oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a Mattermost post."""
        if not self._driver:  # pragma: no branch
            return
        post: dict[str, Any] = {"channel_id": channel_id, "message": text}
        if thread_ts:  # pragma: no branch
            post["root_id"] = thread_ts
        self._driver.posts.create_post(options=post)

    def send_typing(self, channel_id: str, thread_ts: str = "") -> None:
        """Show a best-effort typing indicator in a Mattermost channel.

        POSTs ``/api/v4/users/me/typing`` with a bearer token so channel
        members see the bot "typing" while a task is being worked on.
        Failures (HTTP errors, unreachable server, missing configuration)
        are logged and swallowed; this method never raises.

        Args:
            channel_id: Channel in which to show the typing indicator.
            thread_ts: Root post ID when typing inside a thread; sent as
                ``parent_id`` when non-empty.
        """
        if not channel_id:
            return
        body: dict[str, Any] = {"channel_id": channel_id}
        if thread_ts:
            body["parent_id"] = thread_ts
        try:
            # A fresh agent learns its URL and surrogate from the
            # deferred wiring, so wire before testing the URL.
            self._wire_deferred()
            if not self._base_url:
                return
            # In Muse mode ``_token`` holds a surrogate and ``_http`` is
            # the boundary session (the daemon swaps in the real token
            # and classifies this ephemeral POST as a read).
            self._http.post(
                f"{self._base_url}/api/v4/users/me/typing",
                json=body,
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=10,
            )
        except Exception:
            logger.debug("Mattermost typing indicator failed", exc_info=True)

    def _chat_identity(self) -> tuple[Any, dict[str, Any]]:
        """Use the agent's driver without starting or resetting the poll clock via connect."""
        driver = self._driver
        if driver is None:
            raise RuntimeError("no Mattermost credential is stored")
        return driver, driver.users.get_user("me")

    def chat_conversations(self, limit: int) -> list[dict[str, Any]]:
        """List joined conversations without marking any as viewed.

        Direct and group channels belong to no team, though the API lists
        them on every team. A direct channel's internal name encodes the two
        user ids; show the other person's name instead.

        Args:
            limit: Most conversations to return, across all teams.

        Returns:
            One entry per channel with its id, name, kind, team and last
            activity in epoch seconds, most recently active first.
        """
        driver, me = self._chat_identity()
        names = {me["id"]: _display_name(me)}
        conversations = []
        for channel in _active_channels(driver, 0, limit):
            kind = {"D": "direct", "G": "group"}.get(channel.get("type", ""), "channel")
            name = channel.get("display_name") or _channel_label(channel)
            if kind == "direct":
                first, _, second = (channel.get("name") or "").partition("__")
                peer = second if first == me["id"] else first
                if peer and me["id"] in (first, second):
                    name = _user_name(driver, peer, names)
            conversations.append(
                {
                    "id": channel["id"],
                    "name": name,
                    "kind": kind,
                    "where": channel["team_name"] if kind == "channel" else "",
                    "time": channel["last_post_at"] / 1000,
                }
            )
        return conversations

    def chat_messages(self, conversation: str, limit: int) -> list[dict[str, Any]]:
        """Read one page without updating read receipts or the gateway's poll cursor.

        Args:
            conversation: The Mattermost channel id from :meth:`chat_conversations`.
            limit: Most posts to keep, after excluding joins and file-only posts.

        Returns:
            The newest text posts, oldest first, with sender names and ownership.

        Raises:
            ValueError: The channel id cannot be used as one URL path component.
        """
        if not re.fullmatch(r"[A-Za-z0-9_-]+", conversation):
            raise ValueError("Invalid Mattermost channel ID.")
        driver, me = self._chat_identity()
        names = {me["id"]: _display_name(me)}
        posts = _text_posts(driver, conversation)[: max(0, limit)]
        return [
            {"id": post["id"], **_post_fields(driver, post, me["id"], names)}
            for post in reversed(posts)
        ]

    def chat_send(self, conversation: str, text: str) -> dict[str, Any] | None:
        """Send one post as the signed-in user, with exactly one write.

        Resolve the sender before writing so a failed profile read cannot
        make a successful send look lost.

        Args:
            conversation: The Mattermost channel id from :meth:`chat_conversations`.
            text: The message to send.

        Returns:
            The post as in :meth:`chat_messages`, or ``None`` if none was returned.
        """
        driver, me = self._chat_identity()
        post = driver.posts.create_post(options={"channel_id": conversation, "message": text})
        if not post or not post.get("id"):
            return None
        return {
            "id": post["id"],
            "time": _creation(post)[0] / 1000,
            "sender": _display_name(me),
            "text": post.get("message", text),
            "mine": True,
        }

    def recent_messages(self, since: float, limit: int) -> list[dict[str, Any]]:
        """List the newest posts of the channels the signed-in user is a member of.

        Reads only: no channel is marked as viewed and the cursor of
        :meth:`poll_messages` stays where it is.  Each channel with a
        post since *since* (:func:`_active_channels`) is asked for its
        newest :data:`_HISTORY_PAGE` posts, whatever *limit* is; the
        ``since`` parameter of that request is not used, because it
        selects posts by when they last changed and ignores the page
        size.  The channels are listed team by team, so a user who is on
        no team gets no post, direct and group messages included.
        System posts (joins, leaves, header changes) and posts without
        text are left out.  The senders of the newest *limit* posts are
        named with one request per user; a webhook's post goes by the
        name the webhook gives itself and is not the user's own.

        Args:
            since: Epoch seconds from which posts are wanted.
            limit: Most posts to return.

        Returns:
            ``{"time", "sender", "where", "text", "mine"}`` dicts, the
            newest first (see
            :mod:`kiss.agents.third_party_agents.recent_messages`).

        Raises:
            RuntimeError: No Mattermost credential is stored, or the
                server refused a request made through Muse-auth.
            requests.RequestException: A request made through
                ``mattermostdriver`` failed.
        """
        driver, me = self._chat_identity()
        since_ms = int(since * 1000)
        found: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
        for channel in _active_channels(driver, since_ms):
            for post in _text_posts(driver, channel["id"]):
                if post["create_at"] >= since_ms:
                    found.append((post["create_at"], channel, post))
        found.sort(key=itemgetter(0), reverse=True)
        names = {me["id"]: _display_name(me)}
        return [
            {**_post_fields(driver, post, me["id"], names), "where": _channel_label(channel)}
            for _, channel, post in found[:limit]
        ]

    def list_teams(self) -> str:
        """List Mattermost teams.

        Returns:
            JSON string with team list (id, name, display_name).
        """
        assert self._driver is not None
        try:
            teams = self._driver.teams.get_teams()
            result = [
                {
                    "id": t.get("id", ""),
                    "name": t.get("name", ""),
                    "display_name": t.get("display_name", ""),
                }
                for t in teams
            ]
            return dump_bounded({"ok": True, "teams": result})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_channels(self, team_id: str, page: int = 0, per_page: int = 60) -> str:
        """List channels in a Mattermost team.

        Args:
            team_id: Team ID.
            page: Page number for pagination. Default: 0.
            per_page: Channels per page. Default: 60.

        Returns:
            JSON string with channel list.
        """
        assert self._driver is not None
        try:
            channels = self._driver.channels.get_channels_for_user(
                "me", team_id, params={"page": page, "per_page": per_page}
            )
            result = [
                {
                    "id": c.get("id", ""),
                    "name": c.get("name", ""),
                    "display_name": c.get("display_name", ""),
                    "type": c.get("type", ""),
                }
                for c in channels
            ]
            return dump_bounded({"ok": True, "channels": result})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_channel(self, channel_id: str) -> str:
        """Get information about a Mattermost channel.

        Args:
            channel_id: Channel ID.

        Returns:
            JSON string with channel details.
        """
        assert self._driver is not None
        try:
            channel = self._driver.channels.get_channel(channel_id)
            return dump_bounded({"ok": True, **channel})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_channel_posts(self, channel_id: str, page: int = 0, per_page: int = 30) -> str:
        """List posts in a Mattermost channel.

        Args:
            channel_id: Channel ID.
            page: Page number. Default: 0.
            per_page: Posts per page. Default: 30.

        Returns:
            JSON string with post list.
        """
        assert self._driver is not None
        try:
            posts = self._driver.posts.get_posts_for_channel(
                channel_id, params={"page": page, "per_page": per_page}
            )
            order = posts.get("order", [])
            posts_data = posts.get("posts", {})
            result = [
                {
                    "id": post_id,
                    "message": posts_data[post_id].get("message", ""),
                    "user_id": posts_data[post_id].get("user_id", ""),
                    "create_at": posts_data[post_id].get("create_at", 0),
                }
                for post_id in order
                if post_id in posts_data
            ]
            return dump_bounded({"ok": True, "posts": result})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def create_post(
        self, channel_id: str, message: str, root_id: str = "", file_ids: str = ""
    ) -> str:
        """Create a post in a Mattermost channel.

        Args:
            channel_id: Channel ID.
            message: Post message text.
            root_id: Root post ID if this is a reply.
            file_ids: Comma-separated file IDs to attach.

        Returns:
            JSON string with ok status and post id.
        """
        assert self._driver is not None
        try:
            post: dict[str, Any] = {"channel_id": channel_id, "message": message}
            if root_id:  # pragma: no branch
                post["root_id"] = root_id
            if file_ids:  # pragma: no branch
                post["file_ids"] = [f.strip() for f in file_ids.split(",") if f.strip()]
            result = self._driver.posts.create_post(options=post)
            return json.dumps({"ok": True, "id": result.get("id", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def delete_post(self, post_id: str) -> str:
        """Delete a Mattermost post.

        Args:
            post_id: Post ID to delete.

        Returns:
            JSON string with ok status.
        """
        assert self._driver is not None
        try:
            self._driver.posts.delete_post(post_id)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_user(self, user_id_or_username: str) -> str:
        """Get a Mattermost user's information.

        Args:
            user_id_or_username: User ID or username. Use "me" for current user.

        Returns:
            JSON string with user details.
        """
        assert self._driver is not None
        try:
            user = self._driver.users.get_user(user_id_or_username)
            return json.dumps(
                {
                    "ok": True,
                    "id": user.get("id", ""),
                    "username": user.get("username", ""),
                    "email": user.get("email", ""),
                    "first_name": user.get("first_name", ""),
                    "last_name": user.get("last_name", ""),
                    "roles": user.get("roles", ""),
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_users(
        self, page: int = 0, per_page: int = 60, in_team: str = "", in_channel: str = ""
    ) -> str:
        """List Mattermost users.

        Args:
            page: Page number. Default: 0.
            per_page: Users per page. Default: 60.
            in_team: Optional team ID to filter by.
            in_channel: Optional channel ID to filter by.

        Returns:
            JSON string with user list.
        """
        assert self._driver is not None
        try:
            params: dict[str, Any] = {"page": page, "per_page": per_page}
            if in_team:  # pragma: no branch
                params["in_team"] = in_team
            if in_channel:  # pragma: no branch
                params["in_channel"] = in_channel
            users = self._driver.users.get_users(params=params)
            result = [
                {
                    "id": u.get("id", ""),
                    "username": u.get("username", ""),
                    "email": u.get("email", ""),
                }
                for u in users
            ]
            return dump_bounded({"ok": True, "users": result})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def create_direct_message_channel(self, user1_id: str, user2_id: str) -> str:
        """Create a direct message channel between two users.

        Args:
            user1_id: First user ID.
            user2_id: Second user ID.

        Returns:
            JSON string with channel id.
        """
        assert self._driver is not None
        try:
            channel = self._driver.channels.create_direct_message_channel(
                options=[user1_id, user2_id]
            )
            return json.dumps({"ok": True, "channel_id": channel.get("id", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def add_reaction(self, user_id: str, post_id: str, emoji_name: str) -> str:
        """Add a reaction to a post.

        Args:
            user_id: User ID adding the reaction.
            post_id: Post ID.
            emoji_name: Emoji name (without colons, e.g. "thumbsup").

        Returns:
            JSON string with ok status.
        """
        assert self._driver is not None
        try:
            self._driver.reactions.create_reaction(
                options={"user_id": user_id, "post_id": post_id, "emoji_name": emoji_name}
            )
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


def _muse_authenticate(
    backend: MattermostChannelBackend, url: str, token: str, port: int, scheme: str
) -> str:
    """Enroll a Mattermost token into the Muse vault once the server accepts it.

    A direct ``GET /users/me`` (:func:`probe_credential`) checks the
    token BEFORE anything is stored, so a token the server rejects
    leaves the previous enrollment and ``config.json`` untouched.  Only
    then does :func:`enroll_credential` store the token as a bearer
    credential bound to the server origin (atomically replacing any
    previous vault entry; the token never reaches ``config.json``)
    together with the non-secret ``url``/``port``/``scheme`` metadata,
    under the config lock: a failed metadata write leaves the vault
    untouched, and a refused store puts the old metadata back, so the
    old token stays paired with the old server.  A
    daemon failure after the probe is reported without clearing the
    vault: whichever credential it holds (the old one or the
    just-validated new one) is worth keeping.

    Args:
        backend: The agent's Mattermost backend to (re)wire.
        url: Server hostname (e.g. ``mattermost.example.com``).
        token: Personal access token.
        port: Server port.
        scheme: ``"https"`` or ``"http"``.

    Returns:
        JSON string with the validation result.
    """
    from kiss.agents.third_party_agents.muse_auth._common import (
        insecure_origin_hosts,
        origin_hosts,
        valid_http_url,
    )

    base = f"{scheme}://{url}:{port}"
    if not valid_http_url(base):
        return json.dumps(
            {"ok": False, "error": f"{base!r} is not a valid http(s):// server URL."}
        )
    me, detail = probe_credential(f"{base}/api/v4/users/me", {"Authorization": f"Bearer {token}"})
    if not isinstance(me, dict):
        return json.dumps(
            {"ok": False, "error": f"Mattermost rejected the token: {detail or 'not a user'}"}
        )
    try:
        enroll_credential(
            _config.path,
            {"url": url, "port": str(port), "scheme": scheme},
            "mattermost",
            {"kind": "bearer", "token": token},
            hosts=origin_hosts(base),
            insecure_hosts=insecure_origin_hosts(base),
        )
        if not backend._wire_muse():  # pragma: no cover - credential was just stored
            return json.dumps({"ok": False, "error": backend._connection_info})
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})
    return json.dumps(
        {
            "ok": True,
            "message": "Mattermost credentials saved (Muse-auth).",
            "username": me.get("username", ""),
        }
    )


class MattermostAgent(BaseChannelAgent):
    """Channel agent with Mattermost REST API tools."""

    def __init__(self) -> None:
        super().__init__("Mattermost Agent")
        self._backend = MattermostChannelBackend()
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Muse-auth mode: the backend wires its vault surrogate and
            # boundary driver on first use (see
            # MattermostChannelBackend._driver), so building the tool
            # list (``sea lint``, ``sea docs``, run start) touches no
            # daemon; the real token never enters this process once
            # migrated.
            self._backend._lazy_muse = True
            return
        cfg = _config.load()
        if cfg:  # pragma: no branch
            try:
                from mattermostdriver import Driver

                self._backend._driver = Driver(
                    {
                        "url": cfg["url"],
                        "token": cfg["token"],
                        "port": int(cfg.get("port", 443)),
                        "scheme": cfg.get("scheme", "https"),
                    }
                )
                self._backend._driver.login()
            except Exception:
                pass

    def _is_authenticated(self) -> bool:
        """Return True if a driver is built, or a server URL plus a vault/config token exist."""
        backend = self._backend
        if backend._driver_obj is not None:
            return True
        return backend._lazy_muse and _muse_sign_in_stored()

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_mattermost_auth() -> str:
            """Check if Mattermost credentials are configured and valid.

            Returns:
                Authentication status or instructions.
            """
            if not agent._is_authenticated():  # pragma: no branch
                return (
                    "Not authenticated with Mattermost. "
                    "Use authenticate_mattermost(url=..., token=...) to configure.\n"
                    "You need: server URL (e.g. 'mattermost.example.com') and a "
                    "personal access token from Profile > Security > Personal Access Tokens."
                )
            try:
                result = json.loads(agent._backend.get_user("me"))
                if result.get("ok"):  # pragma: no branch
                    return json.dumps({"ok": True, "username": result.get("username", "")})
                return json.dumps({"ok": False, "error": "Could not verify authentication."})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_mattermost(
            url: str,
            token: str,
            port: int = 443,
            scheme: str = "https",
        ) -> str:
            """Store and validate Mattermost credentials.

            Args:
                url: Mattermost server URL (e.g. "mattermost.example.com").
                token: Personal access token from Account Settings > Security.
                port: Server port. Default: 443.
                scheme: "https" or "http". Default: "https".

            Returns:
                Validation result or error message.
            """
            for val, name in [(url, "url"), (token, "token")]:  # pragma: no branch
                if not val.strip():  # pragma: no branch
                    return f"{name} cannot be empty."
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            if muse_auth_enabled():
                return _muse_authenticate(
                    agent._backend, url.strip(), token.strip(), port, scheme.strip()
                )
            try:
                from mattermostdriver import Driver

                driver = Driver(
                    {
                        "url": url.strip(),
                        "token": token.strip(),
                        "port": port,
                        "scheme": scheme,
                    }
                )
                driver.login()
                me = driver.users.get_user("me")
                _config.save(
                    {
                        "url": url.strip(),
                        "token": token.strip(),
                        "port": str(port),
                        "scheme": scheme.strip(),
                    }
                )
                agent._backend._driver = driver
                return json.dumps(
                    {
                        "ok": True,
                        "message": "Mattermost credentials saved.",
                        "username": me.get("username", ""),
                    }
                )
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def clear_mattermost_auth() -> str:
            """Clear the stored Mattermost credentials.

            Returns:
                Status message.
            """
            # One clear: an enrollment lands whole before it or whole after.
            clear_enrollment(_config.path, "mattermost")
            agent._backend._driver = None
            agent._backend._token = ""
            agent._backend._http = requests
            return "Mattermost authentication cleared."

        return [check_mattermost_auth, authenticate_mattermost, clear_mattermost_auth]


def _make_backend() -> MattermostChannelBackend:
    """Create a backend for channel poll mode.

    Only the stored sign-in is checked here.  The caller's ``connect()``
    wires the Muse boundary or logs the driver in, once: done here too,
    every tick minted a second surrogate and asked the server twice whom
    the token belongs to.
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

    if _muse_sign_in_stored() if muse_auth_enabled() else _config.load():
        return MattermostChannelBackend()
    print("Not authenticated. Run: kiss-mattermost -t 'authenticate'")
    sys.exit(1)


def main() -> None:
    """Run the MattermostAgent from the command line with chat persistence."""
    channel_main(
        MattermostAgent,
        "kiss-mattermost",
        channel_name="Mattermost",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

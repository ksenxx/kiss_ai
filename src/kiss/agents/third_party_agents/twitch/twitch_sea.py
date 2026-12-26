# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Twitch Agent — channel agent with Twitch Helix API + Chat tools.

Provides authenticated access to Twitch via OAuth2 user tokens.  Connects
like the Muse app: ``authenticate_twitch(client_id=...)`` starts Twitch's
device code grant for a public client and hands back a
``twitch.tv/activate`` link with the code pre-filled; the user signs in
and authorizes in their own browser and ``finish_twitch_auth()`` stores
the token pair (the Muse daemon refreshes it, no client secret needed).
An access token can still be supplied directly.  Uses requests for Helix
API and twitchio for chat.  Stores config in
``$KISS_HOME/third_party_agents/twitch/config.json``.

Usage::

    agent = TwitchAgent()
    agent.run(prompt_template="Get stream info for channel 'shroud'")
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

import requests

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._account_inbox import (
    drop_account_inbox,
    sign_in_change,
    sign_in_id,
)
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    clear_enrollment,
    config_file_lock,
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
from kiss.core.browser_handoff import portal_handoff
from kiss.core.config import kiss_home

_TWITCH_DIR = kiss_home() / "third_party_agents" / "twitch"
_HELIX_BASE = "https://api.twitch.tv/helix"
_DEFAULT_OAUTH_BASE = "https://id.twitch.tv"
# Scopes the chat, moderation and clip tools need; public data needs none.
_DEFAULT_SCOPES = (
    "user:read:chat user:write:chat user:bot channel:bot "
    "moderator:read:chatters moderator:manage:banned_users clips:edit"
)


class TwitchSea(ChannelSea):
    """The ``/twitch`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/twitch help``."""
        return (
            "Channel agent for Twitch (Helix API and chat, signed in with the OAuth2 device code "
            "grant) that gets stream, channel and user info, lists chatters, sends chat messages, "
            'bans users, and lists or creates clips; use run_agent(agent="twitch", task="...") '
            "or the `kiss-twitch -t '<task>'` CLI (start with the task `authenticate`)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Twitch channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + TwitchAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + TwitchAgent.channel_system_prompt


def _device_provider() -> DeviceFlowProvider:
    """Return Twitch's device-code-grant endpoints, resolved per call.

    ``TWITCH_OAUTH_BASE`` lets tests point the flow (and the daemon-side
    token refresh, which only accepts the pinned host or loopback) at a
    loopback authorization server.  Twitch spells the scope field
    ``scopes`` and requires it in the token poll as well.

    Returns:
        The provider with ``/oauth2/device`` and ``/oauth2/token``.
    """
    base = os.environ.get("TWITCH_OAUTH_BASE", "") or _DEFAULT_OAUTH_BASE
    return DeviceFlowProvider(
        device_url=f"{base}/oauth2/device",
        token_url=f"{base}/oauth2/token",
        scope_param="scopes",
        token_scope_param="scopes",
    )


_config = ChannelConfig(
    _TWITCH_DIR,
    (
        "client_id",
        "access_token",
    ),
)


def _migrate_legacy_token() -> dict[str, str]:
    """Return config.json's settings, after moving a legacy ``access_token`` into the vault.

    A token still in the legacy config is the newest user intent
    (initial migration, or a rotation done while Muse was off): it is
    stored as a bearer credential replacing any vault entry, and only
    then scrubbed from the file, together with the unused
    ``client_secret``, which must not linger in plaintext either.  The
    non-secret ``client_id``/``channel_name`` metadata is kept, and the
    file is deleted when nothing else was stored.

    The read, the store and the scrub are one step for every other
    writer of the config (:func:`config_file_lock`): a save, an
    enrollment or a clear lands whole before the read (and is what gets
    migrated) or whole after the scrub (and survives it).

    Returns:
        The settings as read (the token included when there was one);
        empty when there is no readable config.
    """
    from kiss.agents.third_party_agents.muse_auth.client import store_credentials

    # Nothing is made for an account without a config, not its lock file either.
    if not _config.path.exists():
        return {}
    with config_file_lock(_config.path):
        cfg = _config.load_metadata() or {}
        if cfg.get("access_token"):
            store_credentials("twitch", {"kind": "bearer", "token": cfg["access_token"]}, [])
        _config.scrub_secrets_locked(("access_token", "client_secret"))
    return cfg


def _account_row(result: Any) -> dict[str, Any] | None:
    """Return the account a ``GET /users`` answer names; ``{}`` for an app token, which has none.

    Args:
        result: The decoded answer, with ``"ok": False`` when Helix refused the read.

    Returns:
        The first row, or ``None`` when the read failed, is not a list of
        rows, or names no account: the row's ``id`` is the sender of its
        chat messages, a non-empty string, and its ``login`` a string.
    """
    users = result.get("data") if isinstance(result, dict) else None
    if not isinstance(users, list) or result.get("ok") is False:
        return None
    if not users:
        return {}
    user = users[0]
    if not isinstance(user, dict) or not isinstance(user.get("login", ""), str):
        return None
    return user if isinstance(user.get("id"), str) and user["id"] else None


class TwitchChannelBackend(ToolMethodBackend):
    """Channel backend for Twitch Helix API.

    ``_wire_lock`` orders what changes the sign-in of one backend: the
    deferred wiring, a sign-in (stored, then taken over) and a clear
    (removed, then dropped) each run whole under it.
    """

    def __init__(self, helix_base: str = _HELIX_BASE) -> None:
        self._helix_base: str = helix_base
        self._client_id: str = ""
        self._access_token: str = ""
        self._user_id: str = ""
        self._http: Any = requests
        self._muse: bool = False
        self._lazy_muse: bool = False
        self._wire_lock = threading.Lock()
        self._connection_info: str = ""

    def _headers(self) -> dict[str, str]:
        # In Muse mode ``_access_token`` holds a surrogate: the daemon
        # swaps this bearer for the real OAuth token at the network
        # boundary.  The Client-ID is not a secret and travels as-is.
        return {
            "Client-ID": self._client_id,
            "Authorization": f"Bearer {self._access_token}",
        }

    def _wire_muse(self) -> bool:
        """Acquire a Twitch surrogate and wire the boundary session.

        An ``access_token`` still in the legacy config is moved into
        the vault first (:func:`_migrate_legacy_token`).  The credential
        may be another account's than the one wired before, so the
        cached sender id is dropped.  No network round trip happens
        here.

        Returns:
            True when the backend holds a surrogate and boundary session.
        """
        from kiss.agents.third_party_agents.muse_auth.client import (
            MuseBoundarySession,
            mint_surrogate,
        )

        cfg = _migrate_legacy_token()
        handle = mint_surrogate("twitch")
        if handle is None:
            self._connection_info = "No Twitch credential in the Muse vault or config."
            return False
        self._client_id = cfg.get("client_id", "")
        self._access_token = handle.token
        self._user_id = ""
        self._http = MuseBoundarySession("twitch")
        self._muse = True
        return True

    def _wire_deferred(self) -> dict[str, Any] | None:
        """Run the Muse wiring :class:`TwitchAgent` deferred, once, before the first request.

        The agent sets ``_lazy_muse`` instead of wiring at construction,
        so building it for its tool list (``sea lint``, ``sea docs``,
        run start) touches no daemon.  Concurrent first requests wait on
        the lock and share the one surrogate; :meth:`_wire_muse`
        publishes ``_muse`` last, so a request that sees it set sees the
        whole wired state.

        Returns:
            None once the backend holds a surrogate (or needs none), or
            the ``{"ok": false, "error": ...}`` reply to return when no
            Twitch credential can be wired.
        """
        if not self._lazy_muse or self._muse:
            return None
        with self._wire_lock:
            if self._muse or self._wire_muse():
                return None
        return {"ok": False, "error": self._connection_info}

    def _get(self, path: str, params: dict | None = None) -> dict[str, Any]:  # type: ignore[type-arg]
        if (unwired := self._wire_deferred()) is not None:
            return unwired
        resp = self._http.get(
            f"{self._helix_base}{path}", headers=self._headers(), params=params, timeout=30
        )
        result: dict[str, Any] = resp.json() if resp.content else {}
        if resp.status_code >= 400:  # pragma: no branch
            result["ok"] = False
            result.setdefault("status", resp.status_code)
        return result

    def _rows(self, path: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Return the ``data`` rows of a Helix read.

        Raises:
            RuntimeError: If the read failed: an outage or a rejected
                token is not "no rows" (offline, not found, no clips).
        """
        result = self._get(path, params)
        if result.get("ok") is False:
            raise RuntimeError(f"Twitch request failed: {result}")
        rows: list[dict[str, Any]] = result.get("data", [])
        return rows

    def _post(
        self,
        path: str,
        json_body: dict | None = None,  # type: ignore[type-arg]
        sign_in: tuple[Any, dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """POST to Helix through *sign_in* (a session and its headers), else the current one."""
        if (unwired := self._wire_deferred()) is not None:
            return unwired
        http, headers = sign_in or (self._http, self._headers())
        resp = http.post(f"{self._helix_base}{path}", headers=headers, json=json_body, timeout=30)
        result: dict[str, Any] = resp.json() if resp.content else {"ok": True}
        if resp.status_code >= 400:  # pragma: no branch
            result["ok"] = False
            result.setdefault("status", resp.status_code)
        return result

    def _send_chat(
        self,
        broadcaster_id: str,
        sender_id: str,
        message: str,
        sign_in: tuple[Any, dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Post one chat message; the answer is ``"ok": False`` unless Twitch sent it.

        Helix answers 200 for a message it dropped (held by AutoMod, a
        banned or timed-out sender): the receipt then has ``is_sent``
        false and a ``drop_reason``.  Only ``is_sent`` true is a sent
        message.  *sign_in* is the session and the headers the message
        is posted with (:meth:`_post`).
        """
        result = self._post(
            "/chat/messages",
            {"broadcaster_id": broadcaster_id, "sender_id": sender_id, "message": message},
            sign_in,
        )
        if result.get("ok") is False:
            return result
        receipt: dict[str, Any] = next(iter(result.get("data") or []), {})
        if receipt.get("is_sent") is True:
            return result
        reason = (receipt.get("drop_reason") or {}).get("message") or "no receipt of a sent message"
        return {**result, "ok": False, "error": f"Twitch did not send the message: {reason}"}

    def connect(self) -> bool:
        """Authenticate with Twitch using stored config."""
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Vault-first surrogate wiring; validation below runs the
            # /users read through the daemon boundary (audited).
            if not self._wire_muse():
                return False
        else:
            cfg = _config.load()
            if not cfg:  # pragma: no branch
                self._connection_info = "No Twitch config found."
                return False
            self._client_id = cfg["client_id"]
            self._access_token = cfg["access_token"]
        try:
            result = self._get("/users")
            user = _account_row(result)
            if user is not None:  # pragma: no branch
                self._user_id = user.get("id", "")
                self._connection_info = f"Authenticated as {user.get('login', '')}"
                return True
            self._connection_info = f"Twitch auth failed: {result}"
            return False
        except Exception as e:
            self._connection_info = f"Twitch connection failed: {e}"
            return False

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll for Twitch events (basic REST polling)."""
        return [], oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a Twitch chat message.

        Raises:
            RuntimeError: If the sender lookup failed, the sign-in changed
                during it, or Twitch did not send the message.
        """
        self._wire_deferred()
        with self._wire_lock:  # the sender, and the session and headers of its sign-in, as one
            user_id, sign_in = self._user_id, (self._http, self._headers())
        if not user_id:
            users = self._rows("/users")
            user_id = users[0].get("id", "") if users else ""
            with self._wire_lock:
                # The answer names the sender of the sign-in the lookup began
                # with; a sign-in or a clear that came meanwhile has its own.
                if sign_in != (self._http, self._headers()):
                    raise RuntimeError(
                        "Twitch send_message failed: the sign-in changed during the send"
                    )
                self._user_id = user_id
        # Posted with the sign-in the sender is of, whatever has taken the backend over since.
        result = self._send_chat(channel_id, user_id, text, sign_in)
        if result.get("ok") is False:  # pragma: no branch
            raise RuntimeError(f"Twitch send_message failed: {result}")

    def get_stream_info(self, broadcaster_login: str) -> str:
        """Get live stream information for a Twitch channel.

        Args:
            broadcaster_login: Twitch channel username.

        Returns:
            JSON string with stream info (game, title, viewer count, etc).
        """
        try:
            streams = self._rows("/streams", {"user_login": broadcaster_login})
            if not streams:  # pragma: no branch
                return json.dumps({"ok": True, "live": False, "channel": broadcaster_login})
            stream = streams[0]
            return json.dumps(
                {
                    "ok": True,
                    "live": True,
                    "title": stream.get("title", ""),
                    "game_name": stream.get("game_name", ""),
                    "viewer_count": stream.get("viewer_count", 0),
                    "started_at": stream.get("started_at", ""),
                    "language": stream.get("language", ""),
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_channel_info(self, broadcaster_id: str) -> str:
        """Get channel information for a Twitch broadcaster.

        Args:
            broadcaster_id: Twitch broadcaster ID.

        Returns:
            JSON string with channel info.
        """
        try:
            channels = self._rows("/channels", {"broadcaster_id": broadcaster_id})
            if not channels:  # pragma: no branch
                return json.dumps({"ok": False, "error": "Channel not found"})
            return dump_bounded({"ok": True, "channel": channels[0]})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_user_info(self, login_or_id: str) -> str:
        """Get Twitch user information.

        Args:
            login_or_id: Twitch username (login) or user ID.

        Returns:
            JSON string with user info.
        """
        try:
            key = "id" if login_or_id.isdigit() else "login"
            users = self._rows("/users", {key: login_or_id})
            if not users:  # pragma: no branch
                return json.dumps({"ok": False, "error": "User not found"})
            return json.dumps({"ok": True, "user": users[0]}, indent=2)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_chatters(self, broadcaster_id: str, moderator_id: str = "") -> str:
        """Get current chatters in a Twitch channel.

        Args:
            broadcaster_id: Broadcaster user ID.
            moderator_id: Moderator user ID (optional, defaults to broadcaster).

        Returns:
            JSON string with chatters list.
        """
        try:
            params: dict[str, str] = {"broadcaster_id": broadcaster_id}
            if moderator_id:  # pragma: no branch
                params["moderator_id"] = moderator_id
            else:
                params["moderator_id"] = broadcaster_id
            result = self._get("/chat/chatters", params=params)
            return dump_bounded({"ok": True, **result})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_chat_message(self, broadcaster_id: str, sender_id: str, message: str) -> str:
        """Send a message to a Twitch chat.

        Args:
            broadcaster_id: Broadcaster channel ID.
            sender_id: Sender user ID.
            message: Message text.

        Returns:
            JSON string with ok status.
        """
        try:
            return json.dumps({"ok": True, **self._send_chat(broadcaster_id, sender_id, message)})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def ban_user(
        self,
        broadcaster_id: str,
        moderator_id: str,
        user_id: str,
        duration: int = 0,
        reason: str = "",
    ) -> str:
        """Ban or timeout a Twitch user.

        Args:
            broadcaster_id: Broadcaster channel ID.
            moderator_id: Moderator user ID.
            user_id: User ID to ban.
            duration: Timeout duration in seconds (0 = permanent ban).
            reason: Optional ban reason.

        Returns:
            JSON string with ok status.
        """
        try:
            body: dict[str, Any] = {"user_id": user_id}
            if duration:  # pragma: no branch
                body["duration"] = duration
            if reason:  # pragma: no branch
                body["reason"] = reason
            result = self._post(
                f"/moderation/bans?broadcaster_id={broadcaster_id}&moderator_id={moderator_id}",
                {"data": body},
            )
            return json.dumps({"ok": True, **result})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def search_channels(self, query: str, limit: int = 10) -> str:
        """Search for Twitch channels by name.

        Args:
            query: Search query.
            limit: Maximum channels to return. Default: 10.

        Returns:
            JSON string with matching channels.
        """
        try:
            channels = self._rows("/search/channels", {"query": query, "first": limit})
            return dump_bounded({"ok": True, "channels": channels})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_clips(self, broadcaster_id: str, limit: int = 20) -> str:
        """Get clips from a Twitch channel.

        Args:
            broadcaster_id: Broadcaster ID.
            limit: Maximum clips to return. Default: 20.

        Returns:
            JSON string with clip list.
        """
        try:
            clips = self._rows("/clips", {"broadcaster_id": broadcaster_id, "first": limit})
            return dump_bounded({"ok": True, "clips": clips})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def create_clip(self, broadcaster_id: str, has_delay: bool = False) -> str:
        """Create a clip from a live stream.

        Args:
            broadcaster_id: Broadcaster ID.
            has_delay: Whether to add a 5-second delay. Default: False.

        Returns:
            JSON string with clip edit URL.
        """
        try:
            result = self._post(
                f"/clips?broadcaster_id={broadcaster_id}&has_delay={str(has_delay).lower()}"
            )
            return json.dumps({"ok": True, **result})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


def _muse_authenticate(
    backend: TwitchChannelBackend,
    client_id: str,
    credential: dict[str, Any],
    channel_name: str,
    login: str,
    started: str | None = None,
) -> str:
    """Enroll an already-validated Twitch credential into the Muse vault.

    The credential — a plain ``bearer`` access token the user supplied,
    or the ``oauth2_refresh_token`` pair a device-code sign-in produced
    — was checked against ``/users`` by the caller (:func:`_probe_token`)
    BEFORE this call, so nothing here can leave an invalid token
    enrolled and a rejected candidate never touches the previous
    enrollment.  The store atomically replaces any previous vault entry
    (the vault never holds a half-written one); only the non-secret
    ``client_id``/``channel_name`` metadata is written to
    ``config.json``, by :func:`enroll_credential` under the config lock
    together with the store: a failed metadata write leaves the vault
    untouched, and a refused store puts the old metadata back, so the
    old token stays paired with its own client id.  The
    ``client_secret`` is never persisted in Muse
    mode: the connector does not use it, and an unused plaintext secret
    must not linger.  A daemon failure is reported without clearing the
    vault: whichever credential it holds at that point (the untouched
    old one or the just-validated new one) is worth keeping.

    Args:
        backend: The agent's Twitch backend to (re)wire.
        client_id: Twitch app client ID (not a secret).
        credential: The vault ``authorized_user_info`` payload.
        channel_name: Optional default channel metadata.
        login: The account login the probe reported.
        started: The :func:`sign_in_id` a browser sign-in started at;
            ``None`` for a hand-supplied token (:func:`_check_started`).

    Returns:
        JSON string with the result.
    """
    meta = {k: v for k, v in (("client_id", client_id), ("channel_name", channel_name)) if v}
    try:
        with sign_in_change(_config), backend._wire_lock:
            _check_started(started)
            enroll_credential(_config.path, meta, "twitch", credential)
            wired = backend._wire_muse()
        if not wired:  # pragma: no cover - credential was just stored
            return json.dumps({"ok": False, "error": backend._connection_info})
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})
    return json.dumps(
        {"ok": True, "message": "Twitch credentials saved (Muse-auth).", "login": login}
    )


def _probe_token(helix_base: str, client_id: str, access_token: str) -> tuple[str | None, str]:
    """Validate a freshly issued token with a direct ``GET /users``.

    Runs BEFORE the token replaces any stored credential, so a token
    Twitch rejects leaves the previous configuration untouched.  The
    request bypasses ambient proxy/netrc settings and never follows a
    redirect (the header carries the token).

    Args:
        helix_base: The Helix API base URL.
        client_id: The app's public client ID.
        access_token: The access token to validate.

    Returns:
        ``(login, "")`` on success (``login`` may be ``""`` for an app
        token), or ``(None, error)`` where *error* never contains the
        token.
    """
    session = requests.Session()
    session.trust_env = False
    try:
        with session:
            resp = session.get(
                f"{helix_base}/users",
                headers={"Client-ID": client_id, "Authorization": f"Bearer {access_token}"},
                timeout=30,
                allow_redirects=False,
            )
    except Exception as e:
        return None, f"{type(e).__name__} while validating the token"
    if resp.status_code != 200:
        return None, f"HTTP {resp.status_code}"
    try:
        data = resp.json()
    except ValueError:
        return None, "non-JSON answer from /users"
    user = _account_row(data)
    if user is None:
        return None, "unexpected /users answer"
    return str(user.get("login", "")), ""


def _check_started(started: str | None) -> None:
    """Refuse to store a browser sign-in when the account was cleared since it *started*.

    Call under :func:`sign_in_change`, which a clear holds too, so the
    check and the store that follows see no clear in between.  The
    network validation runs before, outside the lock.

    Args:
        started: The :func:`sign_in_id` read when the sign-in was
            registered; ``None`` for a change that needs no check.

    Raises:
        RuntimeError: When a clear changed the sign-in id since.
    """
    if started is not None and sign_in_id(_config) != started:
        raise RuntimeError(
            "the Twitch sign-in was cleared meanwhile; run authenticate_twitch again"
        )


def _legacy_authenticate(
    backend: TwitchChannelBackend,
    client_id: str,
    access_token: str,
    channel_name: str,
    client_secret: str = "",
    started: str | None = None,
) -> str:
    """Validate a Twitch access token directly and write ``config.json``.

    Used when Muse-auth is switched off.  Device-code tokens are stored
    as plain access tokens here (no refresh); they last about four
    hours, after which ``authenticate_twitch`` must be run again.

    The token is checked on a backend of its own: *backend* takes it
    over only once Twitch accepted it and named its account, as the
    config is saved, so a rejected token leaves the working sign-in in
    use.

    Args:
        backend: The agent's Twitch backend to configure.
        client_id: Twitch app client ID.
        access_token: OAuth2 access token.
        channel_name: Optional default channel metadata.
        client_secret: Optional app secret kept for the legacy config.
        started: The :func:`sign_in_id` a browser sign-in started at;
            ``None`` for a hand-supplied token (:func:`_check_started`).

    Returns:
        JSON string with the validation result.
    """
    candidate = TwitchChannelBackend(backend._helix_base)
    candidate._client_id = client_id
    candidate._access_token = access_token
    try:
        result = candidate._get("/users")
        user = _account_row(result)
        if user is None:
            return json.dumps({"ok": False, "error": str(result)})
        with sign_in_change(_config), backend._wire_lock:
            _check_started(started)
            _config.save(
                {
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "access_token": access_token,
                    "channel_name": channel_name,
                }
            )
            backend._client_id = client_id
            backend._access_token = access_token
            backend._user_id = user.get("id", "")
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})
    return json.dumps(
        {"ok": True, "message": "Twitch credentials saved.", "login": user.get("login", "")}
    )


class TwitchAgent(BaseChannelAgent):
    """Channel agent with Twitch Helix API tools."""

    channel_system_prompt = connect_prompt(
        "twitch",
        "Twitch",
        "authenticate_twitch(client_id=...) without an access_token",
        "The client_id is the public Client ID of an app registered at "
        "https://dev.twitch.tv/console/apps (client type Public; no secret); the "
        "returned twitch.tv/activate link already carries the code.",
    ).lstrip()

    def __init__(self) -> None:
        super().__init__("Twitch Agent")
        self._backend = TwitchChannelBackend()
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Muse-auth mode: the backend wires its vault surrogate and
            # boundary session on the first request, so building the
            # tool list (``sea lint``, ``sea docs``, run start) touches
            # no daemon; the real token never enters this process once
            # migrated.
            self._backend._lazy_muse = True
            return
        cfg = _config.load()
        if cfg:  # pragma: no branch
            self._backend._client_id = cfg["client_id"]
            self._backend._access_token = cfg["access_token"]

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # In Muse mode only a wired boundary session, or a credential
            # the deferred wiring will enroll (vault entry or legacy
            # config token), counts: after a failed enrollment rollback
            # the backend holds no credential and must not fall back to
            # direct legacy requests.
            backend = self._backend
            if backend._muse and backend._access_token:
                return True
            if not backend._lazy_muse:
                return False
            from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

            return vault_has_credentials("twitch") or bool(
                (_config.load_metadata() or {}).get("access_token")
            )
        return bool(self._backend._client_id)

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_twitch_auth() -> str:
            """Check if Twitch credentials are configured and valid.

            Returns:
                Authentication status or instructions.
            """
            if not agent._is_authenticated():  # pragma: no branch
                return (
                    "Not authenticated with Twitch. Call "
                    "authenticate_twitch(client_id=...) to sign in the way the Muse "
                    "app connects: it opens a twitch.tv/activate page (code "
                    f"pre-filled) where the access is authorized; {FOLLOW_ITS_INSTRUCTIONS}; "
                    "then call finish_twitch_auth(). The client_id "
                    "is the public Client ID of an app registered at "
                    "https://dev.twitch.tv/console/apps (client type Public; no "
                    "secret is needed). Never ask for the user's Twitch password or "
                    "2FA code. Alternatively the user may hand you an access token "
                    "for authenticate_twitch(client_id=..., access_token=...)."
                )
            try:
                result = agent._backend._get("/users")
                user = _account_row(result)
                if user is not None:  # pragma: no branch
                    return json.dumps({"ok": True, "login": user.get("login", "")})
                return json.dumps({"ok": False, "error": str(result)})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_twitch(
            client_id: str,
            client_secret: str = "",
            access_token: str = "",
            channel_name: str = "",
            scopes: str = "",
        ) -> str:
            """Connect Twitch by browser sign-in (device code) or with a token.

            Without ``access_token`` this starts Twitch's device code grant
            for the public app ``client_id`` and returns a
            ``consent_required`` answer whose ``instructions`` say who
            completes the activation page (sign in, authorize): you, when
            it opened in the user's own Chrome or in the Browser tab, else
            the user (ask_user_question); then call finish_twitch_auth().  With
            ``access_token`` the token is validated and stored directly.

            Args:
                client_id: Twitch app client ID from the dev console (public).
                client_secret: Optional app secret (legacy config only; the
                    device flow and Muse-auth never use it).
                access_token: Optional OAuth2 user/app access token to store
                    directly instead of signing in.
                channel_name: Default channel to monitor. Optional.
                scopes: Space-separated scopes for the device flow (default
                    covers chat, moderation and clips).

            Returns:
                A consent_required JSON answer, a validation result, or an
                error message.
            """
            if not client_id.strip():  # pragma: no branch
                return (
                    "client_id cannot be empty. You need the Client ID of an app "
                    "registered once at https://dev.twitch.tv/console/apps (client "
                    "type Public, any redirect URL). "
                    + portal_handoff("https://dev.twitch.tv/console/apps")
                )
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            if access_token.strip():
                # A hand-supplied token supersedes any browser sign-in
                # still pending; drop it so a late approval cannot
                # overwrite this credential.
                ConsentSession.cancel_active("twitch")
                if muse_auth_enabled():
                    login, error = _probe_token(
                        agent._backend._helix_base, client_id.strip(), access_token.strip()
                    )
                    if error:
                        return json.dumps(
                            {"ok": False, "error": f"Twitch rejected the token: {error}"}
                        )
                    return _muse_authenticate(
                        agent._backend,
                        client_id.strip(),
                        {"kind": "bearer", "token": access_token.strip()},
                        channel_name.strip(),
                        login or "",
                    )
                return _legacy_authenticate(
                    agent._backend,
                    client_id.strip(),
                    access_token.strip(),
                    channel_name.strip(),
                    client_secret.strip(),
                )
            try:
                session = DeviceFlowSession(
                    "twitch",
                    _device_provider(),
                    client_id.strip(),
                    scopes.strip() or _DEFAULT_SCOPES,
                )
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})
            # The metadata the finish step needs rides on the session; the
            # stored configuration is untouched until the sign-in lands.
            session.options["channel_name"] = channel_name.strip()
            with sign_in_change(_config):  # a clear after this changes the id it records
                session.options["sign_in"] = sign_in_id(_config)
                session.register()
            return json.dumps(consent_required("twitch", "Twitch", session))

        def finish_twitch_auth() -> str:
            """Complete a browser sign-in started by authenticate_twitch().

            Call once the app is authorized (by you in the user's Chrome
            or in the Browser tab, else when the user reports it); the
            token pair Twitch issued is validated with a `/users` read and
            stored (Muse vault when enabled, where the daemon refreshes it
            with the public client ID; no secret involved).

            Returns:
                The validation result, a pending status while the user has
                not authorized yet, or an error message.
            """
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            session, status = ConsentSession.finish("twitch")
            if status == "pending":
                return json.dumps(consent_pending())
            if not isinstance(session, DeviceFlowSession) or session.result is None:
                return json.dumps({"ok": False, "error": f"Twitch sign-in failed: {status}"})
            grant = TokenGrant.from_session(session)
            channel_name = str(session.options.get("channel_name", ""))
            started = str(session.options.get("sign_in", ""))
            # Validate first: a rejected token must not disturb the
            # credential that is currently in use.
            login, error = _probe_token(
                agent._backend._helix_base, session.client_id, grant.access_token
            )
            if error:
                return json.dumps({"ok": False, "error": f"Twitch rejected the new token: {error}"})
            if muse_auth_enabled():
                return _muse_authenticate(
                    agent._backend,
                    session.client_id,
                    grant.vault_credential(session.provider.token_url, session.client_id),
                    channel_name,
                    login or "",
                    started,
                )
            return _legacy_authenticate(
                agent._backend, session.client_id, grant.access_token, channel_name, "", started
            )

        def clear_twitch_auth() -> str:
            """Clear the stored Twitch credentials.

            Returns:
                Status message.
            """
            ConsentSession.cancel_active("twitch")
            backend = agent._backend
            # Under the sign-in lock, changing the sign-in id: a browser
            # sign-in past its handoff then refuses to store (_check_started).
            with sign_in_change(_config), backend._wire_lock:
                clear_enrollment(_config.path, "twitch")
                drop_account_inbox(_config)
                backend._client_id = ""
                backend._access_token = ""
                backend._user_id = ""
                backend._http = requests
                backend._muse = False
            return "Twitch authentication cleared."

        return [check_twitch_auth, authenticate_twitch, finish_twitch_auth, clear_twitch_auth]


def main() -> None:
    """Run the TwitchAgent from the command line with chat persistence."""
    channel_main(TwitchAgent, "kiss-twitch")


if __name__ == "__main__":
    main()

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Discord Agent — channel agent with Discord REST API tools.

Uses the Discord REST API v10 directly via requests (no discord.py).

Primary sign-in is click-Allow: ``authenticate_discord()`` runs the
OAuth authorization-code grant with PKCE against the KISS-owned public
Discord app (no client secret) with scopes ``identify guilds
webhook.incoming``.  The user signs in, picks a server and a channel,
and clicks Authorize; ``finish_discord_auth()`` stores the resulting
user token and the incoming webhook Discord created for that channel.
A user token can read the user's profile and server list but, by
Discord's rules, cannot read or send channel messages, so messages go
to the authorized channel through the webhook.  Bot-only features
(reading messages, channel poll mode, managing messages) still need a
bot token passed to ``authenticate_discord(bot_token=...)``, because
Discord offers no OAuth equivalent for them.

Storage.  Exactly one Discord credential is active at a time:

* Muse-auth mode (the default): the credential lives in the Muse vault
  under service ``discord`` (the only name the daemon lets reach
  ``discord.com`` and refresh against ``discord.com/api/oauth2/token``).
  A user sign-in is an ``oauth2_refresh_token`` entry the daemon
  refreshes itself; a bot token is a header-kind entry occupying the
  ``Authorization`` header (``Bot <token>``).  Either way this process
  holds only a surrogate bearer.  ``config.json`` keeps non-secret
  metadata only; ``auth_mode: user`` marks a user sign-in.
* Legacy mode: ``$KISS_HOME/third_party_agents/discord/config.json`` holds
  ``bot_token``, or ``access_token`` plus ``auth_mode: user``.

The webhook URL embeds its own secret token, so it is kept like a
credential in ``$KISS_HOME/third_party_agents/discord/webhook/config.json``
(mode 0600) together with its channel and server IDs, and is never
printed.

Usage::

    agent = DiscordAgent()
    agent.run(prompt_template="List all channels in my server")
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from operator import itemgetter
from pathlib import Path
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
    save_refreshed_tokens,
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
from kiss.core.config import kiss_home

_DISCORD_DIR = kiss_home() / "third_party_agents" / "discord"
_API_BASE = "https://discord.com/api/v10"
_OAUTH_SCOPES = "identify guilds webhook.incoming"
_config = ChannelConfig(_DISCORD_DIR, ("bot_token",))
_webhook_config = ChannelConfig(_DISCORD_DIR, ("url",), subdir="webhook")
# Config keys holding real secrets (scrubbed once the vault has them).
_SECRET_KEYS = ("bot_token", "access_token", "refresh_token")

_BOT_ONLY_ERROR = json.dumps(
    {
        "ok": False,
        "error": "This needs a Discord bot token: the signed-in user token cannot "
        "read channels or manage messages (Discord bans self-bots). Ask the user "
        "for a bot token and call authenticate_discord(bot_token=...).",
    }
)


class DiscordSea(ChannelSea):
    """The ``/discord`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/discord help``."""
        return (
            "Channel agent for Discord that signs in with click-Allow OAuth (or a bot token for "
            "reading, polling and managing messages), posts to the authorized channel through its "
            "webhook and lists servers and channels via the REST API v10; use "
            '`run_agent(agent="discord", task=...)` or the `kiss-discord` CLI.'
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Discord channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + DiscordAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + DiscordAgent.channel_system_prompt


def _pkce_provider() -> PkceProvider:
    """Return Discord's OAuth endpoints (``$DISCORD_OAUTH_BASE`` overrides the host)."""
    base = os.environ.get("DISCORD_OAUTH_BASE", "https://discord.com").rstrip("/")
    return PkceProvider(f"{base}/oauth2/authorize", f"{base}/api/oauth2/token")


_REFRESH_MARGIN = 300.0


def _legacy_vault_credential(cfg: dict[str, str]) -> dict[str, Any]:
    """Map a legacy user sign-in config onto its Muse vault credential.

    Args:
        cfg: The stored config dict (``access_token`` and, for a
            refreshable sign-in, ``refresh_token``/``expires_at``/``client_id``).

    Returns:
        An ``oauth2_refresh_token`` credential when a refresh token is
        stored (the daemon keeps refreshing it), else a plain ``bearer``.
    """
    if not cfg.get("refresh_token"):
        return {"kind": "bearer", "token": cfg["access_token"]}
    return {
        "kind": "oauth2_refresh_token",
        "token_url": _pkce_provider().token_url,
        "client_id": cfg.get("client_id", ""),
        "access_token": cfg["access_token"],
        "refresh_token": cfg["refresh_token"],
        "expires_at": float(cfg.get("expires_at") or 0),
    }


def _refresh_legacy_user_token(cfg: dict[str, str]) -> dict[str, str]:
    """Rotate a legacy-mode user token that is about to expire and save it.

    Args:
        cfg: The stored config dict.

    Returns:
        *cfg* itself when no refresh is due or possible, else the
        config as it is stored after the refresh (unchanged when
        Discord refuses the refresh; the old token is then reported as
        expired by the next API call).  *cfg* itself too when the
        account was signed out or deleted before Discord answered: the
        new token is saved only over the one it was rotated from
        (:func:`~kiss.agents.third_party_agents._channel_agent_utils.save_refreshed_tokens`),
        so it does not bring the account back.
    """
    expires_at = float(cfg.get("expires_at") or 0)
    if not cfg.get("refresh_token") or expires_at - _REFRESH_MARGIN > time.time():
        return cfg
    form = {
        "grant_type": "refresh_token",
        "refresh_token": cfg["refresh_token"],
        "client_id": cfg.get("client_id", ""),
    }
    try:
        data = requests.post(_pkce_provider().token_url, data=form, timeout=30).json()
    except (requests.RequestException, ValueError):
        return cfg
    if not isinstance(data, dict) or not data.get("access_token"):
        return cfg
    grant = TokenGrant.from_response(data)
    tokens = {
        "access_token": grant.access_token,
        "refresh_token": grant.refresh_token or cfg["refresh_token"],
        "expires_at": str(grant.acquired_at + (grant.expires_in or 3600.0)),
    }
    return save_refreshed_tokens(_config.path, cfg["refresh_token"], tokens) or cfg


class _SignIn(LoopbackPkceSession):
    """A browser sign-in and the generation of the account's sign-in that it started."""

    generation = ""


def _generation_path() -> Path:
    """Return the file that names the latest change of the account's stored sign-in."""
    return _webhook_config.path.with_name("generation")


def _new_generation() -> str:
    """Start a new generation of the account's sign-in; the caller holds the account lock.

    The generation is a file of the account, so every process reads the
    same one.  A browser sign-in starts a new one, and so does every
    change of the stored sign-in, a clear too (the file stays).  A
    browser sign-in is stored only while the generation it started is
    the current one (:func:`_account_change`).
    """
    generation = uuid.uuid4().hex
    write_private_file(_generation_path(), generation)
    return generation


def _generation(locked: bool = True) -> str:
    """Return the generation of the account's sign-in (``""`` before the first one).

    Args:
        locked: Whether the caller holds the account lock; without it the
            lock is taken here, so no change of the account is under way.
    """
    if not locked:
        with config_file_lock(_webhook_config.path):
            return _generation()
    try:
        return _generation_path().read_text()
    except FileNotFoundError:
        return ""


@contextlib.contextmanager
def _account_change(
    webhook: dict[str, str] | None = None, started: str | None = None
) -> Iterator[str]:
    """Serialize one change of the account's stored sign-in and store its webhook.

    A sign-in is a profile (``config.json`` and the vault entry) and a
    webhook file.  The webhook file's lock is the account's outer lock,
    taken before the lock of ``config.json`` that the profile writers
    take themselves, so two changes never interleave.  The block stores
    or removes the profile and wires or resets the agent's backend under
    that lock: a clear and a sign-in follow each other whole.

    The webhook file is written first (removed for a sign-in that has no
    webhook: a bot, a user who chose no channel, a clear) and names its
    sign-in, as the profile of a user sign-in does (``sign_in``).  If
    the block fails, the previous file is put back, unless the profile
    was stored all the same (a vault store that landed without its
    answer, a Stop after the save): that sign-in keeps its own webhook.

    Args:
        webhook: The webhook of the sign-in being stored, if it has one.
        started: The generation a browser sign-in started
            (:func:`_new_generation`); ``None`` for a change that needs
            no such check.

    Yields:
        The new generation, which names the sign-in in its two files.

    Raises:
        RuntimeError: When the sign-in was cleared or replaced, or a
            newer browser sign-in started, since *started*: storing the
            late one would bring back what the user cleared or replaced.
    """
    with config_file_lock(_webhook_config.path):
        if started is not None and _generation() != started:
            raise RuntimeError("the Discord sign-in was cleared or replaced meanwhile")
        sign_in = _new_generation()
        try:
            previous: str | None = _webhook_config.path.read_text()
        except FileNotFoundError:
            previous = None
        _write_webhook(json.dumps({**webhook, "sign_in": sign_in}, indent=2) if webhook else None)
        try:
            yield sign_in
        except BaseException:
            if (_config.load_metadata() or {}).get("sign_in") != sign_in:
                _write_webhook(previous)
            raise


def _stored_webhook() -> tuple[dict[str, str] | None, str]:
    """Return the webhook of the account's stored user sign-in and the sign-in its profile names.

    The two files are read under the account lock and must name one
    sign-in: the webhook of a sign-in that is being stored, was refused
    or was replaced (by a bot token too) is not the account's.

    Returns:
        The webhook (``None`` when the stored sign-in has none) and the
        profile's ``sign_in`` (``""`` for a bot token).

    Raises:
        OSError: When the account's files cannot be locked.
        ValueError: When the account's files cannot be named.
    """
    with config_file_lock(_webhook_config.path):
        webhook = _webhook_config.load()
        profile = _config.load_metadata() or {}
    sign_in = profile.get("sign_in", "")
    # A sign-in stored before sign-ins were tagged has neither tag: still one pair.
    if profile.get("auth_mode") != "user" or not webhook or webhook.get("sign_in", "") != sign_in:
        return None, sign_in
    return webhook, sign_in


def _write_webhook(text: str | None) -> None:
    """Write the webhook file, or delete it when *text* is ``None``; the caller holds its lock."""
    if text is None:
        _webhook_config.path.unlink(missing_ok=True)
    else:
        write_private_file(_webhook_config.path, text)


def _snowflake_key(msg: dict) -> int:  # type: ignore[type-arg]
    """Return the numeric value of a message's snowflake id for sorting."""
    try:
        return int(msg.get("id", "0"))
    except ValueError:
        return 0


# What one run of ``recent_messages`` reads at most: the channel lists of this many
# servers and the newest messages of this many channels (one request each).
_MAX_RECENT_GUILDS = 10
_MAX_RECENT_CHANNELS = 40
# Messages asked of each of these channels, the most Discord serves per call: the joins,
# pins and blanked messages that are left out must not use up the page.
_RECENT_CHANNEL_PAGE = 100
# Types of the server channels that hold messages: text, voice, announcement, stage.
_MESSAGE_CHANNEL_TYPES = (0, 2, 5, 13)
# Types of the messages somebody wrote: default, reply, slash command, context-menu command.
_WRITTEN_MESSAGE_TYPES = (0, 19, 20, 23)
# Error codes that concern one channel: Unknown Channel, Missing Access, Missing Permissions.
_CHANNEL_REFUSAL_CODES = (10003, 50001, 50013)


def _snowflake_time(snowflake: Any) -> float:
    """Return when a Discord id (a snowflake) was made, in epoch seconds.

    The bits above an id's low 22 count the milliseconds since the
    start of 2015.

    Args:
        snowflake: A message id or a channel's ``last_message_id``
            (``None`` for a channel nobody wrote in).

    Returns:
        The time; ``0.0`` without an id.
    """
    return ((int(snowflake) >> 22) + 1420070400000) / 1000 if snowflake else 0.0


def _refusal_reason(answer: Any) -> str:
    """Show Discord's reason for a refusal, not the whole error object."""
    if isinstance(answer, dict):
        return str(answer.get("message") or "unknown error")
    return str(answer)


def _listing(answer: Any) -> list[dict[str, Any]]:
    """Return *answer*, the body of a GET that lists servers, channels or messages.

    Args:
        answer: The decoded JSON body.

    Returns:
        *answer*, a JSON array.

    Raises:
        RuntimeError: Discord answered with an error object instead.
    """
    if not isinstance(answer, list):
        raise RuntimeError(f"Discord refused a listing: {_refusal_reason(answer)}")
    return answer


def _chat_path(conversation: str) -> str:
    """Return the messages endpoint for a Discord channel ID supplied by the chat page."""
    if not conversation.isdecimal():
        raise ValueError("Discord needs a numeric channel ID.")
    return f"/channels/{conversation}/messages"


def _written_message(msg: dict[str, Any]) -> bool:
    """Whether somebody wrote this message and Discord let the bot see its text."""
    return msg.get("type", 0) in _WRITTEN_MESSAGE_TYPES and bool((msg.get("content") or "").strip())


def _message_fields(msg: dict[str, Any], me: str | None) -> dict[str, Any]:
    """Map the fields shared by recent messages and chat, preferring display names to handles.

    ``me`` is the bot's user ID, or ``None`` for a message it just posted itself.
    """
    author = msg.get("author", {})
    return {
        "time": _snowflake_time(msg["id"]),
        "sender": author.get("global_name") or author.get("username", ""),
        "text": msg["content"],
        "mine": me is None or author.get("id") == me,
    }


def _probe_user(api_base: str, access_token: str) -> dict[str, Any]:
    """Read ``/users/@me`` with a freshly issued user token.

    Runs before the token is stored so a rejected sign-in never
    replaces the credential in use.  Ambient proxy settings are ignored
    because the request carries the new token.

    Args:
        api_base: Discord API base URL.
        access_token: The OAuth user access token.

    Returns:
        The decoded user object, or the error body when ``id`` is missing.

    Raises:
        requests.RequestException: On a transport failure.
    """
    with requests.Session() as session:
        session.trust_env = False
        resp = session.get(
            f"{api_base}/users/@me",
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=30,
        )
    try:
        body = resp.json()
    except ValueError:
        body = {"status": resp.status_code}
    return body if isinstance(body, dict) else {"status": resp.status_code}


class DiscordChannelBackend(ToolMethodBackend):
    """Channel backend for Discord REST API v10."""

    def __init__(self, api_base: str = "") -> None:
        self._api_base = api_base or os.environ.get("DISCORD_API_BASE", _API_BASE)
        # The credential (or its Muse surrogate): a bot token, or a
        # user OAuth token when ``_user_auth`` is set.
        self._token: str = ""
        self._user_auth: bool = False
        # The ``sign_in`` of the profile the credential came from (``""``
        # for a bot token), so a status check can tell a replaced one.
        self._sign_in: str = ""
        self._bot_user_id: str = ""
        self._http_obj: Any = requests
        self._muse: bool = False
        self._lazy_muse: bool = False
        self._wire_lock = threading.Lock()
        # Set by :func:`_make_backend`, which loads the identity itself:
        # the connect that follows validates it without loading it again.
        self._prepared: bool = False
        self._connection_info: str = ""

    def _wire_deferred(self) -> None:
        """Run the Muse wiring :class:`DiscordAgent` deferred, once, before the first request.

        The agent sets ``_lazy_muse`` instead of wiring at construction,
        so building it for its tool list (``sea lint``, ``sea docs``,
        run start) touches no daemon.  Concurrent first requests wait on
        the lock and share the one surrogate; :meth:`_wire_muse`
        publishes ``_muse`` last, so a request that sees it set sees the
        whole wired state.

        Raises:
            MuseAuthError: When no Discord credential can be wired, so
                no request leaves on the direct transport without one.
        """
        if not self._lazy_muse or self._muse:
            return
        with self._wire_lock:
            if not self._muse and not self._wire_muse():
                from kiss.agents.third_party_agents.muse_auth.client import MuseAuthError

                raise MuseAuthError(self._connection_info)

    @property
    def _http(self) -> Any:
        """The HTTP session: ``requests`` or the Muse boundary session (wired on first use)."""
        self._wire_deferred()
        return self._http_obj

    @_http.setter
    def _http(self, http: Any) -> None:
        self._http_obj = http

    def _headers(self) -> dict[str, str]:
        if self._muse or self._user_auth:
            # In Muse mode ``_token`` is a surrogate the daemon swaps at
            # the network boundary for the real ``Bearer`` user token or
            # (header-kind entry) the real ``Authorization: Bot ...``.
            return {"Authorization": f"Bearer {self._token}"}
        return {"Authorization": f"Bot {self._token}"}

    def _load_legacy_config(self) -> bool:
        """Load the legacy ``config.json`` credential into the backend.

        Returns:
            True when a bot token or a user access token was found.
        """
        cfg = _config.load_metadata() or {}
        if cfg.get("bot_token"):
            self._token, self._user_auth = cfg["bot_token"], False
        elif cfg.get("access_token"):
            cfg = _refresh_legacy_user_token(cfg)
            self._token, self._user_auth = cfg["access_token"], True
        else:
            return False
        self._sign_in = cfg.get("sign_in", "")
        return True

    def _wire_muse(self) -> bool:
        """Acquire a Discord surrogate and wire the boundary session.

        A secret still in the legacy config is the newest user intent
        (initial migration, or a rotation done while Muse was off): a
        ``bot_token`` is enrolled as a header-kind credential
        (``Authorization: Bot <token>``), an ``access_token`` from a
        legacy user sign-in as a bearer; either replaces any vault
        entry and is scrubbed from ``config.json`` only after the vault
        holds it.  The config lock is held from the read to the scrub,
        so a sign-in or save in another backend or process lands whole
        before the read or whole after the scrub.  No network round trip
        happens here.

        Returns:
            True when the backend holds a surrogate and boundary session.
        """
        from kiss.agents.third_party_agents.muse_auth.client import (
            MuseBoundarySession,
            mint_surrogate,
            store_credentials,
        )

        with config_file_lock(_config.path):
            cfg = _config.load_metadata() or {}
            if cfg.get("bot_token"):
                store_credentials(
                    "discord",
                    {
                        "kind": "header",
                        "header": "Authorization",
                        "token": f"Bot {cfg['bot_token']}",
                    },
                    [],
                )
            elif cfg.get("access_token"):
                store_credentials("discord", _legacy_vault_credential(cfg), [])
            handle = mint_surrogate("discord")
            if handle is None:
                self._connection_info = "No Discord credential in the Muse vault or config."
                return False
            if any(k in cfg for k in _SECRET_KEYS):
                # The non-secret metadata (``application_id``, ``guild_ids``,
                # ``auth_mode``) stays; a migrated bot token supersedes an
                # older user sign-in marker.
                drop: tuple[str, ...] = _SECRET_KEYS + ("expires_at", "client_id")
                if "bot_token" in cfg:
                    drop += ("auth_mode",)
                _config.scrub_secrets_locked(drop)
            # Wired under the lock a clear removes the credential under, and the
            # clear resets the backend afterwards: a cleared one never stays wired.
            self._token = handle.token
            self._user_auth = not cfg.get("bot_token") and cfg.get("auth_mode") == "user"
            self._sign_in = cfg.get("sign_in", "")
            self._http = MuseBoundarySession("discord")
            self._muse = True
        return True

    def _get(self, path: str, params: dict | None = None) -> Any:  # type: ignore[type-arg]
        resp = self._http.get(
            f"{self._api_base}{path}", headers=self._headers(), params=params, timeout=30
        )
        return resp.json()

    def _post(  # type: ignore[type-arg]
        self, path: str, json_body: dict | None = None, raise_on_error: bool = False
    ) -> Any:
        """POST *json_body* to the Discord API and return the parsed JSON.

        Args:
            path: API path appended to the api base (e.g. ``/channels/1/messages``).
            json_body: Optional JSON payload for the request body.
            raise_on_error: When True, raise ``requests.HTTPError`` on any
                non-2xx response instead of returning the error body. Transport
                failures (e.g. unreachable server) always raise. Default False
                preserves the tool-facing callers' return-the-error-body
                contract.

        Returns:
            The decoded JSON response body.
        """
        resp = self._http.post(
            f"{self._api_base}{path}", headers=self._headers(), json=json_body, timeout=30
        )
        if raise_on_error:
            resp.raise_for_status()
        return resp.json()

    def _delete(self, path: str) -> Any:  # type: ignore[type-arg]
        resp = self._http.delete(f"{self._api_base}{path}", headers=self._headers(), timeout=30)
        if resp.status_code == 204:  # pragma: no branch
            return {"ok": True}
        return resp.json()

    def _patch(self, path: str, json_body: dict | None = None) -> Any:  # type: ignore[type-arg]
        resp = self._http.patch(
            f"{self._api_base}{path}", headers=self._headers(), json=json_body, timeout=30
        )
        return resp.json()

    def connect(self) -> bool:
        """Authenticate with Discord using the stored bot or user token."""
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if self._prepared:
            self._prepared = False
        elif muse_auth_enabled():
            # Vault-first surrogate wiring; validation below runs the
            # /users/@me read through the daemon boundary (audited).
            if not self._wire_muse():
                return False
        elif not self._load_legacy_config():
            self._connection_info = "No Discord token found."
            return False
        try:
            result = self._get("/users/@me")
            if "id" in result:  # pragma: no branch
                self._bot_user_id = str(result["id"])
                username = result.get("username", "")
                discriminator = result.get("discriminator", "")
                kind = "user sign-in" if self._user_auth else "bot"
                self._connection_info = f"Authenticated as {username}#{discriminator} ({kind})"
                return True
            self._connection_info = f"Discord auth failed: {result}"
            return False
        except Exception as e:
            self._connection_info = f"Discord auth failed: {e}"
            return False

    def find_channel(self, name: str) -> str | None:
        """Find a channel by name or numeric ID.

        If *name* is already a numeric snowflake ID, returns it as-is.
        Otherwise queries all guilds for a channel matching the name.

        Args:
            name: Channel name or numeric ID.

        Returns:
            The channel snowflake ID string, or None if not found.
        """
        if not name:
            return None
        if name.isdigit():
            return name
        if self._user_auth:
            return None
        try:
            guilds = self._get("/users/@me/guilds", params={"limit": 100})
            if not isinstance(guilds, list):
                return None
            for guild in guilds:
                channels = self._get(f"/guilds/{guild['id']}/channels")
                if not isinstance(channels, list):
                    continue
                for ch in channels:
                    if ch.get("name") == name:
                        return str(ch["id"])
        except Exception:
            pass
        return None

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll for new Discord messages using REST API.

        Without a cursor (``""``/``"0"``) the poll starts one second
        ago, and that starting snowflake is the cursor an empty answer
        returns: the next poll continues from it instead of from its own
        "one second ago", which would skip what was posted in between.
        A failed request returns the cursor it was given.
        """
        if not channel_id:  # pragma: no branch
            return [], oldest
        try:
            after = oldest
            if not oldest or oldest == "0":
                after = str((int((time.time() - 1) * 1000) - 1420070400000) << 22)
            result = self._get(
                f"/channels/{channel_id}/messages", params={"limit": limit, "after": after}
            )
            if not isinstance(result, list):  # pragma: no branch
                return [], oldest
            msgs: list[dict[str, Any]] = sorted(result, key=_snowflake_key)
            new_oldest = after
            messages = []
            for m in msgs:  # pragma: no branch
                new_oldest = m["id"]
                messages.append(
                    {
                        "ts": m.get("id", ""),
                        "timestamp": m.get("timestamp", ""),
                        "user": m.get("author", {}).get("id", ""),
                        "text": m.get("content", ""),
                        "id": m.get("id", ""),
                    }
                )
            return messages, new_oldest
        except Exception:
            return [], oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a Discord message, optionally as a reply to *thread_ts*.

        Raises on transport failure and on non-2xx API responses so the
        ChannelRunner's delivery ledger sees failed sends and can retry
        them instead of silently marking them delivered.

        Args:
            channel_id: Channel snowflake ID to post into.
            text: Message content.
            thread_ts: Optional message ID to reply to.

        Raises:
            requests.HTTPError: On a non-2xx Discord API response.
            requests.RequestException: On transport failure (e.g. the
                server is unreachable).
        """
        body: dict[str, Any] = {"content": text}
        if thread_ts:
            body["message_reference"] = {"message_id": thread_ts}
        self._post(f"/channels/{channel_id}/messages", body, raise_on_error=True)

    def send_typing(self, channel_id: str, thread_ts: str = "") -> None:
        """Show a typing indicator in a Discord channel (best-effort).

        POSTs the Discord ``/channels/{channel_id}/typing`` REST endpoint,
        which displays "bot is typing…" for a few seconds. Any network or
        API error (including non-2xx responses and unreachable servers) is
        swallowed so a failed indicator can never break message handling.

        Args:
            channel_id: Channel snowflake ID to show the indicator in.
            thread_ts: Reply-target message ID, accepted for interface
                parity with :meth:`send_message`. Ignored here because
                ``send_message`` treats thread ids as message references
                inside *channel_id* (not as separate channels), so the
                typing indicator belongs to *channel_id* as well.
        """
        del thread_ts
        try:
            self._http.post(
                f"{self._api_base}/channels/{channel_id}/typing",
                headers=self._headers(),
                timeout=30,
            )
        except Exception:
            pass

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Return True if *msg* was sent by this bot's own user.

        Args:
            msg: Message dict from :meth:`poll_messages`.

        Returns:
            Whether the message author is the bot itself.
        """
        return bool(self._bot_user_id) and msg.get("user") == self._bot_user_id

    def _require_chat_bot(self) -> None:
        """A user OAuth grant can post to a webhook but cannot take part in channel chat."""
        if self._user_auth:
            raise RuntimeError(
                "a Discord user sign-in cannot read channel messages: that needs a bot "
                "token (authenticate_discord(bot_token=...))"
            )

    def _read_bot_id(self) -> str:
        """Read the bot's ID without changing connection or polling state."""
        self._require_chat_bot()
        me = self._get("/users/@me")
        if not isinstance(me, dict) or "id" not in me:
            raise RuntimeError(f"Discord rejected the credential: {_refusal_reason(me)}")
        return str(me["id"])

    def _message_channels(self, guild_limit: int) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield the server name and channel for each channel that holds messages."""
        guilds = _listing(self._get("/users/@me/guilds", params={"limit": guild_limit}))
        for guild in guilds:
            for channel in _listing(self._get(f"/guilds/{guild['id']}/channels")):
                if channel.get("type") in _MESSAGE_CHANNEL_TYPES:
                    yield guild.get("name", ""), channel

    def recent_messages(self, since: float, limit: int) -> list[dict[str, Any]]:
        """List the newest messages of the server channels the bot can read.

        Reads only, with GET requests: the bot's identity, its servers
        (the first :data:`_MAX_RECENT_GUILDS`), their channel lists and,
        for each channel whose last message is newer than *since* (the
        :data:`_MAX_RECENT_CHANNELS` most recently active), its newest
        :data:`_RECENT_CHANNEL_PAGE` messages, whatever *limit* is.
        Nothing is marked as read, and the cursor of
        :meth:`poll_messages` belongs to its caller.

        Left out: system messages (joins, pins, boosts), messages
        without text (for a bot without the Message Content intent
        Discord blanks what other people wrote, unless it mentions the
        bot), channels whose history the bot may not read, threads, and
        direct messages, which no GET lists for a bot.

        Args:
            since: Epoch seconds from which messages are wanted.
            limit: Most messages to return.

        Returns:
            ``{"time", "sender", "where", "text", "mine"}`` dicts, newest
            first (see :mod:`kiss.agents.third_party_agents.recent_messages`);
            ``where`` is ``#channel (server)``.

        Raises:
            RuntimeError: The sign-in is a user's, which Discord lets
                read no channel messages; no credential is stored;
                Discord rejected the credential or refused a listing.
            requests.RequestException: Discord could not be reached.
        """
        me = self._read_bot_id()
        active: list[tuple[float, str, str]] = []
        for server, channel in self._message_channels(_MAX_RECENT_GUILDS):
            last = _snowflake_time(channel.get("last_message_id"))
            if last >= since:
                where = f"#{channel.get('name', '')} ({server})"
                active.append((last, channel["id"], where))
        active.sort(reverse=True)
        found: list[dict[str, Any]] = []
        for _, channel_id, where in active[:_MAX_RECENT_CHANNELS]:
            history = self._get(
                f"/channels/{channel_id}/messages", params={"limit": _RECENT_CHANNEL_PAGE}
            )
            if isinstance(history, dict) and history.get("code") in _CHANNEL_REFUSAL_CODES:
                continue
            for msg in _listing(history):
                if _written_message(msg) and _snowflake_time(msg["id"]) >= since:
                    found.append({"where": where, **_message_fields(msg, me)})
        found.sort(key=itemgetter("time"), reverse=True)
        return found[:limit]

    def chat_conversations(self, limit: int) -> list[dict[str, Any]]:
        """List the bot's server channels, most recently active first.

        Read one page of servers (up to 200) and their channel lists, not
        message histories. Discord has no GET that lists a bot's direct
        or group messages.

        Args:
            limit: Maximum number of conversations across all servers.

        Returns:
            Channel IDs and names, the server names and last activity in
            epoch seconds (zero for channels with no last message).

        Raises:
            RuntimeError: The sign-in is not a bot or Discord refused a listing.
        """
        self._require_chat_bot()
        channels = [
            {
                "id": channel["id"],
                "name": f"#{channel.get('name', '')}",
                "kind": "channel",
                "where": server,
                "time": _snowflake_time(channel.get("last_message_id")),
            }
            for server, channel in self._message_channels(200)
        ]
        channels.sort(key=itemgetter("time"), reverse=True)
        return channels[:limit]

    def chat_messages(self, conversation: str, limit: int) -> list[dict[str, Any]]:
        """Read the newest written messages of a channel, oldest first.

        Args:
            conversation: Discord channel ID, including a known direct message channel.
            limit: Maximum number to keep from the newest page of 100.

        Returns:
            Messages with ID, time, sender, text and whether the bot wrote
            them. System notices and messages without visible text are omitted.

        Raises:
            ValueError: The channel ID is not numeric.
            RuntimeError: Discord refused the bot's identity or message history.
        """
        path = _chat_path(conversation)
        me = self._read_bot_id()
        history = _listing(self._get(path, params={"limit": _RECENT_CHANNEL_PAGE}))
        written = [msg for msg in history if _written_message(msg)]
        written.sort(key=_snowflake_key, reverse=True)
        return [{"id": msg["id"], **_message_fields(msg, me)} for msg in reversed(written[:limit])]

    def chat_send(self, conversation: str, text: str) -> dict[str, Any] | None:
        """Post one message as the signed-in bot, with no follow-up request.

        Args:
            conversation: Discord channel ID.
            text: Message content.

        Returns:
            The message Discord created, in the shape of :meth:`chat_messages`.

        Raises:
            ValueError: The channel ID is not numeric.
            RuntimeError: The sign-in is not a bot or Discord refused the message.
        """
        self._require_chat_bot()
        sent = self._post(_chat_path(conversation), {"content": text})
        if not isinstance(sent, dict) or "id" not in sent:
            raise RuntimeError(f"Discord refused the message: {_refusal_reason(sent)}")
        return {"id": sent["id"], **_message_fields(sent, None)}

    def list_guilds(self, limit: int = 100) -> str:
        """List guilds (servers) the bot or signed-in user is a member of.

        Args:
            limit: Maximum guilds to return (1-200). Default: 100.

        Returns:
            JSON string with guild list (id, name, icon).
        """
        try:
            result = self._get("/users/@me/guilds", params={"limit": min(limit, 200)})
            if isinstance(result, list):  # pragma: no branch
                guilds = [{"id": g["id"], "name": g.get("name", "")} for g in result]
                return dump_bounded({"ok": True, "guilds": guilds})
            return json.dumps({"ok": False, "error": str(result)})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_channels(self, guild_id: str, channel_type: str = "") -> str:
        """List channels in a guild.

        Args:
            guild_id: Guild (server) ID.
            channel_type: Optional filter by type (0=text, 2=voice, 4=category).

        Returns:
            JSON string with channel list (id, name, type, topic).
        """
        if self._user_auth:
            return _BOT_ONLY_ERROR
        try:
            result = self._get(f"/guilds/{guild_id}/channels")
            if not isinstance(result, list):  # pragma: no branch
                return json.dumps({"ok": False, "error": str(result)})
            channels = [
                {
                    "id": c["id"],
                    "name": c.get("name", ""),
                    "type": c.get("type", 0),
                    "topic": c.get("topic", ""),
                    "position": c.get("position", 0),
                }
                for c in result
                if not channel_type or str(c.get("type", "")) == channel_type
            ]
            return dump_bounded({"ok": True, "channels": channels})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_channel(self, channel_id: str) -> str:
        """Get information about a channel.

        Args:
            channel_id: Channel ID.

        Returns:
            JSON string with channel details.
        """
        if self._user_auth:
            return _BOT_ONLY_ERROR
        try:
            result = self._get(f"/channels/{channel_id}")
            if "id" not in result:  # pragma: no branch
                return json.dumps({"ok": False, "error": str(result)})
            return dump_bounded({"ok": True, **result})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_channel_messages(
        self,
        channel_id: str,
        limit: int = 50,
        before: str = "",
        after: str = "",
    ) -> str:
        """Get messages from a channel.

        Args:
            channel_id: Channel ID.
            limit: Number of messages (1-100). Default: 50.
            before: Get messages before this message ID.
            after: Get messages after this message ID.

        Returns:
            JSON string with message list.
        """
        if self._user_auth:
            return _BOT_ONLY_ERROR
        try:
            params: dict[str, Any] = {"limit": min(limit, 100)}
            if before:  # pragma: no branch
                params["before"] = before
            if after:  # pragma: no branch
                params["after"] = after
            result = self._get(f"/channels/{channel_id}/messages", params=params)
            if not isinstance(result, list):  # pragma: no branch
                return json.dumps({"ok": False, "error": str(result)})
            messages = [
                {
                    "id": m["id"],
                    "author": m.get("author", {}).get("username", ""),
                    "content": m.get("content", ""),
                    "timestamp": m.get("timestamp", ""),
                }
                for m in result
            ]
            return dump_bounded({"ok": True, "messages": messages})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def post_message(
        self,
        channel_id: str,
        content: str,
        tts: bool = False,
        reply_to: str = "",
    ) -> str:
        """Send a message to a Discord channel.

        With a bot token the message is posted through the API to any
        channel the bot can see.  With a user sign-in it goes through
        the incoming webhook created at sign-in, so only the channel the
        user authorized is reachable and replies are not possible.

        Args:
            channel_id: Channel ID.
            content: Message text (up to 2000 chars).
            tts: Text-to-speech flag. Default: False.
            reply_to: Optional message ID to reply to (bot token only).

        Returns:
            JSON string with ok status and message id.
        """
        if self._user_auth:
            return _post_webhook(channel_id, content, tts, reply_to)
        try:
            body: dict[str, Any] = {"content": content, "tts": tts}
            if reply_to:  # pragma: no branch
                body["message_reference"] = {"message_id": reply_to}
            result = self._post(f"/channels/{channel_id}/messages", body)
            if "id" not in result:  # pragma: no branch
                return json.dumps({"ok": False, "error": str(result)})
            return json.dumps({"ok": True, "id": result["id"]})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def edit_message(self, channel_id: str, message_id: str, content: str) -> str:
        """Edit an existing Discord message.

        Args:
            channel_id: Channel ID.
            message_id: Message ID.
            content: New content.

        Returns:
            JSON string with ok status.
        """
        if self._user_auth:
            return _BOT_ONLY_ERROR
        try:
            result = self._patch(
                f"/channels/{channel_id}/messages/{message_id}", {"content": content}
            )
            if "id" not in result:  # pragma: no branch
                return json.dumps({"ok": False, "error": str(result)})
            return json.dumps({"ok": True, "id": result["id"]})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def delete_message(self, channel_id: str, message_id: str) -> str:
        """Delete a Discord message.

        Args:
            channel_id: Channel ID.
            message_id: Message ID to delete.

        Returns:
            JSON string with ok status.
        """
        if self._user_auth:
            return _BOT_ONLY_ERROR
        try:
            result = self._delete(f"/channels/{channel_id}/messages/{message_id}")
            if isinstance(result, dict) and result.get("ok") is True:
                return json.dumps({"ok": True})
            return json.dumps({"ok": False, "error": str(result)})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def add_reaction(self, channel_id: str, message_id: str, emoji: str) -> str:
        """Add a reaction to a message.

        Args:
            channel_id: Channel ID.
            message_id: Message ID.
            emoji: Emoji (e.g. "👍" or "name:id" for custom emojis).

        Returns:
            JSON string with ok status.
        """
        if self._user_auth:
            return _BOT_ONLY_ERROR
        try:
            from urllib.parse import quote

            emoji_url = f"{self._api_base}/channels/{channel_id}/messages/{message_id}"
            emoji_url += f"/reactions/{quote(emoji)}/@me"
            resp = self._http.put(emoji_url, headers=self._headers(), timeout=30)
            return json.dumps({"ok": resp.status_code == 204})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def create_thread(
        self,
        channel_id: str,
        message_id: str,
        name: str,
        auto_archive_duration: int = 1440,
    ) -> str:
        """Create a thread from a message.

        Args:
            channel_id: Channel ID.
            message_id: Message ID to create thread from.
            name: Thread name.
            auto_archive_duration: Minutes before auto-archive (60/1440/4320/10080).

        Returns:
            JSON string with thread id and name.
        """
        if self._user_auth:
            return _BOT_ONLY_ERROR
        try:
            result = self._post(
                f"/channels/{channel_id}/messages/{message_id}/threads",
                {"name": name, "auto_archive_duration": auto_archive_duration},
            )
            if "id" not in result:  # pragma: no branch
                return json.dumps({"ok": False, "error": str(result)})
            return json.dumps({"ok": True, "id": result["id"], "name": result.get("name", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_guild_members(self, guild_id: str, limit: int = 100, after: str = "") -> str:
        """List members of a guild.

        Args:
            guild_id: Guild ID.
            limit: Max members to return (1-1000). Default: 100.
            after: User ID to start after (for pagination).

        Returns:
            JSON string with member list.
        """
        if self._user_auth:
            return _BOT_ONLY_ERROR
        try:
            params: dict[str, Any] = {"limit": min(limit, 1000)}
            if after:  # pragma: no branch
                params["after"] = after
            result = self._get(f"/guilds/{guild_id}/members", params=params)
            if not isinstance(result, list):  # pragma: no branch
                return json.dumps({"ok": False, "error": str(result)})
            members = [
                {
                    "id": m.get("user", {}).get("id", ""),
                    "username": m.get("user", {}).get("username", ""),
                    "nick": m.get("nick", ""),
                    "roles": m.get("roles", []),
                }
                for m in result
            ]
            return dump_bounded({"ok": True, "members": members})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def create_invite(self, channel_id: str, max_age: int = 86400, max_uses: int = 0) -> str:
        """Create an invite link for a channel.

        Args:
            channel_id: Channel ID.
            max_age: Invite expiry in seconds (0 = never). Default: 86400 (1 day).
            max_uses: Maximum uses (0 = unlimited). Default: 0.

        Returns:
            JSON string with invite code and URL.
        """
        if self._user_auth:
            return _BOT_ONLY_ERROR
        try:
            result = self._post(
                f"/channels/{channel_id}/invites",
                {"max_age": max_age, "max_uses": max_uses},
            )
            if "code" not in result:  # pragma: no branch
                return json.dumps({"ok": False, "error": str(result)})
            return json.dumps(
                {
                    "ok": True,
                    "code": result["code"],
                    "url": f"https://discord.gg/{result['code']}",
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


def _post_webhook(channel_id: str, content: str, tts: bool, reply_to: str) -> str:
    """Post *content* through the webhook authorized at user sign-in.

    Args:
        channel_id: Target channel; must be the webhook's channel.
        content: Message text.
        tts: Text-to-speech flag.
        reply_to: Must be empty (webhooks cannot reply).

    Returns:
        JSON string with ok status and message id, or an error that
        never contains the webhook URL.
    """
    try:
        webhook = _stored_webhook()[0]
    except (OSError, ValueError) as e:
        error = f"The Discord webhook cannot be read: {type(e).__name__}"
        return json.dumps({"ok": False, "error": error})
    if not webhook:
        return json.dumps(
            {
                "ok": False,
                "error": "No Discord webhook is stored; sign in again with "
                "authenticate_discord() and pick a channel.",
            }
        )
    if reply_to or channel_id != webhook.get("channel_id"):
        error = (
            f"The signed-in user can post only to channel {webhook.get('channel_id')} "
            "(the one authorized at sign-in) and cannot reply. Anything else needs a "
            "bot token: ask the user for one and call authenticate_discord(bot_token=...)."
        )
        return json.dumps({"ok": False, "error": error})
    try:
        resp = requests.post(
            webhook["url"],
            params={"wait": "true"},
            json={"content": content, "tts": tts},
            timeout=30,
        )
        result = resp.json() if resp.content else {}
    except (requests.RequestException, ValueError) as e:
        return json.dumps({"ok": False, "error": f"webhook post failed: {type(e).__name__}"})
    if resp.ok and isinstance(result, dict) and "id" in result:
        return json.dumps({"ok": True, "id": result["id"]})
    return json.dumps({"ok": False, "error": f"webhook post failed (HTTP {resp.status_code})"})


def _muse_authenticate(
    backend: DiscordChannelBackend, bot_token: str, application_id: str, guild_ids: str
) -> str:
    """Enroll a bot token into the Muse vault once Discord accepts it.

    A direct ``GET /users/@me`` (:func:`probe_credential`) checks the
    token BEFORE anything is stored, so a token Discord rejects leaves
    the previous enrollment, the backend's wiring and ``config.json``
    untouched.  Only then does :func:`enroll_credential` store the token
    as a header-kind credential (``Authorization: Bot <token>``), which
    atomically replaces any previous vault entry and invalidates its
    surrogates, together with the non-secret metadata, under the config
    lock: a failed metadata write leaves the vault untouched, and a
    refused store puts the old file back.  The token never reaches
    ``config.json``, and the backend is rewired only once both landed.
    A daemon failure after the probe is reported without clearing the
    vault: whichever credential it holds is worth keeping.

    Args:
        backend: The agent's Discord backend to (re)wire.
        bot_token: Discord bot token (advanced path for bot-only features).
        application_id: Optional application ID metadata.
        guild_ids: Optional comma-separated guild ID metadata.

    Returns:
        JSON string with the validation result.
    """
    from kiss.agents.third_party_agents.muse_auth.client import (
        MuseBoundarySession,
        mint_surrogate,
    )

    me, detail = probe_credential(
        f"{backend._api_base}/users/@me", {"Authorization": f"Bot {bot_token}"}
    )
    if not (isinstance(me, dict) and "id" in me):
        return json.dumps({"ok": False, "error": f"Discord rejected the token: {detail or me}"})
    meta = {k: v for k, v in (("application_id", application_id), ("guild_ids", guild_ids)) if v}
    try:
        # Never persist the token; replacing the whole file also drops any
        # stale plaintext copy a pre-Muse config may still hold.
        with _account_change():
            enroll_credential(
                _config.path,
                meta or None,
                "discord",
                {"kind": "header", "header": "Authorization", "token": f"Bot {bot_token}"},
            )
            handle = mint_surrogate("discord")
            backend._token = handle.token if handle else ""
            backend._http = MuseBoundarySession("discord")
            backend._muse = True
            backend._user_auth = False
            backend._sign_in = ""
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})
    return json.dumps(
        {
            "ok": True,
            "message": "Discord token saved and validated (Muse-auth).",
            "username": me.get("username", ""),
            "id": me.get("id", ""),
        }
    )


def _store_user_grant(
    backend: DiscordChannelBackend, session: _SignIn, grant: TokenGrant
) -> dict[str, str]:
    """Persist a validated user sign-in and wire *backend* to use it.

    Muse mode enrolls the grant in the vault under ``discord`` (the
    daemon refreshes it with the public client ID; no secret exists)
    together with the ``auth_mode`` marker, via
    :func:`enroll_credential`, so the grant and the marker never
    disagree; legacy mode writes the access token to ``config.json``.
    Either way this replaces a stored bot token.  The webhook Discord
    created for the chosen channel is saved to its own 0600 file, as one
    change of the account with the profile (:func:`_account_change`),
    so a stored profile always has its own sign-in's webhook, or none
    when that sign-in chose no channel.

    Args:
        backend: The agent's backend to (re)wire.
        session: The finished sign-in (token URL, client ID and the
            generation it started).
        grant: The validated token grant.

    Returns:
        The stored webhook (``url``, ``channel_id``, ``guild_id``), or
        ``{}`` when the sign-in has none.

    Raises:
        RuntimeError: When the account's sign-in was cleared or replaced
            since this one started.
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

    chosen = grant.raw.get("webhook")
    webhook: dict[str, str] = {}
    if isinstance(chosen, dict) and chosen.get("url") and chosen.get("channel_id"):
        webhook = {
            "url": str(chosen["url"]),
            "channel_id": str(chosen["channel_id"]),
            "guild_id": str(chosen.get("guild_id") or ""),
        }
    muse = muse_auth_enabled()
    cfg = {"auth_mode": "user"}
    if not muse:
        cfg["access_token"] = grant.access_token
        if grant.refresh_token:
            cfg.update(
                refresh_token=grant.refresh_token,
                expires_at=str(grant.acquired_at + (grant.expires_in or 3600.0)),
                client_id=session.client_id,
            )
    with _account_change(webhook, session.generation) as sign_in:
        cfg["sign_in"] = sign_in
        if muse:
            from kiss.agents.third_party_agents.muse_auth.client import (
                MuseBoundarySession,
                mint_surrogate,
            )

            enroll_credential(
                _config.path,
                cfg,
                "discord",
                grant.vault_credential(session.provider.token_url, session.client_id),
            )
            handle = mint_surrogate("discord")
            backend._token = handle.token if handle else ""
            backend._http = MuseBoundarySession("discord")
            backend._muse = True
        else:
            _config.save(cfg)
            backend._token = grant.access_token
        backend._user_auth = True
        backend._sign_in = sign_in
    return webhook


class DiscordAgent(BaseChannelAgent):
    """Channel agent with Discord REST API tools.

    Example::

        agent = DiscordAgent()
        result = agent.run(prompt_template="List all channels in my server")
    """

    channel_system_prompt = connect_prompt(
        "discord",
        "Discord",
        "authenticate_discord() with no arguments",
        "It asks Discord for the scopes identify, guilds and webhook.incoming, so "
        "the approval page also asks for the server and the channel KISS may post "
        "into (the user's choice: ask them which ones unless they named them).",
    ).lstrip() + (
        "\nReading messages, channel poll mode and message management need a bot "
        "token because Discord offers no OAuth sign-in for them: only for those, ask "
        "the user for a bot token and call authenticate_discord(bot_token=...)."
    )

    def __init__(self) -> None:
        super().__init__("Discord Agent")
        self._backend = DiscordChannelBackend()
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Muse-auth mode: the backend wires its vault surrogate and
            # boundary session on first use (see
            # DiscordChannelBackend._http), so building the tool list
            # (``sea lint``, ``sea docs``, run start) touches no daemon;
            # the real token never enters this process once migrated.
            # The auth mode guards user-only tools before any request,
            # so it is read from the config metadata here, as
            # _wire_muse does.
            cfg = _config.load_metadata() or {}
            self._backend._user_auth = not cfg.get("bot_token") and cfg.get("auth_mode") == "user"
            self._backend._lazy_muse = True
            return
        self._backend._load_legacy_config()

    def _is_authenticated(self) -> bool:
        """Return True if a Discord token is loaded, enrolled in the vault, or in the config."""
        if self._backend._token:
            return True
        if not self._backend._lazy_muse:
            return False
        from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

        cfg = _config.load_metadata() or {}
        return (
            vault_has_credentials("discord")
            or bool(cfg.get("bot_token"))
            or bool(cfg.get("access_token"))
        )

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_discord_auth() -> str:
            """Check whether a Discord credential is configured and valid.

            Returns:
                JSON with the account, whether it is a user sign-in or a
                bot, and the authorized webhook channel; or instructions
                for how to authenticate.
            """
            if not agent._is_authenticated():  # pragma: no branch
                return (
                    "Not authenticated with Discord. Call authenticate_discord() to "
                    "start the browser sign-in (its page asks for a server and a "
                    f"channel and for Authorize) and {FOLLOW_ITS_INSTRUCTIONS}; "
                    "then call finish_discord_auth(). Never ask for the user's Discord "
                    "password or 2FA code."
                )
            try:
                generation = _generation(locked=False)
                result = agent._backend._get("/users/@me")
                if "id" not in result:  # pragma: no branch
                    return json.dumps({"ok": False, "error": str(result)})
                answer: dict[str, Any] = {
                    "ok": True,
                    "auth": "user" if agent._backend._user_auth else "bot",
                    "username": result.get("username", ""),
                    "id": result.get("id", ""),
                }
                webhook, sign_in = _stored_webhook()
                if _generation(locked=False) != generation:
                    # The account read is another sign-in's than the one looked up.
                    error = "The Discord sign-in changed during this check; check it again."
                    return json.dumps({"ok": False, "error": error})
                if sign_in != agent._backend._sign_in:
                    # Replaced before the check: the account looked up is this
                    # agent's, the stored webhook the newer sign-in's.
                    error = (
                        "The Discord sign-in was replaced after this agent loaded it; "
                        "start a new task to use the new one."
                    )
                    return json.dumps({"ok": False, "error": error})
                if webhook:
                    answer["webhook_channel_id"] = webhook.get("channel_id", "")
                if agent._backend._user_auth:
                    answer["note"] = (
                        "User sign-in: list_guilds works and post_message can post to "
                        "the webhook channel; other tools need a bot token."
                    )
                return json.dumps(answer)
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_discord(
            bot_token: str = "",
            application_id: str = "",
            guild_ids: str = "",
        ) -> str:
            """Connect Discord by browser sign-in, or store a bot token.

            Without ``bot_token`` this starts the OAuth sign-in (PKCE, KISS's
            public Discord app, scopes ``identify guilds webhook.incoming``)
            and returns a ``consent_required`` answer whose ``instructions``
            say who completes the page (pick a server and channel, click
            Authorize): you, when it opened in the user's own Chrome or in
            the Browser tab, else the user (ask_user_question); then
            call finish_discord_auth().  A ``bot_token`` is the advanced
            path, only for bot-only features (reading messages, channel
            poll mode, managing messages); it is validated and stored.

            Args:
                bot_token: Optional Discord bot token (bot-only features).
                application_id: Optional application ID (bot token only).
                guild_ids: Optional comma-separated guild IDs (bot token only).

            Returns:
                A consent_required JSON answer, a validation result, or an
                error message.
            """
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            bot_token = bot_token.strip()
            if not bot_token:
                client_id = oauth_client_id("discord")
                if not client_id:
                    return json.dumps(
                        {"ok": False, "error": missing_client_id_error("discord", "Discord")}
                    )
                try:
                    # One start at a time names the generation, takes the redirect
                    # port and becomes the active sign-in: of two starts, the later
                    # one is all three, so it is the one that can be stored.
                    with config_file_lock(_webhook_config.path):
                        generation = _new_generation()
                        try:
                            session = _SignIn(
                                "discord",
                                _pkce_provider(),
                                client_id,
                                LOOPBACK_REDIRECT_URI,
                                {"scope": _OAUTH_SCOPES},
                            )
                        except OSError as e:
                            error = f"cannot listen on {LOOPBACK_REDIRECT_URI}: {e}"
                            return json.dumps({"ok": False, "error": error})
                        session.generation = generation
                        session.register()
                except (OSError, ValueError) as e:
                    return json.dumps(
                        {"ok": False, "error": f"cannot start the Discord sign-in: {e}"}
                    )
                return json.dumps(consent_required("discord", "Discord", session))
            # A bot token supersedes any browser sign-in still pending.
            ConsentSession.cancel_active("discord")
            if muse_auth_enabled():
                return _muse_authenticate(
                    agent._backend, bot_token, application_id.strip(), guild_ids.strip()
                )
            # The token is checked on a backend of its own and saved before
            # the agent's backend takes it: a rejected token or a failed
            # save leaves the previous sign-in (bot or user) in use.
            candidate = DiscordChannelBackend(agent._backend._api_base)
            candidate._token = bot_token
            try:
                result = candidate._get("/users/@me")
                if "id" not in result:  # pragma: no branch
                    return json.dumps({"ok": False, "error": str(result)})
                with _account_change():
                    _config.save(
                        {
                            "bot_token": bot_token,
                            "application_id": application_id.strip(),
                            "guild_ids": guild_ids.strip(),
                        }
                    )
                    agent._backend._token = bot_token
                    agent._backend._user_auth = False
                    agent._backend._sign_in = ""
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})
            return json.dumps(
                {
                    "ok": True,
                    "message": "Discord token saved and validated.",
                    "username": result.get("username", ""),
                    "id": result.get("id", ""),
                }
            )

        def finish_discord_auth() -> str:
            """Complete a browser sign-in started by authenticate_discord().

            Call once Authorize is clicked (by you in the user's Chrome
            or in the Browser tab, else when the user reports it).  The
            user token Discord issued is validated with a ``/users/@me``
            read and stored (Muse vault when enabled, where the daemon
            refreshes it with the public client ID; no secret involved),
            replacing any stored bot token.  The incoming webhook for the
            channel the user picked is stored as a secret and never shown.

            Returns:
                The validation result (user, webhook channel and server
                IDs), a pending status while the user has not approved
                yet, or an error message.
            """
            session, status = ConsentSession.finish("discord")
            if status == "pending":
                return json.dumps(consent_pending())
            if not isinstance(session, _SignIn) or session.result is None:
                return json.dumps({"ok": False, "error": f"Discord sign-in failed: {status}"})
            grant = TokenGrant.from_session(session)
            # Validate first: a rejected token must not disturb the
            # credential that is currently in use.  A clear or a bot token
            # that lands meanwhile finds no session to cancel: the store
            # notices it by the generation this sign-in started.
            try:
                user = _probe_user(agent._backend._api_base, grant.access_token)
            except requests.RequestException as e:
                return json.dumps({"ok": False, "error": f"Discord unreachable: {e}"})
            if "id" not in user:
                return json.dumps({"ok": False, "error": f"Discord rejected the new token: {user}"})
            try:
                webhook = _store_user_grant(agent._backend, session, grant)
            except Exception as e:
                return json.dumps({"ok": False, "error": f"storing the sign-in failed: {e}"})
            return json.dumps(
                {
                    "ok": True,
                    "message": "Discord sign-in saved (user token).",
                    "username": user.get("username", ""),
                    "id": user.get("id", ""),
                    "webhook_channel_id": webhook.get("channel_id", ""),
                    "webhook_guild_id": webhook.get("guild_id", ""),
                }
            )

        def clear_discord_auth() -> str:
            """Clear the stored Discord credential and webhook.

            Returns:
                Status message.
            """
            ConsentSession.cancel_active("discord")
            with _account_change():
                clear_enrollment(_config.path, "discord")
                agent._backend._token = ""
                agent._backend._user_auth = False
                agent._backend._sign_in = ""
                agent._backend._http = requests
                agent._backend._muse = False
            return "Discord authentication cleared."

        return [
            check_discord_auth,
            authenticate_discord,
            finish_discord_auth,
            clear_discord_auth,
        ]


def _make_backend() -> DiscordChannelBackend:
    """Create a configured backend for channel poll mode (needs a bot token)."""
    backend = DiscordChannelBackend()
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

    wired = backend._wire_muse() if muse_auth_enabled() else backend._load_legacy_config()
    if not wired:
        print("Not authenticated. Run: kiss-discord -t 'authenticate'")
        sys.exit(1)
    if backend._user_auth:
        print(
            "Channel poll mode needs a Discord bot token (a user sign-in cannot read "
            "messages). Run: kiss-discord -t 'authenticate with my bot token'"
        )
        sys.exit(1)
    backend._prepared = True
    return backend


def main() -> None:
    """Run the DiscordAgent from the command line with chat persistence."""
    channel_main(
        DiscordAgent,
        "kiss-discord",
        channel_name="Discord",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

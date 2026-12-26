# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Nextcloud Talk Agent — channel agent with Nextcloud Talk API tools.

Provides authenticated access to Nextcloud Talk with an app password
obtained through Nextcloud's Login Flow v2: ``authenticate_nextcloud``
takes only the server URL and hands back a sign-in link the user opens
in their own browser; once they grant access, ``finish_nextcloud_auth``
collects the app password the server issued for this client.  A
username plus password/app password can still be supplied directly.
Stores config in ``$KISS_HOME/third_party_agents/nextcloud/config.json``.

Usage::

    agent = NextcloudTalkAgent()
    agent.run(prompt_template="List all rooms")
"""

from __future__ import annotations

import contextlib
import json
import logging
import sys
import threading
from typing import Any

import requests

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    config_file_lock,
    dump_bounded,
    enroll_credential,
)
from kiss.agents.third_party_agents._device_auth import (
    FOLLOW_ITS_INSTRUCTIONS,
    ConsentSession,
    NextcloudLoginSession,
    connect_prompt,
    consent_pending,
    consent_required,
)
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

_NEXTCLOUD_DIR = kiss_home() / "third_party_agents" / "nextcloud"
# 202: a deletion that a bridge still has to replicate.
_OCS_SUCCESS = (200, 201, 202)
_config = ChannelConfig(
    _NEXTCLOUD_DIR,
    (
        "url",
        "username",
        "password",
    ),
)


class NextcloudSea(ChannelSea):
    """The ``/nextcloud`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/nextcloud help``."""
        return (
            "Channel agent for Nextcloud Talk that signs in with Login Flow v2 (or a username and "
            "app password) and can list, create and rename rooms, list participants, and list, "
            'post and delete messages; use run_agent(agent="nextcloud", task="...") or the '
            "`kiss-nextcloud -t '<task>'` CLI (start with the task `authenticate`)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Nextcloud Talk channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + NextcloudTalkAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + NextcloudTalkAgent.channel_system_prompt


def _basic_credential(username: str, password: str) -> str:
    """Return the ``Authorization: Basic`` value for a username/password.

    Nextcloud authenticates with HTTP Basic auth, which is one header —
    so the Muse vault stores it as a header-kind credential and the
    daemon emits exactly this value at the boundary.

    Args:
        username: Nextcloud login name.
        password: Nextcloud password or app password.

    Returns:
        ``Basic <base64(username:password)>``.
    """
    import base64

    return "Basic " + base64.b64encode(f"{username}:{password}".encode()).decode()


class _OcsError(RuntimeError):
    """The server refused a Talk request; the message names the HTTP and OCS status."""


def _ocs_data(resp: Any) -> Any:
    """Return the ``ocs.data`` of a Talk answer.

    A refusal also arrives inside an ``ocs`` envelope, some under HTTP
    200, so envelope presence proves nothing: both the HTTP status and
    the OCS meta statuscode must signal success.

    Args:
        resp: The HTTP response of a Talk API request.

    Returns:
        The ``data`` member of the envelope.

    Raises:
        _OcsError: When the server refused the request.
    """
    try:
        ocs = resp.json()["ocs"]
        statuscode = ocs["meta"]["statuscode"]
    except (ValueError, LookupError, TypeError):
        ocs, statuscode = {}, None
    if resp.status_code not in _OCS_SUCCESS or statuscode not in _OCS_SUCCESS:
        raise _OcsError(f"HTTP {resp.status_code}, OCS statuscode {statuscode!r}")
    return ocs.get("data")


def _muse_sign_in_stored() -> bool:
    """Return True when a server URL plus a vault (or not yet migrated) password is stored."""
    from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

    cfg = _config.load_metadata() or {}
    return bool(cfg.get("url")) and (
        vault_has_credentials("nextcloud") or bool(cfg.get("password"))
    )


def _stored_sign_in() -> tuple[str | None, str]:
    """Return what tells the stored sign-in from another one.

    Returns:
        The text of the config file (``None`` without one) and the
        generation of the vault credential (``""`` while Muse-auth is
        off, where the file holds the password).

    Raises:
        MuseAuthError: When the vault cannot be asked.
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled
    from kiss.agents.third_party_agents.muse_auth.client import credential_generation

    try:
        text: str | None = _config.path.read_text()
    except FileNotFoundError:
        text = None
    return text, credential_generation("nextcloud") if muse_auth_enabled() else ""


# The latest sign-in or clear of each user and account (ConsentSession._key): a
# sign-in is stored only while it is the latest, checked and stored as one step,
# and a clear reads what it clears in one step too (reentrant: it takes its turn there).
_turn_lock = threading.RLock()
_turns: dict[Any, int] = {}


def _current_turn() -> int:
    """Return the turn of the latest sign-in or clear (``0`` before the first)."""
    with _turn_lock:
        return _turns.get(ConsentSession._key("nextcloud"), 0)


def _take_turn(after: int | None = None) -> int:
    """Start a sign-in or a clear, ending the turn of every one started before it.

    A browser sign-in that is still being checked when a direct
    sign-in or a clear starts is then not stored over it, and the
    pending one is cancelled in the same step: one finished in between
    neither takes the new turn as its baseline nor finds its session.

    Args:
        after: For a browser sign-in, the :func:`_current_turn` seen
            before its grant was collected: no turn is taken when
            another sign-in or a clear started since.

    Returns:
        The turn, for :func:`_apply_credentials`; ``0``, which stores
        nothing, when *after* is not the latest turn any more.
    """
    key = ConsentSession._key("nextcloud")
    with _turn_lock:
        if after is not None and _turns.get(key, 0) != after:
            return 0
        _turns[key] = _turns.get(key, 0) + 1
        if after is None:
            ConsentSession.cancel_active("nextcloud")
        return _turns[key]


class NextcloudTalkChannelBackend(ToolMethodBackend):
    """Channel backend for Nextcloud Talk REST API."""

    def __init__(self) -> None:
        self._url: str = ""
        self._auth: tuple[str, str] = ("", "")
        self._http_obj: Any = requests
        self._muse: bool = False
        self._lazy_muse: bool = False
        self._wire_lock = threading.Lock()
        self._surrogate: str = ""
        self._connection_info: str = ""

    def _wire_deferred(self) -> None:
        """Run the Muse wiring :class:`NextcloudAgent` deferred, once, before the first request.

        The agent sets ``_lazy_muse`` instead of wiring at construction,
        so building it for its tool list (``sea lint``, ``sea docs``,
        run start) touches no daemon.  Concurrent first requests wait on
        the lock and share the one surrogate; :meth:`_wire_muse`
        publishes ``_muse`` last, so a request that sees it set sees the
        whole wired state.

        Raises:
            MuseAuthError: When no Nextcloud credential can be wired, so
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

    def _base(self) -> str:
        return f"{self._url}/ocs/v2.php/apps/spreed/api/v4"

    def _headers(self) -> dict[str, str]:
        return {"OCS-APIRequest": "true", "Accept": "application/json"}

    def _auth_kwargs(self) -> dict[str, Any]:
        """Return the per-request credential kwargs for the current mode.

        Legacy mode sends HTTP Basic auth directly; Muse mode sends a
        surrogate bearer that the daemon swaps for the real
        ``Authorization: Basic`` header at the network boundary.

        Returns:
            Keyword arguments carrying headers (and legacy ``auth``).
        """
        if self._muse:
            return {"headers": {**self._headers(), "Authorization": f"Bearer {self._surrogate}"}}
        return {"auth": self._auth, "headers": self._headers()}

    def _validate_credentials(self) -> tuple[bool, str]:
        """Check the credentials with a ``/room`` read, strictly (:func:`_ocs_data`).

        Returns:
            ``(True, "")`` when the credentials are valid, else
            ``(False, detail)`` with a credential-free failure detail.
        """
        try:
            self._get("/room")
        except _OcsError as e:
            return False, str(e)
        return True, ""

    def revoke_app_password(self) -> bool:
        """Revoke the app password this connection authenticates with.

        Best effort: Nextcloud deletes the app password of the current
        session on ``DELETE /ocs/v2.php/core/apppassword``.  Used when a
        Login Flow v2 password is cleared, so an unused credential does
        not linger on the server.

        Returns:
            True when the server confirmed the revocation.
        """
        try:
            # A fresh agent learns its URL and surrogate from the
            # deferred wiring, so wire before testing the URL.
            self._wire_deferred()
            if not self._url:
                return False
            resp = self._http.delete(
                f"{self._url}/ocs/v2.php/core/apppassword", timeout=30, **self._auth_kwargs()
            )
        except Exception:
            return False
        return bool(resp.status_code == 200)

    def _get(self, path: str, params: dict[str, Any] | None = None, chat_read: bool = False) -> Any:
        """GET a Talk API path and return its checked ``ocs.data`` (:func:`_ocs_data`).

        Args:
            path: The path below the Talk API's base.
            params: The query parameters.
            chat_read: Whether this reads a chat's messages: Talk answers
                that with 304 and no body when there is nothing to read,
                which is no messages.  Any other request it answers 304
                is refused.
        """
        resp = self._http.get(
            f"{self._base()}{path}",
            params=params,
            timeout=30,
            **self._auth_kwargs(),
        )
        return [] if chat_read and resp.status_code == 304 else _ocs_data(resp)

    def _post(self, path: str, data: dict[str, Any] | None = None) -> Any:
        """POST to a Talk API path and return its checked ``ocs.data`` (:func:`_ocs_data`)."""
        resp = self._http.post(
            f"{self._base()}{path}",
            json=data,
            timeout=30,
            **self._auth_kwargs(),
        )
        return _ocs_data(resp)

    def _wire_muse(self) -> bool:
        """Acquire a Nextcloud surrogate and wire the boundary session.

        A ``password`` still in the legacy config is the newest user
        intent (initial migration, or a rotation done while Muse was
        off): together with ``username`` it is enrolled as a header-kind
        Basic credential bound to the configured server origin (flagged
        as a consent-scoped insecure host when the URL is plain
        ``http``), and scrubbed from ``config.json`` only after the
        vault holds it.  The config's lock is held from the read to the
        scrub, so the file scrubbed is the file migrated: a sign-in or a
        clear of another agent lands whole before or whole after.  No
        network round trip happens here.

        Returns:
            True when the backend holds a surrogate and boundary session.
        """
        from kiss.agents.third_party_agents.muse_auth._common import (
            insecure_origin_hosts,
            origin_hosts,
            valid_http_url,
        )
        from kiss.agents.third_party_agents.muse_auth.client import (
            MuseBoundarySession,
            mint_surrogate,
            store_credentials,
        )

        if not _config.path.exists():  # no lock file is made for a config that is gone
            self._connection_info = "No Nextcloud config found."
            return False
        with config_file_lock(_config.path):
            cfg = _config.load_metadata() or {}
            url = str(cfg.get("url") or "").rstrip("/")
            if not url:
                self._connection_info = "No Nextcloud config found."
                return False
            # Validate before any credential state changes: a malformed
            # legacy URL must not auto-migrate the password into a host
            # scope Sentinel can never match, nor scrub the plaintext copy.
            if not valid_http_url(url):
                self._connection_info = (
                    f"Nextcloud URL {url!r} is not a valid http(s):// URL; "
                    "fix config.json and reconnect."
                )
                return False
            username = str(cfg.get("username") or "")
            password = str(cfg.get("password") or "")
            if password and username:
                store_credentials(
                    "nextcloud",
                    {
                        "kind": "header",
                        "header": "Authorization",
                        "token": _basic_credential(username, password),
                    },
                    [],
                    hosts=origin_hosts(url),
                    insecure_hosts=insecure_origin_hosts(url),
                )
            handle = mint_surrogate("nextcloud")
            if handle is None:
                self._connection_info = "No Nextcloud credential in the Muse vault or config."
                return False
            _config.scrub_secrets_locked(("password",))
        self._url = url
        # Keep the username (for is_from_bot); the password never
        # lives in this process once migrated.
        self._auth = (username, "")
        self._surrogate = handle.token
        self._http = MuseBoundarySession("nextcloud")
        self._muse = True
        return True

    def connect(self) -> bool:
        """Authenticate with Nextcloud Talk."""
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Vault-first surrogate wiring; validation below runs the
            # /room read through the daemon boundary (audited).
            if not self._wire_muse():
                return False
        else:
            cfg = _config.load()
            if not cfg:  # pragma: no branch
                self._connection_info = "No Nextcloud config found."
                return False
            self._url = cfg["url"].rstrip("/")
            self._auth = (cfg["username"], cfg["password"])
        try:
            ok, detail = self._validate_credentials()
            if ok:
                self._connection_info = f"Connected to {self._url} as {self._auth[0]}"
                return True
            self._connection_info = f"Nextcloud auth failed: {detail}"
            return False
        except Exception as e:
            self._connection_info = f"Nextcloud connection failed: {e}"
            return False

    def join_channel(self, channel_id: str) -> None:
        """Join a Nextcloud Talk room via the self-join endpoint."""
        try:
            self._post(f"/room/{channel_id}/participants/active")
        except Exception:
            logger.warning("Nextcloud Talk join failed for %s", channel_id, exc_info=True)

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll a Nextcloud Talk room for new messages.

        Without a cursor (``""``/``"0"``) fetches the latest messages
        (``lookIntoFuture=0`` without ``lastKnownMessageId``, which would
        page backwards).  With one, asks for the messages that follow it,
        oldest first (``lookIntoFuture=1`` after ``lastKnownMessageId``,
        without waiting): the newest page alone would skip the rest of a
        backlog longer than *limit*.  ``ts`` carries the Talk message id
        (used as ``replyTo`` by :meth:`send_message`); the unix epoch is
        kept under ``timestamp``.  Returns the id of the last message
        delivered as the cursor.
        """
        if not channel_id:  # pragma: no branch
            return [], oldest
        try:
            cursor = int(oldest) if oldest not in ("", "0") else 0
        except ValueError:
            cursor = 0
        try:
            params: dict[str, Any] = {"lookIntoFuture": 0, "limit": limit}
            if cursor:
                params = {
                    "lookIntoFuture": 1,
                    "lastKnownMessageId": cursor,
                    "limit": limit,
                    "timeout": 0,
                }
            messages: list[dict[str, Any]] = []
            for msg in self._get(
                f"/chat/{channel_id}", params, chat_read=True
            ):  # pragma: no branch
                msg_id = int(msg.get("id", 0) or 0)
                if msg_id <= cursor:
                    continue
                messages.append(
                    {
                        "ts": str(msg_id),
                        "user": msg.get("actorId", ""),
                        "text": msg.get("message", ""),
                        "id": str(msg_id),
                        "timestamp": str(msg.get("timestamp", "")),
                    }
                )
            messages.sort(key=lambda m: int(m["ts"]))
            del messages[limit:]
            return messages, messages[-1]["ts"] if messages else oldest
        except Exception:
            return [], oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a Nextcloud Talk message.

        Raises:
            RuntimeError: If the OCS response reports failure.
        """
        kwargs: dict[str, Any] = {"message": text, "replyTo": 0}
        if thread_ts:  # pragma: no branch
            kwargs["replyTo"] = int(thread_ts)
        try:
            self._post(f"/chat/{channel_id}", kwargs)
        except _OcsError as e:
            raise RuntimeError(f"Nextcloud Talk send failed: {e}") from e

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Check if message is from the bot."""
        return bool(msg.get("user", "") == self._auth[0])

    def list_rooms(self) -> str:
        """List Nextcloud Talk rooms.

        Returns:
            JSON string with room list (token, displayName, type).
        """
        try:
            rooms = [
                {
                    "token": r.get("token", ""),
                    "display_name": r.get("displayName", ""),
                    "type": r.get("type", 0),
                    "participants": r.get("participantCount", 0),
                }
                for r in self._get("/room")
            ]
            return dump_bounded({"ok": True, "rooms": rooms})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_room(self, token: str) -> str:
        """Get information about a Nextcloud Talk room.

        Args:
            token: Room token.

        Returns:
            JSON string with room details.
        """
        try:
            return dump_bounded({"ok": True, "room": self._get(f"/room/{token}")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def create_room(self, room_type: int = 3, invite: str = "", room_name: str = "") -> str:
        """Create a Nextcloud Talk room.

        Args:
            room_type: 1=one-to-one, 2=group, 3=public. Default: 3.
            invite: User ID, group ID, or circle ID to invite.
            room_name: Room display name.

        Returns:
            JSON string with room token.
        """
        try:
            data: dict[str, Any] = {"roomType": room_type}
            if invite:  # pragma: no branch
                data["invite"] = invite
            if room_name:  # pragma: no branch
                data["roomName"] = room_name
            room = self._post("/room", data) or {}
            return json.dumps(
                {
                    "ok": True,
                    "token": room.get("token", ""),
                    "name": room.get("displayName", ""),
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_participants(self, token: str) -> str:
        """List participants in a room.

        Args:
            token: Room token.

        Returns:
            JSON string with participant list.
        """
        try:
            participants = self._get(f"/room/{token}/participants")
            return dump_bounded({"ok": True, "participants": participants})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_messages(
        self,
        token: str,
        look_into_future: int = 0,
        limit: int = 100,
        last_known_message_id: int = 0,
    ) -> str:
        """List messages in a Nextcloud Talk room.

        Args:
            token: Room token.
            look_into_future: 0 for history, 1 for new messages. Default: 0.
            limit: Maximum messages. Default: 100.
            last_known_message_id: Last message ID seen (for pagination).

        Returns:
            JSON string with message list.
        """
        try:
            params: dict[str, Any] = {
                "lookIntoFuture": look_into_future,
                "limit": limit,
            }
            if last_known_message_id:  # pragma: no branch
                params["lastKnownMessageId"] = last_known_message_id
            messages = self._get(f"/chat/{token}", params, chat_read=True)
            return dump_bounded({"ok": True, "messages": messages})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def post_message(self, token: str, message: str, reply_to: int = 0) -> str:
        """Post a message to a Nextcloud Talk room.

        Args:
            token: Room token.
            message: Message text.
            reply_to: Message ID to reply to. Default: 0 (no reply).

        Returns:
            JSON string with ok status and message id.
        """
        try:
            msg_data = self._post(f"/chat/{token}", {"message": message, "replyTo": reply_to})
            return json.dumps({"ok": True, "id": (msg_data or {}).get("id", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def set_room_name(self, token: str, name: str) -> str:
        """Set the name of a Nextcloud Talk room.

        Args:
            token: Room token.
            name: New room name.

        Returns:
            JSON string with ok status.
        """
        try:
            resp = self._http.put(
                f"{self._base()}/room/{token}/name",
                json={"roomName": name},
                timeout=30,
                **self._auth_kwargs(),
            )
            _ocs_data(resp)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def delete_message(self, token: str, message_id: int) -> str:
        """Delete a message from a room.

        Args:
            token: Room token.
            message_id: Message ID to delete.

        Returns:
            JSON string with ok status.
        """
        try:
            resp = self._http.delete(
                f"{self._base()}/chat/{token}/{message_id}",
                timeout=30,
                **self._auth_kwargs(),
            )
            _ocs_data(resp)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


def _muse_authenticate(
    backend: NextcloudTalkChannelBackend, metadata: dict[str, str], password: str
) -> str:
    """Enroll already-validated Nextcloud credentials into the Muse vault.

    The caller (:func:`_apply_credentials`) checked the login name and
    (app) password with a strict ``/room`` read BEFORE this call, so a
    rejected candidate never touches the previous enrollment and
    nothing here can leave invalid credentials enrolled.  The password
    goes straight into the vault as a header-kind Basic credential
    bound to the configured server origin, atomically replacing any
    previous entry, and is never written to ``config.json`` (only the
    non-secret *metadata* is, by
    :func:`enroll_credential` under the config lock together with the
    store: a failed metadata write leaves the vault untouched, and a
    refused store puts the old metadata back, so the old credential
    stays paired with the old server and login).  A daemon failure is
    reported without clearing the vault: whichever credential it holds
    at that point (the untouched old one or the just-validated new
    one) is worth keeping.

    Args:
        backend: The agent's Nextcloud backend to (re)wire.
        metadata: The non-secret settings to store: the validated server
            ``url``, the ``username`` and, for a browser sign-in, the
            ``login_flow`` marker.
        password: Nextcloud password or app password.

    Returns:
        JSON string with the result.
    """
    from kiss.agents.third_party_agents.muse_auth._common import (
        insecure_origin_hosts,
        origin_hosts,
    )

    url = metadata["url"]
    try:
        enroll_credential(
            _config.path,
            metadata,
            "nextcloud",
            {
                "kind": "header",
                "header": "Authorization",
                "token": _basic_credential(metadata["username"], password),
            },
            hosts=origin_hosts(url),
            insecure_hosts=insecure_origin_hosts(url),
        )
        if not backend._wire_muse():  # pragma: no cover - credential was just stored
            return json.dumps({"ok": False, "error": backend._connection_info})
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})
    return json.dumps({"ok": True, "message": "Nextcloud credentials saved (Muse-auth)."})


class NextcloudTalkAgent(BaseChannelAgent):
    """Channel agent with Nextcloud Talk API tools."""

    channel_system_prompt = connect_prompt(
        "nextcloud",
        "Nextcloud",
        "authenticate_nextcloud(url=...) with only the server URL",
        "Nothing else is needed: Nextcloud's Login Flow v2 issues a dedicated app "
        "password for this client once the user grants access.",
    ).lstrip()

    def __init__(self) -> None:
        super().__init__("Nextcloud Talk Agent")
        self._backend = NextcloudTalkChannelBackend()
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Muse-auth mode: the backend wires its vault surrogate and
            # boundary session on first use (see
            # NextcloudTalkChannelBackend._http), so building the tool
            # list (``sea lint``, ``sea docs``, run start) touches no
            # daemon; the real password never enters this process once
            # migrated.
            self._backend._lazy_muse = True
            return
        cfg = _config.load()
        if cfg:  # pragma: no branch
            self._backend._url = cfg["url"].rstrip("/")
            self._backend._auth = (cfg["username"], cfg["password"])

    def _is_authenticated(self) -> bool:
        """Return True if the backend is wired, or a URL plus a vault/config password exist."""
        backend = self._backend
        if backend._url:
            return True
        return backend._lazy_muse and _muse_sign_in_stored()

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_nextcloud_auth() -> str:
            """Check if Nextcloud Talk credentials are configured and valid.

            Returns:
                Authentication status or instructions.
            """
            if not agent._is_authenticated():  # pragma: no branch
                return (
                    "Not authenticated with Nextcloud Talk. Call "
                    "authenticate_nextcloud(url=...) with the server URL (e.g. "
                    "'https://cloud.example.com'): it opens a sign-in page where the "
                    f"access is granted; {FOLLOW_ITS_INSTRUCTIONS}; "
                    "then finish_nextcloud_auth() stores the app password the "
                    "server issued. Never ask for the user's password; only if the "
                    "server lacks Login Flow v2 may the user hand you an app "
                    "password (Settings > Security > Devices & sessions) to pass "
                    "as authenticate_nextcloud(url=..., username=..., password=...)."
                )
            try:
                # One strict read (HTTP status AND OCS statuscode): a revoked
                # app password answers 401 inside an OCS envelope.
                rooms = agent._backend._get("/room")
            except _OcsError as e:
                return json.dumps({"ok": False, "error": f"Authentication failed: {e}"})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})
            return json.dumps({"ok": True, "room_count": len(rooms)})

        def authenticate_nextcloud(url: str, username: str = "", password: str = "") -> str:
            """Connect to Nextcloud Talk by signing in in the browser.

            With only ``url`` this starts Nextcloud's Login Flow v2 and
            returns a ``consent_required`` answer carrying the sign-in
            URL and ``instructions`` saying who completes the page (log
            in, click "Grant access"): you, when it opened in the user's
            own Chrome or in the Browser tab, else the user
            (ask_user_question); then
            call finish_nextcloud_auth().  No password is ever typed into
            the agent.  Passing ``username`` and ``password`` (an app
            password) instead stores those credentials directly.

            Args:
                url: Nextcloud server URL (e.g. "https://nextcloud.example.com").
                username: Optional login name for direct configuration.
                password: Optional password or app password for direct
                    configuration (must be given together with username).

            Returns:
                A consent_required JSON answer, a validation result, or
                an error message.
            """
            from kiss.agents.third_party_agents.muse_auth._common import valid_http_url

            url = url.strip().rstrip("/")
            if not url:
                return "url cannot be empty."
            if not valid_http_url(url):
                return json.dumps(
                    {"ok": False, "error": f"{url!r} is not a valid http(s):// server URL."}
                )
            if username.strip() or password.strip():
                if not (username.strip() and password.strip()):
                    return "username and password must be given together (or neither)."
                # Hand-supplied credentials supersede any browser sign-in
                # still pending or being checked: a late grant does not overwrite them.
                turn = _take_turn()
                return _apply_credentials(
                    agent._backend, url, username.strip(), password.strip(), turn
                )
            try:
                session = NextcloudLoginSession("nextcloud", url)
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})
            session.register()
            return json.dumps(consent_required("nextcloud", "Nextcloud", session))

        def finish_nextcloud_auth() -> str:
            """Complete a browser sign-in started by authenticate_nextcloud().

            Call once access is granted on the page (by you in the user's
            Chrome or in the Browser tab, else when the user reports it);
            the app password Nextcloud issued is validated and
            stored (Muse vault when enabled).

            Returns:
                The validation result, a pending status while the user has
                not granted access yet, or an error message.
            """
            seen = _current_turn()
            session, status = ConsentSession.finish("nextcloud")
            if status == "pending":
                return json.dumps(consent_pending())
            if not isinstance(session, NextcloudLoginSession) or session.result is None:
                return json.dumps({"ok": False, "error": f"Nextcloud sign-in failed: {status}"})
            # Login Flow v2 answers with the server's canonical URL, which
            # clients are meant to use from then on (it falls back to the
            # URL the user gave when the answer carries none).
            return _apply_credentials(
                agent._backend,
                session.server_url(),
                str(session.result["loginName"]),
                str(session.result["appPassword"]),
                _take_turn(after=seen),
                login_flow=True,
            )

        def clear_nextcloud_auth() -> str:
            """Clear the stored Nextcloud credentials.

            Returns:
                Status message.
            """
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled
            from kiss.agents.third_party_agents.muse_auth.client import clear_credentials

            # The sign-in that is cleared is the one stored now, and the one this
            # agent's backend holds unless another agent made it: a sign-in of this
            # process is stored wholly before the look or after it.  Revoking its
            # app password takes a request, during which this agent or another
            # may sign in: that sign-in is not this one, and stays.
            backend = agent._backend
            with contextlib.suppress(Exception):  # moves a password left in the config to the vault
                backend._wire_deferred()
            with _turn_lock:
                _take_turn()
                wired = (backend._url, backend._auth, backend._surrogate)
                signed_in, revoker = _sign_in_to_clear()
            revoked = revoker is not None and revoker.revoke_app_password()
            # The config and the vault credential go as one clear: a sign-in
            # that another agent makes meanwhile stays whole or goes whole.
            with config_file_lock(_config.path):
                if _stored_sign_in() == signed_in:
                    if muse_auth_enabled():
                        clear_credentials("nextcloud", signed_in[1])
                    _config.path.unlink(missing_ok=True)
            with _turn_lock:
                if (backend._url, backend._auth, backend._surrogate) == wired:  # no sign-in since
                    backend._url = ""
                    backend._auth = ("", "")
                    backend._surrogate = ""
                    backend._http = requests
                    backend._muse = False
            if revoked:
                return "Nextcloud authentication cleared; the app password was revoked."
            return "Nextcloud authentication cleared."

        return [
            check_nextcloud_auth,
            authenticate_nextcloud,
            finish_nextcloud_auth,
            clear_nextcloud_auth,
        ]


def _sign_in_to_clear() -> tuple[tuple[str | None, str], NextcloudTalkChannelBackend | None]:
    """Return the stored sign-in and, for a browser one, a backend of its own to revoke it.

    Both are read under the config's lock, so the backend signs in as
    that sign-in: while Muse-auth is off with the password its config
    holds, with it on with a surrogate minted for its vault credential
    (a later store ends it).  A sign-in made while the revocation is
    under way, through the agent's own backend too, changes neither
    what the returned backend sends nor whom it sends it as.

    Returns:
        :func:`_stored_sign_in`, and the backend (``None`` for a
        sign-in the browser did not make, or one that cannot be read).
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled
    from kiss.agents.third_party_agents.muse_auth.client import (
        MuseBoundarySession,
        mint_surrogate,
    )

    if not _config.path.exists():  # no lock file is made for a config that is gone
        return _stored_sign_in(), None
    with config_file_lock(_config.path):
        signed_in = _stored_sign_in()
        try:
            stored = json.loads(signed_in[0] or "{}")
            if stored.get("login_flow") != "true":
                return signed_in, None
        except (ValueError, AttributeError):
            return signed_in, None
        revoker = NextcloudTalkChannelBackend()
        revoker._url = stored.get("url", "")
        revoker._auth = (stored.get("username", ""), stored.get("password", ""))
        if muse_auth_enabled():
            try:
                handle = mint_surrogate("nextcloud")
            except Exception:
                return signed_in, None
            if handle is None:
                return signed_in, None
            revoker._surrogate = handle.token
            revoker._http, revoker._muse = MuseBoundarySession("nextcloud"), True
    return signed_in, revoker


def _apply_credentials(
    backend: NextcloudTalkChannelBackend,
    url: str,
    username: str,
    password: str,
    turn: int,
    login_flow: bool = False,
) -> str:
    """Validate and store a Nextcloud login name plus (app) password.

    Muse-auth mode enrolls the credential into the vault
    (:func:`_muse_authenticate`); legacy mode validates it directly and
    writes ``config.json``.  The ``login_flow`` marker is stored in the
    same write as the credentials it describes, so it can never end up
    on a sign-in that another agent made meanwhile.  Nothing is stored
    once a later sign-in or a clear has started (*turn*).

    Args:
        backend: The agent's Nextcloud backend to (re)wire.
        url: Nextcloud server base URL (validated, no trailing slash).
        username: Login name.
        password: Password or app password.
        turn: The :func:`_take_turn` of this sign-in.
        login_flow: True for an app password that a browser sign-in
            issued for this client only, so clearing the connection
            revokes it again.

    Returns:
        JSON string with the validation result.
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

    # Validate first, directly, so rejected credentials never disturb
    # the credential currently in use (vault entry or config).
    ok, detail = _probe_credentials(url, username, password)
    if not ok:
        return json.dumps({"ok": False, "error": f"Authentication failed: {detail}"})
    metadata = {"url": url, "username": username}
    if login_flow:
        metadata["login_flow"] = "true"
    with _turn_lock:
        if _turns.get(ConsentSession._key("nextcloud")) != turn:
            return json.dumps(
                {
                    "ok": False,
                    "error": "Not stored: another Nextcloud sign-in or a sign-out "
                    "was started meanwhile.",
                }
            )
        if muse_auth_enabled():
            return _muse_authenticate(backend, metadata, password)
        _config.save({**metadata, "password": password})
        backend._url = url
        backend._auth = (username, password)
    return json.dumps({"ok": True, "message": "Nextcloud credentials saved."})


def _probe_credentials(url: str, username: str, password: str) -> tuple[bool, str]:
    """Check a login name plus (app) password with a strict ``/room`` read.

    The request is sent directly (no proxy/netrc environment, no
    redirect followed: the answer is the configured server's own), so
    the check touches neither the live backend nor any stored
    credential.

    Args:
        url: Nextcloud server base URL (validated, no trailing slash).
        username: Login name.
        password: Password or app password.

    Returns:
        ``(True, "")`` when the server accepts the credentials, else
        ``(False, detail)`` with a credential-free failure detail.
    """
    probe = NextcloudTalkChannelBackend()
    probe._url = url
    try:
        with requests.Session() as session:
            session.trust_env = False
            resp = session.get(
                f"{probe._base()}/room",
                auth=(username, password),
                headers=probe._headers(),
                timeout=30,
                allow_redirects=False,
            )
        _ocs_data(resp)
    except _OcsError as e:
        return False, str(e)
    except Exception as e:
        return False, f"{type(e).__name__} while validating the credentials"
    return True, ""


def _make_backend() -> NextcloudTalkChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = NextcloudTalkChannelBackend()
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

    if muse_auth_enabled():
        if not _muse_sign_in_stored():
            print("Not authenticated. Run: kiss-nextcloud -t 'authenticate'")
            sys.exit(1)
        # The tick's connect() wires the Muse boundary, once; wired here
        # too, every tick would mint a surrogate that connect() replaces.
        backend._lazy_muse = True
        return backend
    cfg = _config.load()
    if not cfg:  # pragma: no branch
        print("Not authenticated. Run: kiss-nextcloud -t 'authenticate'")
        sys.exit(1)
    backend._url = cfg["url"].rstrip("/")
    backend._auth = (cfg["username"], cfg["password"])
    return backend


def main() -> None:
    """Run the NextcloudTalkAgent from the command line with chat persistence."""
    channel_main(
        NextcloudTalkAgent,
        "kiss-nextcloud",
        channel_name="Nextcloud Talk",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

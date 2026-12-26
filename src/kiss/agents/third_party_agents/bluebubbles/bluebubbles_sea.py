# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""BlueBubbles Agent — channel agent with BlueBubbles REST API tools.

Provides access to iMessage via the BlueBubbles server running on a local Mac.
macOS only. Stores config in ``$KISS_HOME/third_party_agents/bluebubbles/config.json``.

Usage::

    agent = BlueBubblesAgent()
    agent.run(prompt_template="List recent iMessage conversations")
"""

from __future__ import annotations

import json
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
    clear_enrollment,
    config_file_lock,
    dump_bounded,
)
from kiss.core.brand import HOME_DIR
from kiss.core.config import kiss_home

_BB_DIR = kiss_home() / "third_party_agents" / "bluebubbles"
_MAX_PAGE = 1000  # the longest page a BlueBubbles message query serves; a longer one is refused
_MAX_GROUP = 10 * _MAX_PAGE  # the most messages of one millisecond a poll reads

_PLATFORM_ERROR = json.dumps(
    {
        "ok": False,
        "error": "BlueBubbles requires macOS with a running BlueBubbles server.",
    }
)
_config = ChannelConfig(
    _BB_DIR,
    (
        "server_url",
        "password",
    ),
)


class BluebubblesSea(ChannelSea):
    """The ``/bluebubbles`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/bluebubbles help``."""
        return (
            "Reads and sends iMessages through a BlueBubbles server running on a local Mac "
            "(macOS only; server URL and password in "
            f"~/{HOME_DIR}/third_party_agents/bluebubbles/config.json); use it with "
            '`run_agent(agent="bluebubbles", task=...)` or the `kiss-bluebubbles -t "<task>"` '
            "CLI "
            "(`kiss-bluebubbles --channel <chat guid>` polls a chat and answers new messages)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the BlueBubbles channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + BlueBubblesAgent()._get_tools()


def _data(resp: Any) -> Any:
    """Return the ``data`` of a BlueBubbles reply.

    BlueBubbles wraps every response in a numeric ``status`` envelope; a
    decodable body alone (an HTTP 401 with ``{"status": 401, "message":
    "bad password"}``) is a failure, not an empty result.

    Raises:
        RuntimeError: When the HTTP status or the envelope's is not 200.
    """
    body = resp.json()
    if resp.status_code != 200 or body.get("status") != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {str(body)[:500]}")
    return body.get("data")


def _created(msg: dict[str, Any]) -> int:
    """Return the millisecond ``dateCreated`` of a BlueBubbles message (0 when absent)."""
    return int(msg.get("dateCreated", 0) or 0)


class BlueBubblesChannelBackend(ToolMethodBackend):
    """Channel backend for BlueBubbles REST API."""

    def __init__(self) -> None:
        self._server_url: str = ""
        self._password: str = ""
        self._http_obj: Any = requests
        self._muse: bool = False
        self._lazy_muse: bool = False
        self._wire_lock = threading.Lock()
        self._surrogate: str = ""
        # Set by :func:`_make_backend`, which loads the identity itself:
        # the connect that follows validates it without loading it again.
        self._prepared: bool = False
        self._connection_info: str = ""

    def _wire_deferred(self) -> None:
        """Run the Muse wiring :class:`BlueBubblesAgent` deferred, once, before the first request.

        The agent sets ``_lazy_muse`` instead of wiring at construction,
        so building it for its tool list (``sea lint``, ``sea docs``,
        run start) touches no daemon.  Concurrent first requests wait on
        the lock and share the one surrogate; :meth:`_wire_muse`
        publishes ``_muse`` last, so a request that sees it set sees the
        whole wired state.

        Raises:
            MuseAuthError: When no BlueBubbles credential can be wired, so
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

    def _url(self, path: str) -> str:
        return f"{self._server_url}{path}"

    def _params(self) -> dict[str, str]:
        # In Muse mode the password never enters this process: the
        # daemon splices the real ``password=`` query parameter (a
        # query-kind vault credential) into the URL at the boundary.
        if self._muse:
            return {}
        return {"password": self._password}

    def _headers(self) -> dict[str, str]:
        """Return per-request headers: the surrogate bearer in Muse mode.

        Returns:
            ``{"Authorization": "Bearer <surrogate>"}`` in Muse mode
            (the daemon validates and strips it), else ``{}``.
        """
        if self._muse:
            return {"Authorization": f"Bearer {self._surrogate}"}
        return {}

    def _wire_muse(self) -> bool:
        """Acquire a BlueBubbles surrogate and wire the boundary session.

        A ``password`` still in the legacy config is the newest user
        intent (initial migration, or a rotation done while Muse was
        off): it is enrolled as a query-kind credential (BlueBubbles
        authenticates with a ``password=`` query parameter) bound to the
        configured server origin (flagged as a consent-scoped insecure
        host when the URL is plain ``http`` to a non-loopback host), and
        scrubbed from ``config.json`` only after the vault holds it.
        The config lock is held from the read to the scrub, so a sign-in
        or save in another backend or process lands whole before the
        read or whole after the scrub: the password stored and scrubbed
        is the one the file holds.  No network round trip happens here.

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

        with config_file_lock(_config.path):
            cfg = _config.load_metadata() or {}
            server_url = str(cfg.get("server_url") or "").rstrip("/")
            if not server_url:
                self._connection_info = "No BlueBubbles config found."
                return False
            # Validate before any credential state changes: a malformed
            # legacy URL must not auto-migrate the password into a host
            # scope Sentinel can never match, nor scrub the plaintext copy.
            if not valid_http_url(server_url):
                self._connection_info = (
                    f"BlueBubbles server URL {server_url!r} is not a valid http(s):// URL; "
                    "fix config.json and reconnect."
                )
                return False
            password = str(cfg.get("password") or "")
            if password:
                store_credentials(
                    "bluebubbles",
                    {"kind": "query", "param": "password", "token": password},
                    [],
                    hosts=origin_hosts(server_url),
                    insecure_hosts=insecure_origin_hosts(server_url),
                )
            handle = mint_surrogate("bluebubbles")
            if handle is None:
                self._connection_info = "No BlueBubbles credential in the Muse vault or config."
                return False
            _config.scrub_secrets_locked(("password",))
        self._server_url = server_url
        self._surrogate = handle.token
        self._http = MuseBoundarySession("bluebubbles")
        self._muse = True
        return True

    def connect(self) -> bool:
        """Connect to BlueBubbles server."""
        if sys.platform != "darwin":  # pragma: no branch
            self._connection_info = "BlueBubbles requires macOS."
            return False
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if self._prepared:
            self._prepared = False
        elif muse_auth_enabled():
            # Vault-first surrogate wiring; validation below runs the
            # /server/info read through the daemon boundary (audited).
            if not self._wire_muse():
                return False
        else:
            cfg = _config.load()
            if not cfg:  # pragma: no branch
                self._connection_info = "No BlueBubbles config found."
                return False
            self._server_url = cfg["server_url"].rstrip("/")
            self._password = cfg["password"]
        try:
            resp = self._http.get(
                self._url("/api/v1/server/info"),
                params=self._params(),
                headers=self._headers(),
                timeout=10,
            )
            data = resp.json()
            if data.get("status") == 200:  # pragma: no branch
                self._connection_info = f"Connected to BlueBubbles at {self._server_url}"
                return True
            self._connection_info = f"BlueBubbles auth failed: {data}"
            return False
        except Exception as e:
            self._connection_info = f"BlueBubbles connection failed: {e}"
            return False

    def _message_page(
        self, channel_id: str, cursor: int, limit: int, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Return a page of a chat's messages: the oldest after *cursor*, or the newest without one.

        The page starts *offset* messages into that listing.

        Raises:
            RuntimeError: When the server refuses the query.
        """
        body: dict[str, Any] = {
            "limit": limit,
            "with": ["chat"],
            "sort": "ASC" if cursor else "DESC",
        }
        if channel_id:  # pragma: no branch
            body["chatGuid"] = channel_id
        if cursor:
            body["after"] = cursor
        if offset:
            body["offset"] = offset
        resp = self._http.post(
            self._url("/api/v1/message/query"),
            params=self._params(),
            headers=self._headers(),
            json=body,
            timeout=10,
        )
        return _data(resp) or []

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll BlueBubbles for new messages in a chat.

        ``oldest`` is a millisecond ``dateCreated`` cursor; ``""``/``"0"``
        means fetch the most recent messages without an after-filter.
        After a cursor the oldest messages that follow it are fetched, so
        a burst longer than ``limit`` arrives over several polls and none
        of it is skipped.  The cursor cannot point inside a group of
        messages created in the same millisecond, so such a group is
        returned whole, by one poll, however much longer than ``limit``
        it is.  Returns the messages (oldest first) filtered to
        ``channel_id`` and the max ``dateCreated`` returned as the new
        cursor; a refused request returns nothing and keeps the cursor,
        and so does a group that has not ended after ``_MAX_GROUP``
        messages (a server that serves a full page at any offset).
        """
        try:
            cursor = int(float(oldest)) if oldest not in ("", "0") else 0
            rows = page = self._message_page(channel_id, cursor, limit)
            while cursor and len(page) == limit and _created(rows[0]) == _created(rows[-1]):
                # One millisecond fills every page so far: the page after
                # them, as long as all of them, shows where that group ends.
                if len(rows) >= _MAX_GROUP:
                    raise RuntimeError("The messages of one millisecond do not end")
                limit = min(len(rows), _MAX_PAGE)
                page = self._message_page(channel_id, cursor, limit, len(rows))
                rows = rows + page
            if not cursor:
                rows.reverse()
            elif len(page) == limit:
                # A full page may end inside a group of messages created in
                # the same millisecond: the whole group is left to the next
                # poll, which asks for what follows the cursor returned here.
                last = _created(rows[-1])
                rows = [row for row in rows if _created(row) < last]
            new_cursor = cursor
            messages: list[dict[str, Any]] = []
            for msg in rows:  # pragma: no branch
                ts = _created(msg)
                new_cursor = max(new_cursor, ts)
                chats = msg.get("chats") or []
                chat_guid = chats[0].get("guid", "") if chats else channel_id
                messages.append(
                    {
                        "ts": str(ts),
                        "user": (msg.get("sender") or {}).get("address", ""),
                        "text": msg.get("text", "") or "",
                        "guid": msg.get("guid", ""),
                        "chat_guid": chat_guid,
                        "is_from_me": bool(msg.get("isFromMe")),
                    }
                )
            return messages, str(new_cursor) if new_cursor else oldest
        except Exception:
            return [], oldest

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Check whether a polled message was sent by the bot itself (isFromMe).

        Args:
            msg: Message dict from :meth:`poll_messages`.

        Returns:
            True if the message was sent from this account.
        """
        return bool(msg.get("is_from_me"))

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a BlueBubbles message.

        Raises:
            RuntimeError: If the server reports a non-200 status.
        """
        resp = self._http.post(
            self._url("/api/v1/message/text"),
            params=self._params(),
            headers=self._headers(),
            json={"chatGuid": channel_id, "message": text, "method": "private-api"},
            timeout=30,
        )
        data = resp.json()
        if resp.status_code >= 400 or data.get("status") != 200:
            raise RuntimeError(f"BlueBubbles send failed: {data}")

    def list_chats(self, limit: int = 25, offset: int = 0) -> str:
        """List recent iMessage conversations.

        Args:
            limit: Maximum chats to return. Default: 25.
            offset: Pagination offset. Default: 0.

        Returns:
            JSON string with chat list.
        """
        if sys.platform != "darwin":  # pragma: no branch
            return _PLATFORM_ERROR
        try:
            resp = self._http.get(
                self._url("/api/v1/chat"),
                params={**self._params(), "limit": str(limit), "offset": str(offset)},
                headers=self._headers(),
                timeout=10,
            )
            chats = [
                {
                    "guid": c.get("guid", ""),
                    "display_name": c.get("displayName", ""),
                    "participants": [p.get("address", "") for p in c.get("participants", [])],
                }
                for c in _data(resp) or []
            ]
            return dump_bounded({"ok": True, "chats": chats})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_chat(self, chat_guid: str) -> str:
        """Get a specific iMessage conversation.

        Args:
            chat_guid: Chat GUID (from list_chats).

        Returns:
            JSON string with chat details.
        """
        if sys.platform != "darwin":  # pragma: no branch
            return _PLATFORM_ERROR
        try:
            resp = self._http.get(
                self._url(f"/api/v1/chat/{chat_guid}"),
                params=self._params(),
                headers=self._headers(),
                timeout=10,
            )
            return dump_bounded({"ok": True, "chat": _data(resp) or {}})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_chat_messages(
        self, chat_guid: str, limit: int = 25, before: str = "", after: str = ""
    ) -> str:
        """Get messages from a specific conversation.

        Args:
            chat_guid: Chat GUID.
            limit: Maximum messages to return. Default: 25.
            before: Return messages before this timestamp (ms).
            after: Return messages after this timestamp (ms).

        Returns:
            JSON string with message list.
        """
        if sys.platform != "darwin":  # pragma: no branch
            return _PLATFORM_ERROR
        try:
            params: dict[str, Any] = {**self._params(), "limit": limit}
            if before:  # pragma: no branch
                params["before"] = before
            if after:  # pragma: no branch
                params["after"] = after
            resp = self._http.get(
                self._url(f"/api/v1/chat/{chat_guid}/message"),
                params=params,
                headers=self._headers(),
                timeout=10,
            )
            messages = [
                {
                    "guid": m.get("guid", ""),
                    "text": m.get("text", "") or "",
                    "sender": m.get("sender", {}).get("address", ""),
                    "date_created": m.get("dateCreated", 0),
                    "is_from_me": m.get("isFromMe", False),
                }
                for m in _data(resp) or []
            ]
            return dump_bounded({"ok": True, "messages": messages})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def post_message(self, chat_guid: str, text: str) -> str:
        """Send a message to an iMessage conversation.

        Args:
            chat_guid: Chat GUID to send to.
            text: Message text.

        Returns:
            JSON string with ok status.
        """
        if sys.platform != "darwin":  # pragma: no branch
            return _PLATFORM_ERROR
        try:
            resp = self._http.post(
                self._url("/api/v1/message/text"),
                params=self._params(),
                headers=self._headers(),
                json={"chatGuid": chat_guid, "message": text, "method": "private-api"},
                timeout=30,
            )
            data = resp.json()
            if data.get("status") == 200:  # pragma: no branch
                return json.dumps({"ok": True})
            return json.dumps({"ok": False, "error": str(data)})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_server_info(self) -> str:
        """Get BlueBubbles server information.

        Returns:
            JSON string with server info.
        """
        if sys.platform != "darwin":  # pragma: no branch
            return _PLATFORM_ERROR
        try:
            resp = self._http.get(
                self._url("/api/v1/server/info"),
                params=self._params(),
                headers=self._headers(),
                timeout=10,
            )
            return dump_bounded({"ok": True, "info": _data(resp) or {}})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def mark_chat_read(self, chat_guid: str) -> str:
        """Mark a chat as read.

        Args:
            chat_guid: Chat GUID to mark as read.

        Returns:
            JSON string with ok status.
        """
        if sys.platform != "darwin":  # pragma: no branch
            return _PLATFORM_ERROR
        try:
            resp = self._http.post(
                self._url(f"/api/v1/chat/{chat_guid}/read"),
                params=self._params(),
                headers=self._headers(),
                timeout=10,
            )
            return json.dumps({"ok": resp.json().get("status") == 200})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


def _muse_authenticate(backend: BlueBubblesChannelBackend, server_url: str, password: str) -> str:
    """Enroll a BlueBubbles password into the Muse vault once the server accepts it.

    A direct ``/api/v1/server/info`` read (:func:`probe_credential`)
    checks the password first, so a rejected one leaves the previous
    enrollment, ``config.json`` and the live wiring untouched.  The
    accepted password goes into the vault as a query-kind credential
    (the daemon splices ``password=`` into the URL at the boundary)
    bound to the server origin, and is never written to ``config.json``.
    :func:`enroll_credential` stores it together with the non-secret
    ``server_url`` metadata under the config lock: a failed metadata
    write leaves the vault untouched, and a refused store puts the old
    metadata back, so the old password stays paired with the old server.

    Args:
        backend: The agent's BlueBubbles backend to (re)wire.
        server_url: BlueBubbles server base URL.
        password: BlueBubbles server password.

    Returns:
        JSON string with the validation result.
    """
    from kiss.agents.third_party_agents._channel_agent_utils import (
        enroll_credential,
        probe_credential,
    )
    from kiss.agents.third_party_agents.muse_auth._common import (
        insecure_origin_hosts,
        origin_hosts,
        valid_http_url,
    )

    if not valid_http_url(server_url):
        return json.dumps(
            {"ok": False, "error": f"{server_url!r} is not a valid http(s):// server URL."}
        )
    info, _ = probe_credential(
        f"{server_url}/api/v1/server/info", {}, params={"password": password}
    )
    # BlueBubbles wraps every response in a numeric ``status`` envelope.
    if not isinstance(info, dict) or info.get("status") != 200:
        return json.dumps({"ok": False, "error": "Could not connect to BlueBubbles server."})
    try:
        # Stored and wired as one step of this backend: a clear of the same
        # agent (it takes ``_wire_lock`` too) runs whole before or whole after.
        with backend._wire_lock:
            enroll_credential(
                _config.path,
                {"server_url": server_url},
                "bluebubbles",
                {"kind": "query", "param": "password", "token": password},
                hosts=origin_hosts(server_url),
                insecure_hosts=insecure_origin_hosts(server_url),
            )
            wired = backend._wire_muse()
        if wired:  # pragma: no branch - credential was just stored
            return json.dumps({"ok": True, "message": "BlueBubbles configured (Muse-auth)."})
        return json.dumps(  # pragma: no cover - defense in depth
            {"ok": False, "error": backend._connection_info}
        )
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})


class BlueBubblesAgent(BaseChannelAgent):
    """Channel agent with BlueBubbles REST API tools (macOS only)."""

    def __init__(self) -> None:
        super().__init__("BlueBubbles Agent")
        self._backend = BlueBubblesChannelBackend()
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Muse-auth mode: the backend wires its vault surrogate and
            # boundary session on first use (see
            # BlueBubblesChannelBackend._http), so building the tool list
            # (``sea lint``, ``sea docs``, run start) touches no daemon;
            # the real password never enters this process once migrated.
            self._backend._lazy_muse = True
            return
        cfg = _config.load()
        if cfg:  # pragma: no branch
            self._backend._server_url = cfg["server_url"].rstrip("/")
            self._backend._password = cfg["password"]

    def _is_authenticated(self) -> bool:
        """Return True if the backend is wired, or a server URL and a password are configured."""
        backend = self._backend
        if backend._server_url:
            return True
        if not backend._lazy_muse:
            return False
        from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

        cfg = _config.load_metadata() or {}
        return bool(cfg.get("server_url")) and (
            vault_has_credentials("bluebubbles") or bool(cfg.get("password"))
        )

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_bluebubbles_auth() -> str:
            """Check if BlueBubbles is configured and reachable.

            Returns:
                Connection status or instructions.
            """
            if not agent._is_authenticated():  # pragma: no branch
                return (
                    "Not configured for BlueBubbles. "
                    "Use authenticate_bluebubbles(server_url=..., password=...) "
                    "to configure.\n"
                    "Requires BlueBubbles server (https://bluebubbles.app) running on a Mac. "
                    "Find the server URL and password in the BlueBubbles server app settings."
                )
            try:
                result = json.loads(agent._backend.get_server_info())
                if result.get("ok"):  # pragma: no branch
                    return json.dumps(
                        {
                            "ok": True,
                            "server_url": agent._backend._server_url,
                        }
                    )
                return json.dumps({"ok": False, "error": result.get("error", "Unknown error")})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_bluebubbles(server_url: str, password: str) -> str:
            """Configure BlueBubbles connection.

            Args:
                server_url: BlueBubbles server URL (e.g. "http://localhost:1234").
                password: BlueBubbles server password.

            Returns:
                Connection result or error message.
            """
            if sys.platform != "darwin":  # pragma: no branch
                return _PLATFORM_ERROR
            for val, name in [(server_url, "server_url"), (password, "password")]:
                if not val.strip():  # pragma: no branch
                    return f"{name} cannot be empty."
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            if muse_auth_enabled():
                return _muse_authenticate(
                    agent._backend, server_url.strip().rstrip("/"), password.strip()
                )
            # The candidate is checked on a backend of its own and saved
            # before the agent's backend takes it: a rejected sign-in or a
            # failed save leaves the previous one in use.  The save and the
            # backend's change are one step under ``_wire_lock``, which a
            # clear takes too: a clear that follows the save is not undone
            # by the assignment after it.
            candidate = BlueBubblesChannelBackend()
            candidate._server_url = server_url.strip().rstrip("/")
            candidate._password = password.strip()
            if not json.loads(candidate.get_server_info()).get("ok"):  # pragma: no branch
                return json.dumps(
                    {"ok": False, "error": "Could not connect to BlueBubbles server."}
                )
            with agent._backend._wire_lock:
                _config.save({"server_url": server_url.strip(), "password": password.strip()})
                agent._backend._server_url = candidate._server_url
                agent._backend._password = candidate._password
            return json.dumps({"ok": True, "message": "BlueBubbles configured."})

        def clear_bluebubbles_auth() -> str:
            """Clear the stored BlueBubbles configuration.

            Returns:
                Status message.
            """
            with agent._backend._wire_lock:
                agent._backend._server_url = ""
                agent._backend._password = ""
                agent._backend._surrogate = ""
                agent._backend._http = requests
                agent._backend._muse = False
                clear_enrollment(_config.path, "bluebubbles")
            return "BlueBubbles configuration cleared."

        return [check_bluebubbles_auth, authenticate_bluebubbles, clear_bluebubbles_auth]


def _make_backend() -> BlueBubblesChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = BlueBubblesChannelBackend()
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

    if muse_auth_enabled():
        if not backend._wire_muse():
            print("Not configured. Run: kiss-bluebubbles -t 'authenticate'")
            sys.exit(1)
    else:
        cfg = _config.load()
        if not cfg:  # pragma: no branch
            print("Not configured. Run: kiss-bluebubbles -t 'authenticate'")
            sys.exit(1)
        backend._server_url = cfg["server_url"].rstrip("/")
        backend._password = cfg["password"]
    backend._prepared = True
    return backend


def main() -> None:
    """Run the BlueBubblesAgent from the command line with chat persistence."""
    channel_main(
        BlueBubblesAgent,
        "kiss-bluebubbles",
        channel_name="BlueBubbles",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

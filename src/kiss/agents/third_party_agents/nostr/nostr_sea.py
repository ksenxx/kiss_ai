# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Nostr Agent — channel agent with Nostr protocol tools.

Provides access to the Nostr decentralized protocol via pynostr.
Stores config in ``$KISS_HOME/third_party_agents/nostr/config.json``.

Usage::

    agent = NostrAgent()
    agent.run(prompt_template="Post a note saying hello")
"""

from __future__ import annotations

import contextlib
import json
import time
from typing import Any

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    config_file_lock,
    state_changes,
    write_private_file,
)
from kiss.core.config import kiss_home

_NOSTR_DIR = kiss_home() / "third_party_agents" / "nostr"
_config = ChannelConfig(_NOSTR_DIR, ("private_key",))
_DEFAULT_RELAYS = "wss://relay.damus.io"


def _parse_key(text: str) -> Any:
    """Return the pynostr private key that *text* (``nsec...`` or hex) names."""
    from pynostr.key import PrivateKey

    return PrivateKey.from_nsec(text) if text.startswith("nsec") else PrivateKey.from_hex(text)


def _relay_list(text: str) -> list[str]:
    """Return the relay URLs of a comma-separated list."""
    return [relay.strip() for relay in text.split(",") if relay.strip()]


class NostrSea(ChannelSea):
    """The ``/nostr`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/nostr help``."""
        return (
            "Publishes notes and replies, sends encrypted DMs, reads and sets profiles and "
            "manages relays on the Nostr decentralized protocol via pynostr; use it as "
            '`run_agent(agent="nostr", task="Post a note saying hello")` or through the '
            "`kiss-nostr` CLI."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Nostr channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + NostrAgent()._get_tools()


class NostrChannelBackend(ToolMethodBackend):
    """Channel backend for Nostr protocol via pynostr."""

    def __init__(self) -> None:
        self._private_key: Any = None
        self._public_key: str = ""
        self._stored_key: str = ""  # the stored key text whose relay list this backend has
        self._relays: list[str] = []
        self._connection_info: str = ""

    def connect(self) -> bool:
        """Load Nostr keys from stored config."""
        cfg = _config.load()
        if not cfg:  # pragma: no branch
            self._connection_info = "No Nostr config found."
            return False
        # The relay list is the stored sign-in's, whether or not its key can be loaded.
        relays = _relay_list(cfg.get("relays", _DEFAULT_RELAYS))
        try:
            key = _parse_key(cfg["private_key"])
        except Exception as e:
            self._use(cfg["private_key"], relays, None)
            self._connection_info = f"Nostr key load failed: {e}"
            return False
        self._use(cfg["private_key"], relays, key)
        self._connection_info = f"Nostr key loaded, pubkey: {self._public_key[:16]}..."
        return True

    def _use(self, stored_key: str, relays: list[str], key: Any) -> None:
        """Make the sign-in stored as *stored_key* with *relays* this backend's.

        Args:
            stored_key: The stored key text (``""`` once signed out).
            relays: The sign-in's relay list.
            key: The loaded pynostr private key, or ``None`` when it
                cannot be loaded.
        """
        public_key = key.public_key.hex() if key is not None else ""
        self._stored_key, self._relays = stored_key, relays
        self._private_key, self._public_key = key, public_key

    def _publish_signed_event(self, event: Any) -> None:
        """Publish an already-signed event to all configured relays (pynostr flow)."""
        if not self._relays:
            raise RuntimeError("no relays configured")
        from pynostr.relay_manager import RelayManager

        manager = RelayManager(timeout=6)
        try:
            for relay_url in self._relays:  # pragma: no branch
                manager.add_relay(relay_url)
            manager.publish_event(event)
            manager.run_sync()
            time.sleep(1.0)
        finally:
            # Also after a failure, which leaves the relays it reached connected;
            # a close that fails does not hide that failure.
            with contextlib.suppress(Exception):
                manager.close_all_relay_connections()

    def _publish_event(self, kind: int, content: str, tags: list | None = None) -> dict[str, Any]:
        """Publish a Nostr event to all configured relays."""
        from pynostr.event import Event

        event = Event(kind=kind, content=content, tags=tags or [])
        event.sign(self._private_key.hex())
        self._publish_signed_event(event)
        return {"event_id": event.id}

    def publish_note(self, content: str) -> str:
        """Publish a text note (kind 1) to Nostr.

        Args:
            content: Note content text.

        Returns:
            JSON string with ok status and event id.
        """
        if not self._private_key:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not authenticated"})
        try:
            result = self._publish_event(1, content)
            return json.dumps({"ok": True, "event_id": result.get("event_id", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def publish_reply(self, content: str, reply_to_event_id: str) -> str:
        """Publish a reply to an existing Nostr event.

        Args:
            content: Reply content.
            reply_to_event_id: Event ID to reply to.

        Returns:
            JSON string with ok status and event id.
        """
        if not self._private_key:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not authenticated"})
        try:
            tags = [["e", reply_to_event_id, "", "reply"]]
            result = self._publish_event(1, content, tags)
            return json.dumps({"ok": True, "event_id": result.get("event_id", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_dm(self, recipient_pubkey: str, content: str) -> str:
        """Send an encrypted direct message (NIP-04).

        Args:
            recipient_pubkey: Recipient's public key (hex).
            content: Message content (will be encrypted).

        Returns:
            JSON string with ok status and event id.
        """
        if not self._private_key:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not authenticated"})
        try:
            from pynostr.encrypted_dm import EncryptedDirectMessage

            dm = EncryptedDirectMessage(
                recipient_pubkey=recipient_pubkey,
            )
            dm.encrypt(self._private_key.hex(), cleartext_content=content)
            event = dm.to_event()
            event.sign(self._private_key.hex())
            self._publish_signed_event(event)
            return json.dumps({"ok": True, "event_id": event.id})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_profile(self) -> str:
        """Get the current user's Nostr profile.

        Returns:
            JSON string with public key info.
        """
        if not self._private_key:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not authenticated"})
        try:
            pub = self._private_key.public_key
            return json.dumps(
                {
                    "ok": True,
                    "pubkey_hex": pub.hex(),
                    "pubkey_npub": pub.bech32(),
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def set_profile(
        self,
        name: str = "",
        about: str = "",
        picture: str = "",
        nip05: str = "",
    ) -> str:
        """Set the Nostr user profile (kind 0).

        Args:
            name: Display name.
            about: Bio/about text.
            picture: Profile picture URL.
            nip05: NIP-05 identifier (user@domain.com).

        Returns:
            JSON string with ok status and event id.
        """
        if not self._private_key:  # pragma: no branch
            return json.dumps({"ok": False, "error": "Not authenticated"})
        try:
            profile: dict[str, str] = {}
            if name:  # pragma: no branch
                profile["name"] = name
            if about:  # pragma: no branch
                profile["about"] = about
            if picture:  # pragma: no branch
                profile["picture"] = picture
            if nip05:  # pragma: no branch
                profile["nip05"] = nip05
            result = self._publish_event(0, json.dumps(profile))
            return json.dumps({"ok": True, "event_id": result.get("event_id", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_relays(self) -> str:
        """List configured Nostr relays.

        Returns:
            JSON string with relay list.
        """
        return json.dumps({"ok": True, "relays": self._relays})

    def _edit_relays(self, relay_url: str, add: bool) -> str:
        """Add *relay_url* to, or remove it from, the stored relay list of this backend's key.

        The list is read, changed and written as one step under the
        config's lock: the edits of two agents are both kept, and a
        sign-out is not undone.  Nothing is written for a key that was
        signed out or replaced meanwhile, and the backend's own list
        changes only once the new one is stored, under the same lock, so
        the list it keeps is the one stored last.

        Args:
            relay_url: The relay to add or remove.
            add: Whether to add it; otherwise it is removed.

        Returns:
            JSON string with ok status and, when ok, the stored relay list.
        """
        path = _config.path
        refused = json.dumps({"ok": False, "error": "Not authenticated"})
        try:
            # ``state_changes`` and the look at the config: an account that is
            # being deleted must not get its folder back with a lock file in it.
            with state_changes():
                if not path.exists():
                    return refused
                with config_file_lock(path):
                    cfg = _config.load()
                    if not cfg or cfg["private_key"] != self._stored_key:
                        return refused
                    relays = _relay_list(cfg.get("relays", _DEFAULT_RELAYS))
                    if not add:
                        relays = [relay for relay in relays if relay != relay_url]
                    elif relay_url not in relays:
                        relays.append(relay_url)
                    write_private_file(
                        path, json.dumps({**cfg, "relays": ",".join(relays)}, indent=2)
                    )
                    self._relays = relays
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})
        return json.dumps({"ok": True, "relays": relays})

    def add_relay(self, relay_url: str) -> str:
        """Add a Nostr relay to the configuration.

        Args:
            relay_url: WebSocket URL of the relay (wss://...).

        Returns:
            JSON string with ok status.
        """
        return self._edit_relays(relay_url, add=True)

    def remove_relay(self, relay_url: str) -> str:
        """Remove a Nostr relay from the configuration.

        Args:
            relay_url: Relay URL to remove.

        Returns:
            JSON string with ok status.
        """
        return self._edit_relays(relay_url, add=False)


class NostrAgent(BaseChannelAgent):
    """Channel agent with Nostr protocol tools."""

    def __init__(self) -> None:
        super().__init__("Nostr Agent")
        self._backend = NostrChannelBackend()
        self._backend.connect()  # reads the stored config only: no relay is contacted

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        return self._backend._private_key is not None

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_nostr_auth() -> str:
            """Check if Nostr key is configured.

            Returns:
                Key status or instructions.
            """
            if agent._backend._private_key is None:  # pragma: no branch
                return (
                    "Not configured for Nostr. Use authenticate_nostr(private_key=...) "
                    "to configure. Provide an nsec... key or hex private key."
                )
            try:
                result = json.loads(agent._backend.get_profile())
                if result.get("ok"):  # pragma: no branch
                    return json.dumps(
                        {
                            "ok": True,
                            "pubkey": agent._backend._public_key[:16] + "...",
                            "relays": agent._backend._relays,
                        }
                    )
                return json.dumps({"ok": False, "error": result.get("error", "Unknown error")})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_nostr(private_key: str, relays: str = _DEFAULT_RELAYS) -> str:
            """Configure Nostr with a private key.

            Args:
                private_key: nsec bech32 or hex private key.
                relays: Comma-separated relay WebSocket URLs.

            Returns:
                Configuration result or error message.
            """
            if not private_key.strip():  # pragma: no branch
                return "private_key cannot be empty."
            if not _relay_list(relays):
                return "relays cannot be empty."
            try:
                pk_str = private_key.strip()
                pk = _parse_key(pk_str)
                # Stored and made the backend's under one lock: a key that cannot
                # be stored is not the agent's, and a sign-in or sign-out of
                # another agent lands before both or after both.
                with config_file_lock(_config.path):
                    write_private_file(
                        _config.path,
                        json.dumps({"private_key": pk_str, "relays": relays.strip()}, indent=2),
                    )
                    agent._backend._use(pk_str, _relay_list(relays), pk)
                return json.dumps(
                    {
                        "ok": True,
                        "message": "Nostr key configured.",
                        "pubkey": pk.public_key.hex()[:16] + "...",
                    }
                )
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def clear_nostr_auth() -> str:
            """Clear the stored Nostr configuration.

            Returns:
                Status message.
            """
            with config_file_lock(_config.path):
                _config.path.unlink(missing_ok=True)
                agent._backend._use("", [], None)
            return "Nostr configuration cleared."

        return [check_nostr_auth, authenticate_nostr, clear_nostr_auth]


def main() -> None:
    """Run the NostrAgent from the command line with chat persistence."""
    channel_main(NostrAgent, "kiss-nostr")


if __name__ == "__main__":
    main()

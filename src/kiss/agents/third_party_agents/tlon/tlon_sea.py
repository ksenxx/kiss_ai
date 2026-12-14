# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tlon/Urbit Agent — channel agent with Tlon/Urbit Eyre HTTP tools.

Provides access to Urbit/Tlon via the Eyre HTTP server. Stores config
in ``$KISS_HOME/third_party_agents/tlon/config.json``.

Usage::

    agent = TlonAgent()
    agent.run(prompt_template="List my Urbit groups")
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any

import requests

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    dump_bounded,
)
from kiss.core.config import kiss_home

_TLON_DIR = kiss_home() / "third_party_agents" / "tlon"
_config = ChannelConfig(_TLON_DIR, ("ship_url", "code"))

_NO_SHIP = (
    "Tlon ship name not configured. Re-run authenticate_tlon with the "
    "ship parameter (e.g. '~sampel-palnet')."
)


class TlonSea(ChannelSea):
    """The ``/tlon`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/tlon help``."""
        return (
            "Lists groups and channels, reads and posts messages, reads profiles and runs pokes "
            "and scries on an Urbit ship (Tlon) through its Eyre HTTP server; use it with "
            '`run_agent(agent="tlon", task="...")` or the `kiss-tlon -t \'...\'` CLI.'
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Tlon/Urbit channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + TlonAgent()._get_tools()


class TlonChannelBackend(ToolMethodBackend):
    """Channel backend for Tlon/Urbit Eyre HTTP."""

    def __init__(self) -> None:
        self._ship_url: str = ""
        self._ship: str = ""
        self._code: str = ""
        self._session: requests.Session = requests.Session()
        self._logged_in: bool = False
        self._channel_uid: str = ""
        self._poke_id: int = 0
        # Guards the login of the session and the numbering of its pokes.
        self._lock = threading.Lock()
        self._connection_info: str = ""

    def _use_ship(
        self, cfg: dict[str, str] | None = None, session: requests.Session | None = None
    ) -> None:
        """Point the backend at the ship of the settings *cfg*, on a new Eyre channel.

        The ship's URL, its name and its code are kept from this one
        reading of the settings, so the code never goes to a ship that
        another setup stored before or since.

        Args:
            cfg: The settings (``ship_url``, ``code``, ``ship``); ``None``
                for no ship.
            session: A session that is logged in to the ship; ``None``
                for a new one, which logs in before its first request.
        """
        cfg = cfg or {}
        with self._lock:
            self._session.close()
            self._ship_url, self._code = cfg.get("ship_url", ""), cfg.get("code", "")
            self._ship = cfg.get("ship", "").strip().lstrip("~")
            self._session = session or requests.Session()
            self._logged_in = session is not None
            self._channel_uid, self._poke_id = "", 0

    def _logged_in_session(self) -> requests.Session:
        """Return the session, logged in to the ship with its code if it was not.

        The caller holds ``_lock``.  Every request starts here, so the
        tools of a backend that never ran :meth:`connect` (the one an
        agent builds from the stored settings, without asking the ship)
        log in before their first request, once.

        Raises:
            RuntimeError: When the backend has no ship or the ship
                refuses the code.
            requests.RequestException: When the ship cannot be reached.
        """
        if not self._logged_in:
            if not self._ship_url:
                raise RuntimeError("No Tlon config found.")
            resp = self._session.post(
                f"{self._ship_url}/~/login", data={"password": self._code}, timeout=10
            )
            if resp.status_code not in (200, 204):
                raise RuntimeError(f"Tlon login failed: {resp.status_code}")
            self._logged_in = True
        return self._session

    def connect(self) -> bool:
        """Authenticate with Urbit ship."""
        self._use_ship(_config.load())
        try:
            with self._lock:
                self._logged_in_session()
            self._connection_info = f"Connected to {self._ship_url}"
            return True
        except RuntimeError as e:
            self._connection_info = str(e)
            return False
        except Exception as e:
            self._connection_info = f"Tlon connection failed: {e}"
            return False

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Return no messages: Tlon inbound polling is unsupported.

        Receiving would require an Eyre SSE subscription feeding an
        event queue, which this outbound-only adapter does not
        implement, so poll mode always yields zero messages.
        """
        return [], oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a Tlon/Urbit poke."""
        parts = channel_id.split("/", 2)
        if len(parts) >= 3:  # pragma: no branch
            group_path, channel_name = "/".join(parts[:2]), parts[2]
            self.post_message(group_path, channel_name, text)

    def list_groups(self) -> str:
        """List Urbit groups.

        Returns:
            JSON string with group list.
        """
        try:
            result = self.scry("groups", "/groups/light")
            return result
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_channels(self, group_path: str) -> str:
        """List channels in an Urbit group.

        Args:
            group_path: Group path (e.g. "~sampel/my-group").

        Returns:
            JSON string with channel list.
        """
        try:
            result = self.scry("channels", f"/channels/{group_path}/light")
            return result
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_messages(self, group_path: str, channel_name: str, count: int = 20) -> str:
        """Get recent messages from a Tlon channel.

        Args:
            group_path: Group path.
            channel_name: Channel name within the group.
            count: Number of messages to retrieve. Default: 20.

        Returns:
            JSON string with messages.
        """
        try:
            path = f"/channel/{group_path}/{channel_name}/posts/newest/{count}/15"
            result = self.scry("channels", path)
            return result
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def post_message(self, group_path: str, channel_name: str, content: str) -> str:
        """Post a message to a Tlon channel.

        Args:
            group_path: Group path (e.g. "~sampel/my-group").
            channel_name: Channel name within the group.
            content: Message content text.

        Returns:
            JSON string with ok status.
        """
        try:
            # The author is the ship the action is reserved for, whatever is set up meanwhile.
            session, url, action = self._next_action()
            memo = {"content": [{"inline": [content]}], "author": f"~{action['ship']}"}
            post = {"group": group_path, "channel": channel_name, "action": {"add": {"memo": memo}}}
            action.update(app="channels", mark="channel-action")
            action["json"] = {"channel-action": {"post": post}}
            resp = session.put(url, json=[action], timeout=30)
            return json.dumps({"ok": resp.status_code in (200, 204)})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_profile(self) -> str:
        """Get the current ship's profile.

        Returns:
            JSON string with profile info.
        """
        try:
            return self.scry("contacts", "/profile")
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def poke(self, app: str, mark: str, json_body: str) -> str:
        """Send a poke to an Urbit app via the Eyre channel protocol.

        Issues a PUT to ``/~/channel/{uid}`` with a JSON array containing a
        single poke action addressed to the configured ship.

        Args:
            app: Gall agent name (e.g. "groups").
            mark: Mark name (e.g. "groups-action").
            json_body: JSON string of the poke body.

        Returns:
            JSON string with ok status.

        Raises:
            RuntimeError: If no ship name is configured.
        """
        if not self._ship:
            raise RuntimeError(_NO_SHIP)
        try:
            session, url, action = self._next_action()
            action.update(app=app, mark=mark, json=json.loads(json_body))
            resp = session.put(url, json=[action], timeout=30)
            return json.dumps({"ok": resp.status_code in (200, 204)})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def _next_action(self) -> tuple[requests.Session, str, dict[str, Any]]:
        """Reserve the next action of the Eyre channel, from one reading of the ship.

        The session, the channel and the id of the action are taken
        under the lock and sent from locals: pokes of two threads never
        share an id, and what is sent goes to the ship the action names,
        as that ship, whatever a setup stores meanwhile.

        Returns:
            The logged-in session, the channel's URL and the action with
            its ``id``, ``action`` and ``ship``.

        Raises:
            RuntimeError: If no ship name is configured or the login fails.
        """
        with self._lock:
            if not self._ship:
                raise RuntimeError(_NO_SHIP)
            session = self._logged_in_session()
            if not self._channel_uid:
                self._channel_uid = f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
            self._poke_id += 1
            url = f"{self._ship_url}/~/channel/{self._channel_uid}"
            return session, url, {"id": self._poke_id, "action": "poke", "ship": self._ship}

    def scry(self, app: str, path: str) -> str:
        """Perform a scry request on an Urbit app.

        Args:
            app: Gall agent name.
            path: Scry path (starting with /).

        Returns:
            JSON string with scry result.
        """
        try:
            with self._lock:
                session = self._logged_in_session()
                url = f"{self._ship_url}/~/scry/{app}{path}.json"
            resp = session.get(url, timeout=30)
            if resp.status_code == 200:  # pragma: no branch
                return dump_bounded({"ok": True, "data": resp.json()})
            return json.dumps({"ok": False, "error": f"HTTP {resp.status_code}"})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class TlonAgent(BaseChannelAgent):
    """Channel agent with Tlon/Urbit Eyre HTTP tools."""

    def __init__(self) -> None:
        super().__init__("Tlon Agent")
        self._backend = TlonChannelBackend()
        # Held while the stored settings and the backend's ship change, so both name one ship.
        self._setup_lock = threading.Lock()
        self._backend._use_ship(_config.load())

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        return bool(self._backend._ship_url)

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_tlon_auth() -> str:
            """Check if Tlon/Urbit is configured.

            Returns:
                Configuration status or instructions.
            """
            if not agent._backend._ship_url:  # pragma: no branch
                return (
                    "Not configured for Tlon/Urbit. "
                    "Use authenticate_tlon(ship_url=..., code=...) to configure.\n"
                    "You need your ship URL (e.g. http://localhost:8080) and "
                    "the access code from running +code in your Urbit dojo terminal."
                )
            return json.dumps({"ok": True, "ship_url": agent._backend._ship_url})

        def authenticate_tlon(ship_url: str, code: str, ship: str = "") -> str:
            """Configure Tlon/Urbit connection.

            Args:
                ship_url: URL of your Urbit ship (e.g. "http://localhost:8080").
                code: Urbit access code from running +code in the terminal.
                ship: Your ship name (e.g. "~sampel-palnet"). Required for
                    sending pokes/messages.

            Returns:
                Authentication result or error message.
            """
            for val, name in [(ship_url, "ship_url"), (code, "code")]:  # pragma: no branch
                if not val.strip():  # pragma: no branch
                    return f"{name} cannot be empty."
            # The new settings are tried on a session of their own: the
            # backend keeps the ship it has until the new one accepts the code.
            cfg = {
                "ship_url": ship_url.strip().rstrip("/"),
                "code": code.strip(),
                "ship": ship.strip().lstrip("~"),
            }
            session = requests.Session()
            try:
                resp = session.post(
                    f"{cfg['ship_url']}/~/login", data={"password": cfg["code"]}, timeout=10
                )
                if resp.status_code in (200, 204):  # pragma: no branch
                    with agent._setup_lock:
                        _config.save(cfg)
                        agent._backend._use_ship(cfg, session)
                    return json.dumps({"ok": True, "message": "Tlon configured."})
                session.close()
                return json.dumps({"ok": False, "error": f"Login failed: {resp.status_code}"})
            except Exception as e:
                session.close()
                return json.dumps({"ok": False, "error": str(e)})

        def clear_tlon_auth() -> str:
            """Clear the stored Tlon configuration.

            Returns:
                Status message.
            """
            with agent._setup_lock:
                _config.clear()
                agent._backend._use_ship()
            return "Tlon configuration cleared."

        return [check_tlon_auth, authenticate_tlon, clear_tlon_auth]


def main() -> None:
    """Run the TlonAgent from the command line with chat persistence."""
    channel_main(TlonAgent, "kiss-tlon")


if __name__ == "__main__":
    main()

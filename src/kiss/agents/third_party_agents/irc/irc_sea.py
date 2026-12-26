# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""IRC Agent — channel agent with IRC tools.

Connects to IRC servers via the irc library. Stores config in
``$KISS_HOME/third_party_agents/irc/config.json``.

Usage::

    agent = IRCAgent()
    agent.run(prompt_template="Join #general and say hello")
"""

from __future__ import annotations

import codecs
import json
import queue
import socket
import sys
import threading
import time
import weakref
from typing import Any

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._backend_utils import drain_queue_messages
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
)
from kiss.core import guard_proxy
from kiss.core.brand import HOME_DIR
from kiss.core.config import kiss_home

_IRC_DIR = kiss_home() / "third_party_agents" / "irc"
_config = ChannelConfig(
    _IRC_DIR,
    (
        "server",
        "nick",
    ),
)

# The numerics a server refuses a registration with (no or bad nick, nick in use or
# colliding, not registered, bad password, banned): the session cannot be used.
_REGISTRATION_REFUSALS = frozenset({"431", "432", "433", "436", "451", "464", "465"})


class IrcSea(ChannelSea):
    """The ``/irc`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/irc help``."""
        return (
            "Joins IRC channels and sends and reads messages on the IRC server configured in "
            f"~/{HOME_DIR}/third_party_agents/irc/config.json (server, nick, optional "
            "TLS); use it with "
            "`run_agent(agent=\"irc\", task=...)` or the `kiss-irc -t \"<task>\"` CLI "
            "(`kiss-irc --channel <#channel>` polls a channel and answers new messages)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the IRC channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + IRCAgent()._get_tools()


def _use_tls_enabled(cfg: dict[str, str]) -> bool:
    """Return True if the config enables TLS.

    Accepts canonical "true"/"false" as well as legacy "True"/"False"
    values persisted by older versions via ``str(bool)``.
    """
    return cfg.get("use_tls", "").strip().lower() in ("true", "1", "yes")


def _hang_up(sock: socket.socket) -> None:
    """Close *sock* so that a reader waiting on it returns at once."""
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()


class IRCChannelBackend(ToolMethodBackend):
    """Channel backend for IRC via raw socket."""

    def __init__(self) -> None:
        # One connection: its socket, its reader and the nick it registered.
        # The queue holds what the server ``_origin`` (host and port) sent and
        # no poll took yet: a connection to that server again goes on filling
        # it, one to another server starts an empty queue.  ``_lock`` guards
        # replacing them and ``_attempt``, which every connect, sign-in and
        # disconnect raises: only the latest may publish, and a sign-in stores
        # its configuration under it.  It is reentrant because the
        # agent's finalizer disconnects on whichever thread collects the agent.
        self._sock: socket.socket | None = None
        self._message_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._origin: tuple[str, str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._nick: str = ""
        self._attempt = 0
        self._lock = threading.RLock()
        self._connection_info: str = ""

    def connect(self) -> bool:
        """Connect to the IRC server of the stored configuration.

        The connection in place belongs to the configuration it was made
        with and is closed first, so a failed dial never leaves it to
        carry the traffic of the new one.  The new one is dialled and
        registered on a socket of its own and published with its running
        reader, unless a later :meth:`connect`, sign-in or
        :meth:`disconnect` overtook it; the nick follows the
        configuration this call read and is empty when there is none.
        Messages no poll took yet are kept when the configuration names
        the server that sent them, and dropped when it names another
        server or there is none.

        Returns:
            True when the connection is in place and the server kept it
            open for the second it gets to refuse the registration.
        """
        with self._lock:
            cfg = _config.load()
            claim = self._claim(cfg)
        return not self._dial(cfg, *claim)

    def _sign_in(self, cfg: dict[str, str] | None) -> str:
        """Make *cfg* the stored configuration (``None``: none) and connect with it.

        Storing it and overtaking the attempts so far are one step: of
        two sign-ins that overlap, the later one's configuration is the
        stored one and its connection the one kept, and the earlier one
        fails without touching either.

        Returns:
            ``""`` when connected as :meth:`connect` is, else why not.
        """
        with self._lock:
            if cfg is None:
                _config.clear()
            else:
                _config.save(cfg)
                if any(not cfg.get(key) for key in _config.required_keys):
                    cfg = None  # what the stored file loads as
            claim = self._claim(cfg)
        return self._dial(cfg, *claim)

    def _claim(
        self, cfg: dict[str, str] | None
    ) -> tuple[int, queue.Queue[dict[str, Any]], socket.socket | None, threading.Thread | None]:
        """Begin the attempt at a connection made with *cfg*; the caller holds ``_lock``.

        The nick and the queue become those of *cfg* with the claim: they
        are never those of an attempt that was overtaken.

        Returns:
            The number of the attempt, the queue of its messages, and
            the socket and the reader that were in place.
        """
        sock, reader = self._detach()
        self._nick = cfg["nick"] if cfg else ""
        origin = (cfg["server"], cfg.get("port", "6667")) if cfg else None
        if origin != self._origin:
            self._origin, self._message_queue = origin, queue.Queue()
        return self._attempt, self._message_queue, sock, reader

    def _dial(
        self,
        cfg: dict[str, str] | None,
        attempt: int,
        inbox: queue.Queue[dict[str, Any]],
        old_sock: socket.socket | None,
        old_reader: threading.Thread | None,
    ) -> str:
        """Close the connection that was in place and make the one of *attempt* with *cfg*.

        Returns:
            ``""`` when the connection is in place with its reader
            running after the second the server gets to refuse the
            registration; else why not, which is the status as well
            unless a later attempt overtook this one.
        """
        self._retire(old_sock, old_reader)
        if not cfg:  # pragma: no branch
            return self._failed(attempt, "No IRC config found.")
        sock: socket.socket | None = None
        try:
            port = int(cfg.get("port", "6667"))
            # The reader thread only reads this socket; the one connection is
            # made here, and a guest's server is a public address.
            with guard_proxy.guarded_for_guest():
                sock = socket.create_connection((cfg["server"], port), timeout=30)
            if _use_tls_enabled(cfg):
                import ssl

                context = ssl.create_default_context()
                sock = context.wrap_socket(sock, server_hostname=cfg["server"])
            sock.settimeout(1.0)
            # Registered on its own socket, which is published once that is done.
            lines = [
                f"NICK {cfg['nick']}",
                f"USER {cfg['nick']} 0 * :{cfg.get('realname') or cfg['nick']}",
            ]
            if cfg.get("password"):  # pragma: no branch
                lines.insert(0, f"PASS {cfg['password']}")
            for line in lines:
                sock.sendall(f"{line}\r\n".encode("utf-8", errors="replace"))
        except Exception as e:
            if sock is not None:
                sock.close()
            return self._failed(attempt, f"IRC connection failed: {e}")
        reader = threading.Thread(target=self._read_loop, args=(sock, inbox), daemon=True)
        reader.start()
        with self._lock:
            current = attempt == self._attempt
            if current:
                self._sock, self._reader_thread = sock, reader
        if not current:
            _hang_up(sock)
        reader.join(timeout=1.0)
        with self._lock:
            # Still in place: neither the server nor a disconnect or later attempt closed it.
            connected = self._sock is sock and reader.is_alive()
            if connected:
                self._connection_info = f"Connected to {cfg['server']} as {cfg['nick']}"
        if connected:
            return ""
        self._drop(sock)  # a reader that ended before the publication left it in place
        return self._failed(
            attempt,
            f"IRC connection failed: the connection to {cfg['server']} was closed "
            "while it was being set up",
        )

    def _failed(self, attempt: int, error: str) -> str:
        """Make *error* the status unless a later attempt overtook *attempt*; return it."""
        with self._lock:
            if attempt == self._attempt:
                self._connection_info = error
        return error

    def _detach(self) -> tuple[socket.socket | None, threading.Thread | None]:
        """Overtake every attempt so far and take the connection out of place.

        The caller holds ``_lock``.

        Returns:
            The socket and the reader that were in place, for :meth:`_retire`.
        """
        self._attempt += 1
        sock, self._sock = self._sock, None
        reader, self._reader_thread = self._reader_thread, None
        return sock, reader

    def _retire(self, sock: socket.socket | None, reader: threading.Thread | None) -> None:
        """Hang up a connection taken out of place and wait for its reader.

        Called without the lock, which the reader takes as it ends; the
        reader never joins itself (the finalizer may run on its thread).
        """
        if sock is not None:
            _hang_up(sock)
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=5.0)

    def _drop(self, sock: socket.socket) -> None:
        """Close *sock*, whose reader ended; as the connection in place it is given up."""
        with self._lock:
            if self._sock is sock:
                self._sock = None
        sock.close()

    def _send_raw(self, line: str) -> None:
        """Send a raw IRC line, connecting on demand.

        A fresh backend built by this module's SEA ``tools()`` inside
        the kiss-web daemon starts disconnected; the first send
        connects it from the persisted config instead of silently
        dropping the line.

        Args:
            line: The raw IRC protocol line (without CRLF).

        Raises:
            RuntimeError: When there is no connection and connecting
                from the persisted config fails.
        """
        if self._sock is None and not self.connect():
            raise RuntimeError(f"Not connected to IRC: {self._connection_info}")
        sock = self._sock
        if sock is None:
            raise RuntimeError("IRC connection lost")
        sock.sendall(f"{line}\r\n".encode("utf-8", errors="replace"))

    def _read_loop(self, sock: socket.socket, inbox: queue.Queue[dict[str, Any]]) -> None:
        """Background thread reading IRC data from *sock* into *inbox*.

        Reads only its own socket and fills only the queue of its own
        server, until the server hangs up or the socket is closed
        (:meth:`_retire`): the next connection has a reader and a socket
        of its own, and to another server a queue of its own, so neither
        the protocol lines nor the messages of two servers are ever mixed.

        Args:
            sock: The connected socket this reader owns.
            inbox: The queue of the messages received on *sock*.
        """
        buf = ""
        # A character cut in two by a read is decoded once its last byte has arrived.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            try:
                data = sock.recv(4096)
                if not data:  # pragma: no branch
                    break
                buf += decoder.decode(data)
                while "\r\n" in buf:  # pragma: no branch
                    line, buf = buf.split("\r\n", 1)
                    self._handle_line(line, sock, inbox)
            except TimeoutError:
                continue
            except OSError:
                break
        # The server hung up or the read failed: the next send connects again.
        self._drop(sock)

    def _handle_line(
        self, line: str, sock: socket.socket, inbox: queue.Queue[dict[str, Any]]
    ) -> None:
        """Handle a received IRC line.

        PING is answered directly on *sock* — never via
        :meth:`_send_raw`, whose connect-on-demand would call
        :meth:`disconnect` from this reader thread and leak the fresh
        socket it opens.  A refused registration or an ``ERROR`` hangs
        *sock* up: the server will not take what is sent on it, so the
        connect that waits for the reader reports the failure and the
        next send connects again.

        Args:
            line: The raw IRC protocol line (without CRLF).
            sock: The socket the line arrived on.
            inbox: The queue of the messages received on *sock*.
        """
        # [:prefix] command params [:trailing], the fields apart by runs of spaces.
        prefix, _, rest = line.partition(" ") if line.startswith(":") else ("", "", line)
        middle, colon, trailing = rest.partition(" :")
        params = [p for p in middle.split(" ") if p] + ([trailing] if colon else [])
        command = params.pop(0) if params else ""
        if command == "PING":  # pragma: no branch
            pong = f"PONG :{params[-1]}" if params else "PONG"
            sock.sendall(f"{pong}\r\n".encode("utf-8", errors="replace"))
        else:
            # 437 refuses a nick (the registration's) or a channel (a JOIN's).
            channel_prefixes = ("#", "&", "+", "!")
            nick_unavailable = (
                command == "437" and len(params) >= 2 and not params[1].startswith(channel_prefixes)
            )
            if command == "ERROR" or command in _REGISTRATION_REFUSALS or nick_unavailable:
                _hang_up(sock)
            elif len(params) == 2 and command == "PRIVMSG":
                nick = prefix.lstrip(":").split("!")[0]
                target, text = params
                inbox.put(
                    {
                        "ts": str(time.time()),
                        "user": nick,
                        "text": text,
                        "target": target,
                    }
                )

    def join_channel(self, channel_id: str) -> None:
        """Join an IRC channel."""
        self._send_raw(f"JOIN {channel_id}")
        time.sleep(0.5)

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Return buffered messages of the server last connected to."""
        messages = drain_queue_messages(
            self._message_queue,
            limit=limit,
            keep=lambda msg: not channel_id or msg.get("target") == channel_id,
        )
        return messages, oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send an IRC PRIVMSG, connecting on demand.

        Raises:
            RuntimeError: If the backend is not connected and cannot
                connect from the persisted config.
        """
        self._send_raw(f"PRIVMSG {channel_id} :{text}")

    def disconnect(self) -> None:
        """Close the IRC socket and join the reader thread.

        A connection that :meth:`connect` is making meanwhile is closed
        as soon as it is made instead of being published.
        """
        with self._lock:
            detached = self._detach()
        self._retire(*detached)

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Check if message is from the bot."""
        return bool(msg.get("user", "") == self._nick)

    def strip_bot_mention(self, text: str) -> str:
        """Remove bot mention from text."""
        prefix = f"{self._nick}: "
        if text.startswith(prefix):  # pragma: no branch
            return text[len(prefix) :]
        return text

    def connect_irc(
        self,
        server: str,
        port: int = 6667,
        nick: str = "KISSBot",
        realname: str = "KISS Agent",
        password: str = "",
        use_tls: bool = False,
    ) -> str:
        """Connect to an IRC server.

        Args:
            server: IRC server hostname or IP.
            port: Server port. Default: 6667.
            nick: Nickname to use. Default: "KISSBot".
            realname: Real name. Default: "KISS Agent".
            password: Server password. Optional.
            use_tls: Use TLS encryption. Default: False.

        Returns:
            JSON string with ok status.
        """
        try:
            error = self._sign_in(
                {
                    "server": server.strip(),
                    "nick": nick.strip(),
                    "realname": realname.strip(),
                    "port": str(port),
                    "password": password,
                    "use_tls": "true" if use_tls else "false",
                }
            )
            if not error:  # pragma: no branch
                return json.dumps({"ok": True, "message": f"Connected to {server} as {nick}"})
            return json.dumps({"ok": False, "error": error})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def join_irc_channel(self, channel: str) -> str:
        """Join an IRC channel.

        Args:
            channel: Channel name (e.g. "#general").

        Returns:
            JSON string with ok status.
        """
        try:
            self.join_channel(channel)
            return json.dumps({"ok": True, "channel": channel})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def leave_channel(self, channel: str, reason: str = "") -> str:
        """Leave an IRC channel.

        Args:
            channel: Channel name.
            reason: Optional leave reason.

        Returns:
            JSON string with ok status.
        """
        try:
            self._send_raw(f"PART {channel}" + (f" :{reason}" if reason else ""))
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def post_message(self, channel_or_nick: str, text: str) -> str:
        """Send a message to an IRC channel or user.

        Args:
            channel_or_nick: Target channel (e.g. "#general") or nick.
            text: Message text.

        Returns:
            JSON string with ok status.
        """
        try:
            self._send_raw(f"PRIVMSG {channel_or_nick} :{text}")
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_notice(self, channel_or_nick: str, text: str) -> str:
        """Send a NOTICE to an IRC channel or user.

        Args:
            channel_or_nick: Target channel or nick.
            text: Notice text.

        Returns:
            JSON string with ok status.
        """
        try:
            self._send_raw(f"NOTICE {channel_or_nick} :{text}")
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def set_topic(self, channel: str, topic: str) -> str:
        """Set the topic of an IRC channel.

        Args:
            channel: Channel name.
            topic: New topic text.

        Returns:
            JSON string with ok status.
        """
        try:
            self._send_raw(f"TOPIC {channel} :{topic}")
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def kick_user(self, channel: str, nick: str, reason: str = "") -> str:
        """Kick a user from an IRC channel.

        Args:
            channel: Channel name.
            nick: Nickname to kick.
            reason: Optional kick reason.

        Returns:
            JSON string with ok status.
        """
        try:
            self._send_raw(f"KICK {channel} {nick}" + (f" :{reason}" if reason else ""))
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def identify_nickserv(self, password: str) -> str:
        """Identify to NickServ.

        Args:
            password: NickServ password.

        Returns:
            JSON string with ok status.
        """
        try:
            self._send_raw(f"PRIVMSG NickServ :IDENTIFY {password}")
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class IRCAgent(BaseChannelAgent):
    """Channel agent with IRC tools."""

    def __init__(self) -> None:
        super().__init__("IRC Agent")
        self._backend = IRCChannelBackend()
        # The reader thread keeps a connected backend alive, so the connection
        # ends with the agent that owns the tools: a task that drops them
        # leaves no socket or reader behind in the daemon.
        # typeshed gives ``finalize`` empty ``__slots__``; ``atexit`` is a settable property.
        weakref.finalize(self, self._backend.disconnect).atexit = False  # type: ignore[misc]
        cfg = _config.load()
        if cfg:  # pragma: no branch
            self._backend._nick = cfg.get("nick", "")

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        return bool(self._backend._nick)

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_irc_auth() -> str:
            """Check if IRC is configured and connected.

            Returns:
                Connection status or instructions.
            """
            if not agent._backend._nick:  # pragma: no branch
                return (
                    "Not configured for IRC. "
                    "Use authenticate_irc(server=..., nick=...) to configure and connect.\n"
                    "Example: authenticate_irc(server='irc.libera.chat', nick='MyBot', "
                    "port=6697, use_tls=True)"
                )
            return json.dumps(
                {
                    "ok": True,
                    "nick": agent._backend._nick,
                    "connected": agent._backend._sock is not None,
                }
            )

        def authenticate_irc(
            server: str,
            nick: str,
            port: int = 6667,
            password: str = "",
            use_tls: bool = False,
        ) -> str:
            """Configure and connect to an IRC server.

            Args:
                server: IRC server hostname.
                nick: Nickname to use.
                port: Server port. Default: 6667.
                password: Server password. Optional.
                use_tls: Use TLS. Default: False.

            Returns:
                Connection result or error message.
            """
            for val, name in [(server, "server"), (nick, "nick")]:  # pragma: no branch
                if not val.strip():  # pragma: no branch
                    return f"{name} cannot be empty."
            error = agent._backend._sign_in(
                {
                    "server": server.strip(),
                    "nick": nick.strip(),
                    "port": str(port),
                    "password": password,
                    "use_tls": "true" if use_tls else "false",
                }
            )
            if not error:  # pragma: no branch
                return json.dumps({"ok": True, "message": f"Connected to {server} as {nick}"})
            return json.dumps({"ok": False, "error": error})

        def clear_irc_auth() -> str:
            """Clear the stored IRC configuration.

            Returns:
                Status message.
            """
            # Hangs up and forgets the nick with the configuration, as one step
            # that a sign-in made meanwhile comes before or after.
            agent._backend._sign_in(None)
            return "IRC configuration cleared."

        return [check_irc_auth, authenticate_irc, clear_irc_auth]


def _make_backend() -> IRCChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = IRCChannelBackend()
    cfg = _config.load()
    if not cfg:  # pragma: no branch
        print("Not configured. Run: kiss-irc -t 'authenticate'")
        sys.exit(1)
    backend._nick = cfg["nick"]
    return backend


def main() -> None:
    """Run the IRCAgent from the command line with chat persistence."""
    channel_main(
        IRCAgent,
        "kiss-irc",
        channel_name="IRC",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()

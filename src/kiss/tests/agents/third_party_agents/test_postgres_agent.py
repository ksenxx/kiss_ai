# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the PostgreSQL channel agent.

Runs against a REAL PostgreSQL server in Docker — no mocks, patches,
or fakes.  The Docker-backed tests are skipped at collection time unless a
Docker daemon answers a ping AND the ``docker`` CLI the fixture shells out
to is on PATH; the no-server tests always run.

State is isolated per test: ``isolated_kiss_home`` points ``KISS_HOME`` at a
fresh temporary directory and the config paths resolve ``$KISS_HOME`` lazily.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import socket
import socketserver
import stat
import struct
import subprocess
import sys
import threading
import uuid
from functools import partial
from typing import Any

import psycopg
import pytest

from kiss.agents.third_party_agents.postgres.postgres_sea import (
    _MAX_CELL_CHARS,
    PostgresAgent,
    PostgresChannelBackend,
    _config,
)
from kiss.core.stop_signal import set_thread_stop_event
from kiss.tests.agents.sorcar.docker_test_containers import is_docker_available
from kiss.tests.agents.third_party_agents.muse_test_utils import tools_by_name, wait_until


@pytest.fixture(autouse=True, scope="module")
def _no_libpq_environment() -> Any:
    """Hide the developer's ``PG*`` settings: libpq would apply them to every test URI.

    Module-scoped, so the class-scoped live server's readiness check runs without them too.
    """
    with pytest.MonkeyPatch.context() as patch:
        for option in psycopg.pq.Conninfo.get_defaults():
            if option.envvar:
                patch.delenv(option.envvar.decode(), raising=False)
        yield


def _reject_constant(name: str) -> None:
    """Fail on the bare ``NaN``/``Infinity`` words, which strict JSON does not have."""
    raise ValueError(f"not JSON: {name}")


def _run_stoppable(out: list[str], stop: threading.Event | None, tool: Any, *args: Any) -> None:
    """Run *tool* on this thread as a task bound to *stop* would; append its result to *out*."""
    set_thread_stop_event(stop)
    out.append(tool(*args))


# A syntactically valid URI for tests that must never open a connection.
_UNUSED_URI = "postgresql://user:x@127.0.0.1:5432/db"


# The live fixture drives the container through the ``docker`` CLI, so a
# reachable daemon alone (what the SDK probe checks) is not enough.
_DOCKER_OK = is_docker_available() and shutil.which("docker") is not None


def _refused_uri(port: int) -> str:
    """A URI on the test's ``refusing_port``: every connect fails at once."""
    return f"postgresql://user:x@127.0.0.1:{port}/db"


def _backend(uri: str, read_only: bool) -> PostgresChannelBackend:
    """Build a backend pointed at *uri* in the given access mode."""
    b = PostgresChannelBackend()
    b._database_uri = uri
    b._read_only = read_only
    return b


def test_check_auth_unauthenticated_message() -> None:
    """check_postgres_auth explains how to configure when unauthenticated.

    The fresh-agent auth-trio contract itself is pinned for every channel
    by test_base_channel_agent.py.
    """
    agent = PostgresAgent()
    assert agent.name == "PostgreSQL Agent"
    tools = tools_by_name(agent)
    msg = tools["check_postgres_auth"]()
    assert "authenticate_postgres" in msg
    assert "postgresql://" in msg


def test_authenticate_rejects_empty_uri() -> None:
    """authenticate_postgres refuses an empty or whitespace URI."""
    agent = PostgresAgent()
    tools = tools_by_name(agent)
    assert "cannot be empty" in tools["authenticate_postgres"]("")
    assert "cannot be empty" in tools["authenticate_postgres"]("   ")
    assert not _config.path.exists()


def test_authenticate_unreachable_saves_nothing(refusing_port: int) -> None:
    """An unreachable database yields ok:false and persists no config."""
    agent = PostgresAgent()
    tools = tools_by_name(agent)
    result = json.loads(tools["authenticate_postgres"](_refused_uri(refusing_port)))
    assert result["ok"] is False
    assert "Connection failed" in result["error"]
    assert not _config.path.exists()
    assert agent._is_authenticated() is False


def test_persisted_config_loaded_by_new_agent() -> None:
    """A new agent picks up a persisted config (written 0600)."""
    _config.save({"database_uri": _UNUSED_URI, "read_only": "false"})
    if sys.platform != "win32":
        assert stat.S_IMODE(_config.path.stat().st_mode) == 0o600
    agent = PostgresAgent()
    assert agent._is_authenticated() is True
    assert agent._backend._database_uri == _UNUSED_URI
    assert agent._backend._read_only is False
    names = {t.__name__ for t in agent._get_tools()}
    assert {
        "pg_query",
        "pg_execute",
        "pg_list_schemas",
        "pg_list_tables",
        "pg_describe_table",
        "pg_list_indexes",
        "pg_explain",
    } <= names

    tools = tools_by_name(agent)
    cleared = tools["clear_postgres_auth"]()
    assert "cleared" in cleared.lower()
    assert not _config.path.exists()
    assert agent._is_authenticated() is False
    assert agent._backend._read_only is True
    assert len(agent._get_tools()) == 4  # the auth trio and use_my_chrome


def test_read_only_defaults_to_true_when_key_missing() -> None:
    """A config without the read_only key loads as read-only."""
    _config.save({"database_uri": _UNUSED_URI})
    agent = PostgresAgent()
    assert agent._backend._read_only is True


def test_pg_execute_read_only_refusal_without_connecting() -> None:
    """In read-only mode pg_execute refuses BEFORE any connection attempt.

    A connection attempt would produce a connection error — the exact
    'read-only mode' message proves no connection was tried.
    """
    b = _backend(_UNUSED_URI, read_only=True)
    result = json.loads(b.pg_execute("INSERT INTO t VALUES (1)"))
    assert result == {"ok": False, "error": "Postgres agent is in read-only mode"}


def test_pg_explain_analyze_refused_in_read_only() -> None:
    """pg_explain(analyze=True) is refused in read-only mode without connecting."""
    b = _backend(_UNUSED_URI, read_only=True)
    result = json.loads(b.pg_explain("SELECT 1", analyze=True))
    assert result["ok"] is False
    assert "read-only" in result["error"]
    assert "Connection" not in result["error"]


def test_params_json_validation_errors() -> None:
    """Malformed or non-array params_json yields ok:false before connecting."""
    b = _backend(_UNUSED_URI, read_only=False)
    result = json.loads(b.pg_query("SELECT %s", "{not json"))
    assert result["ok"] is False
    assert "not valid JSON" in result["error"]
    result = json.loads(b.pg_query("SELECT %s", '{"a": 1}'))
    assert result == {"ok": False, "error": "params_json must be a JSON array"}
    result = json.loads(b.pg_execute("INSERT INTO t VALUES (%s)", "not json"))
    assert result["ok"] is False
    assert "not valid JSON" in result["error"]
    result = json.loads(b.pg_execute("INSERT INTO t VALUES (%s)", "42"))
    assert result == {"ok": False, "error": "params_json must be a JSON array"}


def test_every_tool_returns_ok_false_when_unreachable(refusing_port: int) -> None:
    """Every tool returns ok:false against an unreachable server — never raises."""
    b = _backend(_refused_uri(refusing_port), read_only=False)
    for call in (
        lambda: b.pg_query("SELECT 1"),
        lambda: b.pg_execute("CREATE TABLE t (x int)"),
        lambda: b.pg_list_schemas(),
        lambda: b.pg_list_tables(),
        lambda: b.pg_describe_table("t"),
        lambda: b.pg_list_indexes("t"),
        lambda: b.pg_explain("SELECT 1"),
    ):
        result = json.loads(call())
        assert result["ok"] is False
        assert result["error"]


class _SilentServer(socketserver.ThreadingTCPServer):
    """Serves :class:`_SilentPostgres`; keeps its peers and counts the statements sent."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _SilentPostgres)
        self.peers: list[socket.socket] = []
        self.statements = 0
        self.asked = threading.Event()  # set as the first statement arrives

    def hang_up(self) -> None:
        """Stop serving and end every connection, so no handler or client waits on after."""
        self.shutdown()
        for peer in self.peers:
            with contextlib.suppress(OSError):
                peer.shutdown(socket.SHUT_RDWR)


class _SilentPostgres(socketserver.BaseRequestHandler):
    """Sign a client in as PostgreSQL does, then answer nothing: no statement, no cancel request."""

    def handle(self) -> None:
        """Serve one connection until the client ends it, or the server hangs up on it."""
        server = self.server
        assert isinstance(server, _SilentServer)
        conn: socket.socket = self.request
        server.peers.append(conn)
        with contextlib.suppress(OSError):
            self._serve(server, conn)

    @staticmethod
    def _serve(server: _SilentServer, conn: socket.socket) -> None:
        """Answer the startup of *conn*, then note each statement and answer none."""
        length = code = 0
        while len(head := conn.recv(8, socket.MSG_WAITALL)) == 8:
            length, code = struct.unpack("!II", head)
            if code not in (80877103, 80877104):  # a request for TLS or GSS encryption
                break
            conn.sendall(b"N")  # not offered: the client goes on in the clear
        if code == 196608:  # the startup of a session, protocol 3.0 (a cancel request has its own)
            conn.recv(length - 8, socket.MSG_WAITALL)
            signed_in = b"R" + struct.pack("!II", 8, 0) + b"K" + struct.pack("!III", 12, 1, 1)
            conn.sendall(signed_in + b"Z" + struct.pack("!I", 5) + b"I")
            while len(head := conn.recv(5, socket.MSG_WAITALL)) == 5:  # a type, then a length
                kind, length = head[:1], struct.unpack("!I", head[1:])[0]
                if length > 4:
                    conn.recv(length - 4, socket.MSG_WAITALL)
                if kind in (b"Q", b"P"):  # a simple query, or the parse of an extended one
                    server.statements += 1
                    server.asked.set()
        while conn.recv(4096):
            pass


def test_stop_ends_a_statement_the_server_never_answers() -> None:
    """A Stop ends the wait for a server that answers neither the statement nor its cancel."""
    with _SilentServer() as server:
        serving = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        serving.start()
        b = _backend(f"postgresql://u:p@127.0.0.1:{server.server_address[1]}/db", False)
        stop = threading.Event()
        out: list[str] = []
        waiter = threading.Thread(
            target=_run_stoppable, args=(out, stop, b.pg_execute, "SELECT 1"), daemon=True
        )
        try:
            waiter.start()
            assert server.asked.wait(30)  # the statement is sent: it waits for the server
            stop.set()
            waiter.join(15.0)
            assert not waiter.is_alive() and json.loads(out[0])["ok"] is False
            # The next statement begins with the task stopped already: it is not sent.
            late: list[str] = []
            stopped = threading.Thread(
                target=_run_stoppable, args=(late, stop, b.pg_query, "SELECT 2"), daemon=True
            )
            stopped.start()
            stopped.join(15.0)
            assert "not sent" in json.loads(late[0])["error"]
            assert server.statements == 1
        finally:
            stop.set()
            server.hang_up()
            waiter.join(15.0)
            serving.join(15.0)


def _waits_on(holder: psycopg.Connection[Any]) -> bool:
    """True while another session waits for a lock that *holder*'s session holds.

    *holder* is inside its open transaction, which caches the activity
    statistics it first read: the snapshot is cleared so each probe sees
    the sessions as they are now.
    """
    holder.execute("SELECT pg_stat_clear_snapshot()")
    row = holder.execute(
        "SELECT count(*) FROM pg_stat_activity WHERE pg_backend_pid() = ANY(pg_blocking_pids(pid))"
    ).fetchone()
    return row is not None and row[0] > 0


def _pg_ready(uri: str) -> bool:
    """True once the server at *uri* signs a client in and is ready for its queries."""
    try:
        # A connection is made only once the server has signed the client in and is ready
        # for a query; the connect's timeout bounds every wait for the server on the way.
        with psycopg.connect(uri, connect_timeout=3):
            pass
    except psycopg.OperationalError:
        return False
    return True


class _RelayServer(socketserver.ThreadingTCPServer):
    """Passes connections on to the PostgreSQL server at ``upstream``; counts what it sends."""

    daemon_threads = True

    def __init__(self, upstream: tuple[str, int]) -> None:
        super().__init__(("127.0.0.1", 0), _Relay)
        self.upstream = upstream
        self.received = 0


class _Relay(socketserver.BaseRequestHandler):
    """One connection of a :class:`_RelayServer`."""

    def handle(self) -> None:
        """Copy both ways until either side ends; add the server's bytes to the count."""
        relay = self.server
        assert isinstance(relay, _RelayServer)
        client: socket.socket = self.request
        with socket.create_connection(relay.upstream, timeout=30) as upstream:
            upstream.settimeout(None)
            asked = threading.Thread(target=_copy, args=(client, upstream), daemon=True)
            asked.start()
            while data := upstream.recv(65536):
                relay.received += len(data)
                client.sendall(data)
            asked.join(10)


def _copy(source: socket.socket, sink: socket.socket) -> None:
    """Send what *source* gives to *sink*; when it ends, or either breaks, end *sink*'s input."""
    try:
        while data := source.recv(65536):
            sink.sendall(data)
    except OSError:
        pass
    with contextlib.suppress(OSError):
        sink.shutdown(socket.SHUT_RDWR)


@pytest.mark.skipif(not _DOCKER_OK, reason="docker daemon or docker CLI not available")
class TestPostgresLive:
    """End-to-end tests against a real PostgreSQL 17 server in Docker."""

    @pytest.fixture(scope="class")
    def pg_uri(self):
        """Start a disposable PostgreSQL container; yield its connection URI."""
        image = "postgres:17-alpine"
        cached = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            timeout=60,
            check=False,
        )
        if cached.returncode != 0:
            # Only contact the registry when the image is absent; without
            # outbound network (or a rate-limited Hub) skip instead of
            # erroring every live test after a 900 s wait.
            pulled = subprocess.run(
                ["docker", "pull", image],
                capture_output=True,
                text=True,
                timeout=900,
                check=False,
            )
            if pulled.returncode != 0:
                pytest.skip(f"cannot pull {image}: {pulled.stderr.strip()[-200:]}")
        # Pre-generate the container name so cleanup can target it even if
        # `docker run` times out after the daemon has created the container,
        # and let Docker pick the host port (`::5432`) to avoid the
        # reserve/close/re-bind port race.
        name = f"kiss-pg-test-{uuid.uuid4().hex}"
        try:
            subprocess.run(
                [
                    "docker",
                    "run",
                    "-d",
                    "--rm",
                    "--name",
                    name,
                    "-e",
                    "POSTGRES_PASSWORD=kisstest",
                    "-p",
                    "127.0.0.1::5432",
                    image,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            mapping = subprocess.run(
                ["docker", "port", name, "5432"],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            ).stdout.strip()
            port = int(mapping.splitlines()[0].rsplit(":", 1)[1])
            uri = f"postgresql://postgres:kisstest@127.0.0.1:{port}/postgres"
            assert wait_until(partial(_pg_ready, uri), timeout=120), f"{name} never became ready"
            yield uri
        finally:
            subprocess.run(
                ["docker", "rm", "-f", name],
                capture_output=True,
                timeout=60,
                check=False,
            )

    def test_authenticate_against_live_server_persists(self, pg_uri: str) -> None:
        """authenticate_postgres verifies SELECT 1 and persists the config."""
        agent = PostgresAgent()
        tools = tools_by_name(agent)
        result = json.loads(tools["authenticate_postgres"](pg_uri, False))
        assert result["ok"] is True
        assert "read-write" in result["message"]
        saved = json.loads(_config.path.read_text(encoding="utf-8"))
        assert saved == {"database_uri": pg_uri, "read_only": "false"}
        tools = tools_by_name(agent)
        checked = json.loads(tools["check_postgres_auth"]())
        assert checked == {"ok": True, "read_only": False}

    def test_authenticate_save_failure_returns_error(self, pg_uri: str) -> None:
        """A failed config save yields ok:false and leaves the agent unconfigured.

        A regular file pre-created at the config *directory* path makes
        ``_config.save``'s mkdir fail, so the never-raise contract of the
        authenticate tool is exercised end to end against the live server.
        """
        config_dir = _config.path.parent
        config_dir.parent.mkdir(parents=True, exist_ok=True)
        config_dir.write_text("blocker", encoding="utf-8")
        try:
            agent = PostgresAgent()
            tools = tools_by_name(agent)
            result = json.loads(tools["authenticate_postgres"](pg_uri, False))
            assert result["ok"] is False
            assert "could not save config" in result["error"]
            assert agent._backend._database_uri == ""
            assert agent._backend._read_only is True
            assert agent._is_authenticated() is False
        finally:
            config_dir.unlink()

    def test_execute_create_and_insert_with_params(self, pg_uri: str) -> None:
        """pg_execute runs DDL and parameterized inserts in read-write mode."""
        b = _backend(pg_uri, read_only=False)
        result = json.loads(b.pg_execute("CREATE TABLE live_users (id int PRIMARY KEY, name text)"))
        assert result == {"ok": True, "row_count": -1}
        result = json.loads(b.pg_execute("INSERT INTO live_users VALUES (%s, %s)", '[1, "alice"]'))
        assert result == {"ok": True, "row_count": 1}
        result = json.loads(b.pg_query("SELECT name FROM live_users WHERE id = %s", "[1]"))
        assert result["rows"] == [["alice"]]

    def test_query_columns_rows_and_max_rows_truncation(self, pg_uri: str) -> None:
        """pg_query returns columns/rows and respects max_rows truncation."""
        b = _backend(pg_uri, read_only=False)
        assert json.loads(b.pg_execute("CREATE TABLE live_nums (n int)"))["ok"] is True
        assert (
            json.loads(b.pg_execute("INSERT INTO live_nums SELECT generate_series(1, 5)"))[
                "row_count"
            ]
            == 5
        )
        result = json.loads(b.pg_query("SELECT n FROM live_nums ORDER BY n", max_rows=3))
        assert result["ok"] is True
        assert result["columns"] == ["n"]
        assert result["rows"] == [[1], [2], [3]]
        assert result["row_count"] == 3
        assert result["truncated"] is True
        result = json.loads(b.pg_query("SELECT n FROM live_nums ORDER BY n"))
        assert result["row_count"] == 5
        assert result["truncated"] is False

    def test_read_only_guc_blocks_writes_server_side(self, pg_uri: str) -> None:
        """In read-only mode the SERVER rejects an INSERT sent via pg_query."""
        rw = _backend(pg_uri, read_only=False)
        assert json.loads(rw.pg_execute("CREATE TABLE live_ro (x int)"))["ok"] is True
        ro = _backend(pg_uri, read_only=True)
        result = json.loads(ro.pg_query("INSERT INTO live_ro VALUES (1)"))
        assert result["ok"] is False
        assert "read-only transaction" in result["error"]
        # Reads still work in read-only mode.
        result = json.loads(ro.pg_query("SELECT count(*) FROM live_ro"))
        assert result["ok"] is True
        assert result["rows"] == [[0]]

    def test_read_only_multi_statement_bypass_blocked(self, pg_uri: str) -> None:
        """A multi-statement 'BEGIN READ WRITE; ...' cannot bypass read-only mode.

        The extended query protocol (prepare=True) makes the server
        reject multi-statement strings, so the write never happens.
        """
        ro = _backend(pg_uri, read_only=True)
        result = json.loads(
            ro.pg_query(
                "BEGIN READ WRITE; CREATE TABLE ro_bypass(x int); "
                "INSERT INTO ro_bypass VALUES (1); COMMIT"
            )
        )
        assert result["ok"] is False
        assert "multiple commands" in result["error"]
        # A separate read-write connection confirms the table was never created.
        rw = _backend(pg_uri, read_only=False)
        check = json.loads(rw.pg_query("SELECT to_regclass('public.ro_bypass')"))
        assert check["ok"] is True
        assert check["rows"] == [[None]]

    def test_explain_rejects_multi_statement_in_both_modes(self, pg_uri: str) -> None:
        """pg_explain never executes an appended second statement."""
        for read_only in (True, False):
            b = _backend(pg_uri, read_only=read_only)
            result = json.loads(b.pg_explain("SELECT 1; CREATE TABLE explain_rw(x int)"))
            assert result["ok"] is False, f"read_only={read_only}"
            assert "multiple commands" in result["error"]
        rw = _backend(pg_uri, read_only=False)
        check = json.loads(rw.pg_query("SELECT to_regclass('public.explain_rw')"))
        assert check["ok"] is True
        assert check["rows"] == [[None]]

    def test_max_rows_clamped_to_valid_range(self, pg_uri: str) -> None:
        """max_rows of 0/negative behaves as 1; huge values clamp to 10000 rows of valid JSON."""
        b = _backend(pg_uri, read_only=False)
        assert json.loads(b.pg_execute("CREATE TABLE live_clamp (n int)"))["ok"] is True
        assert (
            json.loads(b.pg_execute("INSERT INTO live_clamp SELECT generate_series(1, 10001)"))[
                "row_count"
            ]
            == 10001
        )
        for bad in (0, -5):
            result = json.loads(b.pg_query("SELECT n FROM live_clamp ORDER BY n", max_rows=bad))
            assert result["ok"] is True, f"max_rows={bad}"
            assert result["rows"] == [[1]]
            assert result["row_count"] == 1
            assert result["truncated"] is True
        # The upper clamp returns 10,000 of the 10,001 rows as one complete
        # JSON document (no clipped text), and reports the cut.
        result = json.loads(b.pg_query("SELECT n FROM live_clamp ORDER BY n", max_rows=10**9))
        assert result["ok"] is True
        assert result["row_count"] == 10000
        assert result["rows"][-1] == [10000]
        assert result["truncated"] is True
        result = json.loads(
            b.pg_query("SELECT n FROM live_clamp WHERE n <= 5 ORDER BY n", max_rows=10**9)
        )
        assert result["row_count"] == 5
        assert result["truncated"] is False

    def test_wide_cell_is_cut_and_reported(self, pg_uri: str) -> None:
        """A text cell past the per-cell cap is cut; the result stays valid JSON and says so."""
        b = _backend(pg_uri, read_only=True)
        result = json.loads(b.pg_query("SELECT repeat('x', 20000) AS wide, 7 AS n"))
        assert result["ok"] is True
        assert result["columns"] == ["wide", "n"]
        [[wide, n]] = result["rows"]
        assert wide == "x" * _MAX_CELL_CHARS
        assert n == 7
        assert result["row_count"] == 1
        assert result["truncated"] is True
        # A cell exactly at the cap is returned whole and nothing is reported cut.
        result = json.loads(b.pg_query("SELECT repeat('y', %s)", json.dumps([_MAX_CELL_CHARS])))
        assert result["rows"] == [["y" * _MAX_CELL_CHARS]]
        assert result["truncated"] is False

    def test_statement_timeout_cancels_long_query(self, pg_uri: str) -> None:
        """A lowered _statement_timeout_ms cancels a pg_sleep server-side."""
        b = _backend(pg_uri, read_only=True)
        b._statement_timeout_ms = 200
        result = json.loads(b.pg_query("SELECT pg_sleep(2)"))
        # The server's own cancel message proves the timeout fired; a
        # wall-clock bound would only measure Docker connect latency.
        assert result["ok"] is False
        assert "statement timeout" in result["error"] or "canceling statement" in result["error"]

    def test_lock_wait_is_bounded_and_stop_cancels_a_statement(self, pg_uri: str) -> None:
        """A lock held by another session fails a write at the lock timeout; Stop ends a wait."""
        b = _backend(pg_uri, read_only=False)
        assert json.loads(b.pg_execute("CREATE TABLE live_locked (id int PRIMARY KEY, v int)"))[
            "ok"
        ]
        assert json.loads(b.pg_execute("INSERT INTO live_locked VALUES (1, 0)"))["ok"]
        update = "UPDATE live_locked SET v = 2 WHERE id = 1"
        timed_out: list[str] = []
        stopped: list[str] = []
        stop = threading.Event()
        read_stop = threading.Event()
        reader = _backend(pg_uri, read_only=True)
        reader._lock_timeout_ms = 0
        read: list[str] = []
        waiter = threading.Thread(
            target=_run_stoppable, args=(stopped, stop, b.pg_execute, update), daemon=True
        )
        querying = threading.Thread(
            target=_run_stoppable,
            args=(read, read_stop, reader.pg_query, "SELECT v FROM live_locked"),
            daemon=True,
        )
        try:
            with psycopg.connect(pg_uri, connect_timeout=10) as holder:
                holder.execute("UPDATE live_locked SET v = 1 WHERE id = 1")  # holds the row lock
                b._lock_timeout_ms = 300
                blocked = threading.Thread(
                    target=_run_stoppable,
                    args=(timed_out, None, b.pg_execute, update),
                    daemon=True,
                )
                blocked.start()
                blocked.join(15.0)
                assert not blocked.is_alive()
                # With no limit on the wait, the task's Stop still ends it.
                b._lock_timeout_ms = 0
                waiter.start()
                assert wait_until(partial(_waits_on, holder), 30.0)  # it waits for the lock
                stop.set()
                waiter.join(15.0)
                assert not waiter.is_alive()
                # A read-only query waits for a table lock as its cursor is declared.  Stopped
                # there, it is over: it is not run once more as a plain statement, which waits
                # again.
                holder.execute("LOCK TABLE live_locked IN ACCESS EXCLUSIVE MODE")
                querying.start()
                assert wait_until(partial(_waits_on, holder), 30.0)
                read_stop.set()
                querying.join(15.0)
                assert not querying.is_alive()
                holder.rollback()
        finally:  # the holder's locks are gone with it; a Stop ends what still waits
            stop.set()
            read_stop.set()
            for worker in (waiter, querying):
                if worker.ident is not None:
                    worker.join(15.0)
        assert "lock timeout" in json.loads(timed_out[0])["error"]
        assert "canceling statement" in json.loads(stopped[0])["error"]
        assert "canceling statement" in json.loads(read[0])["error"]
        # A statement that is no cursor's query still runs, directly.
        assert json.loads(reader.pg_query("SHOW lock_timeout"))["rows"] == [["0"]]
        assert json.loads(b.pg_query("SELECT v FROM live_locked"))["rows"] == [[0]]

    def test_nonfinite_floats_are_strict_json(self, pg_uri: str) -> None:
        """NaN and the infinities of float8, also inside an array, arrive as strings."""
        b = _backend(pg_uri, read_only=True)
        out = b.pg_query(
            "SELECT 'NaN'::float8, 'Infinity'::float8, '-Infinity'::float8, "
            "ARRAY['NaN'::float8, 1.5], 2.5::float8"
        )
        result = json.loads(out, parse_constant=_reject_constant)
        assert result["rows"] == [["NaN", "Infinity", "-Infinity", ["NaN", 1.5], 2.5]]
        assert result["truncated"] is False

    def test_read_only_query_computes_only_the_rows_it_returns(self, pg_uri: str) -> None:
        """A capped read stops the server after max_rows + 1 rows instead of receiving them all."""
        b = _backend(pg_uri, read_only=True)
        # Row 20 divides by zero: the result computed whole fails, its first rows do not.
        sql = "SELECT 10 / (20 - g) AS q FROM generate_series(1, 100) AS g"
        result = json.loads(b.pg_query(sql, max_rows=5))
        assert result["ok"] is True and result["truncated"] is True
        assert result["columns"] == ["q"] and len(result["rows"]) == 5
        assert "division by zero" in json.loads(b.pg_query(sql, max_rows=50))["error"]
        # An empty result keeps its column names; a statement that is no query runs as before.
        empty = json.loads(b.pg_query("SELECT 1 AS a, 2 AS b WHERE %s", "[false]"))
        assert empty["columns"] == ["a", "b"] and empty["rows"] == [] and not empty["truncated"]
        shown = json.loads(b.pg_query("SHOW default_transaction_read_only"))
        assert shown["rows"] == [["on"]]

    def test_read_write_query_runs_whole_and_is_sent_only_the_rows_it_returns(
        self, pg_uri: str
    ) -> None:
        """A capped query on a read-write connection runs whole and is sent max_rows + 1 rows.

        The statement may write (each row here takes a number of a
        sequence), so the server runs it to its end; all its rows were
        sent as well, and held by the client until the cut (A5-32).
        What the server sends is counted on its way.  The fetch and the
        run to the end share the statement's time limit.
        """
        rw = _backend(pg_uri, read_only=False)
        assert json.loads(rw.pg_execute("CREATE SEQUENCE taken"))["ok"] is True
        port = int(pg_uri.rsplit(":", 1)[1].split("/")[0])
        sql = "SELECT nextval('taken') AS n, repeat('x', 1000) FROM generate_series(1, 3000)"
        with _RelayServer(("127.0.0.1", port)) as relay:
            threading.Thread(target=relay.serve_forever, args=(0.05,), daemon=True).start()
            try:
                through = pg_uri.replace(f":{port}/", f":{relay.server_address[1]}/")
                result = json.loads(_backend(through, read_only=False).pg_query(sql, max_rows=2))
            finally:
                relay.shutdown()
        assert result["ok"] is True and result["truncated"] is True
        assert [row[0] for row in result["rows"]] == [1, 2]
        assert json.loads(rw.pg_query("SELECT last_value FROM taken"))["rows"] == [[3000]]
        assert relay.received < 100_000, "the rows past the cap were sent"  # 3 MB of them

        # 4 rows of 0.5 s under a limit of 1.5 s: the fetch of two is within it, the whole is not.
        slow_sql = "SELECT pg_sleep(0.5) FROM generate_series(1, 4)"
        rw._statement_timeout_ms = 1500
        slow = json.loads(rw.pg_query(slow_sql, max_rows=1))
        assert slow["ok"] is False and "statement timeout" in slow["error"]
        rw._statement_timeout_ms = 0  # no limit: the same statement runs to its end
        assert json.loads(rw.pg_query(slow_sql, max_rows=1))["truncated"] is True

    def test_query_that_fails_as_its_rows_are_fetched_runs_once(self, pg_uri: str) -> None:
        """An error that a declared cursor's query raises is the query's: it is not run again.

        The function notes each call in a file of the server and fails
        with the SQLSTATE of an unsupported feature, the one that a
        statement which cannot be a cursor's query is refused with.
        """
        rw = _backend(pg_uri, read_only=False)
        created = rw.pg_execute(
            "CREATE FUNCTION fails_when_fetched() RETURNS int LANGUAGE plpgsql AS $$ BEGIN "
            "COPY (SELECT 1) TO PROGRAM 'echo call >> /tmp/kiss_fetch_calls'; "
            "RAISE EXCEPTION 'not while fetching' USING ERRCODE = 'feature_not_supported'; END $$"
        )
        assert json.loads(created)["ok"] is True
        failed = json.loads(_backend(pg_uri, True).pg_query("SELECT fails_when_fetched()"))
        assert failed["ok"] is False and "not while fetching" in failed["error"]
        calls = json.loads(rw.pg_query("SELECT pg_read_file('/tmp/kiss_fetch_calls')"))
        assert calls["rows"] == [["call\n"]]

    def test_statement_of_a_task_stopped_already_is_not_sent(self, pg_uri: str) -> None:
        """A task that was stopped before its statement was sent changes nothing on the server."""
        b = _backend(pg_uri, read_only=False)
        assert json.loads(b.pg_execute("CREATE TABLE never_written (v int)"))["ok"] is True
        stop = threading.Event()
        stop.set()
        writes = (
            (b.pg_execute, "INSERT INTO never_written VALUES (1)"),
            (b.pg_query, "INSERT INTO never_written VALUES (2) RETURNING v"),
        )
        for tool, sql in writes:
            out: list[str] = []
            stopped = threading.Thread(target=_run_stoppable, args=(out, stop, tool, sql))
            stopped.start()
            stopped.join(30)
            assert "task was stopped" in json.loads(out[0]).get("error", "")
        assert json.loads(b.pg_query("SELECT count(*) FROM never_written"))["rows"] == [[0]]

    def test_describe_table_happy_and_not_found(self, pg_uri: str) -> None:
        """pg_describe_table lists columns and reports missing tables."""
        b = _backend(pg_uri, read_only=False)
        assert (
            json.loads(
                b.pg_execute("CREATE TABLE live_desc (id serial PRIMARY KEY, note text NOT NULL)")
            )["ok"]
            is True
        )
        result = json.loads(b.pg_describe_table("live_desc"))
        assert result["ok"] is True
        by_name = {c["name"]: c for c in result["columns"]}
        assert by_name["id"]["data_type"] == "integer"
        assert by_name["id"]["is_nullable"] == "NO"
        assert "nextval" in by_name["id"]["column_default"]
        assert by_name["note"]["data_type"] == "text"
        assert by_name["note"]["column_default"] is None
        result = json.loads(b.pg_describe_table("no_such_table"))
        assert result == {"ok": False, "error": "table not found"}
        # Identifier params are bound, never interpolated: a quote is data.
        result = json.loads(b.pg_describe_table("x' OR '1'='1"))
        assert result == {"ok": False, "error": "table not found"}

    def test_list_schemas_tables_indexes(self, pg_uri: str) -> None:
        """pg_list_schemas/pg_list_tables/pg_list_indexes return catalog data."""
        b = _backend(pg_uri, read_only=False)
        assert (
            json.loads(b.pg_execute("CREATE TABLE live_idx (id int PRIMARY KEY, v text)"))["ok"]
            is True
        )
        assert json.loads(b.pg_execute("CREATE INDEX live_idx_v ON live_idx (v)"))["ok"] is True
        result = json.loads(b.pg_list_schemas())
        assert result["ok"] is True
        assert "public" in result["schemas"]
        assert "information_schema" in result["schemas"]
        result = json.loads(b.pg_list_tables())
        assert result["ok"] is True
        tables = {t["name"]: t["type"] for t in result["tables"]}
        assert tables["live_idx"] == "BASE TABLE"
        result = json.loads(b.pg_list_tables(schema="information_schema"))
        assert result["ok"] is True
        assert any(t["type"] == "VIEW" for t in result["tables"])
        result = json.loads(b.pg_list_indexes("live_idx"))
        assert result["ok"] is True
        names = {i["name"] for i in result["indexes"]}
        assert names == {"live_idx_pkey", "live_idx_v"}
        assert all("CREATE" in i["definition"] for i in result["indexes"])

    def test_explain_plain_and_analyze(self, pg_uri: str) -> None:
        """pg_explain returns a JSON plan, with and without ANALYZE."""
        b = _backend(pg_uri, read_only=False)
        result = json.loads(b.pg_explain("SELECT 1"))
        assert result["ok"] is True
        assert result["plan"][0]["Plan"]["Node Type"] == "Result"
        result = json.loads(b.pg_explain("SELECT 1", analyze=True))
        assert result["ok"] is True
        assert "Actual Rows" in result["plan"][0]["Plan"]
        # Read-only mode still allows plain EXPLAIN.
        ro = _backend(pg_uri, read_only=True)
        result = json.loads(ro.pg_explain("SELECT 1"))
        assert result["ok"] is True

    def test_query_with_no_result_set_returns_rowcount(self, pg_uri: str) -> None:
        """pg_query of a statement with no result set returns just row_count."""
        b = _backend(pg_uri, read_only=False)
        result = json.loads(b.pg_query("CREATE TABLE live_norows (x int)"))
        assert result == {"ok": True, "row_count": -1}
        result = json.loads(b.pg_query("INSERT INTO live_norows VALUES (1), (2)"))
        assert result == {"ok": True, "row_count": 2}

    def test_datetime_and_decimal_serialized_via_str(self, pg_uri: str) -> None:
        """Non-JSON-native values (timestamp, numeric) come back as strings."""
        b = _backend(pg_uri, read_only=False)
        assert (
            json.loads(b.pg_execute("CREATE TABLE live_types (ts timestamptz, amt numeric)"))["ok"]
            is True
        )
        assert (
            json.loads(
                b.pg_execute(
                    "INSERT INTO live_types VALUES (%s, %s)",
                    '["2024-06-01T12:30:00+00:00", "12.50"]',
                )
            )["ok"]
            is True
        )
        result = json.loads(b.pg_query("SELECT ts, amt FROM live_types"))
        assert result["ok"] is True
        ts_value, amt_value = result["rows"][0]
        assert isinstance(ts_value, str)
        assert ts_value.startswith("2024-06-01")
        assert isinstance(amt_value, str)
        assert amt_value == "12.50"

    def test_sql_error_returns_ok_false(self, pg_uri: str) -> None:
        """A SQL syntax/relation error yields ok:false, never an exception."""
        b = _backend(pg_uri, read_only=False)
        result = json.loads(b.pg_query("SELECT * FROM no_such_relation_xyz"))
        assert result["ok"] is False
        assert "no_such_relation_xyz" in result["error"]
        result = json.loads(b.pg_explain("SELECT * FROM no_such_relation_xyz"))
        assert result["ok"] is False

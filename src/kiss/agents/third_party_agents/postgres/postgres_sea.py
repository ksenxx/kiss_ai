# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""PostgreSQL Agent — channel agent for PostgreSQL databases via psycopg 3.

Provides read (and optionally write) access to a PostgreSQL database
identified by a ``postgresql://`` connection URI.  Stores config in
``$KISS_HOME/third_party_agents/postgres/config.json``.

Read-only enforcement is done at the root cause, entirely server-side —
no SQL parsing is involved.  When the agent is in read-only mode (the
default) every connection is opened with
``options="-c default_transaction_read_only=on"`` so the server rejects
any write statement, and ``pg_query`` executes via the extended query
protocol (``prepare=True``) so the server also rejects multi-statement
strings that could otherwise open an explicit ``READ WRITE``
transaction.  ``pg_explain`` always uses the extended protocol so
appended statements after a ``;`` are rejected in both modes.

Read paths (``pg_query``, ``pg_explain``, and the catalog tools) run
with a server-side ``statement_timeout`` (default 60s, see
``PostgresChannelBackend._statement_timeout_ms``); ``pg_execute`` has
no statement timeout because long-running DDL is legitimate.

PostgreSQL has no inbound message stream, so this adapter is
outbound-only: ``poll_messages`` always returns no messages and the
``--channel`` poll mode is disabled (``main`` passes
``make_backend=None`` to ``channel_main``).

libpq connects from compiled code and fills in what a connection string
leaves out from the environment and the home of the account it runs as.
For the owner that is how PostgreSQL clients work.  A guest of the
machine (:mod:`kiss.core.guest`) gets a connection made of
:func:`_guest_parameters` only: a public address that was checked, and
nothing of the machine's.

Usage::

    agent = PostgresAgent()
    agent.run(prompt_template="List the ten most recent orders")
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import psycopg
from psycopg.conninfo import conninfo_to_dict

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
)
from kiss.core import guard_proxy, guest
from kiss.core.config import kiss_home
from kiss.core.stop_signal import get_thread_stop_event

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT = 10
# How often a running statement's watcher looks at the task's Stop.
_STOP_POLL_SECONDS = 0.2
# How long a stopped task's statement has to end once the server was asked to cancel it.
_CANCEL_GRACE_SECONDS = 2.0
_MAX_ROWS_CAP = 10000
# Characters kept of one cell's text, so a wide column cannot swamp a result.
_MAX_CELL_CHARS = 2000

_POSTGRES_DIR = kiss_home() / "third_party_agents" / "postgres"
_config = ChannelConfig(_POSTGRES_DIR, ("database_uri",))

_GUEST_MAY_SET = (
    "host",
    "port",
    "dbname",
    "user",
    "password",
    "sslmode",
    "sslrootcert",
    "channel_binding",
    "options",
    "application_name",
)
"""The parameters a guest's connection URI may carry.

None of them names a file, a service or a credential store of the
machine (``sslrootcert`` only as ``system``, the public authorities).
"""

_NOWHERE = os.path.join(os.devnull, "guest")
"""A path at which no file can be, for the files libpq looks for in the account's home."""

_GUEST_FIXED = {
    "password": "",  # not PGPASSWORD
    "passfile": _NOWHERE,  # not ~/.pgpass
    "sslcertmode": "disable",  # no certificate of the account is shown to the server:
    "sslcert": _NOWHERE,  # not ~/.postgresql/postgresql.crt
    "sslkey": _NOWHERE,  # not ~/.postgresql/postgresql.key
    "sslrootcert": _NOWHERE,  # not ~/.postgresql/root.crt
    "sslcrl": _NOWHERE,  # not ~/.postgresql/root.crl
    "sslcrldir": _NOWHERE,
    "gssencmode": "disable",  # not the account's Kerberos tickets, to encrypt
    "require_auth": "!gss,!sspi",  # or to sign in
}
"""What a guest's connection sets in place of what libpq finds on the machine."""


class PostgresSea(ChannelSea):
    """The ``/postgres`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/postgres help``."""
        return (
            "Queries a PostgreSQL database given by a postgresql:// URI (read-only by default, "
            "with schema, table, index and EXPLAIN inspection and optional write statements); "
            'use it with `run_agent(agent="postgres", task="...")` or the '
            "`kiss-postgres -t '...'` CLI."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the PostgreSQL channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + PostgresAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + PostgresAgent.channel_system_prompt


def _read_only_from_config(cfg: dict[str, str]) -> bool:
    """Parse the persisted ``read_only`` flag, defaulting to True.

    Args:
        cfg: Loaded config dictionary.

    Returns:
        False only when the config explicitly stores ``"false"``.
    """
    return cfg.get("read_only", "true").strip().lower() != "false"


def _parse_params(params_json: str) -> tuple[list[Any] | None, str | None]:
    """Parse an optional JSON-array string of SQL bind parameters.

    Args:
        params_json: JSON array string (e.g. ``'["x", 1]'``) or ``""``.

    Returns:
        ``(params, None)`` on success (``params`` is ``None`` when
        *params_json* is empty), or ``(None, error_json)`` where
        ``error_json`` is an ``{"ok": false, ...}`` JSON string.
    """
    if not params_json.strip():
        return None, None
    try:
        parsed = json.loads(params_json)
    except ValueError as e:
        return None, json.dumps({"ok": False, "error": f"params_json is not valid JSON: {e}"})
    if not isinstance(parsed, list):
        return None, json.dumps({"ok": False, "error": "params_json must be a JSON array"})
    return parsed, None


def _json_safe(value: Any) -> Any:
    """Return a JSON-native *value* with its non-finite floats as their SQL text.

    ``float8`` holds ``NaN`` and the infinities, which JSON has no
    number for; a strict parser refuses the bare words ``json.dumps``
    writes for them.

    Args:
        value: A cell value, or a member of an array, record or object cell.

    Returns:
        *value*, with ``"NaN"``, ``"Infinity"`` or ``"-Infinity"`` in
        place of each such float, nested ones included.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    return value


def _cap_cells(row: tuple[Any, ...]) -> tuple[list[Any], bool]:
    """Render one result row for JSON, cutting any cell's text past ``_MAX_CELL_CHARS``.

    JSON-native values (``None``, booleans, numbers, arrays, records,
    objects) pass through, a non-finite float as its SQL text
    (:func:`_json_safe`); anything else (text, bytes, decimals,
    timestamps, UUIDs) is rendered with ``str`` as
    ``json.dumps(default=str)`` would, so the output shape of untouched
    cells does not change.

    Args:
        row: One fetched row.

    Returns:
        The cells, and whether any of them was cut.
    """
    cells: list[Any] = []
    cut = False
    for value in row:
        if value is None or isinstance(value, (bool, int, float, list, tuple, dict)):
            cells.append(_json_safe(value))
            continue
        text = value if isinstance(value, str) else str(value)
        if len(text) > _MAX_CELL_CHARS:
            text = text[:_MAX_CELL_CHARS]
            cut = True
        cells.append(text)
    return cells, cut


def _guest_parameters(uri: str, **ours: Any) -> dict[str, Any]:
    """Return every parameter of a guest's connection to *uri*: checked, with nothing left to libpq.

    libpq connects where the guard of :mod:`kiss.core.guard_proxy` cannot
    see it.  So the host is resolved here, every address it has is judged
    with :func:`kiss.core.guard_proxy.refused` and those addresses are
    what libpq connects to (``hostaddr``; the host then only names the
    server for TLS).  What libpq would take from the machine is set
    here: the files of the account's home point nowhere, and a parameter
    the daemon's environment has a variable for gets libpq's built-in
    default.

    Args:
        uri: The connection URI the guest gave.
        **ours: The parameters the calling code sets itself.

    Returns:
        The keyword arguments for :func:`psycopg.connect`.

    Raises:
        guest.Refused: The URI sets a parameter a guest may not set, does
            not name the user and one host of the network, names a host
            with an address that is not public, or the daemon's
            environment sets a libpq variable nothing can stand in for.
    """
    asked = conninfo_to_dict(uri)
    extra = sorted(set(asked) - set(_GUEST_MAY_SET))
    if extra or asked.get("sslrootcert", "system") != "system":
        raise guest.Refused(
            f"A guest's PostgreSQL connection may set only {', '.join(_GUEST_MAY_SET)} "
            f"(sslrootcert only as 'system'), not {', '.join(extra) or 'a certificate file'}: "
            "the rest names files and credentials of this machine."
        )
    host, port = str(asked.get("host", "")), str(asked.get("port", "5432"))
    named = host and host[0] not in "/@" and "," not in host
    if not (asked.get("user") and named and port.isdigit() and 0 < int(port) < 65536):
        raise guest.Refused(
            "A guest's PostgreSQL connection must name the user, one host of the network and "
            "at most one port (postgresql://user:password@host:5432/database): what is left "
            "out, libpq takes from this machine's account, and a path is one of its sockets."
        )
    try:
        answers = socket.getaddrinfo(host, int(port), type=socket.SOCK_STREAM)
    except (OSError, ValueError) as error:  # as the guard: the resolver or the IDNA encoding
        raise guest.Refused(f"{host} cannot be resolved: {error}") from error
    addresses = list(dict.fromkeys(str(answer[4][0]) for answer in answers))
    for address in addresses:
        why = guard_proxy.refused(address, int(port))
        if why:
            raise guest.Refused(why if address == host else f"{host} resolves to {address}: {why}")
    parameters = {
        **_GUEST_FIXED,
        **asked,
        "host": ",".join([host] * len(addresses)),
        "hostaddr": ",".join(addresses),
        "port": port,
        "dbname": asked.get("dbname") or asked["user"],
        **ours,
    }
    for option in psycopg.pq.Conninfo.parse(b""):  # libpq's parameters as built, without values
        keyword, variable = option.keyword.decode(), (option.envvar or b"").decode()
        if keyword in parameters or variable not in os.environ:
            continue
        if option.compiled is None:
            raise guest.Refused(
                "PostgreSQL is not available to guests while the environment of this machine's "
                f"daemon sets {variable}: libpq would apply it to a guest's connection."
            )
        parameters[keyword] = option.compiled.decode()
    return parameters


def _open(uri: str, **ours: Any) -> psycopg.Connection[Any]:
    """Connect to *uri* for whoever the calling code runs for.

    Args:
        uri: The connection URI.
        **ours: Keyword arguments for :func:`psycopg.connect`.

    Returns:
        The owner's connection as libpq makes it from *uri*, the
        environment and the account's home; a guest's from
        :func:`_guest_parameters` alone.

    Raises:
        guest.Refused: A guest's connection is not one a guest may make.
    """
    if not guest.active():
        return psycopg.connect(uri, **ours)
    return psycopg.connect(**_guest_parameters(uri, **ours))


def _request_cancel(conn: psycopg.Connection[Any]) -> None:
    """Ask the server to cancel what *conn* runs; a request that fails cancels nothing."""
    with contextlib.suppress(Exception):
        conn.cancel_safe(timeout=_CONNECT_TIMEOUT)


def _hang_up(conn: psycopg.Connection[Any]) -> None:
    """Shut the socket of *conn* down: what waits on it fails, whatever the server does."""
    with contextlib.suppress(OSError, psycopg.Error):  # closed already, or no socket to reach
        # A duplicate made by the socket module: on Windows the socket is no file descriptor.
        with socket.fromfd(conn.fileno(), socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.shutdown(socket.SHUT_RDWR)


def _refuse_if_stopped() -> None:
    """Fail the statement that is about to be sent when the calling task was stopped already.

    Raises:
        psycopg.errors.QueryCanceled: The task was stopped; nothing was sent.
    """
    stop = get_thread_stop_event()
    if stop is not None and stop.is_set():
        raise psycopg.errors.QueryCanceled("The task was stopped: the statement was not sent")


def _watch_stop(
    conn: psycopg.Connection[Any], stop: threading.Event, done: threading.Event
) -> None:
    """End what *conn* runs once *stop* is set; return when *done* is.

    The server is asked to cancel the statement, on a thread of its own:
    the request is one more wait for the server.  A server that answers
    ends the statement at once and the connection stays in order.  When
    the work on the connection is not over ``_CANCEL_GRACE_SECONDS``
    later (the server answers nothing, or another statement was begun),
    the connection is hung up, which ends the client's wait by itself.
    The request reads the connection only as it begins: either way it
    has had that long to begin before the caller may close the
    connection, and its wait for the server's answer may outlast that.
    """
    while not done.wait(_STOP_POLL_SECONDS):
        if stop.is_set():
            request = threading.Thread(target=_request_cancel, args=(conn,), daemon=True)
            request.start()
            if done.wait(_CANCEL_GRACE_SECONDS):
                request.join(_CANCEL_GRACE_SECONDS)
            else:
                _hang_up(conn)
            return


@contextlib.contextmanager
def _cancelled_on_stop(conn: psycopg.Connection[Any]) -> Iterator[None]:
    """Cancel what *conn* runs in the ``with`` body when the calling task is stopped.

    A statement waits inside libpq for the server (for a lock, a long
    query, a peer that went silent), where the task's Stop does not
    reach it.  A watcher thread then ends it (:func:`_watch_stop`), and
    the statement fails like any other.  The watcher's own waits are
    all limited, so leaving the ``with`` body is too.  Outside a
    stoppable task no thread is started.  The watcher looks at Stop
    only every ``_STOP_POLL_SECONDS``, by when a short statement is
    over: for a task that was stopped already the body is not entered.

    Args:
        conn: The connection whose statement to cancel.

    Yields:
        None while the watcher runs.

    Raises:
        psycopg.errors.QueryCanceled: The task was stopped already.
    """
    _refuse_if_stopped()
    stop = get_thread_stop_event()
    if stop is None:
        yield
        return
    done = threading.Event()
    watcher = threading.Thread(target=_watch_stop, args=(conn, stop, done), daemon=True)
    watcher.start()
    try:
        yield
    finally:
        done.set()
        watcher.join()


def _first_rows(
    conn: psycopg.Connection[Any],
    sql: str,
    params: list[Any] | None,
    count: int,
    whole_within_ms: int | None,
) -> tuple[list[str], list[Any]] | None:
    """Fetch the first *count* rows of a query through a server-side cursor.

    The server sends only the rows that are fetched, where a plain
    ``execute`` receives the whole result before its first row can be
    read.  On a read-only connection it computes no other row either:
    there a statement has no effect that stopping early could cut
    short.  On a read-write one a query may write (a function it
    calls), so the server is told to run it to its end, which sends
    nothing more.  The cursor's declaration travels as one prepared
    statement, so a multi-statement string is refused before any of it
    runs.

    Args:
        conn: An autocommit connection.
        sql: The statement.
        params: Its bind parameters, or ``None``.
        count: How many rows to fetch at most.
        whole_within_ms: ``None`` on a read-only connection.  Else the
            connection's ``statement_timeout`` (0: none), which the
            server applies to each command: the run to the query's end
            gets what the fetch left of it.

    Returns:
        The column names and the rows, or ``None`` when the server
        refuses *sql* as a cursor's query (it is no
        ``SELECT``/``VALUES``, or no statement at all; the errors that
        say so, a syntax error and an unsupported feature): the caller
        executes it directly for its result or its error.

    Raises:
        psycopg.Error: Any other failure, of the declaration too (a
            cancel, a lock that was not had in time, a lost connection,
            a table that is not there): it is the statement's own, and
            running the statement again would wait or fail again.  So is
            every error once the cursor is declared, those two included:
            the query raised it as its rows were computed.
    """
    declared = False
    try:
        with conn.transaction(), conn.cursor(name="kiss_pg_query") as cur:
            started = time.monotonic()
            cur.execute(sql, params)  # type: ignore[arg-type]
            declared = True
            result = [d.name for d in cur.description or ()], cur.fetchmany(count)
            if whole_within_ms is not None:
                spent = int((time.monotonic() - started) * 1000)
                left = max(whole_within_ms - spent, 1) if whole_within_ms else 0
                conn.execute(f"SET LOCAL statement_timeout = {left}")  # type: ignore[arg-type]
                conn.execute('MOVE FORWARD ALL FROM "kiss_pg_query"')
            return result
    except (psycopg.errors.SyntaxError, psycopg.errors.FeatureNotSupported):
        if declared:
            raise
        return None


class PostgresChannelBackend(ToolMethodBackend):
    """Channel backend for PostgreSQL via psycopg 3.

    Opens a fresh autocommit connection per tool call and closes it via
    a context manager.  Outbound-only: there is no inbound message
    stream, so :meth:`poll_messages` always returns no messages.
    """

    def __init__(self) -> None:
        self._database_uri: str = ""
        self._read_only: bool = True
        self._connection_info: str = ""
        self._statement_timeout_ms: int = 60000
        self._lock_timeout_ms: int = 60000

    def connect(self) -> bool:
        """Load the PostgreSQL config from disk.

        Returns:
            True if a valid config with ``database_uri`` was loaded.
        """
        cfg = _config.load()
        if not cfg:
            self._connection_info = "No PostgreSQL config found."
            return False
        self._database_uri = cfg["database_uri"]
        self._read_only = _read_only_from_config(cfg)
        mode = "read-only" if self._read_only else "read-write"
        self._connection_info = f"PostgreSQL configured ({mode})."
        return True

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Return no messages: PostgreSQL has no inbound message stream.

        Args:
            channel_id: Ignored.
            oldest: Cursor, returned unchanged.
            limit: Ignored.

        Returns:
            ``([], oldest)``.
        """
        return [], oldest

    def _connect(self, statement_timeout: bool = True) -> psycopg.Connection[Any]:
        """Open a fresh autocommit connection honoring the read-only mode.

        When :attr:`_read_only` is set, the connection is opened with
        ``-c default_transaction_read_only=on`` so the server itself
        rejects every write statement.  Every connection waits at most
        :attr:`_lock_timeout_ms` milliseconds for a lock, so a statement
        that another session's open transaction blocks fails instead of
        waiting for ever; the limit is on the wait for the lock, not on
        the work, so long-running DDL keeps running.

        Args:
            statement_timeout: When True (the default), set a
                server-side ``statement_timeout`` of
                :attr:`_statement_timeout_ms` milliseconds so a runaway
                query cannot hang the tool.  ``pg_execute`` passes
                False because long-running DDL is legitimate.

        Returns:
            An open :class:`psycopg.Connection`.
        """
        options = [f"-c lock_timeout={self._lock_timeout_ms}"]
        if self._read_only:
            options.append("-c default_transaction_read_only=on")
        if statement_timeout:
            options.append(f"-c statement_timeout={self._statement_timeout_ms}")
        return _open(
            self._database_uri,
            connect_timeout=_CONNECT_TIMEOUT,
            autocommit=True,
            options=" ".join(options),
        )

    def pg_query(self, sql: str, params_json: str = "", max_rows: int = 100) -> str:
        """Run a SQL query and return the resulting rows.

        Args:
            sql: SQL statement to execute, with ``%s`` placeholders for
                bind parameters.
            params_json: Optional JSON array of bind parameter values,
                e.g. ``'["alice", 42]'``.  Empty means no parameters.
            max_rows: Maximum number of rows to return (default 100,
                clamped to the range 1..10000).

        The query runs with a server-side statement timeout (default
        60s).  In read-only mode ``sql`` must be a single statement:
        the server rejects multi-statement strings.  The result is
        always one complete JSON document: at most ``max_rows`` rows,
        each cell's text cut at 2,000 characters; ``truncated`` reports
        either cut.  The rows of a ``SELECT`` or ``VALUES`` come from a
        server-side cursor, so the server sends ``max_rows + 1`` of
        them at most: in read-only mode it computes no more than
        those, in read-write mode it runs the statement to its end (it
        may have effects) within the same time limit.  A statement that
        cannot be a cursor's query (a write with ``RETURNING``, a
        multi-statement string, ``EXPLAIN``, ``SHOW``) runs directly
        and its result is received whole before it is cut.

        Returns:
            JSON string ``{"ok": true, "columns": [...], "rows": [...],
            "row_count": n, "truncated": bool}``; for statements with
            no result set, ``{"ok": true, "row_count": n}``; or
            ``{"ok": false, "error": ...}``.
        """
        try:
            max_rows = min(max(max_rows, 1), _MAX_ROWS_CAP)
            params, err = _parse_params(params_json)
            if err:
                return err
            with self._connect() as conn, _cancelled_on_stop(conn):
                whole_within_ms = None if self._read_only else self._statement_timeout_ms
                result = _first_rows(conn, sql, params, max_rows + 1, whole_within_ms)
                if result is None:
                    _refuse_if_stopped()  # a Stop that came while the cursor was refused
                    with conn.cursor() as cur:
                        # In read-only mode, prepare=True forces the extended
                        # query protocol: the server rejects multi-statement
                        # strings, so 'BEGIN READ WRITE; ...' cannot bypass the
                        # default_transaction_read_only GUC.
                        prepare = True if self._read_only else None
                        cur.execute(sql, params, prepare=prepare)  # type: ignore[arg-type]
                        if cur.description is None:
                            return json.dumps({"ok": True, "row_count": cur.rowcount})
                        result = [d.name for d in cur.description], cur.fetchmany(max_rows + 1)
                columns, fetched = result
                truncated = len(fetched) > max_rows
                rows = []
                for row in fetched[:max_rows]:
                    cells, cut = _cap_cells(row)
                    rows.append(cells)
                    truncated = truncated or cut
                return json.dumps(
                    {
                        "ok": True,
                        "columns": columns,
                        "rows": rows,
                        "row_count": len(rows),
                        "truncated": truncated,
                    },
                    default=str,
                    allow_nan=False,
                )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def pg_execute(self, sql: str, params_json: str = "") -> str:
        """Execute a write statement (INSERT/UPDATE/DELETE/DDL).

        Refused without even connecting when the agent is in read-only
        mode; use ``authenticate_postgres(..., read_only=False)`` to
        enable writes.  Runs without a statement timeout because
        long-running DDL is legitimate; the wait for a lock that another
        session holds is still limited (60s by default), and a Stop of
        the task cancels the statement.

        Args:
            sql: SQL statement to execute, with ``%s`` placeholders for
                bind parameters.
            params_json: Optional JSON array of bind parameter values.
                Empty means no parameters.

        Returns:
            JSON string ``{"ok": true, "row_count": n}`` (``n`` is the
            affected row count, ``-1`` for DDL) or
            ``{"ok": false, "error": ...}``.
        """
        try:
            if self._read_only:
                return json.dumps({"ok": False, "error": "Postgres agent is in read-only mode"})
            params, err = _parse_params(params_json)
            if err:
                return err
            with (
                self._connect(statement_timeout=False) as conn,
                _cancelled_on_stop(conn),
                conn.cursor() as cur,
            ):
                if params is None:
                    cur.execute(sql)  # type: ignore[arg-type]
                else:
                    cur.execute(sql, params)  # type: ignore[arg-type]
                return json.dumps({"ok": True, "row_count": cur.rowcount})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def pg_list_schemas(self) -> str:
        """List all schemas in the database.

        Returns:
            JSON string ``{"ok": true, "schemas": [...]}`` or
            ``{"ok": false, "error": ...}``.
        """
        try:
            with self._connect() as conn, _cancelled_on_stop(conn), conn.cursor() as cur:
                cur.execute(
                    "SELECT schema_name FROM information_schema.schemata ORDER BY schema_name"
                )
                schemas = [row[0] for row in cur.fetchall()]
                return json.dumps({"ok": True, "schemas": schemas}, default=str)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def pg_list_tables(self, schema: str = "public") -> str:
        """List the tables and views in a schema.

        Args:
            schema: Schema name (default ``"public"``).

        Returns:
            JSON string ``{"ok": true, "tables": [{"name": ...,
            "type": ...}, ...]}`` or ``{"ok": false, "error": ...}``.
        """
        try:
            with self._connect() as conn, _cancelled_on_stop(conn), conn.cursor() as cur:
                cur.execute(
                    "SELECT table_name, table_type FROM information_schema.tables "
                    "WHERE table_schema = %s ORDER BY table_name",
                    (schema,),
                )
                tables = [{"name": row[0], "type": row[1]} for row in cur.fetchall()]
                return json.dumps({"ok": True, "tables": tables}, default=str)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def pg_describe_table(self, table: str, schema: str = "public") -> str:
        """Describe the columns of a table.

        Args:
            table: Table name.
            schema: Schema name (default ``"public"``).

        Returns:
            JSON string ``{"ok": true, "columns": [{"name": ...,
            "data_type": ..., "is_nullable": ..., "column_default":
            ...}, ...]}``; ``{"ok": false, "error": "table not found"}``
            when the table has no columns; or
            ``{"ok": false, "error": ...}``.
        """
        try:
            with self._connect() as conn, _cancelled_on_stop(conn), conn.cursor() as cur:
                cur.execute(
                    "SELECT column_name, data_type, is_nullable, column_default "
                    "FROM information_schema.columns "
                    "WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position",
                    (schema, table),
                )
                columns = [
                    {
                        "name": row[0],
                        "data_type": row[1],
                        "is_nullable": row[2],
                        "column_default": row[3],
                    }
                    for row in cur.fetchall()
                ]
                if not columns:
                    return json.dumps({"ok": False, "error": "table not found"})
                return json.dumps({"ok": True, "columns": columns}, default=str)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def pg_list_indexes(self, table: str, schema: str = "public") -> str:
        """List the indexes of a table.

        Args:
            table: Table name.
            schema: Schema name (default ``"public"``).

        Returns:
            JSON string ``{"ok": true, "indexes": [{"name": ...,
            "definition": ...}, ...]}`` or
            ``{"ok": false, "error": ...}``.
        """
        try:
            with self._connect() as conn, _cancelled_on_stop(conn), conn.cursor() as cur:
                cur.execute(
                    "SELECT indexname, indexdef FROM pg_indexes "
                    "WHERE schemaname = %s AND tablename = %s ORDER BY indexname",
                    (schema, table),
                )
                indexes = [{"name": row[0], "definition": row[1]} for row in cur.fetchall()]
                return json.dumps({"ok": True, "indexes": indexes}, default=str)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def pg_explain(self, sql: str, analyze: bool = False) -> str:
        """Show the PostgreSQL execution plan for a SQL statement.

        Args:
            sql: A single SQL statement to explain.  Multi-statement
                strings are rejected by the server (the EXPLAIN runs
                over the extended query protocol), so nothing after a
                ``;`` can be executed.
            analyze: Run ``EXPLAIN ANALYZE`` (actually executes the
                statement).  Refused in read-only mode.

        Returns:
            JSON string ``{"ok": true, "plan": [...]}`` or
            ``{"ok": false, "error": ...}``.
        """
        try:
            if analyze and self._read_only:
                return json.dumps(
                    {
                        "ok": False,
                        "error": (
                            "EXPLAIN ANALYZE executes the statement and is refused "
                            "in read-only mode"
                        ),
                    }
                )
            prefix = "EXPLAIN (ANALYZE, FORMAT JSON) " if analyze else "EXPLAIN (FORMAT JSON) "
            with self._connect() as conn, _cancelled_on_stop(conn), conn.cursor() as cur:
                # prepare=True forces the extended query protocol in
                # BOTH modes: the server rejects multi-statement input,
                # so 'SELECT 1; CREATE TABLE ...' cannot execute the
                # appended statement.
                cur.execute(prefix + sql, prepare=True)  # type: ignore[arg-type]
                row = cur.fetchone()
                plan = row[0] if row else None
                return json.dumps({"ok": True, "plan": plan}, default=str)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class PostgresAgent(BaseChannelAgent):
    """Channel agent with PostgreSQL query tools."""

    channel_system_prompt = (
        "You are operating a PostgreSQL database through psycopg. Use "
        "pg_list_schemas, pg_list_tables, pg_describe_table, and "
        "pg_list_indexes to explore the schema, pg_query to run SELECT "
        "queries (bind values via a JSON-array params_json, never by "
        "string interpolation), pg_explain to inspect query plans, and "
        "pg_execute for INSERT/UPDATE/DDL. The agent is read-only by "
        "default: the server rejects all writes, pg_query accepts only "
        "a single statement, and pg_execute refuses to run. Re-run "
        "authenticate_postgres(database_uri, read_only=False) to "
        "enable writes. pg_explain always takes a single statement. "
        "Reads run with a 60s server-side statement timeout; pg_query "
        "returns at most 10000 rows per call."
    )

    def __init__(self) -> None:
        super().__init__("PostgreSQL Agent")
        self._backend = PostgresChannelBackend()
        cfg = _config.load()
        if cfg:
            self._backend._database_uri = cfg["database_uri"]
            self._backend._read_only = _read_only_from_config(cfg)

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        return bool(self._backend._database_uri)

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_postgres_auth() -> str:
            """Check if PostgreSQL is configured.

            Returns:
                Configuration status or instructions.
            """
            if not agent._is_authenticated():
                return (
                    "Not configured for PostgreSQL. Use "
                    "authenticate_postgres() to configure.\n"
                    "You need a PostgreSQL connection URI of the form "
                    "postgresql://user:password@host:port/database. Pass "
                    "read_only=False only if the agent should be allowed "
                    "to modify the database."
                )
            return json.dumps({"ok": True, "read_only": agent._backend._read_only})

        def authenticate_postgres(database_uri: str, read_only: bool = True) -> str:
            """Configure the PostgreSQL connection URI and access mode.

            Verifies connectivity with a ``SELECT 1`` before saving; an
            unreachable database is reported and nothing is persisted.

            Args:
                database_uri: Connection URI, e.g.
                    ``postgresql://user:password@host:5432/database``.
                read_only: Keep the agent read-only (default True).
                    Pass False to allow writes via pg_execute.

            Returns:
                Configuration result or error message.
            """
            uri = database_uri.strip()
            if not uri:
                return "database_uri cannot be empty."
            try:
                with _open(uri, connect_timeout=_CONNECT_TIMEOUT) as conn:
                    with conn.cursor() as cur:
                        cur.execute("SELECT 1")
                        cur.fetchone()
            except Exception as e:
                return json.dumps({"ok": False, "error": f"Connection failed: {e}"})
            try:
                _config.save({"database_uri": uri, "read_only": "true" if read_only else "false"})
                agent._backend._database_uri = uri
                agent._backend._read_only = read_only
            except Exception as e:
                return json.dumps({"ok": False, "error": f"could not save config: {e}"})
            mode = "read-only" if read_only else "read-write"
            return json.dumps({"ok": True, "message": f"PostgreSQL configured ({mode})."})

        def clear_postgres_auth() -> str:
            """Clear the stored PostgreSQL configuration.

            Returns:
                Status message.
            """
            _config.clear()
            agent._backend._database_uri = ""
            agent._backend._read_only = True
            return "PostgreSQL configuration cleared."

        return [check_postgres_auth, authenticate_postgres, clear_postgres_auth]


def main() -> None:
    """Run the PostgresAgent from the command line with chat persistence.

    Poll mode is disabled (``make_backend=None``): PostgreSQL has no
    inbound message stream to poll.
    """
    channel_main(
        PostgresAgent,
        "kiss-postgres",
        channel_name="Postgres",
        make_backend=None,
    )


if __name__ == "__main__":
    main()

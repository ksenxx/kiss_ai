# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""CLI for Muse-style connector authentication.

Usage (via ``python -m kiss.agents.third_party_agents.muse_auth``):

* ``status`` — enrolled services and pending state locations.
* ``import <service>`` — migrate an existing legacy plaintext token
  into the vault and delete or scrub the plaintext original.
* ``grant <service> <read|write> [--scope once|session|perpetual|ttl] [--ttl SECONDS]``
  — approve asked actions (Muse's human-in-the-loop grant).
* ``revoke <service> [action]`` — remove grants.
* ``export <service>`` — print a service's vault credential so a
  legacy config can be restored after opting out (``KISS_MUSE_AUTH=0``).
* ``clear <service>`` — remove a service's credential from the vault.
* ``audit [--tail N]`` — show recent Sentinel decisions.
* ``daemon`` — run the daemon in the foreground.
* ``stop`` — stop a running daemon.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kiss.agents.third_party_agents.muse_auth._common import muse_auth_dir, valid_http_url
from kiss.agents.third_party_agents.muse_auth.client import (
    clear_credentials,
    enrolled_services,
    ensure_daemon,
    grant,
    revoke,
    stop_daemon,
    store_credentials,
)

# Plain token connectors: the legacy config.json key holding the token,
# plus the credential header when it is not ``Authorization: Bearer``,
# an optional value prefix for non-Bearer Authorization schemes
# (Discord sends ``Authorization: Bot <token>``), an optional query
# ``param`` for query-kind credentials (BlueBubbles authenticates with
# ``password=`` in the URL), and optional extra secret keys to scrub
# after the migration (Twitch's unused ``client_secret``).
_TOKEN_SERVICES: dict[str, dict[str, Any]] = {
    "notion": {"key": "token"},
    "github": {"key": "token"},
    "firecrawl": {"key": "api_key"},
    "brave_search": {"key": "api_key", "header": "X-Subscription-Token"},
    "discord": {"key": "bot_token", "header": "Authorization", "prefix": "Bot "},
    "homeassistant": {"key": "token"},
    "ntfy": {"key": "token"},
    "twitch": {"key": "access_token", "also_scrub": ("client_secret",)},
    "zalo": {"key": "access_token", "header": "access_token"},
    "line": {"key": "channel_access_token"},
    "mattermost": {"key": "token"},
    "bluebubbles": {"key": "password", "param": "password"},
    # Telegram's token travels inside the URL path (/bot<token>/...),
    # so it is stored as a path-kind credential.
    "telegram": {"key": "bot_token", "kind": "path"},
}


def _import_hosts(service: str, cfg: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the (hosts, insecure_hosts) to enroll for a legacy config.

    Self-hosted connectors (Firecrawl, Home Assistant, ntfy) enroll
    their configured base host with the credential; plain-``http://``
    bases additionally enroll it as a consent-scoped insecure host.

    Args:
        service: Connector service name.
        cfg: The parsed legacy ``config.json`` contents.

    Returns:
        ``(hosts, insecure_hosts)`` tuples (possibly empty).
    """
    if service == "firecrawl":
        from kiss.agents.third_party_agents.firecrawl import firecrawl_sea

        # Firecrawl is origin-bound with no built-in host, so a cloud
        # key (no base_url) must still enroll the cloud origin.
        base_url = str(cfg.get("base_url") or firecrawl_sea._DEFAULT_BASE_URL)
        return (
            firecrawl_sea._extra_hosts(base_url),
            firecrawl_sea._insecure_extra_hosts(base_url),
        )
    if service == "homeassistant" and cfg.get("base_url"):
        from kiss.agents.third_party_agents.homeassistant import homeassistant_sea as ha

        base_url = str(cfg["base_url"])
        return ha._extra_hosts(base_url), ha._insecure_extra_hosts(base_url)
    if service == "ntfy":
        from kiss.agents.third_party_agents.ntfy import ntfy_sea

        # ntfy is origin-bound with no built-in host, so a public-cloud
        # token (no server configured) must still enroll ntfy.sh — the
        # same default the connector's loader substitutes.
        server = str(cfg.get("server") or ntfy_sea._DEFAULT_SERVER)
        return ntfy_sea._extra_hosts(server), ntfy_sea._insecure_extra_hosts(server)
    if service in ("mattermost", "bluebubbles"):
        from kiss.agents.third_party_agents.muse_auth._common import (
            insecure_origin_hosts,
            origin_hosts,
        )

        base_url = _service_base_url(service, cfg)
        return origin_hosts(base_url), insecure_origin_hosts(base_url)
    return (), ()


def _service_base_url(service: str, cfg: dict) -> str:
    """Return the origin-binding base URL of a legacy config.

    Args:
        service: ``"mattermost"`` (URL composed from ``url``/``port``/
            ``scheme``) or ``"bluebubbles"`` (``server_url``).
        cfg: The parsed legacy ``config.json`` contents.

    Returns:
        The base URL string (may be empty or invalid; callers validate).
    """
    if service == "mattermost":
        from kiss.agents.third_party_agents.mattermost.mattermost_sea import _base_url_from_config

        return _base_url_from_config(cfg)
    return str(cfg.get("server_url") or "")


def _import_config(service: str, migrate: Callable[[Path, dict[str, Any]], int]) -> int:
    """Migrate a connector's legacy ``config.json`` as one transaction with its writers.

    *migrate* gets the config as read under ``config_file_lock``, stores
    its secret in the vault and writes back what survives
    (:func:`_write_scrubbed`) while the lock is still held.  A save, an
    enrollment or a clear by the connector therefore lands whole before
    the read (and is what gets migrated) or whole after the scrub (and
    survives it).  Read outside the lock, a config saved while the vault
    stored the old secret lost its own secret to the scrub.

    Args:
        service: Connector service name (the name of its config folder).
        migrate: Called with the config's path and parsed content;
            returns the process exit code.

    Returns:
        Process exit code (1 when there is no config).
    """
    from kiss.agents.third_party_agents._channel_agent_utils import config_file_lock

    path = muse_auth_dir().parent / "third_party_agents" / service / "config.json"
    # Nothing is made for a connector without a config, not its lock file either.
    if path.exists():
        with config_file_lock(path):
            try:
                text = path.read_text()
            except FileNotFoundError:  # cleared while this waited for the lock
                text = None
            if text is not None:
                return migrate(path, json.loads(text))
    print(f"no legacy config at {path}", file=sys.stderr)
    return 1


def _write_scrubbed(path: Path, kept: dict[str, Any]) -> None:
    """Replace a migrated ``config.json`` with the settings that survive it.

    Completes the migration in the same command instead of leaving a
    plaintext copy behind: the non-secret keys (``base_url``,
    ``server``, ``application_id``, ...) are written back as stored, a
    ``false``, a ``0`` or an empty list included: as text, a ``true``
    or a number where LINE or Zalo keep their webhook-verification key
    would become a string, and so a key anyone can guess.  The file is
    deleted when nothing but the secret was stored.

    Raw primitives: the caller holds ``config_file_lock``
    (:func:`_import_config`), which is not reentrant, so the locked
    ``save_json_config`` must not be used here.

    Args:
        path: The connector's ``config.json``.
        kept: Its content without the migrated secret.
    """
    from kiss.agents.third_party_agents._channel_agent_utils import write_private_file

    if kept:
        write_private_file(path, json.dumps(kept, indent=2))
    else:
        path.unlink()


def _cmd_status() -> int:
    """Print enrolled services and state file locations.

    Returns:
        Process exit code.
    """
    ensure_daemon()
    # Everything in the vault, unfiltered, so workspace-keyed names
    # (slack-<slug>-<hash>) and custom services show up too.
    print(json.dumps({
        "enrolled": enrolled_services(),
        "vault_dir": str(muse_auth_dir() / "vault"),
        "policy": str(muse_auth_dir() / "policy.json"),
        "audit": str(muse_auth_dir() / "audit.jsonl"),
    }, indent=2))
    return 0


def _cmd_import(service: str) -> int:
    """Migrate a legacy plaintext credential into the vault.

    Token services (notion, github, firecrawl,
    brave_search, discord, homeassistant, ntfy, twitch, zalo, line,
    mattermost, bluebubbles, telegram) move the token out of their
    ``config.json``: the secret keys are scrubbed after a successful
    store while non-secret settings survive.  ``nextcloud`` folds its
    username/password into one Basic credential; ``synology`` extracts
    the ``token=`` parameter embedded in its webhook URL.  ``slack``
    migrates the default workspace's token file (a rotating user token
    keeps refreshing through the vault) and deletes the plaintext file;
    other Slack workspaces migrate automatically on their first
    Muse-mode connect.  ``govee`` enrolls
    ``$GOVEE_API_KEY`` from the environment (there is no config file);
    unset the shell export afterwards.

    Args:
        service: Connector service name.

    Returns:
        Process exit code.
    """
    if service == "slack":
        return _cmd_import_slack()
    if service == "govee":
        key = os.environ.get("GOVEE_API_KEY", "")
        if not key:
            print("GOVEE_API_KEY is not set in the environment", file=sys.stderr)
            return 1
        store_credentials(
            "govee", {"kind": "header", "header": "Govee-API-Key", "token": key}, []
        )
        print("enrolled $GOVEE_API_KEY into the Muse-auth vault; you may unset it now.")
        return 0
    if service == "nextcloud":
        return _import_config(service, _import_nextcloud)
    if service == "synology":
        return _import_config(service, _import_synology)
    if service in _TOKEN_SERVICES:
        return _import_config(service, functools.partial(_import_token, service))
    print(f"unknown service '{service}' for import", file=sys.stderr)
    return 1


def _cmd_import_slack() -> int:
    """Migrate the default Slack workspace's token file into the vault.

    The move of a token file of the old flat layout into the workspace's
    folder, the read, the store and the removal of the plaintext file
    are one step for the workspace's removal (``state_changes``), and
    the last three for every writer of the file (``config_file_lock``),
    as in the connector's own migration: a token saved meanwhile is not
    the one deleted, and a workspace removed meanwhile is not enrolled
    again, nor is its folder taken away under the move.

    Returns:
        Process exit code.
    """
    from kiss.agents.third_party_agents._channel_agent_utils import (
        config_file_lock,
        load_json_config,
        state_changes,
    )
    from kiss.agents.third_party_agents.slack.slack_sea import (
        _legacy_vault_credential,
        _migrate_legacy_token,
        _token_path,
    )

    path = _token_path("default")
    cfg = None
    with state_changes():
        _migrate_legacy_token()
        # Nothing is made for a workspace without a token file, not its
        # lock file either.
        if path.exists():
            with config_file_lock(path):
                cfg = load_json_config(path, ("access_token",))
                if cfg is not None:
                    store_credentials("slack", _legacy_vault_credential(cfg), [])
                    path.unlink()
    if cfg is None:
        print(f"no legacy token at {path}", file=sys.stderr)
        return 1
    print("migrated the default Slack workspace token into the Muse-auth vault "
          "and removed the plaintext token.")
    return 0


def _import_token(service: str, path: Path, cfg: dict[str, Any]) -> int:
    """Migrate a token connector's legacy config; :func:`_import_config` holds its lock.

    Args:
        service: A :data:`_TOKEN_SERVICES` connector name.
        path: The connector's ``config.json``.
        cfg: Its parsed content.

    Returns:
        Process exit code.
    """
    spec = _TOKEN_SERVICES[service]
    token = cfg.get(spec["key"], "")
    if not token:
        print(f"no '{spec['key']}' key in {path}", file=sys.stderr)
        return 1
    if not isinstance(token, str):
        # Type-strict pre-coercion: a JSON boolean/number is a
        # malformed config, not a credential.
        print(f"'{spec['key']}' in {path} must be a string", file=sys.stderr)
        return 1
    # Validate a configured self-hosted URL the same way the
    # authenticate tools do: a userinfo/malformed URL must not be
    # migrated (its password would persist and the credential could
    # not be spent).
    url_key = {
        "firecrawl": "base_url",
        "homeassistant": "base_url",
        "ntfy": "server",
        "bluebubbles": "server_url",
    }.get(service)
    if url_key is not None:
        raw_url = cfg.get(url_key)
        if raw_url is None or raw_url == "":
            # Null/absent/empty selects the documented default for
            # the optional firecrawl/ntfy URLs (their loaders and
            # _import_hosts substitute it).  Home Assistant and
            # BlueBubbles are always self-hosted: without a base URL
            # the credential would be stored hostless and unusable,
            # so reject.
            if service in ("homeassistant", "bluebubbles"):
                print(
                    f"'{url_key}' in {path} is required and must be a "
                    "valid http(s):// URL",
                    file=sys.stderr,
                )
                return 1
        elif not isinstance(raw_url, str) or not valid_http_url(raw_url):
            # Non-string JSON values (false, 0, [], {}) are
            # malformed configs, not "use the default".
            print(
                f"'{url_key}' in {path} is not a valid http(s):// URL "
                "(no userinfo, valid host and port)",
                file=sys.stderr,
            )
            return 1
    if service == "mattermost" and not valid_http_url(_service_base_url(service, cfg)):
        # Mattermost's origin is composed from url/scheme/port.
        print(
            f"the mattermost config in {path} does not compose a valid "
            "http(s):// server URL (url, scheme, port)",
            file=sys.stderr,
        )
        return 1
    token = spec.get("prefix", "") + token
    header = spec.get("header", "")
    param = spec.get("param", "")
    if spec.get("kind") == "path":
        info = {"kind": "path", "token": token}
    elif param:
        info = {"kind": "query", "param": param, "token": token}
    elif header:
        info = {"kind": "header", "header": header, "token": token}
    else:
        info = {"kind": "bearer", "token": token}
    hosts, insecure_hosts = _import_hosts(service, cfg)
    store_credentials(service, info, [], hosts=hosts, insecure_hosts=insecure_hosts)
    scrubbed = {spec["key"], *spec.get("also_scrub", ())}
    _write_scrubbed(path, {k: v for k, v in cfg.items() if k not in scrubbed})
    print(
        f"imported the {service} token into the Muse-auth vault and scrubbed "
        f"the plaintext copy from {path}."
    )
    return 0


def _import_nextcloud(path: Path, cfg: dict[str, Any]) -> int:
    """Migrate a legacy Nextcloud username/password into the vault.

    The pair becomes one header-kind ``Authorization: Basic`` credential
    bound to the configured server origin; the ``password`` is scrubbed
    from ``config.json`` while the non-secret ``url``/``username``
    survive.  :func:`_import_config` holds the config's lock.

    Args:
        path: The connector's ``config.json``.
        cfg: Its parsed content.

    Returns:
        Process exit code.
    """
    from kiss.agents.third_party_agents.muse_auth._common import (
        insecure_origin_hosts,
        origin_hosts,
    )
    from kiss.agents.third_party_agents.nextcloud import nextcloud_sea as nc

    url = str(cfg.get("url") or "").rstrip("/")
    username = str(cfg.get("username") or "")
    password = str(cfg.get("password") or "")
    if not (url and username and password):
        print(f"{path} must hold url, username, and password", file=sys.stderr)
        return 1
    if not valid_http_url(url):
        print(
            f"'url' in {path} is not a valid http(s):// URL "
            "(no userinfo, valid host and port)",
            file=sys.stderr,
        )
        return 1
    store_credentials(
        "nextcloud",
        {
            "kind": "header",
            "header": "Authorization",
            "token": nc._basic_credential(username, password),
        },
        [],
        hosts=origin_hosts(url),
        insecure_hosts=insecure_origin_hosts(url),
    )
    _write_scrubbed(path, {k: v for k, v in cfg.items() if k != "password"})
    print(
        f"imported the nextcloud credentials into the Muse-auth vault and scrubbed "
        f"the plaintext password from {path}."
    )
    return 0


def _import_synology(path: Path, cfg: dict[str, Any]) -> int:
    """Migrate the token embedded in a Synology webhook URL into the vault.

    The ``token=`` query parameter becomes a query-kind credential bound
    to the webhook's origin; ``config.json`` keeps the URL without it,
    and the marker that tells a scrubbed URL from one that never had a
    token.  :func:`_import_config` holds the config's lock.

    Args:
        path: The connector's ``config.json``.
        cfg: Its parsed content.

    Returns:
        Process exit code.
    """
    from kiss.agents.third_party_agents.muse_auth._common import (
        insecure_origin_hosts,
        origin_hosts,
        strip_url_query_param,
    )
    from kiss.agents.third_party_agents.synology import synology_sea as syno

    webhook_url = str(cfg.get("webhook_url") or "")
    if not webhook_url:
        print(f"no 'webhook_url' key in {path}", file=sys.stderr)
        return 1
    if not valid_http_url(webhook_url):
        print(
            f"'webhook_url' in {path} is not a valid http(s):// URL "
            "(no userinfo, valid host and port)",
            file=sys.stderr,
        )
        return 1
    embedded = syno._embedded_token(webhook_url)
    if not embedded:
        print(f"the webhook_url in {path} carries no token= query parameter", file=sys.stderr)
        return 1
    store_credentials(
        "synology",
        {"kind": "query", "param": "token", "token": embedded},
        [],
        hosts=origin_hosts(webhook_url),
        insecure_hosts=insecure_origin_hosts(webhook_url),
    )
    _write_scrubbed(
        path,
        {**cfg, "webhook_url": strip_url_query_param(webhook_url, "token"), "muse": "1"},
    )
    print(
        f"imported the synology webhook token into the Muse-auth vault and scrubbed "
        f"it from the webhook_url in {path}."
    )
    return 0


def _cmd_export(service: str) -> int:
    """Print a service's vault credential as JSON on stdout.

    The Muse-auth default migrates plaintext credentials into the vault
    and scrubs the legacy copies, so a user opting out afterwards
    (``KISS_MUSE_AUTH=0``) needs the real credential back to rebuild a
    legacy config.  The vault file already belongs to
    (and is readable by) the invoking user, so printing it discloses
    nothing the user cannot read; the daemon itself still never returns
    credentials over the socket.

    Args:
        service: Connector service name.

    Returns:
        Process exit code (1 when the service has no vault credential).
    """
    from kiss.agents.third_party_agents.muse_auth._common import valid_service_name

    if not valid_service_name(service):
        print(f"invalid service name {service!r}", file=sys.stderr)
        return 1
    path = muse_auth_dir() / "vault" / f"{service}.json"
    if not path.exists():
        print(f"no vault credential for '{service}'", file=sys.stderr)
        return 1
    payload = json.loads(path.read_text())
    print(json.dumps(payload.get("authorized_user_info"), indent=2))
    return 0


def _cmd_audit(tail: int) -> int:
    """Print the last *tail* Sentinel audit records.

    Args:
        tail: Number of records to show (none for 0).

    Returns:
        Process exit code.
    """
    try:
        with open(muse_auth_dir() / "audit.jsonl", encoding="utf-8") as log:
            # The log only grows: keep the last *tail* lines while
            # reading it, never the whole file.  (A deque holds at most
            # ``sys.maxsize`` items and refuses a larger ``maxlen``.)
            for line in deque(log, maxlen=min(tail, sys.maxsize)) if tail else ():
                print(line.rstrip("\n"))
    except FileNotFoundError:
        print("no audit records yet")
    return 0


def _record_count(text: str) -> int:
    """Parse the ``--tail`` value: a number of records, 0 or more.

    Raises:
        argparse.ArgumentTypeError: When *text* is negative.
        ValueError: When *text* is not an integer.
    """
    count = int(text)
    if count < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return count


def main(argv: list[str] | None = None) -> int:
    """Entry point for the Muse-auth CLI.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="muse_auth", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("import").add_argument("service")
    p_grant = sub.add_parser("grant")
    p_grant.add_argument("service")
    p_grant.add_argument("action", choices=["read", "write"])
    p_grant.add_argument("--scope", default="once",
                         choices=["once", "session", "perpetual", "ttl"])
    p_grant.add_argument("--ttl", type=float, default=0.0)
    p_revoke = sub.add_parser("revoke")
    p_revoke.add_argument("service")
    p_revoke.add_argument("action", nargs="?", default="")
    sub.add_parser("export").add_argument("service")
    sub.add_parser("clear").add_argument("service")
    p_audit = sub.add_parser("audit")
    p_audit.add_argument("--tail", type=_record_count, default=20)
    sub.add_parser("daemon")
    sub.add_parser("stop")
    args = parser.parse_args(argv)

    if args.cmd == "status":
        return _cmd_status()
    if args.cmd == "import":
        return _cmd_import(args.service)
    if args.cmd == "grant":
        grant_id = grant(args.service, args.action, args.scope, args.ttl)
        print(f"granted ({args.scope}) id={grant_id}")
        return 0
    if args.cmd == "revoke":
        print(f"revoked {revoke(args.service, args.action)} grant(s)")
        return 0
    if args.cmd == "export":
        return _cmd_export(args.service)
    if args.cmd == "clear":
        clear_credentials(args.service)
        print(f"cleared '{args.service}' from the vault")
        return 0
    if args.cmd == "audit":
        return _cmd_audit(args.tail)
    if args.cmd == "daemon":
        from kiss.agents.third_party_agents.muse_auth.daemon import main as daemon_main

        daemon_main()
        return 0
    if not stop_daemon():
        print("the daemon did not stop", file=sys.stderr)
        return 1
    print("daemon stopped")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised as a subprocess
    sys.exit(main())

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""authd: the daemon-side credential vault with surrogation.

Stores each connector service's OAuth authorized-user info under
``$KISS_HOME/muse_auth/vault/<service>.json`` (directory 0700, files
0600), mints opaque surrogate tokens bound to a single service, and
resolves surrogates back to a real bearer token — refreshing the
underlying Google credential when it has expired.  Only the daemon
process instantiates this class; agent processes never import it.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import math
import re
import secrets
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import requests
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

from kiss.agents.third_party_agents._channel_agent_utils import write_private_file
from kiss.agents.third_party_agents.muse_auth import bounded_http
from kiss.agents.third_party_agents.muse_auth._common import SURROGATE_PREFIX, muse_auth_dir

# The only token-endpoint error strings ever relayed into an error
# message: the RFC 6749 / RFC 8628 authorization-server error codes.  A
# shape-based rule is not enough — a reflected secret can itself look
# like a plausible identifier.
_OAUTH_ERROR_CODES = frozenset(
    {
        "access_denied",
        "authorization_pending",
        "bad_refresh_token",
        "expired_token",
        "invalid_client",
        "invalid_grant",
        "invalid_request",
        "invalid_scope",
        "server_error",
        "slow_down",
        "temporarily_unavailable",
        "unauthorized_client",
        "unsupported_grant_type",
        "unsupported_response_type",
    }
)


# Longest plausible access-token lifetime (30 days).  A cached expiry
# beyond this — from a buggy earlier build or a hostile token endpoint
# — is treated as malformed on both the write and the read path.
_MAX_CACHE_LIFETIME = 30 * 86400.0

REFRESH_SECONDS = 60.0
"""What one resolution of a token may take in all: its wait for a refresh
that is under way and its own exchange with the token endpoint.  A timeout
of the exchange bounds each read, not the answer: an endpoint that sent a
byte now and then kept the refresh, and every request waiting for it."""


class TokenRefusedError(RuntimeError):
    """The token endpoint refused the stored grant: only a new sign-in helps.

    Raised for the statuses RFC 6749 section 5.2 gives a refusal (HTTP
    400, or 401 for the client), as opposed to an endpoint that could
    not be asked (transport failure, 5xx, rate limit).
    """


class _TokenEndpointRedirectError(Exception):
    """Internal: the OAuth token endpoint answered with a 3xx status."""

    def __init__(self, status: int) -> None:
        super().__init__(str(status))
        self.status = status


def _access_token_usable(entry: dict[str, Any]) -> bool:
    """Return whether *entry* holds an access token that is still valid.

    Rejects a non-finite/NaN OR implausibly-far-future persisted expiry
    (an ``inf`` or a ``1e308`` written by an earlier build) before
    trusting the token: it must never read as valid forever.  The
    ceiling mirrors the write-path clamp (30 days); the 60 s skew means
    a token about to expire mid-request is never handed out.

    Args:
        entry: A dict with ``access_token`` and ``expires_at`` keys
            (a client-credentials cache or an ``oauth2_refresh_token``
            credential).

    Returns:
        True when the stored access token can be used as is.
    """
    try:
        expires_at = float(entry.get("expires_at", 0.0))
    except (TypeError, ValueError, OverflowError):  # 10**400 is a JSON integer too
        expires_at = 0.0
    now = time.time()
    return bool(
        entry.get("access_token")
        and math.isfinite(expires_at)
        and now < expires_at - 60.0
        and expires_at <= now + _MAX_CACHE_LIFETIME + 60.0
    )


def _token_lifetime(data: dict[str, Any]) -> float:
    """Return the sanitized ``expires_in`` of a token response, in seconds.

    A non-finite, non-positive, or absurd lifetime must not create a
    token that never expires (or non-RFC-8259 JSON).

    Args:
        data: The decoded token response.

    Returns:
        The announced lifetime clamped to ``(0, 30 days]``, else 3600.
    """
    try:
        lifetime = float(data.get("expires_in", 3600.0))
    except (TypeError, ValueError, OverflowError):
        lifetime = 3600.0
    if not math.isfinite(lifetime) or not 0.0 < lifetime <= _MAX_CACHE_LIFETIME:
        lifetime = 3600.0
    return lifetime


def _token_endpoint_exchange(
    service: str, token_url: str, form: dict[str, str], what: str, seconds: float
) -> dict[str, Any]:
    """POST a grant to an OAuth token endpoint and return the token body, within *seconds*.

    Like the boundary and the Google refresh, the exchange is immune to
    ambient proxy/netrc environment configuration.  It never follows a
    redirect: only the stored ``token_url`` was pinned at enrollment,
    and a 307/308 would forward the secret-bearing POST body to an
    unvalidated origin.

    Args:
        service: Connector service name (for messages).
        token_url: The pinned token endpoint.
        form: The URL-encoded grant parameters (may carry secrets).
        what: Short description of the grant for error messages.
        seconds: The time the exchange has in all, however slowly the
            endpoint answers (:func:`~.bounded_http.session_within`).

    Returns:
        The decoded JSON body, guaranteed to carry ``access_token``.

    Raises:
        RuntimeError: When the exchange fails (a
            :class:`TokenRefusedError` when the endpoint refused the
            grant itself).  Messages never contain
            a secret: transport errors are reduced to the exception
            class plus the (credential-free) token URL, and endpoint
            refusals carry only a known OAuth error code or the HTTP
            status.
    """
    try:
        with bounded_http.session_within(seconds) as session:
            # GitHub answers form-encoded unless JSON is requested explicitly.
            resp = session.post(
                token_url,
                data=form,
                headers={"Accept": "application/json"},
                timeout=min(30.0, seconds),
                allow_redirects=False,
            )
        if 300 <= resp.status_code < 400:
            raise _TokenEndpointRedirectError(resp.status_code)
        try:
            data = resp.json() if resp.content else {}
        except ValueError:
            if resp.ok:
                raise
            data = {}  # a refusal is told by its status, with or without a JSON body
    except _TokenEndpointRedirectError as redirect:
        raise RuntimeError(
            f"the token endpoint at {token_url} answered with a redirect "
            f"(HTTP {redirect.status}); refusing to follow it with the "
            f"'{service}' credentials"
        ) from None
    except Exception as e:
        raise RuntimeError(
            f"{type(e).__name__} during the '{service}' {what} at {token_url}"
        ) from None
    token = data.get("access_token") if isinstance(data, dict) else None
    if not resp.ok or not token:
        # Never relay arbitrary endpoint text (it can reflect the
        # request form verbatim or in reversible encodings): expose
        # the error only when it is a known OAuth error code.
        hint = data.get("error") if isinstance(data, dict) else None
        detail = (
            hint
            if isinstance(hint, str) and hint in _OAUTH_ERROR_CODES
            else (f"HTTP {resp.status_code}")
        )
        error = TokenRefusedError if resp.status_code in (400, 401) else RuntimeError
        raise error(f"the token endpoint at {token_url} refused the '{service}' {what}: {detail}")
    return dict(data)


def _usable_token(service: str, payload: dict[str, Any]) -> str | None:
    """Return the token a vault entry yields as stored, without a round trip.

    Args:
        service: Connector service name (for messages).
        payload: The loaded vault payload.

    Returns:
        The stored bearer token or the unexpired access token, else
        ``None``: the entry needs :func:`_refresh` first.

    Raises:
        RuntimeError: When a Google credential is neither valid nor refreshable.
    """
    info = payload["authorized_user_info"]
    kind = info.get("kind")
    if kind == "bearer":
        # Plain bearer-token services (Notion, GitHub, ...): the stored
        # token is the credential itself.
        return str(info["token"])
    if kind == "oauth2_client_credentials":
        cache = payload.get("cached_token") or {}
        return str(cache["access_token"]) if _access_token_usable(cache) else None
    if kind == "oauth2_refresh_token":
        return str(info["access_token"]) if _access_token_usable(info) else None
    creds = Credentials.from_authorized_user_info(info, payload.get("scopes") or None)
    if creds.valid:
        return str(creds.token)
    if not (creds.expired and creds.refresh_token):
        raise RuntimeError(f"vault credential for '{service}' is not refreshable")
    return None


def _refresh(service: str, payload: dict[str, Any], seconds: float) -> str:
    """Get a new access token for an entry whose stored one ran out, within *seconds*.

    The exchange happens HERE in the daemon: the agent process never
    sees the client secret, the refresh token or the acquired token.
    *payload* is updated in place (its generation is kept): a
    client-credentials entry caches the token, a refresh-token entry
    replaces its access token and, for providers that rotate refresh
    tokens (Twitch, Microsoft), its refresh token; an entry carrying a
    ``client_secret`` (a Google "Desktop app" client) sends it with the
    grant.  This waits for the token endpoint, so it must NOT be called
    with the vault lock held.

    Args:
        service: Connector service name (for messages).
        payload: The loaded vault payload (mutated with the new tokens).
        seconds: The time the exchange has in all, however slowly the
            endpoint answers.

    Returns:
        The acquired access token.

    Raises:
        RuntimeError: When the exchange fails or is not over in time
            (credential-free message; see :func:`_token_endpoint_exchange`).
    """
    info = payload["authorized_user_info"]
    kind = info.get("kind")
    if kind == "oauth2_client_credentials":
        form = {
            "grant_type": "client_credentials",
            "client_id": str(info["client_id"]),
            "client_secret": str(info["client_secret"]),
        }
        if info.get("token_scope"):
            form["scope"] = str(info["token_scope"])
        data = _token_endpoint_exchange(
            service, str(info["token_url"]), form, "client-credentials exchange", seconds
        )
        payload["cached_token"] = {
            "access_token": str(data["access_token"]),
            "expires_at": time.time() + _token_lifetime(data),
        }
        return str(data["access_token"])
    if kind == "oauth2_refresh_token":
        form = {
            "grant_type": "refresh_token",
            "refresh_token": str(info["refresh_token"]),
            "client_id": str(info["client_id"]),
        }
        if info.get("client_secret"):
            form["client_secret"] = str(info["client_secret"])
        if info.get("token_scope"):
            form["scope"] = str(info["token_scope"])
        data = _token_endpoint_exchange(
            service, str(info["token_url"]), form, "token refresh", seconds
        )
        info["access_token"] = str(data["access_token"])
        if data.get("refresh_token"):
            info["refresh_token"] = str(data["refresh_token"])
        info["expires_at"] = time.time() + _token_lifetime(data)
        return str(info["access_token"])
    creds = Credentials.from_authorized_user_info(info, payload.get("scopes") or None)
    # The refresh carries the refresh token to Google's token endpoint:
    # like the boundary itself, it must be immune to ambient proxy/netrc
    # environment configs.
    try:
        with bounded_http.session_within(seconds) as session:
            creds.refresh(Request(session=session))
    except requests.Timeout:
        raise RuntimeError(f"Timeout during the '{service}' token refresh") from None
    payload["authorized_user_info"] = json.loads(creds.to_json())
    return str(creds.token)


# A surrogate: the prefix, its service, a 16-digit nonce and the 32-digit tag of the nonce.
_SURROGATE_RE = re.compile(re.escape(SURROGATE_PREFIX) + r"(.+)\.([0-9a-f]{16})([0-9a-f]{32})")


def _surrogate_tag(key: bytes, nonce: str) -> str:
    """Return the 32 hex digits that make *nonce* a surrogate of the service *key* signs for."""
    return hmac.new(key, nonce.encode(), "sha256").hexdigest()[:32]


_PRE_GENERATION = "pre-generation"


def _check_generation(service: str, payload: dict[str, Any], generation: str | None) -> None:
    """Raise if the entry *payload* just read is no longer of *generation*.

    Args:
        service: Connector service name.
        payload: The service's entry, read under the vault lock.
        generation: The generation the caller's request is pinned
            to; ``None`` skips the check.

    Raises:
        RuntimeError: When the credential was replaced since.
    """
    if generation is not None and _generation_of(payload) != generation:
        raise RuntimeError(f"the '{service}' credential was replaced after this request started")


def _generation_of(payload: dict[str, Any]) -> str:
    """Return the credential generation of a vault entry's *payload*.

    Args:
        payload: The entry's stored payload; ``{}`` for no entry.

    Returns:
        The entry's nonce, a fixed marker for an entry stored before
        generations existed, or ``""`` for no entry: an entry that is
        cleared never reads like the one that was there.
    """
    if not payload:
        return ""
    return str(payload.get("generation") or _PRE_GENERATION)


class CredentialVault:
    """Daemon-owned store of real OAuth credentials plus surrogate minting."""

    def __init__(self) -> None:
        # Reentrant so callers can compose multi-step critical sections
        # via :meth:`locked` around the single-step vault methods.
        self._lock = threading.RLock()
        # service -> the key that signs its surrogates.  A surrogate is
        # valid while its service's key is: the key goes with every
        # store and clear of the service, and all keys die with the
        # daemon.  Surrogates are worthless outside the boundary.
        self._surrogate_keys: dict[str, bytes] = {}
        # service -> set once the token refresh under way for its entry is
        # over, or the entry was replaced or deleted (_entry_gone).
        self._refreshes: dict[str, threading.Event] = {}

    def _entry_gone(self, service: str) -> None:
        """Drop what belongs to the entry of *service* just replaced or deleted (lock held).

        Surrogates minted against the old credential or host scope die
        with it, so an old handle can never spend the new token (or ship
        the old token under the new host scope).  A refresh under way is
        for the credential that is gone and what it returns is dropped:
        the requests waiting for it read the entry again now, not when
        its endpoint answers, and a refresh of the new entry does not
        queue behind it.
        """
        self._surrogate_keys.pop(service, None)
        under_way = self._refreshes.pop(service, None)
        if under_way is not None:
            under_way.set()

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the vault lock across a multi-step critical section.

        The lock is reentrant, so the vault methods called inside the
        section acquire it again without deadlocking.  Two compositions
        need this:

        * the daemon's atomic store-if-absent — the presence check,
          candidate validation, and conditional write form ONE critical
          section, so a concurrent authoritative store either lands
          before the section (making the candidate irrelevant,
          ``created=False``) or after it, never in between;
        * the boundary's transport-write gate — the credential
          generation is re-checked and the credential-bearing request
          head is written to the (already-connected) socket under the
          lock, so a rotation can never complete between the check and
          the moment the credential bytes are emitted.

        Never hold this lock across a wait for a network PEER (a
        response read): the peer could itself trigger a rotation whose
        store would then deadlock against this lock.

        Yields:
            None while the lock is held.
        """
        with self._lock:
            yield

    def _vault_dir(self) -> Path:
        """Return the vault directory, without creating it.

        Only :meth:`store` creates it: a read, clear or sweep after the
        ``KISS_HOME`` was deleted must not bring the deleted tree back
        (the daemon serving it exits once its state directory is gone).

        Returns:
            Path to ``$KISS_HOME/muse_auth/vault``.
        """
        return muse_auth_dir() / "vault"

    def _entry_path(self, service: str) -> Path:
        """Return the vault file for *service*.

        Args:
            service: Connector service name (e.g. ``"gmail"``).

        Returns:
            Path to ``<vault>/<service>.json``.
        """
        return self._vault_dir() / f"{service}.json"

    def has_credentials(self, service: str) -> bool:
        """Return whether the vault holds a credential for *service*.

        Args:
            service: Connector service name.

        Returns:
            True when an enrollment exists.
        """
        return self._entry_path(service).exists()

    def store(
        self,
        service: str,
        authorized_user_info: dict[str, Any],
        scopes: list[str],
        hosts: list[str] | None = None,
        insecure_hosts: list[str] | None = None,
        only_if_absent: bool = False,
    ) -> bool:
        """Persist a service's real OAuth credential into the vault.

        Args:
            service: Connector service name.
            authorized_user_info: Google authorized-user JSON dict
                (token, refresh_token, client_id, client_secret, ...),
                or ``{"kind": "bearer"|"header", ...}`` for plain-token
                services.
            scopes: OAuth scopes the credential was granted.
            hosts: Extra hostnames the credential may be spent against
                (consent-time allowlist extension, e.g. a self-hosted
                Firecrawl instance); merged with the built-in hosts by
                Sentinel.
            insecure_hosts: Hostnames the credential may reach over
                plain HTTP (consent-time exception for services the
                user pointed at an ``http://`` base URL, e.g. a LAN
                Home Assistant instance); implicitly part of the host
                allowlist.
            only_if_absent: When True, store ATOMICALLY only if the
                service has no credential yet (auto-migration's
                store-if-absent); an existing credential is left
                untouched.  The absence check and the write happen under
                one lock, so a concurrent writer cannot slip a credential
                in between them.

        Returns:
            True when this call wrote the credential; False only when
            *only_if_absent* was set and a credential already existed.
        """
        with self._lock:
            if only_if_absent and self._entry_path(service).exists():
                return False
            payload: dict[str, Any] = {
                "authorized_user_info": authorized_user_info,
                "scopes": scopes,
                # Every store starts a new generation: in-flight
                # requests pinned to the previous generation abort
                # instead of spending this credential (token refreshes
                # rewrite the payload in place, preserving the
                # generation, so they never abort anything).
                "generation": secrets.token_hex(8),
            }
            if hosts:
                payload["hosts"] = list(hosts)
            if insecure_hosts:
                payload["insecure_hosts"] = list(insecure_hosts)
            folder = self._vault_dir()
            folder.mkdir(parents=True, exist_ok=True)
            folder.chmod(0o700)
            write_private_file(self._entry_path(service), json.dumps(payload))
            self._entry_gone(service)
        return True

    def sweep_stale_pending(self, max_age_seconds: float = 300.0) -> None:
        """Delete abandoned candidate-validation scratch vault files.

        Candidate validation enrolls a ``<root>-pending-<hex>`` file and
        removes it in a ``finally``; a validation caller killed before
        that ``finally`` runs would leave the file behind.  These
        scratch entries are short-lived by construction, so any pending
        file older than *max_age_seconds* is swept.

        Args:
            max_age_seconds: Age past which a pending file is removed.
        """
        import time

        from kiss.agents.third_party_agents.muse_auth._common import scratch_root

        cutoff = time.time() - max_age_seconds
        with self._lock:
            for path in self._vault_dir().glob("*-pending-*.json"):
                # Only the exact token-exchange scratch grammar, so a
                # legitimate per-workspace service whose name contains
                # "-pending-" (e.g. slack-pending-<hash>) is never swept.
                if not scratch_root(path.stem):
                    continue
                try:
                    if path.stat().st_mtime < cutoff:
                        path.unlink()
                        self._entry_gone(path.stem)
                except OSError:
                    continue

    def _payload(self, service: str) -> dict[str, Any]:
        """Load a service's vault payload, tolerating absence.

        Args:
            service: Connector service name.

        Returns:
            The stored payload dict, or ``{}`` when the service is not
            enrolled or the file is unreadable or holds no JSON object.
        """
        try:
            payload = json.loads(self._entry_path(service).read_text())
        except (OSError, ValueError, RecursionError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def enrolled_hosts(self, service: str) -> tuple[str, ...]:
        """Return the extra hosts enrolled with a service's credential.

        Insecure enrollment hosts are included: consenting to reach a
        host over plain HTTP implies the host is allowed at all.

        Args:
            service: Connector service name.

        Returns:
            Hostnames stored at enrollment time, or ``()`` when the
            service is not enrolled or declared none.
        """
        with self._lock:
            payload = self._payload(service)
        return tuple(str(h) for h in payload.get("hosts", [])) + tuple(
            str(h) for h in payload.get("insecure_hosts", [])
        )

    def enrolled_insecure_hosts(self, service: str) -> tuple[str, ...]:
        """Return the hosts the credential may reach over plain HTTP.

        Args:
            service: Connector service name.

        Returns:
            The consent-time insecure hostnames, or ``()``.
        """
        with self._lock:
            payload = self._payload(service)
        return tuple(str(h) for h in payload.get("insecure_hosts", []))

    def generation(self, service: str) -> str:
        """Return the current credential generation for *service*.

        Args:
            service: Connector service name.

        Returns:
            The generation nonce written by :meth:`store`, a fixed
            marker for a pre-upgrade entry without one, or ``""`` when
            the service has no entry.
        """
        with self._lock:
            return _generation_of(self._payload(service))

    def clear(self, service: str, generation: str | None = None) -> None:
        """Delete a service's vault entry and invalidate its surrogates.

        Args:
            service: Connector service name.
            generation: When given, the entry goes only while it is
                still of that generation (:meth:`generation`): one
                stored since is another sign-in, and stays.
        """
        with self._lock:
            if generation is not None and generation != self.generation(service):
                return
            path = self._entry_path(service)
            if path.exists():
                path.unlink()
            self._entry_gone(service)

    def mint_surrogate(self, service: str) -> str:
        """Mint a fresh surrogate token bound to *service*.

        The vault keeps no record of a surrogate: it is valid while the
        key that signed it is the service's, that is until the next
        store or clear of the service or the daemon's exit.  A backend
        that mints one each time it is opened therefore leaves nothing
        behind when it is closed.

        Args:
            service: Connector service name; must be enrolled.

        Returns:
            An opaque ``muse-sgt.<service>.<hex>`` token.

        Raises:
            KeyError: When the service has no vault credential.
        """
        with self._lock:
            # Check-and-mint under the lock so a concurrent clear()
            # cannot leave a freshly minted surrogate alive for a
            # credential that was just removed.
            if not self._entry_path(service).exists():
                raise KeyError(f"no vault credential for service '{service}'")
            key = self._surrogate_keys.setdefault(service, secrets.token_bytes(32))
        nonce = secrets.token_hex(8)
        return f"{SURROGATE_PREFIX}{service}.{nonce}{_surrogate_tag(key, nonce)}"

    def surrogate_service(self, surrogate: str) -> str | None:
        """Return the service a minted surrogate is bound to.

        Args:
            surrogate: Token presented by an agent.

        Returns:
            The bound service name, or ``None`` for unknown surrogates.
        """
        match = _SURROGATE_RE.fullmatch(surrogate) if isinstance(surrogate, str) else None
        if match is None:
            return None
        service, nonce, tag = match.groups()
        with self._lock:
            key = self._surrogate_keys.get(service)
        if key is None or not hmac.compare_digest(tag, _surrogate_tag(key, nonce)):
            return None
        return str(service)

    def placement(self, service: str) -> str:
        """Return where a service's credential travels, without the value.

        Lets the boundary know — before Sentinel sees the URL — whether
        the request URL itself embeds the credential (so path-placed
        surrogates can be redacted from decisions and the audit log).

        Args:
            service: Connector service name.

        Returns:
            ``"header"``, ``"query"``, or ``"path"`` (unenrolled and
            token-resolving kinds report ``"header"``, where the
            eventual ``Authorization: Bearer`` credential travels).
        """
        with self._lock:
            info = self._payload(service).get("authorized_user_info", {})
        kind = info.get("kind") if isinstance(info, dict) else None
        return kind if kind in ("query", "path") else "header"

    def resolve_credential(
        self, service: str, generation: str | None = None
    ) -> tuple[str, str, str]:
        """Return the real credential and where the boundary must place it.

        ``{"kind": "header"}`` credentials (e.g. Brave Search's
        ``X-Subscription-Token``) are sent verbatim in their declared
        header; ``{"kind": "query"}`` credentials (BlueBubbles'
        ``password``, Synology's webhook ``token``) are spliced into the
        request URL's query string; ``{"kind": "path"}`` credentials
        (Telegram's ``/bot<token>/...``) replace the surrogate inside
        the URL path; every other kind resolves through
        :meth:`resolve_token` into ``Authorization: Bearer <token>``.

        Args:
            service: Connector service name.
            generation: When given, the vault generation the caller's
                request is pinned to; resolution fails if the credential
                was replaced since (a token refresh keeps the
                generation, so it never trips this check).

        Raises:
            KeyError: When the service has no vault credential.
            RuntimeError: When the stored credential is unusable or was
                replaced after the caller's request started.

        Returns:
            ``(placement, name, value)`` where *placement* is
            ``"header"`` or ``"query"``, *name* is the header or query
            parameter name, and *value* is the real credential.
        """
        with self._lock:
            path = self._entry_path(service)
            if not path.exists():
                raise KeyError(f"no vault credential for service '{service}'")
            payload = json.loads(path.read_text())
        info = payload["authorized_user_info"]
        kind = info.get("kind")
        if kind not in ("header", "query", "path"):
            # Token kinds are checked by resolve_token, on the entry it reads.
            return "header", "Authorization", f"Bearer {self.resolve_token(service, generation)}"
        _check_generation(service, payload, generation)
        if kind == "header":
            return "header", str(info["header"]), str(info["token"])
        if kind == "query":
            return "query", str(info["param"]), str(info["token"])
        # Path placement has no header/parameter name: the value
        # replaces the surrogate inside the URL path itself.
        return "path", "", str(info["token"])

    def token_status(self, service: str) -> str:
        """Return whether *service*'s credential still yields a token, without handing it out.

        An access token that has not expired answers ``"ACTIVE"`` with no
        round trip; an expired one is refreshed like any request would,
        so ``"EXPIRED"`` is the token endpoint's own answer.

        Args:
            service: Connector service name.

        Returns:
            ``"ACTIVE"``, ``"EXPIRED"`` when the token endpoint refused
            the stored grant, or ``"UNKNOWN"`` when it could not be asked.

        Raises:
            KeyError: When the service has no vault credential.
        """
        try:
            self.resolve_token(service)
        except TokenRefusedError:
            return "EXPIRED"
        except RuntimeError:
            return "UNKNOWN"
        return "ACTIVE"

    def resolve_token(self, service: str, generation: str | None = None) -> str:
        """Return a currently valid real bearer token for *service*.

        Loads the vault credential, refreshes it against its token
        endpoint when expired, and persists the refreshed credential.
        The refresh waits for the endpoint WITHOUT the vault lock, so
        the stores, clears and requests of other services go on
        meanwhile.  One refresh runs per entry at a time (a request
        that arrives during it waits and uses its token), and its
        result is stored and returned only while the entry is still the
        generation it was made for: a store or clear of the service
        lets the waiting requests go at once (:meth:`_entry_gone`).
        Never call this with the vault lock held.

        Args:
            service: Connector service name.
            generation: When given, the vault generation the caller's
                request is pinned to; resolution fails if the credential
                was replaced since.

        Returns:
            The real OAuth2 access token.

        Raises:
            KeyError: When the service has no vault credential.
            RuntimeError: When the stored credential is unusable, cannot
                be refreshed (within :data:`REFRESH_SECONDS`, the wait
                for a refresh under way included), or was replaced
                after the caller's request started.
        """
        ends = time.monotonic() + REFRESH_SECONDS
        timed_out = RuntimeError(
            f"the '{service}' token was not refreshed within {REFRESH_SECONDS:g}s"
        )
        while True:
            mine = threading.Event()
            # The wait for the vault lock is spent from the same budget.
            if not self._lock.acquire(timeout=max(0.0, ends - time.monotonic())):
                raise timed_out
            try:
                path = self._entry_path(service)
                if not path.exists():
                    raise KeyError(f"no vault credential for service '{service}'")
                payload = json.loads(path.read_text())
                _check_generation(service, payload, generation)
                token = _usable_token(service, payload)
                if token is not None:
                    return token
                under_way = self._refreshes.setdefault(service, mine)
            finally:
                self._lock.release()
            left = ends - time.monotonic()
            try:
                if left <= 0:
                    raise timed_out
                if under_way is not mine:
                    # One refresh per entry: wait for it, as long as this call
                    # has, then read the entry again.
                    under_way.wait(left)
                    continue
                # Replaced or cleared meanwhile, the old entry's token or failure
                # is neither stored nor handed out: the next round reads the new
                # entry (and a request pinned to the old one fails as replaced).
                try:
                    token = _refresh(service, payload, left)
                except Exception:
                    with self._lock:
                        if self.generation(service) == _generation_of(payload):
                            raise
                    continue
                with self._lock:
                    if self.generation(service) == _generation_of(payload):
                        write_private_file(path, json.dumps(payload))
                        return token
            finally:
                if under_way is mine:
                    with self._lock:
                        # Retired by a store or clear, it is no longer there, and
                        # a refresh of the new entry may be: that one is not ended.
                        if self._refreshes.get(service) is mine:
                            del self._refreshes[service]
                        mine.set()

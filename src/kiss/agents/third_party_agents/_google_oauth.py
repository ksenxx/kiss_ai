# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Google sign-in and transport for the six Google Workspace agents.

Gmail, Calendar, Drive, Docs, Sheets and Chat talk to Google directly:
the user signs in through an OAuth client of type "Desktop app" and
every API call goes from this machine to a Google host, signed with a
token Google issued to that client.  No third party is involved.

A service is connected exactly when ``<service>/oauth.json`` under
``$KISS_HOME/third_party_agents`` records a sign-in:

1. ``authenticate_<service>()`` (:func:`start_connect`) starts Google's
   authorization-code flow for installed apps with PKCE and the fixed
   loopback redirect of :mod:`._oauth_apps`, asking only for the scopes
   that service's tools need (:data:`SCOPES`), and opens the consent
   page in the user's browser.  Without an OAuth client it answers
   ``client_required`` and opens the console page that creates one.
2. ``finish_<service>_auth()`` (:func:`finish_connect`) exchanges the
   code once the redirect has landed and stores the token pair: in the
   Muse vault when Muse-auth is on (the daemon refreshes it and this
   process only ever holds a surrogate; ``oauth.json`` then keeps the
   client ID and the granted scope), otherwise in ``oauth.json`` itself
   (0600), refreshed here before it expires.  A pair found in the file
   while Muse-auth is on moves into the vault on first use.
3. :class:`GoogleSession` gives the REST backends the ``requests`` call
   shape and :class:`GoogleHttp` gives ``googleapiclient`` the
   ``httplib2`` shape, so the agents' request code does not know where
   the token lives.

One client serves all six services (the pair saved in
``google/oauth_client.json``: the one passed to an authenticate tool,
or the "Desktop app" client an earlier KISS version signed in with;
else the KISS app of :mod:`._oauth_apps`), but each service has its own
token, so :func:`clear_connection` disconnects that service alone.  It
does not call Google's revocation endpoint: revoking any one token cancels the
user's whole grant to the client's Cloud project ("removes all OAuth
2.0 scopes previously granted to a project", Google's OAuth 2.0 guide
for desktop apps), which would disconnect the other five services and
the user's other machines.  The user removes the grant itself at
https://myaccount.google.com/permissions.

A service can hold several Google accounts
(:mod:`.channel_accounts`): each has its own ``oauth.json`` (the
account ``work``'s is ``<service>/accounts/work/oauth.json``) and its
own vault entry (``<service>-work``), and every function here works on
the account the calling code is bound to.  The OAuth client is one for
all of them.

``GOOGLE_OAUTH_BASE`` moves the authorization and token endpoints, and
``GOOGLE_API_BASE`` every API host, to a stand-in server.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

from kiss.agents.third_party_agents import _oauth_apps, channel_accounts
from kiss.agents.third_party_agents._channel_agent_utils import (
    GATEWAY_FILE_PREFIX,
    config_file_lock,
    enroll_credential,
    write_private_file,
)
from kiss.agents.third_party_agents._device_auth import (
    ConsentSession,
    LoopbackPkceSession,
    PkceProvider,
    TokenGrant,
    consent_pending,
    consent_required,
)
from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled
from kiss.agents.third_party_agents.muse_auth.client import (
    MuseAuthError,
    MuseBoundarySession,
    clear_credentials,
    mint_surrogate,
    store_credentials,
    token_status,
    vault_has_credentials,
)
from kiss.core.browser_handoff import portal_handoff
from kiss.core.config import kiss_home

_AUTH = "https://www.googleapis.com/auth/"

# KISS service name -> the OAuth scopes its tools need, and no more.
# Docs and Sheets list their files through the Drive API.
SCOPES: dict[str, tuple[str, ...]] = {
    "gmail": (_AUTH + "gmail.modify",),
    "google_calendar": (_AUTH + "calendar.events", _AUTH + "calendar.calendarlist.readonly"),
    "google_drive": (_AUTH + "drive",),
    "google_docs": (_AUTH + "documents", _AUTH + "drive.metadata.readonly"),
    "google_sheets": (_AUTH + "spreadsheets", _AUTH + "drive.metadata.readonly"),
    "googlechat": (
        _AUTH + "chat.spaces",
        _AUTH + "chat.memberships.readonly",
        _AUTH + "chat.messages",
    ),
}

# Google's one-page setup for a single-account ("Personal") app: it
# creates the project, the consent configuration and the client, shows
# no "unverified app" screen and issues refresh tokens that do not
# expire after seven days.
_CLIENT_PAGE = (
    "https://console.cloud.google.com/auth/overview/personal?clientType=desktop&isAgent=true"
)
_ENABLE_APIS_PAGE = (
    "https://console.cloud.google.com/flows/enableapi?apiid=gmail.googleapis.com,"
    "calendar-json.googleapis.com,drive.googleapis.com,docs.googleapis.com,"
    "sheets.googleapis.com,chat.googleapis.com"
)

# Seconds a request of ``googleapiclient`` (which passes none) may take.
_TIMEOUT = 60


class SignInExpiredError(RuntimeError):
    """Google refused a service's refresh token: only a new sign-in helps."""


def service_dir(service: str) -> Path:
    """Return a Google service's state directory, honoring ``KISS_HOME``.

    Args:
        service: KISS service name (e.g. ``"google_drive"``).

    Returns:
        ``$KISS_HOME/third_party_agents/<service>``.
    """
    return kiss_home() / "third_party_agents" / service


def _record_path(service: str) -> Path:
    """Return the file that records the sign-in of *service*'s bound account."""
    return channel_accounts.path(service_dir(service), "oauth.json")


def _client_path() -> Path:
    """Return the file holding the OAuth client an authenticate tool saved."""
    return service_dir("google") / "oauth_client.json"


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object file, returning ``{}`` when missing or invalid."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError, RecursionError):  # unreadable, not JSON, nested too deep
        return {}
    return data if isinstance(data, dict) else {}


def google_client() -> tuple[str, str]:
    """Return the OAuth client a new Google sign-in uses.

    Returns:
        ``(client_id, client_secret)``: the pair an authenticate tool
        saved, else the KISS app of :mod:`._oauth_apps` (its environment
        override or the embedded one); two empty strings when there is
        none.
    """
    saved = _read_json(_client_path())
    if saved.get("client_id"):
        return str(saved["client_id"]), str(saved.get("client_secret") or "")
    return _oauth_apps.oauth_client_id("google"), _oauth_apps.oauth_client_secret("google")


def _save_client(client_id: str, client_secret: str) -> None:
    """Save the OAuth client all six Google services sign in with (0600).

    The caller holds the lock of the client's file
    (:func:`~kiss.agents.third_party_agents._channel_agent_utils.config_file_lock`).
    It orders the client a user passes and the adoption of an earlier
    version's, which looks for a client and saves one under it
    (:func:`_adopt_earlier_client`), so the adopted client never
    replaces one that was passed meanwhile.
    """
    write_private_file(
        _client_path(), json.dumps({"client_id": client_id, "client_secret": client_secret})
    )


def _adopt_earlier_client(service: str) -> None:
    """Save the OAuth client an earlier KISS version signed in with, when none is configured.

    That version read a "Desktop app" client from the ``credentials.json``
    the Cloud console offers for download, kept in a service's directory
    or in the shared ``google`` one.  Who made such a client is not asked
    to make another, and a clear that empties the directory does not
    lose it.  A file of any other kind is left alone (a "Web
    application" client cannot redirect to the loopback port).

    Args:
        service: KISS service name; its own directory is looked at first.
    """
    with config_file_lock(_client_path()):
        if all(google_client()):
            return
        for folder in (service, "google", *SCOPES):
            client = _read_json(service_dir(folder) / "credentials.json").get("installed")
            if isinstance(client, dict) and client.get("client_id") and client.get("client_secret"):
                _save_client(str(client["client_id"]), str(client["client_secret"]))
                return


def _provider() -> PkceProvider:
    """Return Google's authorization and token endpoints."""
    base = os.environ.get("GOOGLE_OAUTH_BASE", "").rstrip("/")
    if base:
        return PkceProvider(f"{base}/o/oauth2/v2/auth", f"{base}/token")
    return PkceProvider(
        "https://accounts.google.com/o/oauth2/v2/auth", "https://oauth2.googleapis.com/token"
    )


def _client_required(service: str) -> dict[str, Any]:
    """Build the authenticate answer when no OAuth client is configured.

    Opens the console page that creates one (see
    :func:`~kiss.core.browser_handoff.portal_handoff`).

    Args:
        service: KISS service name (used in the tool name).

    Returns:
        A JSON-ready dict with ``status: client_required`` and the steps.
    """
    return {
        "ok": False,
        "status": "client_required",
        "error": "No Google OAuth client is configured.",
        "instructions": (
            "Google signs a user in through an OAuth client of a Google Cloud "
            "project. One client of type 'Desktop app' serves Gmail, Calendar, "
            "Drive, Docs, Sheets and Chat, it is free, and it is created once, "
            "signed in to Google as the account the connectors will use. "
            f"1) On {_CLIENT_PAGE} choose the application type 'Desktop app', tick "
            "'Use this client for an AI-powered agent', accept the terms and "
            "continue. The dialog 'OAuth client created' shows the Client ID and "
            "the Client secret; Google never shows the secret again, so read both "
            f"before closing it. 2) On {_ENABLE_APIS_PAGE} pick the project of step "
            "1 (a new one is named 'personal-mode-app') and enable the six APIs. "
            f"3) Call authenticate_{service}(client_id='...', client_secret='...') "
            "with the two values; they are saved for all six Google connectors. "
            + portal_handoff(_CLIENT_PAGE)
        ),
    }


def start_connect(
    service: str, label: str, client_id: str = "", client_secret: str = ""
) -> dict[str, Any]:
    """Start signing *service* in to Google and open the consent page.

    Args:
        service: KISS service name (a key of :data:`SCOPES`).
        label: Human-readable service label.
        client_id: Client ID of a "Desktop app" OAuth client to save
            first, for all six services; empty to use the configured one.
        client_secret: That client's secret (Google's token endpoint
            refuses a Desktop client without it).

    Returns:
        The ``consent_required`` answer of
        :func:`~kiss.agents.third_party_agents._device_auth.consent_required`,
        ``status: client_required`` with the steps to create a client
        when none is configured, or ``{"ok": False, "error": ...}``.
    """
    if client_id or client_secret:
        if not (client_id and client_secret):
            return {
                "ok": False,
                "error": "Pass client_id and client_secret together: Google's token "
                "endpoint refuses a 'Desktop app' client without its secret.",
            }
        # This sign-in uses the pair it was passed, not the one it would read
        # back: another start may have saved its own by then.
        with config_file_lock(_client_path()):
            _save_client(client_id, client_secret)
    else:
        _adopt_earlier_client(service)
        client_id, client_secret = google_client()
    if not (client_id and client_secret):
        return _client_required(service)
    try:
        session = LoopbackPkceSession(
            service,
            _provider(),
            client_id,
            _oauth_apps.LOOPBACK_REDIRECT_URI,
            {"scope": " ".join(SCOPES[service]), "access_type": "offline", "prompt": "consent"},
            client_secret=client_secret,
        )
    except OSError as e:
        return {"ok": False, "error": f"Could not start the {label} sign-in: {e}"}
    session.register()
    return consent_required(service, label, session)


def finish_connect(service: str, label: str) -> dict[str, Any]:
    """Complete the sign-in started by :func:`start_connect` and store its tokens.

    Args:
        service: KISS service name.
        label: Human-readable service label.

    Returns:
        ``{"ok": True, ...}`` once the tokens are stored, the
        ``pending`` answer while the consent page is not finished, or an
        error: Google lets the user untick single permissions, and a
        grant that lacks one the tools need is refused, as is one
        without a refresh token.
    """
    session, status = ConsentSession.finish(service)
    if status == "pending":
        return consent_pending()
    if not isinstance(session, LoopbackPkceSession):
        return {"ok": False, "error": f"{label} sign-in failed: {status}"}
    grant = TokenGrant.from_session(session)
    # RFC 6749 section 5.1: a response without ``scope`` granted what was asked.
    missing = sorted(set(SCOPES[service]) - set(grant.scope.split() or SCOPES[service]))
    if missing:
        return {
            "ok": False,
            "error": f"The {label} sign-in did not grant {', '.join(missing)}. Call "
            f"authenticate_{service}() again and leave every permission ticked on "
            "Google's page.",
        }
    if not grant.refresh_token:
        return {"ok": False, "error": f"Google returned no refresh token for {label}."}
    try:
        _store(service, session, grant)
    except Exception as e:
        return {"ok": False, "error": f"storing the {label} sign-in failed: {e}"}
    return {"ok": True, "message": f"{label} connected."}


def _store(service: str, session: LoopbackPkceSession, grant: TokenGrant) -> None:
    """Persist a finished sign-in as *service*'s only one.

    The token record names the client and the token endpoint it was
    issued by, so it keeps refreshing after another client is saved.
    A client without a secret (a sign-in that renews at KISS Connect,
    which keeps the secret itself) has none in the record.

    Args:
        service: KISS service name.
        session: The finished session (client and token endpoint).
        grant: Its token grant, with a refresh token.
    """
    path = _record_path(service)
    credential = grant.vault_credential(session.provider.token_url, session.client_id)
    if session.client_secret:
        credential["client_secret"] = session.client_secret
    if muse_auth_enabled():
        enroll_credential(
            path, {"client_id": session.client_id, "scope": grant.scope}, service, credential
        )
        return
    with config_file_lock(path):
        write_private_file(path, json.dumps({**credential, "scope": grant.scope}))


def in_vault(service: str) -> bool:
    """Return whether the Muse vault holds *service*'s sign-in.

    Two file checks, so no daemon is started.  The Connectors probe
    (:mod:`.auth_status`) asks this directly, because it builds the
    agents with Muse-auth switched off.

    Args:
        service: KISS service name.

    Returns:
        True when ``oauth.json`` names the client of a sign-in and the
        vault has the service's entry: an entry without the record is
        the leftover of an older install.
    """
    record = _read_json(_record_path(service))
    return bool(record.get("client_id")) and vault_has_credentials(service)


def is_connected(service: str) -> bool:
    """Return whether *service* has a stored Google sign-in, without any network call.

    Args:
        service: KISS service name.

    Returns:
        True when ``oauth.json`` holds the token pair (with Muse-auth on
        it moves into the vault on first use, see
        :func:`_move_into_vault`) or, with Muse-auth on, names a sign-in
        the vault holds.  Whether Google still accepts it is
        :func:`connection_status`'s question.
    """
    if _read_json(_record_path(service)).get("refresh_token"):
        return True
    return muse_auth_enabled() and in_vault(service)


def _move_into_vault(service: str) -> None:
    """Move a token pair that ``oauth.json`` holds into the Muse vault.

    A sign-in made while Muse-auth was off keeps working once it is on,
    and the agent process stops holding its tokens, as with every
    Muse-covered connector's file credential.  The move runs under the
    record's lock and re-reads the record first, so it cannot enrol a
    pair that a clear deleted meanwhile; the vault is written before
    the file, so a failure leaves the pair in the file for the next try.

    Args:
        service: KISS service name.
    """
    path = _record_path(service)
    if not _read_json(path).get("refresh_token"):
        return
    with config_file_lock(path):
        record = _read_json(path)
        if record.get("refresh_token"):
            scope = str(record.pop("scope", ""))
            store_credentials(service, record, [])
            write_private_file(path, json.dumps({"client_id": record["client_id"], "scope": scope}))


def _usable(record: dict[str, Any]) -> bool:
    """Return whether *record*'s access token is good for at least another minute."""
    return bool(record.get("access_token")) and time.time() < record.get("expires_at", 0) - 60


_OAUTH_ERRORS = (
    "invalid_request",
    "invalid_client",
    "invalid_grant",
    "unauthorized_client",
    "unsupported_grant_type",
    "invalid_scope",
)
"""The reasons a token endpoint may give for a refusal (RFC 6749, section 5.2)."""


def _refusal(record: dict[str, Any], resp: requests.Response) -> str:
    """Return what the error of a refused refresh tells of the answer *resp*.

    Google's own token endpoint is quoted, as far as 200 characters go.
    Any other is the one a record names in its place (the KISS Connect
    a sign-in was made at): its answer is another party's text, and of
    it only the reason is told, when it is one of :data:`_OAUTH_ERRORS`.

    Args:
        record: The token record that was refreshed.
        resp: The 400 or 401 of its token endpoint.
    """
    if record["token_url"] == _provider().token_url:
        return resp.text[:200]
    try:
        reason = resp.json().get("error")
    except (ValueError, AttributeError):  # no JSON, or JSON that is no object
        reason = None
    return str(reason) if reason in _OAUTH_ERRORS else "no reason given"


def _access_token(service: str) -> str:
    """Return *service*'s access token from its token file, refreshed when due.

    The refresh runs under the file's lock and re-reads the record
    first, so it neither repeats a refresh another process just did nor
    writes a token back over a sign-in that was cleared meanwhile.

    The refresh token is posted to the token endpoint of the record and
    nowhere else: a token endpoint does not redirect, and one that
    answers with a redirect is not followed (a 307 or a 308 would have
    the form sent again, as it is, to the address it names).

    Args:
        service: KISS service name.

    Returns:
        A bearer token valid for at least a minute.

    Raises:
        RuntimeError: When *service* is not connected; a
            :class:`SignInExpiredError` when Google refused the refresh
            token.
        requests.RequestException: When the token endpoint could not be
            asked (unreachable, a server error, or a redirect).
    """
    path = _record_path(service)
    record = _read_json(path)
    if _usable(record):
        return str(record["access_token"])
    with config_file_lock(path):
        record = _read_json(path)
        if not record.get("refresh_token"):
            raise RuntimeError(f"{service} is not connected; call authenticate_{service}() first")
        if _usable(record):
            return str(record["access_token"])
        form = {
            "grant_type": "refresh_token",
            "refresh_token": record["refresh_token"],
            "client_id": record["client_id"],
        }
        if record.get("client_secret"):
            form["client_secret"] = record["client_secret"]
        resp = requests.post(record["token_url"], data=form, timeout=30, allow_redirects=False)
        if resp.status_code in (400, 401):
            raise SignInExpiredError(
                f"Google no longer accepts the {service} sign-in (HTTP {resp.status_code}: "
                f"{_refusal(record, resp)}); call authenticate_{service}() to sign in again"
            )
        if 300 <= resp.status_code < 400:
            raise requests.HTTPError(
                f"the token endpoint of the {service} sign-in answered with a redirect "
                f"(HTTP {resp.status_code}), which is not followed",
                response=resp,
            )
        resp.raise_for_status()
        data = resp.json()
        record["access_token"] = str(data["access_token"])
        record["expires_at"] = time.time() + float(data.get("expires_in") or 3600)
        if data.get("refresh_token"):
            record["refresh_token"] = str(data["refresh_token"])
        write_private_file(path, json.dumps(record))
        return str(record["access_token"])


def connection_status(service: str) -> str:
    """Return whether Google still accepts *service*'s stored sign-in.

    The cron pre-flight hook of every Google SEA.  An access token that
    has not expired answers without a round trip; an expired one is
    refreshed, by the Muse daemon when Muse-auth is on.

    Args:
        service: KISS service name.

    Returns:
        ``""`` when *service* is not connected, ``"ACTIVE"``,
        ``"EXPIRED"`` when Google refused the refresh token (only a new
        sign-in helps), or ``"UNKNOWN"`` when the check itself failed.
    """
    if not is_connected(service):
        return ""
    try:
        if muse_auth_enabled():
            _move_into_vault(service)
            return token_status(service)
        _access_token(service)
    except SignInExpiredError:
        return "EXPIRED"
    except Exception:
        return "UNKNOWN"
    return "ACTIVE"


def clear_connection(service: str) -> None:
    """Forget *service*'s Google sign-in on this machine.

    Removes the vault entry (also when this process runs with Muse-auth
    off: the entry and the surrogates minted for it would otherwise
    outlive the clear), deletes every file in the bound account's
    directory of the service but the lock file and what a gateway of
    the account keeps there (:func:`_delete_files`), and then cancels
    a pending sign-in.  The sign-in is cancelled last: a clear that is
    refused or fails (a link on the way to the record of a named
    account or in the place of the record's lock file,
    :func:`.channel_accounts.path`; a lock file that cannot be opened;
    a file that cannot be deleted, one of the shared directory
    included) ends no sign-in that is under way.
    Clearing the account ``default`` also deletes every file in the
    shared ``google`` directory but the saved OAuth client: what an
    earlier KISS version left there (a broker's API key and connection
    record, a token of a retired flow) goes with it, after the OAuth
    client among it was saved (:func:`_adopt_earlier_client`).  None of
    that was ever a named account's: its clear neither saves a client
    nor touches the shared directory.  The record's lock is held, so
    neither a refresh nor a move into the vault in flight can write a
    token back.  Nothing is revoked at Google (see the module docstring).

    Args:
        service: KISS service name.
    """
    path = _record_path(service)
    earlier = path.parent == service_dir(service)  # the account ``default``: see above
    if earlier:
        _adopt_earlier_client(service)
    with config_file_lock(path):
        if vault_has_credentials(service):
            clear_credentials(service)
        _delete_files(path.parent, path.name + ".lock")
        if earlier:
            client = _client_path()
            _delete_files(client.parent, client.name, client.name + ".lock")
        ConsentSession.cancel_active(service)


# The name of a file that is being written, until it is renamed to its own:
# ``.<name>-<32 hex digits>`` (:func:`kiss.core.utils.atomic_write_text`).
_STAGED = re.compile(r"\.(.+)-[0-9a-f]{32}")


def _delete_files(directory: Path, *keep: str) -> None:
    """Delete every file in *directory* except those named *keep* and those of a gateway.

    The state of a named account's gateway and its lock file are in
    the account's directory and are not the connection's: a tick that
    is under way saves there, and the deletion of the account removes
    them
    (:func:`~kiss.agents.third_party_agents._channel_agent_utils.delete_named_account`).
    What is being written to a file that stays (``_STAGED``) stays with
    it: without it the write that is under way fails.
    """
    for entry in directory.glob("*"):
        staged = _STAGED.fullmatch(entry.name)
        name = staged.group(1) if staged else entry.name
        kept = name in keep or name.startswith(GATEWAY_FILE_PREFIX)
        if not kept and entry.is_file():
            entry.unlink(missing_ok=True)


def _api_url(url: str) -> str:
    """Return *url*, moved to ``$GOOGLE_API_BASE`` when a stand-in serves Google's API hosts."""
    base = os.environ.get("GOOGLE_API_BASE", "").rstrip("/")
    if not base:
        return url
    parts = urlsplit(url)
    return base + parts.path + (f"?{parts.query}" if parts.query else "")


class GoogleSession:
    """``requests``-shaped client that signs every call as one Google service.

    With Muse-auth on, the request carries a surrogate and runs at the
    daemon's boundary, which swaps in the real token; otherwise it
    carries the access token of the service's token file.

    Args:
        service: KISS service name whose sign-in signs the requests.
    """

    def __init__(self, service: str) -> None:
        self.service = service
        self._surrogate = ""

    def _at_boundary(
        self, method: str, url: str, headers: dict[str, str], kwargs: dict[str, Any]
    ) -> requests.Response:
        """Send one request through the Muse daemon, signed with this session's surrogate.

        The surrogate is minted on first use and kept: the vault holds
        every surrogate it minted until the sign-in is replaced.  A
        vault entry without the service's record (what an older version
        left) signs nothing.

        Raises:
            RuntimeError: When the vault holds no sign-in of the service;
                a :class:`MuseAuthError` when the daemon refuses the request.
        """
        if not self._surrogate:
            _move_into_vault(self.service)
            handle = mint_surrogate(self.service) if in_vault(self.service) else None
            if handle is None:
                raise RuntimeError(
                    f"{self.service} is not connected; call authenticate_{self.service}() first"
                )
            self._surrogate = handle.token
        headers["Authorization"] = f"Bearer {self._surrogate}"
        return MuseBoundarySession(self.service).request(method, url, headers=headers, **kwargs)

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        """Send one signed request (``requests.request`` signature).

        Args:
            method: HTTP method.
            url: Absolute Google API URL.
            **kwargs: ``params``, ``json``, ``data``, ``files``,
                ``headers`` and ``timeout`` as for ``requests.request``.

        Returns:
            The response.

        Raises:
            RuntimeError: When the service is not connected or its
                sign-in expired (see :func:`_access_token`).
        """
        headers = dict(kwargs.pop("headers", None) or {})
        kwargs.setdefault("timeout", _TIMEOUT)
        url = _api_url(url)
        if not muse_auth_enabled():
            headers["Authorization"] = f"Bearer {_access_token(self.service)}"
            return requests.request(method, url, headers=headers, **kwargs)
        try:
            return self._at_boundary(method, url, headers, kwargs)
        except MuseAuthError as e:
            # The daemon refuses the surrogate of a sign-in since replaced,
            # or of a daemon since restarted, before it sends anything, so
            # one more try with a fresh surrogate cannot repeat a write.
            if "stale surrogate" not in str(e):
                raise
            self._surrogate = ""
            return self._at_boundary(method, url, headers, kwargs)

    def get(self, url: str, **kwargs: Any) -> requests.Response:
        """Send a GET request."""
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> requests.Response:
        """Send a POST request."""
        return self.request("POST", url, **kwargs)


class GoogleHttp:
    """``httplib2.Http``-shaped transport for ``googleapiclient``.

    Pass it as ``build(..., http=GoogleHttp(service))``.

    Args:
        service: KISS service name whose sign-in signs the requests.
    """

    def __init__(self, service: str) -> None:
        self._session = GoogleSession(service)

    def request(
        self,
        uri: str,
        method: str = "GET",
        body: Any = None,
        headers: dict[str, str] | None = None,
        **_: Any,
    ) -> tuple[Any, bytes]:
        """Send one request and answer the way ``httplib2`` does.

        Args:
            uri: Absolute URL with query string.
            method: HTTP method.
            body: Request body (JSON text for Google API calls).
            headers: Request headers.

        Returns:
            ``(httplib2.Response, content)``.
        """
        import httplib2  # type: ignore[import-untyped]

        answer = self._session.request(method, uri, data=body, headers=headers)
        info = {k.lower(): v for k, v in answer.headers.items()}
        info["status"] = str(answer.status_code)
        return httplib2.Response(info), answer.content

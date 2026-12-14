# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""GitHub Agent — channel agent for the GitHub REST API.

Provides access to GitHub via its REST API (https://api.github.com)
using an OAuth token sent as ``Authorization:
Bearer`` with ``Accept: application/vnd.github+json`` and
``X-GitHub-Api-Version: 2022-11-28`` on every call.

Connecting works like the Muse app: ``authenticate_github()`` starts
GitHub's device flow (RFC 8628) with the KISS-owned public OAuth app
(``oauth_client_id("github")``, overridable with
``$KISS_GITHUB_CLIENT_ID``) and hands back
``https://github.com/login/device`` plus a short code; the user signs
in and clicks Authorize in their own browser and
``finish_github_auth()`` collects the token — nothing is pasted back.
Stores config in ``$KISS_HOME/third_party_agents/github/config.json``
(keys: ``token`` — only when Muse auth is off, otherwise the token
lives in the Muse vault — and optional ``read_only``: ``"true"``
blocks every mutating tool).

GitHub's REST API has no inbound message stream, so this adapter is
outbound-only and the ``--channel`` poll mode is disabled (``main``
passes ``make_backend=None`` to ``channel_main``).

Usage::

    agent = GitHubAgent()
    agent.run(prompt_template="List the open issues in octocat/Hello-World")
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from datetime import datetime
from typing import Any
from urllib.parse import quote

import requests

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    clear_enrollment,
    dump_bounded,
    enroll_credential,
)
from kiss.agents.third_party_agents._device_auth import (
    FOLLOW_ITS_INSTRUCTIONS,
    ConsentSession,
    DeviceFlowProvider,
    DeviceFlowSession,
    TokenGrant,
    connect_prompt,
    consent_pending,
    consent_required,
)
from kiss.agents.third_party_agents._oauth_apps import (
    missing_client_id_error,
    oauth_client_id,
)
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

_TIMEOUT = 30
_READ_ONLY = "GitHub agent is in read-only mode"
_JSON_ACCEPT = "application/vnd.github+json"
_DIFF_ACCEPT = "application/vnd.github.v3.diff"
_RAW_ACCEPT = "application/vnd.github.raw+json"
_MAX_OUTPUT = 8000
_BODY_TRUNCATE = 1000
_MERGE_METHODS = ("merge", "squash", "rebase")

_GITHUB_DIR = kiss_home() / "third_party_agents" / "github"
_config = ChannelConfig(_GITHUB_DIR, ("token",))
_DEFAULT_OAUTH_BASE = "https://github.com"
# Scopes requested by the device flow: repository read/write, org and
# profile reads.  OAuth-app scopes are coarse; the agent's read_only
# flag is what blocks writes.
_DEFAULT_SCOPE = "repo read:org read:user"


class GithubSea(ChannelSea):
    """The ``/github`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/github help``."""
        return (
            "Works with GitHub repositories, issues, pull requests, commits and files through the "
            "GitHub REST API after a device-flow sign-in (outbound only, no message polling); use "
            'it as run_agent(agent="github", task="...") or the `kiss-github -t <task>` CLI.'
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the GitHub channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + GitHubAgent()._get_tools()

    def system_prompt(self, system_prompt: str) -> str:
        """Return the channel guidance appended to the run's system prompt."""
        return system_prompt + "\n\n" + GitHubAgent.channel_system_prompt


def _device_provider() -> DeviceFlowProvider:
    """Return GitHub's device-flow endpoints, resolved per call.

    ``GITHUB_OAUTH_BASE`` lets tests point the flow (and the daemon-side
    token refresh, which only accepts the pinned host or loopback) at a
    loopback authorization server.

    Returns:
        The provider with ``/login/device/code`` and
        ``/login/oauth/access_token`` under the base URL.
    """
    base = os.environ.get("GITHUB_OAUTH_BASE", "") or _DEFAULT_OAUTH_BASE
    return DeviceFlowProvider(
        device_url=f"{base}/login/device/code",
        token_url=f"{base}/login/oauth/access_token",
    )


def _relaxed_config() -> dict[str, str]:
    """Read ``config.json`` without required-key validation.

    After the token is migrated into the Muse vault the config may
    legitimately lack the ``token`` key while still carrying the
    ``read_only`` setting.

    Returns:
        The raw config dict (values stringified), or ``{}`` when
        missing/unreadable.
    """
    try:
        data = json.loads(_config.path.read_text())
    except Exception:
        return {}
    return {k: str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def _split_granted_scopes(scope: str) -> list[str]:
    """Split GitHub's granted-scope answer into individual scopes.

    Real GitHub reports the granted scopes COMMA-separated in the token
    answer (``"read:org,read:user,repo"``, verified live 2026-09-15)
    although the request format is space-separated.  Commas are treated
    as separators only here in the GitHub adapter: a comma is legal
    inside a generic OAuth scope token, so the shared device-flow code
    must not split on it.

    Args:
        scope: The ``scope`` string from GitHub's token answer.

    Returns:
        The individual granted scopes, in the order GitHub sent them.
    """
    return [s for s in scope.replace(",", " ").split() if s]


def _probe_token(api_base: str, token: str) -> tuple[dict[str, Any] | None, str]:
    """Validate a freshly issued token with a direct ``GET /user``.

    Runs BEFORE the token replaces any stored credential, so a token
    GitHub rejects leaves the previous configuration untouched.  The
    request bypasses ambient proxy/netrc settings and never follows a
    redirect (the header carries the token).

    Args:
        api_base: The GitHub REST API base URL.
        token: The access token to validate.

    Returns:
        ``(user, "")`` with the decoded ``/user`` object on success, or
        ``(None, error)`` where *error* never contains the token.
    """
    session = requests.Session()
    session.trust_env = False
    try:
        with session:
            resp = session.get(
                api_base.rstrip("/") + "/user",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": _JSON_ACCEPT,
                    "X-GitHub-Api-Version": "2022-11-28",
                },
                timeout=_TIMEOUT,
                allow_redirects=False,
            )
    except Exception as e:
        return None, f"{type(e).__name__} while validating the token"
    if resp.status_code != 200:
        return None, f"HTTP {resp.status_code}"
    try:
        data = resp.json()
    except ValueError:
        return None, "non-JSON answer from /user"
    return (data, "") if isinstance(data, dict) else (None, "unexpected /user answer")


def _bad_segment(value: str, name: str) -> str | None:
    """Reject *value* if it cannot safely form a single URL path segment.

    Values containing a path separator or a ``..`` sequence could
    traverse out of the intended API endpoint, so they are refused up
    front (defense in depth on top of ``quote(value, safe="")``).

    Args:
        value: Caller-supplied identifier destined for a URL path segment.
        name: Parameter name used in the error message.

    Returns:
        An ``{"ok": false, "error": ...}`` JSON string if *value* is
        unsafe, otherwise None.
    """
    if not value or "/" in value or "\\" in value or ".." in value:
        return json.dumps(
            {"ok": False, "error": f"invalid {name}: must not contain path separators or '..'"}
        )
    return None


def _bad_file_path(value: str, name: str) -> str | None:
    """Reject a repository file path containing ``..`` or backslashes.

    File paths may contain ``/`` separators (nested files), and the
    empty path is allowed (the GitHub API defines it as the repository
    root directory), but a ``..`` segment or a backslash could traverse
    out of the intended endpoint.

    Args:
        value: Caller-supplied repository-relative file path.
        name: Parameter name used in the error message.

    Returns:
        An ``{"ok": false, "error": ...}`` JSON string if *value* is
        unsafe, otherwise None.
    """
    if "\\" in value or ".." in value:
        return json.dumps({"ok": False, "error": f"invalid {name}: must not contain '..' or '\\'"})
    return None


def _first_line(text: str) -> str:
    """Return the first line of *text*.

    Args:
        text: Possibly multi-line string (e.g. a commit message).

    Returns:
        Everything before the first newline.
    """
    return text.split("\n", 1)[0]


def _condense_repo(repo: dict[str, Any]) -> dict[str, Any]:
    """Condense a repository API object to its useful fields.

    Args:
        repo: Raw repository object from the GitHub API.

    Returns:
        Dict with full_name, description, stars, url, default_branch,
        and private.
    """
    return {
        "full_name": repo.get("full_name", ""),
        "description": repo.get("description") or "",
        "stars": repo.get("stargazers_count", 0),
        "url": repo.get("html_url", ""),
        "default_branch": repo.get("default_branch", ""),
        "private": repo.get("private", False),
    }


def _condense_issue(issue: dict[str, Any], with_body: bool = False) -> dict[str, Any]:
    """Condense an issue or pull-request API object to its useful fields.

    Args:
        issue: Raw issue/PR object from the GitHub API.
        with_body: Whether to include the (truncated) body text.

    Returns:
        Dict with number, title, state, user, created_at, url, and
        optionally body.
    """
    user = issue.get("user") or {}
    condensed = {
        "number": issue.get("number", 0),
        "title": issue.get("title", ""),
        "state": issue.get("state", ""),
        "user": user.get("login", ""),
        "created_at": issue.get("created_at", ""),
        "url": issue.get("html_url", ""),
    }
    if with_body:
        condensed["body"] = (issue.get("body") or "")[:_BODY_TRUNCATE]
    return condensed


def _condense_commit(commit: dict[str, Any]) -> dict[str, Any]:
    """Condense a commit API object to its useful fields.

    Args:
        commit: Raw commit object from the GitHub API.

    Returns:
        Dict with the abbreviated sha, first message line, author, and date.
    """
    meta = commit.get("commit") or {}
    author = meta.get("author") or {}
    return {
        "sha": commit.get("sha", "")[:12],
        "message": _first_line(meta.get("message", "")),
        "author": author.get("name", ""),
        "date": author.get("date", ""),
    }


def _notification_message(thread: dict[str, Any]) -> dict[str, Any]:
    """Turn a notification thread of the GitHub API into a ``recent_messages`` entry.

    Args:
        thread: One object of ``GET /notifications``.

    Returns:
        ``{"time", "sender", "where", "text", "mine"}``: when the thread
        was last updated, the repository, and its subject with the
        reason GitHub notified the user (``review_requested``,
        ``mention``, ``assign``, ``ci_activity``, ...).  A notification
        names no author.  The text of a thread without a subject title
        is empty, so the collector drops it.
    """
    subject = thread.get("subject") or {}
    title = subject.get("title")
    return {
        "time": datetime.fromisoformat(thread["updated_at"]).timestamp(),
        "sender": "",
        "where": (thread.get("repository") or {}).get("full_name", ""),
        "text": f"{subject.get('type', '')}: {title} ({thread.get('reason', '')})" if title else "",
        "mine": False,
    }


class GitHubChannelBackend(ToolMethodBackend):
    """Channel backend for the GitHub REST API.

    Talks to GitHub over HTTPS with an OAuth access token.
    Outbound-only: there is no inbound message stream, so poll mode is
    disabled.  When read-only mode is enabled, every mutating tool
    refuses to run before making any HTTP call.
    """

    def __init__(self) -> None:
        self._base_url: str = "https://api.github.com"
        self._token: str = ""
        self._http: Any = requests
        self._muse: bool = False
        self._lazy_muse: bool = False
        self._read_only: bool = False
        self._wire_lock = threading.Lock()
        # One request at a time, and none while a sign-in is put in place (``_publish``).
        self._request_lock = threading.Lock()
        self._connection_info: str = ""

    def _publish(self, token: str, read_only: bool, http: Any = None) -> None:
        """Put a credential and its mode in place as the one connection requests use.

        Under the lock a request is checked and sent under, so no
        request goes out with the token of one sign-in and the mode of
        another.

        Args:
            token: The access token or its Muse surrogate ("" once cleared).
            read_only: Whether the sign-in blocks every write.
            http: The transport of the requests; None keeps the one in place.
        """
        with self._request_lock:
            self._token, self._read_only = token, read_only
            if http is not None:
                self._http = http

    def _wire_deferred(self) -> bool:
        """Run the Muse wiring :class:`GitHubAgent` deferred, once, before the first request.

        The agent sets ``_lazy_muse`` instead of calling :meth:`connect`
        at construction, so building it for its tool list (``sea lint``,
        ``sea docs``, run start) touches no daemon.  Concurrent first
        requests wait on the lock and share the one surrogate;
        :meth:`connect` publishes ``_muse`` last, so a request that sees
        it set sees the whole wired state.

        Returns:
            True once the backend is wired (or Muse is off); False when
            no GitHub credential could be wired, with the reason in
            ``_connection_info``.
        """
        if not self._lazy_muse or self._muse:
            return True
        with self._wire_lock:
            return self._muse or self.connect()

    def connect(self) -> bool:
        """Load the GitHub config from disk.

        In Muse-auth mode (the default) the real access token lives in
        the Muse vault (auto-enrolled from the legacy config on first
        connect); this process only holds a
        surrogate and every API call is executed at the daemon boundary.

        Returns:
            True if a valid config with a ``token`` was loaded.
        """
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            from kiss.agents.third_party_agents.muse_auth.client import (
                MuseBoundarySession,
                mint_surrogate,
            )

            handle = mint_surrogate("github")
            if handle is None:
                # Vault-first: the legacy config token is only read when
                # the vault has no enrollment yet (one-time migration).
                from kiss.agents.third_party_agents.muse_auth.client import bearer_surrogate

                cfg = _config.load()
                surrogate = bearer_surrogate("github", (cfg or {}).get("token", ""))
            else:
                surrogate = handle.token
            if not surrogate:
                self._connection_info = "No GitHub credential in the Muse vault or config."
                return False
            # The credential lives in the vault now; scrub any plaintext
            # copy left in the legacy config (read_only survives).
            _config.scrub_secrets(("token",))
            # The read_only flag lives in config.json; read it leniently
            # so it survives after the token key is migrated out.
            read_only = _relaxed_config().get("read_only", "false") == "true"
            self._publish(surrogate, read_only, MuseBoundarySession("github"))
            # Set last: a request that sees ``_muse`` set sees the
            # whole wired state (see ``_wire_deferred``).
            self._muse = True
            mode = "read-only" if read_only else "read-write"
            self._connection_info = f"GitHub configured ({mode}, Muse-auth)."
            return True
        cfg = _config.load()
        if not cfg:
            self._connection_info = "No GitHub config found."
            return False
        read_only = cfg.get("read_only", "false") == "true"
        self._publish(cfg["token"], read_only)
        mode = "read-only" if read_only else "read-write"
        self._connection_info = f"GitHub configured ({mode})."
        return True

    def _api(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        accept: str = _JSON_ACCEPT,
    ) -> tuple[Any, str]:
        """Issue an authenticated GitHub REST request.

        Args:
            method: HTTP method (``"GET"``, ``"POST"``, ``"PATCH"``, ``"PUT"``).
            path: API path starting with ``/``.
            params: Optional query parameters.
            payload: Optional JSON body.
            accept: ``Accept`` header value (JSON by default; diff media
                type for pull-request diffs, raw media type for large
                file contents).

        Returns:
            ``(data, "")`` on success — *data* is the decoded JSON (or
            raw text for the diff/raw media types and non-JSON
            responses) — or ``(None, error)`` on an HTTP error status,
            when Muse-auth is on and no GitHub credential can be wired,
            or when a write is asked of a read-only sign-in.
        """
        if not self._wire_deferred():
            return None, self._connection_info
        url = self._base_url.rstrip("/") + path
        with self._request_lock:
            # Checked on the sign-in the request is sent with: one put in place
            # since the tool's own check may have changed the mode.
            if self._read_only and method != "GET":
                return None, _READ_ONLY
            headers = {
                "Authorization": f"Bearer {self._token}",
                "Accept": accept,
                "X-GitHub-Api-Version": "2022-11-28",
            }
            resp = self._http.request(
                method, url, headers=headers, params=params, json=payload, timeout=_TIMEOUT
            )
        if resp.status_code >= 400:
            return None, f"HTTP {resp.status_code}: {resp.text[:500]}"
        if accept in (_DIFF_ACCEPT, _RAW_ACCEPT):
            return resp.text, ""
        try:
            return resp.json(), ""
        except ValueError:
            return resp.text, ""

    def _read_only_error(self) -> str | None:
        """Return the refusal of a write tool, or None when writes are allowed.

        Returns:
            An ``{"ok": false, ...}`` JSON string when the backend cannot
            be wired or its sign-in is read-only, otherwise None.
        """
        # The wiring loads the mode: check the one the request will run under.
        if not self._wire_deferred():
            return json.dumps({"ok": False, "error": self._connection_info})
        if self._read_only:
            return json.dumps({"ok": False, "error": _READ_ONLY})
        return None

    def recent_messages(self, since: float, limit: int) -> list[dict[str, Any]]:
        """List the user's notifications that GitHub updated since *since*.

        ``GET /notifications`` with ``all=true`` returns the read ones
        too and marks nothing as read: review requests, mentions,
        assignments, CI results and activity on watched threads.

        Args:
            since: Epoch seconds from which notifications are wanted.
            limit: Most notifications to return (GitHub serves 50 per call).

        Returns:
            ``{"time", "sender", "where", "text", "mine"}`` dicts, newest
            first (see :func:`_notification_message`).

        Raises:
            RuntimeError: GitHub refused the request, or no credential
                is stored.
        """
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(since))
        data, err = self._api(
            "GET",
            "/notifications",
            params={"all": "true", "since": stamp, "per_page": min(limit, 50)},
        )
        if err:
            raise RuntimeError(err)
        return [_notification_message(thread) for thread in data]

    # ------------------------------------------------------------------
    # Read tools
    # ------------------------------------------------------------------

    def gh_get_me(self) -> str:
        """Get the authenticated GitHub user.

        Returns:
            JSON string with ok status and the user's login, name,
            company, url, and public repo count.
        """
        try:
            data, err = self._api("GET", "/user")
            if err:
                return json.dumps({"ok": False, "error": err})
            return json.dumps(
                {
                    "ok": True,
                    "user": {
                        "login": data.get("login", ""),
                        "name": data.get("name") or "",
                        "company": data.get("company") or "",
                        "url": data.get("html_url", ""),
                        "public_repos": data.get("public_repos", 0),
                    },
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_search_repositories(self, query: str, per_page: int = 10, page: int = 1) -> str:
        """Search GitHub repositories.

        Args:
            query: Search query (GitHub search syntax, e.g.
                ``"language:python stars:>1000"``).
            per_page: Results per page (default 10).
            page: Page number (default 1).

        Returns:
            JSON string with ok status, total_count, and condensed
            repositories (full_name, description, stars, url,
            default_branch, private).
        """
        try:
            data, err = self._api(
                "GET",
                "/search/repositories",
                params={"q": query, "per_page": per_page, "page": page},
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            repos = [_condense_repo(r) for r in data.get("items", [])]
            return dump_bounded(
                {"ok": True, "total_count": data.get("total_count", 0), "repositories": repos},
                indent=None,
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_get_repository(self, owner: str, repo: str) -> str:
        """Get a repository's metadata.

        Args:
            owner: Repository owner (user or organization login).
            repo: Repository name.

        Returns:
            JSON string with ok status and the condensed repository
            (full_name, description, stars, url, default_branch, private).
        """
        try:
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            data, err = self._api("GET", f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}")
            if err:
                return json.dumps({"ok": False, "error": err})
            return json.dumps({"ok": True, "repository": _condense_repo(data)})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_list_issues(
        self,
        owner: str,
        repo: str,
        state: str = "open",
        labels: str = "",
        per_page: int = 20,
        page: int = 1,
    ) -> str:
        """List a repository's issues.

        Args:
            owner: Repository owner.
            repo: Repository name.
            state: Issue state filter: ``"open"``, ``"closed"``, or
                ``"all"`` (default ``"open"``).
            labels: Optional comma-separated label names to filter by.
            per_page: Results per page (default 20).
            page: Page number (default 1).

        Returns:
            JSON string with ok status and condensed issues (number,
            title, state, user, created_at, url).
        """
        try:
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            params: dict[str, Any] = {"state": state, "per_page": per_page, "page": page}
            if labels:
                params["labels"] = labels
            data, err = self._api(
                "GET",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/issues",
                params=params,
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            return dump_bounded(
                {"ok": True, "issues": [_condense_issue(i) for i in data]}, indent=None
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_get_issue(self, owner: str, repo: str, number: int) -> str:
        """Get one issue, including its (truncated) body.

        Args:
            owner: Repository owner.
            repo: Repository name.
            number: Issue number.

        Returns:
            JSON string with ok status and the condensed issue (number,
            title, state, user, created_at, url, body).
        """
        try:
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            data, err = self._api(
                "GET",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/issues/{int(number)}",
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            return json.dumps({"ok": True, "issue": _condense_issue(data, with_body=True)})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_list_issue_comments(
        self, owner: str, repo: str, number: int, per_page: int = 20, page: int = 1
    ) -> str:
        """List the comments on an issue or pull request.

        Args:
            owner: Repository owner.
            repo: Repository name.
            number: Issue or pull request number.
            per_page: Results per page (default 20).
            page: Page number (default 1).

        Returns:
            JSON string with ok status and condensed comments (user,
            created_at, truncated body).
        """
        try:
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            data, err = self._api(
                "GET",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}"
                f"/issues/{int(number)}/comments",
                params={"per_page": per_page, "page": page},
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            comments = [
                {
                    "user": (c.get("user") or {}).get("login", ""),
                    "created_at": c.get("created_at", ""),
                    "body": (c.get("body") or "")[:_BODY_TRUNCATE],
                }
                for c in data
            ]
            return dump_bounded({"ok": True, "comments": comments}, indent=None)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_search_issues(self, query: str, per_page: int = 10, page: int = 1) -> str:
        """Search issues and pull requests across GitHub.

        Args:
            query: Search query (GitHub search syntax, e.g.
                ``"repo:octocat/Hello-World is:open label:bug"``).
            per_page: Results per page (default 10).
            page: Page number (default 1).

        Returns:
            JSON string with ok status, total_count, and condensed
            issues (number, title, state, user, created_at, url).
        """
        try:
            data, err = self._api(
                "GET",
                "/search/issues",
                params={"q": query, "per_page": per_page, "page": page},
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            issues = [_condense_issue(i) for i in data.get("items", [])]
            return dump_bounded(
                {"ok": True, "total_count": data.get("total_count", 0), "issues": issues},
                indent=None,
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_search_code(self, query: str, per_page: int = 10, page: int = 1) -> str:
        """Search code across GitHub.

        Args:
            query: Search query (GitHub code-search syntax, e.g.
                ``"def connect repo:octocat/Hello-World"``).
            per_page: Results per page (default 10).
            page: Page number (default 1).

        Returns:
            JSON string with ok status, total_count, and matches
            (name, path, repository, url).
        """
        try:
            data, err = self._api(
                "GET",
                "/search/code",
                params={"q": query, "per_page": per_page, "page": page},
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            matches = [
                {
                    "name": item.get("name", ""),
                    "path": item.get("path", ""),
                    "repository": (item.get("repository") or {}).get("full_name", ""),
                    "url": item.get("html_url", ""),
                }
                for item in data.get("items", [])
            ]
            return dump_bounded(
                {"ok": True, "total_count": data.get("total_count", 0), "matches": matches},
                indent=None,
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_list_pull_requests(
        self, owner: str, repo: str, state: str = "open", per_page: int = 20, page: int = 1
    ) -> str:
        """List a repository's pull requests.

        Args:
            owner: Repository owner.
            repo: Repository name.
            state: PR state filter: ``"open"``, ``"closed"``, or
                ``"all"`` (default ``"open"``).
            per_page: Results per page (default 20).
            page: Page number (default 1).

        Returns:
            JSON string with ok status and condensed pull requests
            (number, title, state, user, created_at, url).
        """
        try:
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            data, err = self._api(
                "GET",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls",
                params={"state": state, "per_page": per_page, "page": page},
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            return dump_bounded(
                {"ok": True, "pull_requests": [_condense_issue(p) for p in data]}, indent=None
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_get_pull_request(self, owner: str, repo: str, number: int) -> str:
        """Get one pull request, including its (truncated) body.

        Args:
            owner: Repository owner.
            repo: Repository name.
            number: Pull request number.

        Returns:
            JSON string with ok status and the condensed pull request
            (number, title, state, user, created_at, url, body, plus
            head/base branch names and merged flag).
        """
        try:
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            data, err = self._api(
                "GET",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls/{int(number)}",
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            pr = _condense_issue(data, with_body=True)
            pr["head"] = (data.get("head") or {}).get("ref", "")
            pr["base"] = (data.get("base") or {}).get("ref", "")
            pr["merged"] = data.get("merged", False)
            return json.dumps({"ok": True, "pull_request": pr})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_get_pull_request_diff(self, owner: str, repo: str, number: int) -> str:
        """Get a pull request's unified diff (truncated to 8000 chars).

        Args:
            owner: Repository owner.
            repo: Repository name.
            number: Pull request number.

        Returns:
            JSON string with ok status and the diff text.
        """
        try:
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            data, err = self._api(
                "GET",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls/{int(number)}",
                accept=_DIFF_ACCEPT,
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            return json.dumps({"ok": True, "diff": str(data)[:_MAX_OUTPUT]})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_get_file_contents(self, owner: str, repo: str, path: str, ref: str = "") -> str:
        """Get a file's decoded text content, or list a directory.

        Args:
            owner: Repository owner.
            repo: Repository name.
            path: File or directory path within the repository (may
                contain ``/`` but not ``..``); an empty path lists the
                repository root directory.
            ref: Optional branch, tag, or commit SHA (default: the
                repository's default branch).

        Returns:
            JSON string with ok status and either the file text
            (truncated to 8000 chars; large files are re-fetched via the
            raw media type) or the directory entries (name, path, type,
            size).
        """
        try:
            bad = (
                _bad_segment(owner, "owner")
                or _bad_segment(repo, "repo")
                or _bad_file_path(path, "path")
            )
            if bad:
                return bad
            params: dict[str, Any] = {}
            if ref:
                params["ref"] = ref
            api_path = (
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}"
                f"/contents/{quote(path, safe='/')}"
            )
            data, err = self._api("GET", api_path, params=params or None)
            if err:
                return json.dumps({"ok": False, "error": err})
            if isinstance(data, list):
                entries = [
                    {
                        "name": e.get("name", ""),
                        "path": e.get("path", ""),
                        "type": e.get("type", ""),
                        "size": e.get("size", 0),
                    }
                    for e in data
                ]
                return dump_bounded({"ok": True, "directory": entries}, indent=None)
            if data.get("encoding") == "base64":
                text = base64.b64decode(data.get("content", "")).decode("utf-8", errors="replace")
                return dump_bounded(
                    {
                        "ok": True,
                        "path": data.get("path", ""),
                        "size": data.get("size", 0),
                        "content": text,
                    },
                    indent=None,
                )
            if data.get("encoding") == "none":
                # Files 1-100 MB: the contents API omits the inline
                # content, so re-fetch the raw text directly.
                raw, raw_err = self._api("GET", api_path, params=params or None, accept=_RAW_ACCEPT)
                if raw_err:
                    return json.dumps({"ok": False, "error": raw_err})
                return json.dumps(
                    {
                        "ok": True,
                        "path": data.get("path", ""),
                        "size": data.get("size", 0),
                        "content": str(raw)[:_MAX_OUTPUT],
                    }
                )
            return json.dumps(
                {
                    "ok": True,
                    "path": data.get("path", ""),
                    "type": data.get("type", ""),
                    "size": data.get("size", 0),
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_list_commits(
        self,
        owner: str,
        repo: str,
        sha: str = "",
        path: str = "",
        per_page: int = 20,
        page: int = 1,
    ) -> str:
        """List a repository's commits.

        Args:
            owner: Repository owner.
            repo: Repository name.
            sha: Optional branch name or commit SHA to start listing from.
            path: Optional file path — only commits touching it are listed.
            per_page: Results per page (default 20).
            page: Page number (default 1).

        Returns:
            JSON string with ok status and condensed commits
            (abbreviated sha, first message line, author, date).
        """
        try:
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            params: dict[str, Any] = {"per_page": per_page, "page": page}
            if sha:
                params["sha"] = sha
            if path:
                params["path"] = path
            data, err = self._api(
                "GET",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/commits",
                params=params,
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            return dump_bounded(
                {"ok": True, "commits": [_condense_commit(c) for c in data]}, indent=None
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_list_branches(self, owner: str, repo: str, per_page: int = 50, page: int = 1) -> str:
        """List a repository's branches.

        Args:
            owner: Repository owner.
            repo: Repository name.
            per_page: Results per page (default 50).
            page: Page number (default 1).

        Returns:
            JSON string with ok status and branches (name, abbreviated
            head sha, protected flag).
        """
        try:
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            data, err = self._api(
                "GET",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/branches",
                params={"per_page": per_page, "page": page},
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            branches = [
                {
                    "name": b.get("name", ""),
                    "sha": (b.get("commit") or {}).get("sha", "")[:12],
                    "protected": b.get("protected", False),
                }
                for b in data
            ]
            return dump_bounded({"ok": True, "branches": branches}, indent=None)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    # ------------------------------------------------------------------
    # Write tools (blocked in read-only mode)
    # ------------------------------------------------------------------

    def gh_create_issue(
        self, owner: str, repo: str, title: str, body: str = "", labels: str = ""
    ) -> str:
        """Create an issue in a repository.

        Args:
            owner: Repository owner.
            repo: Repository name.
            title: Issue title.
            body: Optional issue body text.
            labels: Optional comma-separated label names.

        Returns:
            JSON string with ok status and the created issue's number
            and url.
        """
        try:
            blocked = self._read_only_error()
            if blocked:
                return blocked
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            payload: dict[str, Any] = {"title": title}
            if body:
                payload["body"] = body
            if labels:
                payload["labels"] = [lbl.strip() for lbl in labels.split(",") if lbl.strip()]
            data, err = self._api(
                "POST",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/issues",
                payload=payload,
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            return json.dumps(
                {"ok": True, "number": data.get("number", 0), "url": data.get("html_url", "")}
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_comment_on_issue(self, owner: str, repo: str, number: int, body: str) -> str:
        """Comment on an issue or pull request.

        Args:
            owner: Repository owner.
            repo: Repository name.
            number: Issue or pull request number.
            body: Comment text.

        Returns:
            JSON string with ok status and the created comment's url.
        """
        try:
            blocked = self._read_only_error()
            if blocked:
                return blocked
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            data, err = self._api(
                "POST",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}"
                f"/issues/{int(number)}/comments",
                payload={"body": body},
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            return json.dumps({"ok": True, "url": data.get("html_url", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_update_issue(
        self,
        owner: str,
        repo: str,
        number: int,
        state: str = "",
        title: str = "",
        body: str = "",
    ) -> str:
        """Update an issue's state, title, and/or body.

        Only the supplied (non-empty) fields are changed.

        Args:
            owner: Repository owner.
            repo: Repository name.
            number: Issue number.
            state: Optional new state: ``"open"`` or ``"closed"``.
            title: Optional new title.
            body: Optional new body text.

        Returns:
            JSON string with ok status and the updated issue's number,
            state, and url.
        """
        try:
            blocked = self._read_only_error()
            if blocked:
                return blocked
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            payload: dict[str, Any] = {}
            if state:
                payload["state"] = state
            if title:
                payload["title"] = title
            if body:
                payload["body"] = body
            if not payload:
                return json.dumps(
                    {"ok": False, "error": "nothing to update: supply state, title, or body"}
                )
            data, err = self._api(
                "PATCH",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/issues/{int(number)}",
                payload=payload,
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            return json.dumps(
                {
                    "ok": True,
                    "number": data.get("number", 0),
                    "state": data.get("state", ""),
                    "url": data.get("html_url", ""),
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_create_pull_request(
        self,
        owner: str,
        repo: str,
        title: str,
        head: str,
        base: str,
        body: str = "",
        draft: bool = False,
    ) -> str:
        """Open a pull request.

        Args:
            owner: Repository owner.
            repo: Repository name.
            title: Pull request title.
            head: Branch with the changes (``"branch"`` or ``"user:branch"``).
            base: Branch to merge into (e.g. ``"main"``).
            body: Optional pull request description.
            draft: Whether to open the PR as a draft (default False).

        Returns:
            JSON string with ok status and the created pull request's
            number and url.
        """
        try:
            blocked = self._read_only_error()
            if blocked:
                return blocked
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            payload: dict[str, Any] = {
                "title": title,
                "head": head,
                "base": base,
                "draft": draft,
            }
            if body:
                payload["body"] = body
            data, err = self._api(
                "POST",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls",
                payload=payload,
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            return json.dumps(
                {"ok": True, "number": data.get("number", 0), "url": data.get("html_url", "")}
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def gh_merge_pull_request(
        self, owner: str, repo: str, number: int, merge_method: str = "merge"
    ) -> str:
        """Merge a pull request.

        Args:
            owner: Repository owner.
            repo: Repository name.
            number: Pull request number.
            merge_method: ``"merge"``, ``"squash"``, or ``"rebase"``
                (default ``"merge"``).

        Returns:
            JSON string with ok status, the merged flag, and the API's
            result message.
        """
        try:
            blocked = self._read_only_error()
            if blocked:
                return blocked
            bad = _bad_segment(owner, "owner") or _bad_segment(repo, "repo")
            if bad:
                return bad
            if merge_method not in _MERGE_METHODS:
                return json.dumps(
                    {
                        "ok": False,
                        "error": f"invalid merge_method: must be one of {_MERGE_METHODS}",
                    }
                )
            data, err = self._api(
                "PUT",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls/{int(number)}/merge",
                payload={"merge_method": merge_method},
            )
            if err:
                return json.dumps({"ok": False, "error": err})
            return json.dumps(
                {
                    "ok": True,
                    "merged": data.get("merged", False),
                    "message": data.get("message", ""),
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class GitHubAgent(BaseChannelAgent):
    """Channel agent with GitHub REST API tools."""

    channel_system_prompt = (
        "You are operating GitHub through its REST API. Read tools: "
        "gh_get_me (authenticated user), gh_search_repositories, "
        "gh_get_repository, gh_list_issues, gh_get_issue, "
        "gh_list_issue_comments, gh_search_issues, gh_search_code, "
        "gh_list_pull_requests, gh_get_pull_request, "
        "gh_get_pull_request_diff, gh_get_file_contents (file text or "
        "directory listing), gh_list_commits, and gh_list_branches. "
        "Write tools (refused when the agent is configured read-only): "
        "gh_create_issue, gh_comment_on_issue, gh_update_issue, "
        "gh_create_pull_request, and gh_merge_pull_request. There is no "
        "inbound message stream."
    ) + connect_prompt(
        "github",
        "GitHub",
        "authenticate_github()",
        "It uses the KISS GitHub OAuth app, so no app has to be registered and its "
        "page only asks to sign in and to Authorize; pass read_only=True to block "
        "every write tool.",
    )

    def __init__(self) -> None:
        super().__init__("GitHub Agent")
        self._backend = GitHubChannelBackend()
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Muse-auth mode: the backend wires its vault surrogate and
            # boundary session on the first request, so building the
            # tool list (``sea lint``, ``sea docs``, run start) touches
            # no daemon; the real token never enters this process.  The
            # read_only flag guards write tools before any request, so
            # it is read here (leniently: the token may be migrated out).
            self._backend._read_only = _relaxed_config().get("read_only", "false") == "true"
            self._backend._lazy_muse = True
            return
        cfg = _config.load()
        if cfg:
            self._backend._token = cfg["token"]
            self._backend._read_only = cfg.get("read_only", "false") == "true"

    def _is_authenticated(self) -> bool:
        """Return True if a GitHub token is loaded, enrolled in the vault, or in the config."""
        if self._backend._token:
            return True
        if not self._backend._lazy_muse:
            return False
        from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

        return vault_has_credentials("github") or bool((_config.load() or {}).get("token"))

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_github_auth() -> str:
            """Check if GitHub is configured.

            Returns:
                Configuration status or instructions.
            """
            if not agent._is_authenticated():
                return (
                    "Not configured for GitHub. Call authenticate_github() to sign "
                    "in the way the Muse app connects: it opens "
                    "https://github.com/login/device, where a short code is entered "
                    f"and Authorize is pressed; {FOLLOW_ITS_INSTRUCTIONS}; then call "
                    "finish_github_auth(). Never ask for the user's GitHub password "
                    "or 2FA code."
                )
            return json.dumps({"ok": True, "read_only": agent._backend._read_only})

        def authenticate_github(read_only: bool = False, scope: str = "") -> str:
            """Connect GitHub by browser sign-in (device flow).

            Starts GitHub's device flow with the KISS-owned OAuth app
            (``$KISS_GITHUB_CLIENT_ID`` overrides its client ID) and
            returns a ``consent_required`` answer whose ``instructions``
            say who enters the code and approves on the page: you, when
            it opened in the user's own Chrome or in the Browser tab, else
            the user (ask_user_question); then call finish_github_auth().  The
            credential in use stays in force until the sign-in finishes.

            Args:
                read_only: When True, every mutating tool (create/update/
                    comment/merge) is refused (default False).
                scope: Space-separated OAuth scopes for the device flow
                    (default "repo read:org read:user").

            Returns:
                A consent_required JSON answer or an error message.
            """
            client_id = oauth_client_id("github")
            if not client_id:
                return json.dumps(
                    {"ok": False, "error": missing_client_id_error("github", "GitHub")}
                )
            try:
                session = DeviceFlowSession(
                    "github",
                    _device_provider(),
                    client_id,
                    scope.strip() or _DEFAULT_SCOPE,
                )
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})
            session.options["read_only"] = read_only
            session.register()
            return json.dumps(consent_required("github", "GitHub", session))

        def finish_github_auth() -> str:
            """Complete a browser sign-in started by authenticate_github().

            Call once the code is entered and access approved on the page
            (by you in the user's Chrome or in the Browser tab, else when
            the user reports it); the OAuth token GitHub issued is validated
            with a `/user` read and stored (Muse vault when enabled, where
            an expiring token is refreshed by the daemon).

            Returns:
                The configuration result, a pending status while the user
                has not approved yet, or an error message.
            """
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            session, status = ConsentSession.finish("github")
            if status == "pending":
                return json.dumps(consent_pending())
            if not isinstance(session, DeviceFlowSession) or session.result is None:
                return json.dumps({"ok": False, "error": f"GitHub sign-in failed: {status}"})
            grant = TokenGrant.from_session(session)
            read_only = bool(session.options.get("read_only", False))
            # Validate first: a rejected token must not disturb the
            # credential that is currently in use.
            data, error = _probe_token(agent._backend._base_url, grant.access_token)
            if error or data is None:
                return json.dumps({"ok": False, "error": f"GitHub rejected the new token: {error}"})
            try:
                if muse_auth_enabled():
                    meta = dict(_relaxed_config())
                    meta.pop("token", None)
                    meta.pop("oauth_client_id", None)
                    meta["read_only"] = "true" if read_only else "false"
                    # One enrollment: a store the vault refuses leaves the
                    # previous settings in place, and the store atomically
                    # replaces any previous vault entry.
                    enroll_credential(
                        _config.path,
                        meta,
                        "github",
                        grant.vault_credential(session.provider.token_url, session.client_id),
                        scopes=tuple(_split_granted_scopes(grant.scope)),
                    )
                    if not agent._backend.connect():
                        raise RuntimeError(agent._backend._connection_info)
                else:
                    _config.save(
                        {
                            "token": grant.access_token,
                            "read_only": "true" if read_only else "false",
                        }
                    )
                    agent._backend._publish(grant.access_token, read_only)
            except Exception as e:
                return json.dumps({"ok": False, "error": f"failed to store the GitHub token: {e}"})
            return json.dumps(
                {
                    "ok": True,
                    "message": "GitHub connected.",
                    "login": data.get("login", ""),
                    "read_only": read_only,
                    "scope": " ".join(_split_granted_scopes(grant.scope)),
                }
            )

        def clear_github_auth() -> str:
            """Clear the stored GitHub configuration.

            Returns:
                Status message.
            """
            ConsentSession.cancel_active("github")
            clear_enrollment(_config.path, "github")
            agent._backend._publish("", False)
            return "GitHub configuration cleared."

        return [check_github_auth, authenticate_github, finish_github_auth, clear_github_auth]


def main() -> None:
    """Run the GitHubAgent from the command line with chat persistence.

    Poll mode is disabled (``make_backend=None``): GitHub's REST API
    has no inbound message stream to poll.
    """
    channel_main(
        GitHubAgent,
        "kiss-github",
        channel_name="GitHub",
        make_backend=None,
    )


if __name__ == "__main__":
    main()

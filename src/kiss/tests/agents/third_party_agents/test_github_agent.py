# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the GitHub channel agent.

Runs a REAL local HTTP server (stdlib ``ThreadedHTTPServer``) emulating
the GitHub REST API endpoints — no mocks, patches, or fakes.  The
server asserts the ``Authorization: Bearer`` header on every call,
returns canned JSON (or a raw diff for the diff media type), and
records every request (method, path, headers, body) for verification.

State is isolated per test: ``isolated_kiss_home`` points ``KISS_HOME`` at a
fresh temporary directory and the config paths resolve ``$KISS_HOME`` lazily.

Branch-coverage note: every branch of ``github_sea`` is reachable
end-to-end with this emulator (validation, read-only gating, HTTP
errors, connection refusal, non-JSON responses), so no branch needed a
test double.
"""

from __future__ import annotations

import base64
import json
import time
from calendar import timegm
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlparse

import pytest
import requests

from kiss.agents.third_party_agents._oauth_apps import missing_client_id_error
from kiss.agents.third_party_agents.github.github_sea import (
    GitHubAgent,
    GitHubChannelBackend,
    _config,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import loopback_policy, tools_by_name
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    serve_recording,
)
from kiss.tests.server.pause import Pause

# Policy of the ``muse_env`` fixture: the daemon may reach the emulator on loopback.
MUSE_POLICY = loopback_policy("github")

_TOKEN = "test-gh-token"
_DIFF_ACCEPT = "application/vnd.github.v3.diff"
_RAW_ACCEPT = "application/vnd.github.raw+json"

_REPO = {
    "full_name": "octo/hello",
    "description": None,
    "stargazers_count": 5,
    "html_url": "https://github.com/octo/hello",
    "default_branch": "main",
    "private": False,
    "watchers": 999,  # noise: must not appear in condensed output
}
_ISSUE_5 = {
    "number": 5,
    "title": "Crash on start",
    "state": "open",
    "user": {"login": "alice"},
    "created_at": "2026-01-01T00:00:00Z",
    "html_url": "https://github.com/octo/hello/issues/5",
    "body": "B" * 1500,
}
_PR_7 = {
    "number": 7,
    "title": "Add feature",
    "state": "open",
    "user": {"login": "bob"},
    "created_at": "2026-02-01T00:00:00Z",
    "html_url": "https://github.com/octo/hello/pull/7",
    "body": None,
    "head": {"ref": "feature"},
    "base": {"ref": "main"},
    "merged": False,
}
_COMMENT = {
    "user": {"login": "carol"},
    "created_at": "2026-01-02T00:00:00Z",
    "body": "C" * 1200,
}
_COMMIT = {
    "sha": "a" * 40,
    "commit": {
        "message": "fix: crash\n\nlong details",
        "author": {"name": "Alice", "date": "2026-01-03T00:00:00Z"},
    },
}
_BRANCH = {"name": "main", "commit": {"sha": "b" * 40}, "protected": True}
_CODE_MATCH = {
    "name": "main.py",
    "path": "src/main.py",
    "repository": {"full_name": "octo/hello"},
    "html_url": "https://github.com/octo/hello/blob/main/src/main.py",
}
_FILE_TEXT = "hello world\n"
_FILE_OBJ = {
    "type": "file",
    "encoding": "base64",
    "path": "README.md",
    "size": len(_FILE_TEXT),
    "content": base64.b64encode(_FILE_TEXT.encode()).decode(),
}
_LONG_TEXT = "".join(f'line {n} says "hi"\n' for n in range(500))
_LONG_OBJ = {
    **_FILE_OBJ,
    "path": "long.txt",
    "size": len(_LONG_TEXT),
    "content": base64.b64encode(_LONG_TEXT.encode()).decode(),
}
_READ_ONLY_REFUSAL = {"ok": False, "error": "GitHub agent is in read-only mode"}
_DIR_LISTING = [
    {"name": "main.py", "path": "src/main.py", "type": "file", "size": 12},
    {"name": "lib", "path": "src/lib", "type": "dir", "size": 0},
]
_SYMLINK_OBJ = {"type": "symlink", "path": "link.txt", "size": 9}
_ROOT_LISTING = [
    {"name": "README.md", "path": "README.md", "type": "file", "size": 12},
    {"name": "src", "path": "src", "type": "dir", "size": 0},
]
_BIG_RAW = "R" * 9000
_BIG_OBJ = {
    "type": "file",
    "encoding": "none",
    "path": "big.bin",
    "size": len(_BIG_RAW),
    "content": "",
}
_BIGFAIL_OBJ = {
    "type": "file",
    "encoding": "none",
    "path": "bigfail.bin",
    "size": 5,
    "content": "",
}
_DIFF_7 = "diff --git a/x.py b/x.py\n+print(1)\n"
_DIFF_99 = "d" * 9000
_NOTIFICATIONS = [
    {
        "id": "2",
        "unread": False,
        "reason": "review_requested",
        "updated_at": "2026-12-07T10:30:00Z",
        "subject": {"title": "Fix the parser", "type": "PullRequest"},
        "repository": {"full_name": "octo/hello"},
    },
    # GitHub sends a subject and a repository with every thread; this one has neither.
    {"id": "1", "reason": "subscribed", "updated_at": "2026-12-05T23:59:59Z", "subject": None},
]


class _GHRequestHandler(RecordingHandler):
    """Emulates the GitHub REST API and records requests."""

    def _route(self, body: dict[str, Any] | None) -> None:
        self.record_request(
            body,
            accept=self.headers.get("Accept", ""),
            api_version=self.headers.get("X-GitHub-Api-Version", ""),
        )
        if not self.bearer_ok(_TOKEN):
            self._reply(401, json.dumps({"message": "Bad credentials"}))
            return
        path = urlparse(self.path).path
        key = (self.command, path)
        if key == ("GET", "/fail"):
            self._reply(500, json.dumps({"message": "Internal Server Error"}))
        elif key == ("GET", "/plain"):
            self._reply(200, "plain text", content_type="text/plain")
        elif key == ("GET", "/user"):
            self._reply(
                200,
                json.dumps(
                    {
                        "login": "octo",
                        "name": None,
                        "company": "ACME",
                        "html_url": "https://github.com/octo",
                        "public_repos": 3,
                    }
                ),
            )
        elif key == ("GET", "/notifications"):
            self._reply(200, json.dumps(_NOTIFICATIONS))
        elif key == ("GET", "/search/repositories"):
            self._reply(200, json.dumps({"total_count": 1, "items": [_REPO]}))
        elif key == ("GET", "/search/issues"):
            self._reply(200, json.dumps({"total_count": 2, "items": [_ISSUE_5]}))
        elif key == ("GET", "/search/code"):
            self._reply(200, json.dumps({"total_count": 1, "items": [_CODE_MATCH]}))
        elif key == ("GET", "/repos/octo/hello"):
            self._reply(200, json.dumps(_REPO))
        elif key == ("GET", "/repos/octo/hello/issues"):
            self._reply(200, json.dumps([_ISSUE_5]))
        elif key == ("GET", "/repos/octo/hello/issues/5"):
            self._reply(200, json.dumps(_ISSUE_5))
        elif key == ("GET", "/repos/octo/hello/issues/5/comments"):
            self._reply(200, json.dumps([_COMMENT]))
        elif key == ("GET", "/repos/octo/hello/pulls"):
            self._reply(200, json.dumps([_PR_7]))
        elif key == ("GET", "/repos/octo/hello/pulls/7"):
            if self.headers.get("Accept") == _DIFF_ACCEPT:
                self._reply(200, _DIFF_7, content_type="application/vnd.github.v3.diff")
            else:
                self._reply(200, json.dumps(_PR_7))
        elif key == ("GET", "/repos/octo/hello/pulls/99"):
            self._reply(200, _DIFF_99, content_type="application/vnd.github.v3.diff")
        elif key == ("GET", "/repos/octo/hello/contents/README.md"):
            self._reply(200, json.dumps(_FILE_OBJ))
        elif key == ("GET", "/repos/octo/hello/contents/long.txt"):
            self._reply(200, json.dumps(_LONG_OBJ))
        elif key == ("GET", "/repos/octo/hello/contents/src"):
            self._reply(200, json.dumps(_DIR_LISTING))
        elif key == ("GET", "/repos/octo/hello/contents/link.txt"):
            self._reply(200, json.dumps(_SYMLINK_OBJ))
        elif key == ("GET", "/repos/octo/hello/contents/"):
            self._reply(200, json.dumps(_ROOT_LISTING))
        elif key == ("GET", "/repos/octo/hello/contents/big.bin"):
            if self.headers.get("Accept") == _RAW_ACCEPT:
                self._reply(200, _BIG_RAW, content_type=_RAW_ACCEPT)
            else:
                self._reply(200, json.dumps(_BIG_OBJ))
        elif key == ("GET", "/repos/octo/hello/contents/bigfail.bin"):
            if self.headers.get("Accept") == _RAW_ACCEPT:
                self._reply(500, json.dumps({"message": "Internal Server Error"}))
            else:
                self._reply(200, json.dumps(_BIGFAIL_OBJ))
        elif key == ("GET", "/repos/octo/hello/commits"):
            self._reply(200, json.dumps([_COMMIT]))
        elif key == ("GET", "/repos/octo/hello/branches"):
            self._reply(200, json.dumps([_BRANCH]))
        elif key == ("POST", "/repos/octo/hello/issues"):
            self._reply(
                201,
                json.dumps({"number": 42, "html_url": "https://github.com/octo/hello/issues/42"}),
            )
        elif key == ("POST", "/repos/octo/hello/issues/5/comments"):
            self._reply(
                201,
                json.dumps({"html_url": "https://github.com/octo/hello/issues/5#issuecomment-1"}),
            )
        elif key == ("PATCH", "/repos/octo/hello/issues/5"):
            self._reply(
                200,
                json.dumps(
                    {
                        "number": 5,
                        "state": "closed",
                        "html_url": "https://github.com/octo/hello/issues/5",
                    }
                ),
            )
        elif key == ("POST", "/repos/octo/hello/pulls"):
            self._reply(
                201,
                json.dumps({"number": 8, "html_url": "https://github.com/octo/hello/pull/8"}),
            )
        elif key == ("PUT", "/repos/octo/hello/pulls/7/merge"):
            self._reply(
                200, json.dumps({"merged": True, "message": "Pull Request successfully merged"})
            )
        else:
            self._reply(404, json.dumps({"message": "Not Found"}))

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        self._route(None)

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        self._route(self._read_body())

    def do_PATCH(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        self._route(self._read_body())

    def do_PUT(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        self._route(self._read_body())


@pytest.fixture()
def gh_server():
    """Start the emulated GitHub REST server on a free port; yield the recording server."""
    yield from serve_recording(_GHRequestHandler)


@pytest.fixture()
def backend(gh_server):
    """A backend pointed at the emulated server with the valid token."""
    b = GitHubChannelBackend()
    b._base_url = gh_server.base_url
    b._token = _TOKEN
    return b, gh_server


@pytest.fixture()
def zone_ahead_of_utc():
    """Put the process 5:30 ahead of UTC, where a conversion through local time would show.

    Windows cannot (it has no ``time.tzset``): there the test runs in the machine's own zone.
    """
    if not hasattr(time, "tzset"):
        yield
        return
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TZ", "IST-5:30")
        time.tzset()
        yield
    time.tzset()


pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


def _call_every_tool(b: GitHubChannelBackend) -> list[str]:
    """Invoke every backend tool once with valid arguments; return the results."""
    return [
        b.gh_get_me(),
        b.gh_search_repositories("q"),
        b.gh_get_repository("octo", "hello"),
        b.gh_list_issues("octo", "hello"),
        b.gh_get_issue("octo", "hello", 5),
        b.gh_list_issue_comments("octo", "hello", 5),
        b.gh_search_issues("q"),
        b.gh_search_code("q"),
        b.gh_list_pull_requests("octo", "hello"),
        b.gh_get_pull_request("octo", "hello", 7),
        b.gh_get_pull_request_diff("octo", "hello", 7),
        b.gh_get_file_contents("octo", "hello", "README.md"),
        b.gh_list_commits("octo", "hello"),
        b.gh_list_branches("octo", "hello"),
        b.gh_create_issue("octo", "hello", "t"),
        b.gh_comment_on_issue("octo", "hello", 5, "hi"),
        b.gh_update_issue("octo", "hello", 5, state="closed"),
        b.gh_create_pull_request("octo", "hello", "t", "feature", "main"),
        b.gh_merge_pull_request("octo", "hello", 7),
    ]


# ----------------------------------------------------------------------
# Auth tools and config persistence
# ----------------------------------------------------------------------


def test_check_auth_unauthenticated_message() -> None:
    """check_github_auth points at the device-flow sign-in when unauthenticated."""
    agent = GitHubAgent()
    tools = tools_by_name(agent)
    msg = tools["check_github_auth"]()
    assert "authenticate_github()" in msg
    assert "https://github.com/login/device" in msg
    assert "settings/tokens" not in msg


def test_authenticate_without_client_id_explains_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no embedded or overriding client ID, sign-in reports the setup error."""
    monkeypatch.setenv("KISS_GITHUB_CLIENT_ID", "")
    agent = GitHubAgent()
    tools = tools_by_name(agent)
    result = json.loads(tools["authenticate_github"]())
    assert result["ok"] is False
    assert result["error"] == missing_client_id_error("github", "GitHub")
    assert not _config.path.exists()


def test_new_agent_loads_persisted_config() -> None:
    """A new agent picks up previously persisted credentials and read_only flag."""
    _config.save({"token": _TOKEN, "read_only": "true"})
    agent = GitHubAgent()
    assert agent._is_authenticated() is True
    assert agent._backend._token == _TOKEN
    assert agent._backend._read_only is True

    _config.save({"token": _TOKEN})  # no read_only key -> defaults to read-write
    agent2 = GitHubAgent()
    assert agent2._backend._read_only is False


def test_connect_without_config_fails() -> None:
    """connect() fails cleanly when no config is persisted."""
    b = GitHubChannelBackend()
    assert b.connect() is False
    assert "No GitHub config" in b.connection_info


def test_connect_with_config_succeeds() -> None:
    """connect() loads persisted token and read_only mode into the backend."""
    _config.save({"token": _TOKEN, "read_only": "false"})
    b = GitHubChannelBackend()
    assert b.connect() is True
    assert b._token == _TOKEN
    assert b._read_only is False
    assert "read-write" in b.connection_info

    _config.save({"token": _TOKEN, "read_only": "true"})
    b2 = GitHubChannelBackend()
    assert b2.connect() is True
    assert b2._read_only is True
    assert "read-only" in b2.connection_info


# ----------------------------------------------------------------------
# Read tools
# ----------------------------------------------------------------------


def test_gh_get_me(backend) -> None:
    """gh_get_me hits GET /user with all three GitHub headers."""
    b, server = backend
    result = json.loads(b.gh_get_me())
    assert result == {
        "ok": True,
        "user": {
            "login": "octo",
            "name": "",
            "company": "ACME",
            "url": "https://github.com/octo",
            "public_repos": 3,
        },
    }
    req = server.requests[-1]
    assert (req["method"], req["path"]) == ("GET", "/user")
    assert req["authorization"] == f"Bearer {_TOKEN}"
    assert req["accept"] == "application/vnd.github+json"
    assert req["api_version"] == "2022-11-28"


def test_gh_search_repositories(backend) -> None:
    """gh_search_repositories passes q/per_page/page and condenses repos."""
    b, server = backend
    result = json.loads(b.gh_search_repositories("language:python", per_page=7, page=2))
    assert result["ok"] is True
    assert result["total_count"] == 1
    assert result["repositories"] == [
        {
            "full_name": "octo/hello",
            "description": "",
            "stars": 5,
            "url": "https://github.com/octo/hello",
            "default_branch": "main",
            "private": False,
        }
    ]
    query = server.requests[-1]["query"]
    assert query == {"q": ["language:python"], "per_page": ["7"], "page": ["2"]}


def test_gh_get_repository(backend) -> None:
    """gh_get_repository hits /repos/{owner}/{repo} and condenses the repo."""
    b, server = backend
    result = json.loads(b.gh_get_repository("octo", "hello"))
    assert result["ok"] is True
    assert result["repository"]["full_name"] == "octo/hello"
    assert "watchers" not in result["repository"]
    assert server.requests[-1]["path"] == "/repos/octo/hello"


def test_gh_list_issues_default(backend) -> None:
    """gh_list_issues passes state/per_page/page and omits the labels param."""
    b, server = backend
    result = json.loads(b.gh_list_issues("octo", "hello"))
    assert result["ok"] is True
    assert result["issues"] == [
        {
            "number": 5,
            "title": "Crash on start",
            "state": "open",
            "user": "alice",
            "created_at": "2026-01-01T00:00:00Z",
            "url": "https://github.com/octo/hello/issues/5",
        }
    ]
    assert server.requests[-1]["path"] == "/repos/octo/hello/issues"
    query = server.requests[-1]["query"]
    assert query == {"state": ["open"], "per_page": ["20"], "page": ["1"]}


def test_gh_list_issues_with_labels(backend) -> None:
    """gh_list_issues forwards a non-empty labels filter."""
    b, server = backend
    json.loads(b.gh_list_issues("octo", "hello", state="all", labels="bug,p1"))
    query = server.requests[-1]["query"]
    assert query["labels"] == ["bug,p1"]
    assert query["state"] == ["all"]


def test_gh_get_issue_includes_truncated_body(backend) -> None:
    """gh_get_issue includes the body truncated to 1000 chars."""
    b, server = backend
    result = json.loads(b.gh_get_issue("octo", "hello", 5))
    assert result["ok"] is True
    assert result["issue"]["number"] == 5
    assert result["issue"]["body"] == "B" * 1000
    assert server.requests[-1]["path"] == "/repos/octo/hello/issues/5"


def test_gh_list_issue_comments(backend) -> None:
    """gh_list_issue_comments condenses comments and truncates bodies."""
    b, server = backend
    result = json.loads(b.gh_list_issue_comments("octo", "hello", 5, per_page=3))
    assert result["ok"] is True
    assert result["comments"] == [
        {"user": "carol", "created_at": "2026-01-02T00:00:00Z", "body": "C" * 1000}
    ]
    assert server.requests[-1]["path"] == "/repos/octo/hello/issues/5/comments"
    assert server.requests[-1]["query"] == {"per_page": ["3"], "page": ["1"]}


def test_gh_list_issue_comments_page_forwarded(backend) -> None:
    """gh_list_issue_comments forwards the page parameter for later pages."""
    b, server = backend
    result = json.loads(b.gh_list_issue_comments("octo", "hello", 5, per_page=3, page=4))
    assert result["ok"] is True
    query = server.requests[-1]["query"]
    assert query == {"per_page": ["3"], "page": ["4"]}


def test_gh_search_issues(backend) -> None:
    """gh_search_issues hits /search/issues and condenses items."""
    b, server = backend
    result = json.loads(b.gh_search_issues("is:open repo:octo/hello"))
    assert result["ok"] is True
    assert result["total_count"] == 2
    assert result["issues"][0]["number"] == 5
    assert "body" not in result["issues"][0]
    assert server.requests[-1]["path"] == "/search/issues"
    assert server.requests[-1]["query"]["q"] == ["is:open repo:octo/hello"]


def test_gh_search_code(backend) -> None:
    """gh_search_code hits /search/code and condenses matches."""
    b, server = backend
    result = json.loads(b.gh_search_code("def connect"))
    assert result["ok"] is True
    assert result["matches"] == [
        {
            "name": "main.py",
            "path": "src/main.py",
            "repository": "octo/hello",
            "url": "https://github.com/octo/hello/blob/main/src/main.py",
        }
    ]
    assert server.requests[-1]["path"] == "/search/code"


def test_gh_list_pull_requests(backend) -> None:
    """gh_list_pull_requests hits /repos/{owner}/{repo}/pulls with params."""
    b, server = backend
    result = json.loads(b.gh_list_pull_requests("octo", "hello", state="closed"))
    assert result["ok"] is True
    assert result["pull_requests"][0]["number"] == 7
    assert result["pull_requests"][0]["user"] == "bob"
    assert server.requests[-1]["path"] == "/repos/octo/hello/pulls"
    assert server.requests[-1]["query"]["state"] == ["closed"]


def test_gh_get_pull_request(backend) -> None:
    """gh_get_pull_request adds head/base/merged and a body ('' when null)."""
    b, server = backend
    result = json.loads(b.gh_get_pull_request("octo", "hello", 7))
    assert result["ok"] is True
    pr = result["pull_request"]
    assert (pr["head"], pr["base"], pr["merged"]) == ("feature", "main", False)
    assert pr["body"] == ""  # null body condensed to empty string
    assert server.requests[-1]["path"] == "/repos/octo/hello/pulls/7"


def test_gh_get_pull_request_diff(backend) -> None:
    """gh_get_pull_request_diff sends the diff Accept media type."""
    b, server = backend
    result = json.loads(b.gh_get_pull_request_diff("octo", "hello", 7))
    assert result == {"ok": True, "diff": _DIFF_7}
    req = server.requests[-1]
    assert req["path"] == "/repos/octo/hello/pulls/7"
    assert req["accept"] == _DIFF_ACCEPT
    assert req["api_version"] == "2022-11-28"


def test_gh_get_pull_request_diff_truncated(backend) -> None:
    """A huge diff is truncated to 8000 chars."""
    b, _ = backend
    result = json.loads(b.gh_get_pull_request_diff("octo", "hello", 99))
    assert result["ok"] is True
    assert result["diff"] == "d" * 8000


def test_gh_get_file_contents_file(backend) -> None:
    """gh_get_file_contents decodes base64 file content; no ref param sent."""
    b, server = backend
    result = json.loads(b.gh_get_file_contents("octo", "hello", "README.md"))
    assert result == {
        "ok": True,
        "path": "README.md",
        "size": len(_FILE_TEXT),
        "content": _FILE_TEXT,
    }
    assert server.requests[-1]["path"] == "/repos/octo/hello/contents/README.md"
    assert server.requests[-1]["query"] == {}


def test_a_result_over_the_size_limit_is_cut_inside_its_values(backend) -> None:
    """A result too long to return is still JSON: its text is shortened, not its encoding."""
    b, _ = backend
    assert len(json.dumps(_LONG_TEXT)) > 8000
    result = json.loads(b.gh_get_file_contents("octo", "hello", "long.txt"))
    assert result["ok"] is True and result["truncated"] is True
    assert (result["path"], result["size"]) == ("long.txt", len(_LONG_TEXT))
    assert result["content"] and _LONG_TEXT.startswith(result["content"])


def test_gh_get_file_contents_with_ref(backend) -> None:
    """gh_get_file_contents forwards a non-empty ref as a query param."""
    b, server = backend
    result = json.loads(b.gh_get_file_contents("octo", "hello", "README.md", ref="dev"))
    assert result["ok"] is True
    assert server.requests[-1]["query"]["ref"] == ["dev"]


@pytest.mark.parametrize(
    "path,listing",
    [("src", _DIR_LISTING), ("", _ROOT_LISTING)],
    ids=["subdirectory", "repo_root"],
)
def test_gh_get_file_contents_directory(backend, path: str, listing: list) -> None:
    """A directory path (the repo root for '') returns the condensed directory listing."""
    b, server = backend
    result = json.loads(b.gh_get_file_contents("octo", "hello", path))
    assert result == {"ok": True, "directory": listing}
    assert server.requests[-1]["path"] == f"/repos/octo/hello/contents/{path}"


def test_gh_get_file_contents_non_base64_object(backend) -> None:
    """A non-base64 content object (e.g. symlink) returns its metadata."""
    b, _ = backend
    result = json.loads(b.gh_get_file_contents("octo", "hello", "link.txt"))
    assert result == {"ok": True, "path": "link.txt", "type": "symlink", "size": 9}


def test_gh_get_file_contents_encoding_none_refetches_raw(backend) -> None:
    """encoding 'none' (1-100 MB file) triggers a raw re-fetch, truncated to 8000."""
    b, server = backend
    result = json.loads(b.gh_get_file_contents("octo", "hello", "big.bin"))
    assert result == {
        "ok": True,
        "path": "big.bin",
        "size": len(_BIG_RAW),
        "content": "R" * 8000,
    }
    first, second = server.requests[-2], server.requests[-1]
    assert first["path"] == "/repos/octo/hello/contents/big.bin"
    assert first["accept"] == "application/vnd.github+json"
    assert second["path"] == "/repos/octo/hello/contents/big.bin"
    assert second["accept"] == _RAW_ACCEPT
    assert second["api_version"] == "2022-11-28"


def test_gh_get_file_contents_encoding_none_raw_fetch_error(backend) -> None:
    """An HTTP error on the raw re-fetch yields ok:false, not an exception."""
    b, server = backend
    result = json.loads(b.gh_get_file_contents("octo", "hello", "bigfail.bin"))
    assert result["ok"] is False
    assert "500" in result["error"]
    assert server.requests[-1]["accept"] == _RAW_ACCEPT


def test_gh_list_commits_default(backend) -> None:
    """gh_list_commits condenses commits; sha/path params omitted by default."""
    b, server = backend
    result = json.loads(b.gh_list_commits("octo", "hello"))
    assert result["ok"] is True
    assert result["commits"] == [
        {
            "sha": "a" * 12,
            "message": "fix: crash",
            "author": "Alice",
            "date": "2026-01-03T00:00:00Z",
        }
    ]
    query = server.requests[-1]["query"]
    assert "sha" not in query
    assert "path" not in query


def test_gh_list_commits_with_sha_and_path(backend) -> None:
    """gh_list_commits forwards non-empty sha and path filters."""
    b, server = backend
    json.loads(b.gh_list_commits("octo", "hello", sha="dev", path="src/main.py"))
    query = server.requests[-1]["query"]
    assert query["sha"] == ["dev"]
    assert query["path"] == ["src/main.py"]


def test_gh_list_branches(backend) -> None:
    """gh_list_branches condenses branches to name/sha/protected."""
    b, server = backend
    result = json.loads(b.gh_list_branches("octo", "hello", per_page=5))
    assert result == {
        "ok": True,
        "branches": [{"name": "main", "sha": "b" * 12, "protected": True}],
    }
    assert server.requests[-1]["path"] == "/repos/octo/hello/branches"
    assert server.requests[-1]["query"] == {"per_page": ["5"], "page": ["1"]}


def test_gh_list_branches_page_forwarded(backend) -> None:
    """gh_list_branches forwards the page parameter for later pages."""
    b, server = backend
    result = json.loads(b.gh_list_branches("octo", "hello", per_page=5, page=3))
    assert result["ok"] is True
    query = server.requests[-1]["query"]
    assert query == {"per_page": ["5"], "page": ["3"]}


# ----------------------------------------------------------------------
# Write tools
# ----------------------------------------------------------------------


def test_gh_create_issue_full(backend) -> None:
    """gh_create_issue posts title/body/labels (comma-split, trimmed)."""
    b, server = backend
    result = json.loads(b.gh_create_issue("octo", "hello", "Bug", body="text", labels="bug, p1,"))
    assert result == {"ok": True, "number": 42, "url": "https://github.com/octo/hello/issues/42"}
    req = server.requests[-1]
    assert (req["method"], req["path"]) == ("POST", "/repos/octo/hello/issues")
    assert req["body"] == {"title": "Bug", "body": "text", "labels": ["bug", "p1"]}


def test_gh_create_issue_minimal(backend) -> None:
    """gh_create_issue omits body and labels when not supplied."""
    b, server = backend
    result = json.loads(b.gh_create_issue("octo", "hello", "Bug"))
    assert result["ok"] is True
    assert server.requests[-1]["body"] == {"title": "Bug"}


def test_gh_comment_on_issue(backend) -> None:
    """gh_comment_on_issue posts the body to the comments endpoint."""
    b, server = backend
    result = json.loads(b.gh_comment_on_issue("octo", "hello", 5, "Looks good"))
    assert result["ok"] is True
    assert result["url"].endswith("#issuecomment-1")
    req = server.requests[-1]
    assert (req["method"], req["path"]) == (
        "POST",
        "/repos/octo/hello/issues/5/comments",
    )
    assert req["body"] == {"body": "Looks good"}


def test_gh_update_issue_each_field(backend) -> None:
    """gh_update_issue PATCHes only the supplied fields."""
    b, server = backend
    result = json.loads(b.gh_update_issue("octo", "hello", 5, state="closed"))
    assert result == {
        "ok": True,
        "number": 5,
        "state": "closed",
        "url": "https://github.com/octo/hello/issues/5",
    }
    req = server.requests[-1]
    assert (req["method"], req["path"]) == (
        "PATCH",
        "/repos/octo/hello/issues/5",
    )
    assert req["body"] == {"state": "closed"}

    json.loads(b.gh_update_issue("octo", "hello", 5, title="New title"))
    assert server.requests[-1]["body"] == {"title": "New title"}

    json.loads(b.gh_update_issue("octo", "hello", 5, body="New body"))
    assert server.requests[-1]["body"] == {"body": "New body"}

    json.loads(b.gh_update_issue("octo", "hello", 5, state="open", title="T", body="B"))
    assert server.requests[-1]["body"] == {"state": "open", "title": "T", "body": "B"}


def test_gh_update_issue_nothing_to_update(backend) -> None:
    """gh_update_issue with no fields returns ok:false without any request."""
    b, server = backend
    result = json.loads(b.gh_update_issue("octo", "hello", 5))
    assert result["ok"] is False
    assert "nothing to update" in result["error"]
    assert server.requests == []


def test_gh_create_pull_request(backend) -> None:
    """gh_create_pull_request posts title/head/base/draft (+body when given)."""
    b, server = backend
    result = json.loads(
        b.gh_create_pull_request("octo", "hello", "Add feature", "feature", "main", body="desc")
    )
    assert result == {"ok": True, "number": 8, "url": "https://github.com/octo/hello/pull/8"}
    req = server.requests[-1]
    assert (req["method"], req["path"]) == ("POST", "/repos/octo/hello/pulls")
    assert req["body"] == {
        "title": "Add feature",
        "head": "feature",
        "base": "main",
        "draft": False,
        "body": "desc",
    }

    json.loads(b.gh_create_pull_request("octo", "hello", "T", "feature", "main", draft=True))
    assert server.requests[-1]["body"] == {
        "title": "T",
        "head": "feature",
        "base": "main",
        "draft": True,
    }


def test_gh_merge_pull_request(backend) -> None:
    """gh_merge_pull_request PUTs the merge_method to /pulls/{n}/merge."""
    b, server = backend
    result = json.loads(b.gh_merge_pull_request("octo", "hello", 7, merge_method="squash"))
    assert result == {"ok": True, "merged": True, "message": "Pull Request successfully merged"}
    req = server.requests[-1]
    assert (req["method"], req["path"]) == (
        "PUT",
        "/repos/octo/hello/pulls/7/merge",
    )
    assert req["body"] == {"merge_method": "squash"}


def test_gh_merge_pull_request_invalid_method(backend) -> None:
    """An unknown merge_method is refused without any request."""
    b, server = backend
    result = json.loads(b.gh_merge_pull_request("octo", "hello", 7, merge_method="fast-forward"))
    assert result["ok"] is False
    assert "merge_method" in result["error"]
    assert server.requests == []


def test_read_only_mode_blocks_every_write_tool(backend) -> None:
    """In read-only mode every write tool refuses before any HTTP call."""
    b, server = backend
    b._read_only = True
    assert _call_every_write_tool(b) == [_READ_ONLY_REFUSAL] * 5
    assert server.requests == []  # nothing ever reached the server

    result = json.loads(b.gh_get_repository("octo", "hello"))  # reads still work
    assert result["ok"] is True


def test_a_read_only_sign_in_made_after_a_write_tools_check_refuses_its_request(gh_server) -> None:
    """The request is checked on the sign-in it is sent with, not on the one the tool saw.

    The tool is held at its request, past its own look at the mode,
    while the backend connects again from a read-only configuration.
    """
    _config.save({"token": _TOKEN})
    b = GitHubChannelBackend()
    b._base_url = gh_server.base_url
    assert b.connect() is True and "read-write" in b.connection_info
    request = GitHubChannelBackend._api.__code__
    with ThreadPoolExecutor(max_workers=1) as pool, Pause(request, lambda _locals: True) as held:
        writing = pool.submit(b.gh_create_issue, "octo", "hello", "t")
        assert held.paused.wait(10)
        _config.save({"token": _TOKEN, "read_only": "true"})
        assert b.connect() is True and "read-only" in b.connection_info
        held.release()
        assert json.loads(writing.result(timeout=10)) == _READ_ONLY_REFUSAL
    assert gh_server.requests == []


def test_read_only_mode_chosen_before_the_first_request_blocks_every_write_tool(
    muse_env, gh_server
) -> None:
    """A write tool checks the mode its first request is wired with, not the one it was built in."""
    _config.save({"token": _TOKEN})
    b = GitHubAgent()._backend  # writes are allowed; the first request wires the vault
    b._base_url = gh_server.base_url
    _config.save({"token": _TOKEN, "read_only": "true"})
    assert _call_every_write_tool(b) == [_READ_ONLY_REFUSAL] * 5
    assert gh_server.requests == []


def test_a_write_tool_that_cannot_be_wired_says_so(muse_env) -> None:
    """Without a credential a write tool reports that, not the mode it was built in."""
    _config.path.parent.mkdir(parents=True, exist_ok=True)
    _config.path.write_text(json.dumps({"read_only": "true"}))
    refusal = {"ok": False, "error": "No GitHub credential in the Muse vault or config."}
    assert _call_every_write_tool(GitHubAgent()._backend) == [refusal] * 5


def _call_every_write_tool(b: GitHubChannelBackend) -> list[dict[str, Any]]:
    """Call each tool that changes something on GitHub; return the decoded results."""
    return [
        json.loads(result)
        for result in (
            b.gh_create_issue("octo", "hello", "t"),
            b.gh_comment_on_issue("octo", "hello", 5, "hi"),
            b.gh_update_issue("octo", "hello", 5, state="closed"),
            b.gh_create_pull_request("octo", "hello", "t", "feature", "main"),
            b.gh_merge_pull_request("octo", "hello", 7),
        )
    ]


# ----------------------------------------------------------------------
# Validation and error paths
# ----------------------------------------------------------------------


def test_invalid_owner_repo_path_rejected_before_any_request(backend) -> None:
    """Traversal attempts in owner/repo/path are refused up front — no HTTP."""
    b, server = backend
    for attempt in (
        b.gh_get_repository("../evil", "hello"),
        b.gh_get_repository("octo", "a/b"),
        b.gh_get_repository("octo", "a\\b"),
        b.gh_get_repository("", "hello"),
        b.gh_list_issues("..", "hello"),
        b.gh_get_issue("octo", "..", 5),
        b.gh_list_issue_comments("o/o", "hello", 5),
        b.gh_list_pull_requests("octo", "h/h"),
        b.gh_get_pull_request("o\\o", "hello", 7),
        b.gh_get_pull_request_diff("octo", "..", 7),
        b.gh_get_file_contents("../evil", "hello", "README.md"),
        b.gh_get_file_contents("octo", "hello", "src/../../etc/passwd"),
        b.gh_get_file_contents("octo", "hello", "a\\b"),
        b.gh_list_commits("o/o", "hello"),
        b.gh_list_branches("octo", "h/h"),
        b.gh_create_issue("../evil", "hello", "t"),
        b.gh_comment_on_issue("octo", "..", 5, "hi"),
        b.gh_update_issue("o/o", "hello", 5, state="closed"),
        b.gh_create_pull_request("octo", "a\\b", "t", "h", "b"),
        b.gh_merge_pull_request("..", "hello", 7),
    ):
        result = json.loads(attempt)
        assert result["ok"] is False
        assert "invalid" in result["error"]
    assert server.requests == []  # nothing ever reached the server


def test_owner_is_encoded_as_single_path_segment(backend) -> None:
    """Special characters in owner are percent-encoded, never path-interpreted."""
    b, server = backend
    result = json.loads(b.gh_get_repository("octo cat", "hello"))
    assert result["ok"] is False  # emulator 404s the unknown repo — that's fine
    assert server.requests[-1]["path"] == "/repos/octo%20cat/hello"


def test_nested_file_path_keeps_slashes(backend) -> None:
    """File paths keep '/' separators but encode other special characters."""
    b, server = backend
    json.loads(b.gh_get_file_contents("octo", "hello", "src/a b.py"))
    assert server.requests[-1]["path"] == "/repos/octo/hello/contents/src/a%20b.py"


def test_unauthorized_token_returns_ok_false_for_every_tool(gh_server) -> None:
    """A 401 yields ok:false JSON from every tool — no exception."""
    base_url = gh_server.base_url
    b = GitHubChannelBackend()
    b._base_url = base_url
    b._token = "wrong-token"
    for result_str in _call_every_tool(b):
        result = json.loads(result_str)
        assert result["ok"] is False
        assert "401" in result["error"]


def test_server_error_returns_ok_false(backend) -> None:
    """A 500 from the server yields ok:false JSON, not an exception."""
    b, _ = backend
    data, err = b._api("GET", "/fail")
    assert data is None
    assert "500" in err


def test_non_json_success_response_returns_text(backend) -> None:
    """A 200 with a non-JSON body is returned as raw text by _api."""
    b, _ = backend
    data, err = b._api("GET", "/plain")
    assert err == ""
    assert data == "plain text"


def test_connection_refused_returns_ok_false_for_every_tool(refusing_port: int) -> None:
    """Tools return ok:false when the server is unreachable — never raise."""
    b = GitHubChannelBackend()
    b._base_url = f"http://127.0.0.1:{refusing_port}"
    b._token = _TOKEN
    for result_str in _call_every_tool(b):
        result = json.loads(result_str)
        assert result["ok"] is False
        assert result["error"]


# ----------------------------------------------------------------------
# recent_messages: the read-only notifications reader
# ----------------------------------------------------------------------


def test_recent_messages_reads_notifications(backend, zone_ahead_of_utc) -> None:
    """recent_messages maps every thread (no text without a subject) and sends only its GET."""
    b, server = backend
    since = timegm((2026, 12, 5, 4, 43, 39)) + 0.5
    assert b.recent_messages(since, 30) == [
        {
            "time": timegm((2026, 12, 7, 10, 30, 0)),
            "sender": "",
            "where": "octo/hello",
            "text": "PullRequest: Fix the parser (review_requested)",
            "mine": False,
        },
        {
            "time": timegm((2026, 12, 5, 23, 59, 59)),
            "sender": "",
            "where": "",
            "text": "",
            "mine": False,
        },
    ]
    b.recent_messages(since, 80)
    assert [(r["method"], r["path"]) for r in server.requests] == [("GET", "/notifications")] * 2
    assert server.requests[0]["query"] == {
        "all": ["true"],
        "since": ["2026-12-05T04:43:39Z"],
        "per_page": ["30"],
    }
    assert server.requests[1]["query"]["per_page"] == ["50"]  # GitHub serves 50 per call


def test_recent_messages_raises_when_github_cannot_be_read(backend, refusing_port: int) -> None:
    """A rejected token and an unreachable server make recent_messages raise, unlike the tools."""
    b, _ = backend
    b._token = "revoked-token"
    with pytest.raises(RuntimeError, match="HTTP 401: .*Bad credentials"):
        b.recent_messages(0.0, 30)
    b._base_url = f"http://127.0.0.1:{refusing_port}"
    with pytest.raises(requests.ConnectionError):
        b.recent_messages(0.0, 30)


def test_recent_messages_under_muse_auth(muse_env, gh_server) -> None:
    """Under Muse-auth it refuses without a credential, then reads through the daemon with one."""
    b = GitHubAgent()._backend
    b._base_url = gh_server.base_url
    with pytest.raises(RuntimeError, match="No GitHub credential"):
        b.recent_messages(0.0, 30)
    assert gh_server.requests == []

    _config.save({"token": _TOKEN})  # enrolled in the vault by the next request
    assert len(b.recent_messages(0.0, 30)) == len(_NOTIFICATIONS)
    # The policy passes reads and asks for writes: the daemon sent the GET with the real token.
    assert [(r["method"], r["authorization"]) for r in gh_server.requests] == [
        ("GET", f"Bearer {_TOKEN}")
    ]

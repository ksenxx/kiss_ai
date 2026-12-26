# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A real local HTTP server standing in for Google: sign-in, tokens and a few API calls.

The Google agents sign in and call the API exactly as in production,
with ``GOOGLE_OAUTH_BASE`` (and ``GOOGLE_API_BASE`` for the agents that
build their URLs from Google's discovery document) pointing here:

* ``GET /o/oauth2/v2/auth`` is the consent page.  It names the account
  and the requested permissions and has an Allow and a Cancel button; a
  press redirects the browser to the request's ``redirect_uri`` with a
  code (or ``error=access_denied``), as Google does.
* ``POST /token`` exchanges a code (checking the client, its secret, the
  redirect URI and the PKCE verifier) and refreshes access tokens.  Every
  token carries the scopes of the sign-in it comes from.
* a few API paths answer an access token whose scopes cover the method
  (:attr:`GoogleServer.api`) and refuse any other, as Google does.

Any other request, a revocation included, is recorded and answered 404,
so a test can assert that nothing of the kind was sent.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
import threading
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qsl, urlencode, urlsplit

import requests

from kiss.agents.third_party_agents import _google_oauth
from kiss.tests.agents.third_party_agents.recording_http import RecordingHandler, RecordingServer

CLIENT_ID = "kiss-test.apps.googleusercontent.com"
CLIENT_SECRET = "GOCSPX-kiss-test-secret"
ACCOUNT = "alice@example.com"
# What the first sign-in is issued; sign-in number n after it gets the same
# two names with ".n" appended.  Refresh number k issues TOKEN-k (and, when
# the refresh token rotates, REFRESH_TOKEN-k).
TOKEN = "google-access-token"
REFRESH_TOKEN = "google-refresh-token"

_AUTH = "https://www.googleapis.com/auth/"

_CONSENT_PAGE = """<!doctype html>
<title>Sign in - Google Accounts</title>
<h1>{client} wants to access your Google Account</h1>
<p>{account}</p>
<ul>{scopes}</ul>
<form method="get" action="/consent">
<input type="hidden" name="request" value="{request}">
<button type="submit" name="choice" value="cancel">Cancel</button>
<button type="submit" name="choice" value="allow">Allow</button>
</form>
"""


class GoogleServer(RecordingServer):
    """The stand-in's state; a test sets the knobs before the step they shape.

    Attributes:
        expires_in: Lifetime the token endpoint announces.  ``1`` makes
            every access token due for a refresh as soon as it is stored.
        withheld: Scopes the user unticked on the consent page.
        issue_refresh_token: False makes a code exchange return none.
        refresh_status: HTTP status a refresh is answered with: 200, 400
            (``invalid_grant``: the grant was revoked or expired) or any
            other failure (the endpoint is down).
        rotate: Answer every refresh with a new refresh token.
        api: API path -> the scopes Google's discovery document accepts
            for the method, and the JSON a token carrying one of them is
            answered with.
        access_tokens: Every access token issued -> the scopes of its
            sign-in.  Emptying it is the user removing the access at
            Google.
        refresh_tokens: The same for the refresh tokens still valid.
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _GoogleHandler)
        self.lock = threading.Lock()
        self.expires_in = 3599
        self.withheld: set[str] = set()
        self.issue_refresh_token = True
        self.refresh_status = 200
        self.rotate = False
        self.api: dict[str, tuple[set[str], Any]] = {
            "/gmail/v1/users/me/profile": (
                {"https://mail.google.com/", _AUTH + "gmail.compose", _AUTH + "gmail.metadata"}
                | {_AUTH + "gmail.modify", _AUTH + "gmail.readonly"},
                {"emailAddress": ACCOUNT, "messagesTotal": 3},
            ),
            "/calendar/v3/users/me/calendarList": (
                {_AUTH + "calendar", _AUTH + "calendar.readonly"}
                | {_AUTH + "calendar.calendarlist", _AUTH + "calendar.calendarlist.readonly"},
                {"items": [{"id": "primary", "primary": True}]},
            ),
            "/v1/spaces": (
                {_AUTH + "chat.bot", _AUTH + "chat.spaces", _AUTH + "chat.spaces.readonly"},
                {"spaces": [{"name": "spaces/AAA", "displayName": "Team"}]},
            ),
        }
        self.auth_requests: list[dict[str, str]] = []
        self.codes: dict[str, dict[str, str]] = {}
        self.codes_issued = 0
        self.access_tokens: dict[str, set[str]] = {}
        self.refresh_tokens: dict[str, set[str]] = {}
        self.sign_ins = 0
        self.refreshes = 0

    def token_requests(self, grant_type: str) -> list[dict[str, str]]:
        """Return the forms POSTed to the token endpoint with *grant_type*, in order."""
        return [
            r["form"]
            for r in self.requests
            if r["path"] == "/token" and r["form"].get("grant_type") == grant_type
        ]


class _GoogleHandler(RecordingHandler):
    """Request handler for :class:`GoogleServer`."""

    @property
    def google(self) -> GoogleServer:
        return cast(GoogleServer, self.server)

    def do_GET(self) -> None:  # noqa: N802
        parts = urlsplit(self.path)
        query = dict(parse_qsl(parts.query))
        self.record_request(None)
        if parts.path == "/o/oauth2/v2/auth":
            self._consent_page(query)
        elif parts.path == "/consent":
            self._consent_choice(query)
        else:
            self._api_call(parts.path)

    def _api_call(self, path: str) -> None:
        """Answer an API call by its access token, its method and the token's scopes."""
        granted = self.google.access_tokens.get(self.headers.get("Authorization", "")[7:])
        accepted, answer = self.google.api.get(path, (set(), None))
        if granted is None:
            self._json(401, {"error": {"code": 401, "message": "Invalid Credentials"}})
        elif answer is None:
            self._json(404, {"error": {"code": 404, "message": "Not Found"}})
        elif granted.isdisjoint(accepted):
            message = "Request had insufficient authentication scopes."
            self._json(403, {"error": {"code": 403, "message": message}})
        else:
            self._json(200, answer)

    def _consent_page(self, query: dict[str, str]) -> None:
        """Show what the client asks for, or the error page Google shows for a bad client."""
        if query.get("client_id") != CLIENT_ID:
            page = "Error 401: invalid_client. The OAuth client was not found."
            self._reply(401, page, "text/html")
            return
        with self.google.lock:
            self.google.auth_requests.append(query)
            request = len(self.google.auth_requests) - 1
        scopes = "".join(f"<li>{html.escape(s)}</li>" for s in query.get("scope", "").split())
        page = _CONSENT_PAGE.format(
            client="KISS test client", account=ACCOUNT, scopes=scopes, request=request
        )
        self._reply(200, page, "text/html; charset=utf-8")

    def _consent_choice(self, query: dict[str, str]) -> None:
        """Redirect to the client's redirect URI with a code, or with the user's refusal."""
        asked = self.google.auth_requests[int(query["request"])]
        answer = {"state": asked.get("state", "")}
        if query.get("choice") == "allow":
            with self.google.lock:
                # A count of its own: the number of codes not yet exchanged
                # repeats once one is, and would overwrite a pending code.
                self.google.codes_issued += 1
                code = f"code-{self.google.codes_issued}"
                self.google.codes[code] = asked
            answer["code"] = code
        else:
            answer["error"] = "access_denied"
        self.send_response(302)
        self.send_header("Location", f"{asked['redirect_uri']}?{urlencode(answer)}")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        form = dict(parse_qsl(self._read_raw().decode(errors="replace")))
        self.record_request(None, form=form)
        if urlsplit(self.path).path != "/token":
            self._json(404, {"error": {"code": 404, "message": "Not Found"}})
        elif not form.get("client_secret"):
            self._token_error("invalid_request", "client_secret is missing.")
        elif (form.get("client_id"), form["client_secret"]) != (CLIENT_ID, CLIENT_SECRET):
            self._json(401, {"error": "invalid_client", "error_description": "Unauthorized"})
        elif form.get("grant_type") == "authorization_code":
            self._exchange_code(form)
        else:
            self._refresh(form)

    def _token_error(self, error: str, description: str) -> None:
        self._json(400, {"error": error, "error_description": description})

    def _exchange_code(self, form: dict[str, str]) -> None:
        """Answer the authorization-code grant after the checks Google makes."""
        with self.google.lock:
            asked = self.google.codes.pop(form.get("code", ""), None)
        challenge = base64.urlsafe_b64encode(
            hashlib.sha256(form.get("code_verifier", "").encode()).digest()
        ).rstrip(b"=")
        if asked is None:
            self._token_error("invalid_grant", "Malformed auth code.")
        elif form.get("redirect_uri") != asked["redirect_uri"]:
            self._token_error("redirect_uri_mismatch", "Bad Request")
        elif asked.get("code_challenge_method") != "S256" or (
            challenge.decode() != asked.get("code_challenge")
        ):
            self._token_error("invalid_grant", "Invalid code verifier.")
        else:
            granted = [s for s in asked["scope"].split() if s not in self.google.withheld]
            with self.google.lock:
                self.google.sign_ins += 1
                nth = "" if self.google.sign_ins == 1 else f".{self.google.sign_ins}"
                body: dict[str, Any] = {
                    "access_token": TOKEN + nth,
                    "expires_in": self.google.expires_in,
                    "scope": " ".join(granted),
                    "token_type": "Bearer",
                }
                self.google.access_tokens[TOKEN + nth] = set(granted)
                if self.google.issue_refresh_token:
                    body["refresh_token"] = REFRESH_TOKEN + nth
                    self.google.refresh_tokens[REFRESH_TOKEN + nth] = set(granted)
            self._json(200, body)

    def _refresh(self, form: dict[str, str]) -> None:
        """Answer the refresh-token grant as the ``refresh_status`` knob says."""
        presented = form.get("refresh_token", "")
        if self.google.refresh_status != 200 and self.google.refresh_status != 400:
            self._json(self.google.refresh_status, {"error": "backend_error"})
            return
        # The check and the use of the grant are one step: two refreshes that
        # present one rotating token at once must not both pass the check.
        body: dict[str, Any] = {}  # what a valid grant is answered with
        with self.google.lock:
            valid = self.google.refresh_status == 200 and presented in self.google.refresh_tokens
            if valid:
                self.google.refreshes += 1
                access = f"{TOKEN}-{self.google.refreshes}"
                granted = self.google.access_tokens[access] = self.google.refresh_tokens[presented]
                body = {
                    "access_token": access,
                    "expires_in": self.google.expires_in,
                    "token_type": "Bearer",
                }
                if self.google.rotate:
                    rotated = f"{REFRESH_TOKEN}-{self.google.refreshes}"
                    del self.google.refresh_tokens[presented]
                    self.google.refresh_tokens[rotated] = granted
                    body["refresh_token"] = rotated
        if valid:
            self._json(200, body)
        else:
            self._token_error("invalid_grant", "Token has been expired or revoked.")


def approve(google: GoogleServer, started: dict[str, Any], choice: str = "allow") -> None:
    """Play the user's browser: open the consent page and press *choice*.

    The press is the page's own form, so the redirect reaches the
    sign-in's loopback listener like a browser's would.

    Args:
        google: The stand-in the sign-in was started against.
        started: The ``consent_required`` answer of an authenticate tool.
        choice: ``"allow"`` or ``"cancel"``.
    """
    page = requests.get(started["verification_uri"], timeout=10)
    assert page.status_code == 200, page.text
    request = re.search(r'name="request" value="(\d+)"', page.text)
    assert request is not None and f'value="{choice}"' in page.text, page.text
    landed = requests.get(
        f"{google.base_url}/consent",
        params={"request": request.group(1), "choice": choice},
        timeout=10,
    )
    assert landed.text.startswith("Sign-in received."), landed.text


def finish(service: str, label: str = "Google") -> dict[str, Any]:
    """Call :func:`_google_oauth.finish_connect` until it stops answering ``pending``."""
    for _ in range(30):
        result = _google_oauth.finish_connect(service, label)
        if result.get("status") != "pending":
            return result
    raise AssertionError("finish_connect kept answering pending")


def sign_in(google: GoogleServer, service: str) -> None:
    """Connect *service* through the whole sign-in: start, Allow, finish.

    Args:
        google: The running stand-in (the ``google`` fixture).
        service: KISS service name.
    """
    started = _google_oauth.start_connect(service, service)
    assert started.get("status") == "consent_required", started
    approve(google, started)
    assert finish(service) == {"ok": True, "message": "Google connected."}


def read_json(path: Any) -> dict[str, Any]:
    """Return the JSON object stored at *path*."""
    return dict(json.loads(path.read_text()))


def oauth_record(service: str) -> Path:
    """Return the file that records *service*'s sign-in."""
    return _google_oauth.service_dir(service) / "oauth.json"


def update_record(service: str, **fields: Any) -> None:
    """Overwrite *fields* of *service*'s stored sign-in, as time or another process would."""
    record = oauth_record(service)
    record.write_text(json.dumps({**read_json(record), **fields}))


def assert_tool_errors(results: list[str], contains: str = "") -> None:
    """Assert every tool answer of *results* is ``ok: false`` with an error holding *contains*."""
    for raw in results:
        result = json.loads(raw)
        assert result["ok"] is False and result["error"] and contains in result["error"], raw

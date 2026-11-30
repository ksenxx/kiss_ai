# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the shared Google sign-in tools.

Drives the tools ``make_google_auth_tools`` builds for real agents (the
Calendar agent, and Gmail where the backend's first API call matters)
through the real sign-in against the local stand-in for Google of
``google_test_utils`` (the ``google`` fixture), with no mocks or
patches.  ``isolated_kiss_home`` points ``KISS_HOME`` at a fresh
temporary directory for every test.
"""

from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.third_party_agents import _google_oauth as google_oauth
from kiss.agents.third_party_agents.gcal.gcal_sea import _SERVICE, GoogleCalendarAgent
from kiss.agents.third_party_agents.gmail.gmail_sea import GmailAgent
from kiss.tests.agents.third_party_agents.google_test_utils import (
    ACCOUNT,
    CLIENT_ID,
    CLIENT_SECRET,
    GoogleServer,
    approve,
    read_json,
    sign_in,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools
from kiss.tests.conftest import IS_WINDOWS

pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


def _record() -> Path:
    """Return the file that records the Calendar sign-in."""
    return google_oauth.service_dir(_SERVICE) / "oauth.json"


def _tools() -> dict[str, Any]:
    """Return the sign-in tools of a fresh Calendar agent by name."""
    return auth_tools(GoogleCalendarAgent())


def _without_oauth_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leave no Google OAuth client configured, whatever the shell or a fixture set."""
    monkeypatch.delenv("KISS_GOOGLE_CLIENT_ID", raising=False)
    monkeypatch.delenv("KISS_GOOGLE_CLIENT_SECRET", raising=False)


def test_finish_wires_the_backend_with_its_first_api_call_and_reports_a_failure(
    google: GoogleServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """finish stores the sign-in, then Gmail's backend asks Google who the user is."""
    monkeypatch.setenv("GOOGLE_API_BASE", google.base_url)
    agent = GmailAgent()
    tools = auth_tools(agent)
    profile = google.api.pop("/gmail/v1/users/me/profile")  # Google answers 404
    approve(google, json.loads(tools["authenticate_gmail"]()))
    failed = json.loads(tools["finish_gmail_auth"]())
    assert failed["ok"] is False
    assert failed["error"].startswith(
        "Gmail is signed in but its first API call failed: Gmail auth failed: <HttpError 404 "
    )
    google.api["/gmail/v1/users/me/profile"] = profile
    approve(google, json.loads(tools["authenticate_gmail"]()))
    assert json.loads(tools["finish_gmail_auth"]()) == {"ok": True, "message": "Gmail connected."}
    assert agent._backend._connection_info == f"Authenticated as {ACCOUNT}"
    asked = [r["path"] for r in google.requests if r["path"].startswith("/gmail/")]
    assert asked == ["/gmail/v1/users/me/profile"] * 2  # one call per finished sign-in
    assert json.loads(tools["check_gmail_auth"]()) == {"ok": True, "message": "Gmail is connected."}


def test_tool_names_and_docstrings() -> None:
    """The four tools carry per-service names and real docstrings."""
    tools = _tools()
    assert list(tools) == [
        "check_google_calendar_auth",
        "authenticate_google_calendar",
        "clear_google_calendar_auth",
        "finish_google_calendar_auth",
    ]
    assert all("Google Calendar" in (t.__doc__ or "") for t in tools.values())
    authenticate_doc = tools["authenticate_google_calendar"].__doc__ or ""
    assert "client_id" in authenticate_doc and "client_secret" in authenticate_doc


def test_check_without_an_oauth_client_says_one_is_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no OAuth client configured, check says authenticate answers how to create one."""
    _without_oauth_client(monkeypatch)
    msg = _tools()["check_google_calendar_auth"]()
    assert msg.startswith(
        "Not authenticated with Google Calendar. Call authenticate_google_calendar() "
    )
    assert msg.endswith(
        "finish_google_calendar_auth(). No Google OAuth client is configured yet: "
        "the call answers with the steps that create one."
    )


def test_check_with_an_oauth_client_skips_the_client_hint(google: GoogleServer) -> None:
    """With a client configured, check only points at authenticate/finish."""
    msg = _tools()["check_google_calendar_auth"]()
    assert msg.startswith("Not authenticated with Google Calendar.")
    assert msg.endswith("then finish_google_calendar_auth().")
    assert "No Google OAuth client" not in msg


def test_authenticate_without_an_oauth_client_says_how_to_create_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """authenticate answers ``client_required`` with the steps instead of raising."""
    _without_oauth_client(monkeypatch)
    result = json.loads(_tools()["authenticate_google_calendar"]())
    assert (result["ok"], result["status"]) == (False, "client_required")
    assert result["error"] == "No Google OAuth client is configured."
    assert (
        "authenticate_google_calendar(client_id='...', client_secret='...')"
        in result["instructions"]
    )


def test_authenticate_saves_the_oauth_client_then_opens_consent(
    google: GoogleServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client_id/client_secret pair is saved (0600) and used for the consent page."""
    _without_oauth_client(monkeypatch)
    result = json.loads(
        _tools()["authenticate_google_calendar"](
            client_id=f" {CLIENT_ID} ", client_secret=f" {CLIENT_SECRET}\n"
        )
    )
    assert result["status"] == "consent_required"
    assert result["verification_uri"].startswith(f"{google.base_url}/o/oauth2/v2/auth?")
    assert f"&client_id={CLIENT_ID}&" in result["verification_uri"]
    assert google_oauth.google_client() == (CLIENT_ID, CLIENT_SECRET)
    mode = (google_oauth.service_dir("google") / "oauth_client.json").stat().st_mode
    assert IS_WINDOWS or stat.S_IMODE(mode) == 0o600  # NTFS has no mode bits


def test_check_reports_a_sign_in_google_no_longer_accepts(google: GoogleServer) -> None:
    """A finished sign-in reads connected until Google refuses its refresh token."""
    tools = _tools()
    approve(google, json.loads(tools["authenticate_google_calendar"]()))
    assert json.loads(tools["finish_google_calendar_auth"]()) == {
        "ok": True,
        "message": "Google Calendar connected.",
    }
    assert json.loads(tools["check_google_calendar_auth"]()) == {
        "ok": True,
        "message": "Google Calendar is connected.",
    }
    assert google_oauth.connection_status(_SERVICE) == "ACTIVE"
    # The access token comes due and Google refuses to renew it.
    _record().write_text(json.dumps({**read_json(_record()), "expires_at": 0}))
    google.refresh_status = 400
    assert google_oauth.connection_status(_SERVICE) == "EXPIRED"
    answer = tools["check_google_calendar_auth"]()
    assert answer.startswith("Google no longer accepts the stored Google Calendar sign-in")
    assert "call authenticate_google_calendar() to sign in again" in answer


def test_connection_status_without_a_sign_in_or_without_google(
    google: GoogleServer, refusing_port: int
) -> None:
    """No stored sign-in gives ``""``; an unreachable Google gives UNKNOWN, not a false alarm."""
    assert google_oauth.connection_status(_SERVICE) == ""
    sign_in(google, _SERVICE)
    unreachable = {"expires_at": 0, "token_url": f"http://127.0.0.1:{refusing_port}/token"}
    _record().write_text(json.dumps({**read_json(_record()), **unreachable}))
    assert google_oauth.connection_status(_SERVICE) == "UNKNOWN"
    # check does not send the agent to sign in again over a failed check.
    assert json.loads(_tools()["check_google_calendar_auth"]())["ok"] is True


def test_finish_pending_and_failed_do_not_call_on_connected(google: GoogleServer) -> None:
    """Unapproved or refused sign-ins leave the agent unconnected and its backend unwired."""
    agent = GoogleCalendarAgent()
    tools = auth_tools(agent)
    started = json.loads(tools["authenticate_google_calendar"]())
    # Not approved yet (this one answer waits out the finish grace period).
    pending = json.loads(tools["finish_google_calendar_auth"]())
    assert pending["status"] == "pending"
    approve(google, started, choice="cancel")
    assert json.loads(tools["finish_google_calendar_auth"]()) == {
        "ok": False,
        "error": "Google Calendar sign-in failed: sign-in refused (access_denied)",
    }
    assert agent._backend._connection_info == ""  # connect() never ran
    assert not google_oauth.is_connected(_SERVICE)


def test_finish_without_authenticate_explains() -> None:
    """finish before authenticate says to call authenticate first."""
    result = json.loads(_tools()["finish_google_calendar_auth"]())
    assert result["ok"] is False
    assert "authenticate_google_calendar()" in result["error"]


def test_clear_forgets_the_sign_in_on_this_machine(google: GoogleServer) -> None:
    """clear deletes the local sign-in, says what stays at Google and sends Google nothing."""
    cleared = (
        "Google Calendar connection cleared on this machine. Google still lists the "
        "access, which every Google connector signed in with the same client "
        "shares: the user removes it at https://myaccount.google.com/permissions."
    )
    sign_in(google, _SERVICE)
    sent = len(google.requests)
    tools = _tools()
    assert tools["clear_google_calendar_auth"]() == cleared
    assert not google_oauth.is_connected(_SERVICE) and not _record().exists()
    assert len(google.requests) == sent
    # With no sign-in left there is nothing at Google to point the user to.
    assert tools["clear_google_calendar_auth"]() == cleared.split(" Google still")[0]


def test_sidebar_probe_follows_the_sign_in_record(google: GoogleServer) -> None:
    """The sidebar probe follows the sign-in record, not a vault enrollment alone.

    Without a recorded sign-in the channel is unauthenticated even when
    the vault lists ``google_calendar`` (the leftover of an older
    install); signing in makes it authenticated and clearing undoes it.
    """
    from kiss.agents.third_party_agents import auth_status

    assert not _record().exists()
    for enrolled in (None, set(), {"google_calendar"}):
        status = auth_status.channel_status("gcal", enrolled)
        assert (status["authenticated"], status["error"]) == (False, "")
    sign_in(google, _SERVICE)
    assert auth_status.channel_status("gcal", {"google_calendar"})["authenticated"] is True
    google_oauth.clear_connection(_SERVICE)
    assert auth_status.channel_status("gcal", set())["authenticated"] is False

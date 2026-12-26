# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for slack_sea — no mocks or test doubles.

Tests token persistence, tool creation, SlackAgent construction,
authentication workflows, and tool function signatures.  Invalid-token
scenarios run against a loopback Slack Web API emulator that answers
``invalid_auth``, so no test contacts ``slack.com``.
"""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from slack_sdk import WebClient

from kiss.agents.third_party_agents.slack.slack_sea import (
    SlackAgent,
    SlackChannelBackend,
    _delete_workspace,
    _list_workspaces,
    _load_config,
    _migrate_legacy_token,
    _save_token,
    _token_path,
    main,
)
from kiss.tests.agents.third_party_agents.recording_http import RecordingServer


def _run_after(
    start: threading.Barrier, errors: list[BaseException], call: Callable[..., Any], *args: Any
) -> None:
    """Wait at *start*, run ``call(*args)`` and record what it raises in *errors*."""
    start.wait(timeout=30)
    try:
        call(*args)
    except BaseException as error:  # noqa: BLE001 - the test asserts on every failure
        errors.append(error)


def _auth_test_called(server: RecordingServer) -> bool:
    """Return whether *server* recorded a ``POST /api/auth.test``."""
    return ("POST", "/api/auth.test") in [(r["method"], r["path"]) for r in server.requests]


class TestTokenPersistence:
    """Tests for loading unusable token files, legacy migration and workspace-scoped clear."""

    @pytest.mark.parametrize("content", ["{bad json!!", '"just a string"'])
    def test_load_unusable_token_file(self, content: str) -> None:
        """Corrupt or non-object JSON in the token file reads as no token."""
        path = _token_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        assert _load_config() is None


class TestWorkspaceTokenPaths:
    """Tests for workspace-keyed token storage and legacy migration."""

    def test_migrate_legacy_token(self, _isolated_slack_dir: Path) -> None:
        """Legacy token at <slack dir>/token.json migrates to default/."""
        legacy = _isolated_slack_dir / "token.json"
        legacy.parent.mkdir(parents=True, exist_ok=True)
        legacy.write_text('{"access_token": "xoxb-legacy"}')
        _migrate_legacy_token()
        assert not legacy.exists()
        assert _load_config() == {"access_token": "xoxb-legacy"}

    def test_migration_races_readers_and_a_save(self, _isolated_slack_dir: Path) -> None:
        """Readers that migrate the legacy file at once all succeed; a save made meanwhile stays.

        Three threads start together on a fresh legacy file: two read the
        default workspace (each migrates) and one saves a new token.  The
        unlocked migration let the second reader's ``rename`` fail on the
        file the first had moved, or move the legacy file over the token
        just saved; the rounds repeat because that takes an interleaving
        of a few system calls.
        """
        legacy = _isolated_slack_dir / "token.json"
        legacy.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(60):
            _token_path().unlink(missing_ok=True)
            legacy.write_text('{"access_token": "xoxb-legacy"}')
            saved = f"xoxb-saved-{attempt}"
            start = threading.Barrier(3)
            errors: list[BaseException] = []
            threads = [
                threading.Thread(target=_run_after, args=(start, errors, _load_config)),
                threading.Thread(target=_run_after, args=(start, errors, _load_config)),
                threading.Thread(target=_run_after, args=(start, errors, _save_token, saved)),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
            assert errors == []
            assert _load_config() == {"access_token": saved}


class TestWorkspaceSlackAgent:
    """Tests for SlackAgent and SlackChannelBackend with workspace parameter."""

    def test_clear_auth_uses_workspace(self) -> None:
        """clear_slack_auth clears only the agent's workspace token."""
        ws = "test-ws-clear-auth"
        _save_token("xoxb-to-clear-ws", workspace=ws)
        _save_token("xoxb-keep-default")
        agent = SlackAgent(workspace=ws)
        tools = agent._get_tools()
        clear = next(t for t in tools if t.__name__ == "clear_slack_auth")
        clear()
        assert _load_config(workspace=ws) is None
        assert _load_config() == {"access_token": "xoxb-keep-default"}

    def test_cli_workspace_flag_in_usage(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """main() with no args shows --workspace in usage."""
        monkeypatch.setattr(sys, "argv", ["kiss-slack"])
        with pytest.raises(SystemExit):
            main()
        assert "--workspace" in capsys.readouterr().out


class TestListWorkspaces:
    """Tests for _list_workspaces() and --list-workspaces CLI flag."""

    def test_no_slack_dir(
        self, capsys: pytest.CaptureFixture[str], _isolated_slack_dir: Path
    ) -> None:
        """_list_workspaces() prints 'No workspaces found.' when the dir is missing."""
        assert not _isolated_slack_dir.exists()
        _list_workspaces()
        assert "No workspaces found" in capsys.readouterr().out

    def test_empty_slack_dir(
        self, capsys: pytest.CaptureFixture[str], _isolated_slack_dir: Path
    ) -> None:
        """_list_workspaces() prints 'No workspaces found.' when no workspace dirs."""
        _isolated_slack_dir.mkdir(parents=True)
        _list_workspaces()
        assert "No workspaces found" in capsys.readouterr().out

    def test_workspace_with_no_token_value(
        self, capsys: pytest.CaptureFixture[str], _isolated_slack_dir: Path
    ) -> None:
        """_list_workspaces() shows 'no token' for empty/malformed token file."""
        ws = "test-ws-list-notoken"
        ws_dir = _isolated_slack_dir / ws
        ws_dir.mkdir(parents=True, exist_ok=True)
        (ws_dir / "token.json").write_text("{}")
        _list_workspaces()
        out = capsys.readouterr().out
        assert ws in out
        assert "no token" in out

    def test_cli_list_workspaces_flag(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        invalid_auth_server: RecordingServer,
    ) -> None:
        """main() with --list-workspaces runs _list_workspaces() and returns."""
        # Listing validates each stored token with auth.test; keep that call
        # on the loopback emulator.
        monkeypatch.setenv("KISS_SLACK_BASE_URL", invalid_auth_server.base_url)
        invalid_auth_server.requests.clear()  # the fixture is module-scoped
        ws = "test-ws-cli-list"
        _save_token("xoxb-cli-list-test", workspace=ws)
        monkeypatch.setattr(sys, "argv", ["kiss-slack", "--list-workspaces"])
        main()
        out = capsys.readouterr().out
        assert ws in out
        assert _auth_test_called(invalid_auth_server)


class TestDeleteWorkspace:
    """Tests for _delete_workspace() and --delete-workspace CLI flag."""

    def test_delete_nonexistent_workspace(self) -> None:
        """_delete_workspace() exits with code 1 for missing workspace."""
        with pytest.raises(SystemExit) as exc_info:
            _delete_workspace("no-such-workspace")
        assert exc_info.value.code == 1

    def test_cli_delete_workspace_flag(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        _isolated_slack_dir: Path,
    ) -> None:
        """main() with --delete-workspace removes the workspace."""
        ws = "test-ws-cli-del"
        _save_token("xoxb-cli-del", workspace=ws)
        assert (_isolated_slack_dir / ws).is_dir()
        monkeypatch.setattr(sys, "argv", ["kiss-slack", "--delete-workspace", ws])
        main()
        assert not (_isolated_slack_dir / ws).exists()
        out = capsys.readouterr().out
        assert "deleted" in out.lower()

    def test_cli_delete_workspace_missing_arg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """main() with --delete-workspace but no value exits with code 1."""
        monkeypatch.setattr(sys, "argv", ["kiss-slack", "--delete-workspace"])
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1


_SLACK_TOOL_ERROR_CASES = [
    ("list_channels", {}),
    ("read_messages", {"channel": "C01234567"}),
    ("post_message", {"channel": "C01234567", "text": "test"}),
    ("list_users", {}),
    ("get_user_info", {"user": "U01234567"}),
    ("create_channel", {"name": "test-channel"}),
    ("delete_message", {"channel": "C01234567", "ts": "1234.5678"}),
    ("update_message", {"channel": "C01234567", "ts": "1234.5678", "text": "new"}),
    ("read_thread", {"channel": "C01234567", "thread_ts": "1234.5678"}),
    ("invite_to_channel", {"channel": "C01234567", "users": "U01234567"}),
    ("add_reaction", {"channel": "C01234567", "timestamp": "1234.5678", "name": "thumbsup"}),
    ("search_messages", {"query": "test"}),
    ("set_channel_topic", {"channel": "C01234567", "topic": "new topic"}),
    (
        "upload_file",
        {
            "channels": "C01234567",
            "content": "hello",
            "filename": "test.txt",
        },
    ),
    ("get_channel_info", {"channel": "C01234567"}),
]


class TestSlackTools:
    """Tests for SlackChannelBackend tool methods."""

    @pytest.mark.parametrize("tool_name,kwargs", _SLACK_TOOL_ERROR_CASES)
    def test_tool_returns_error_on_invalid_token(
        self, tool_name: str, kwargs: dict, invalid_auth_server: RecordingServer
    ) -> None:
        """Every Slack tool returns {ok: false, error: ...} with invalid token."""
        backend = SlackChannelBackend()
        backend._client = WebClient(
            token="xoxb-invalid-token-for-test",
            base_url=f"{invalid_auth_server.base_url}/",
            retry_handlers=[],
        )
        tools = backend.get_tool_methods()
        fn = next(t for t in tools if t.__name__ == tool_name)
        before = len(invalid_auth_server.requests)
        result = json.loads(fn(**kwargs))
        assert result["ok"] is False
        assert "error" in result
        assert len(invalid_auth_server.requests) > before

    def test_malformed_blocks_answer_ok_false(self, invalid_auth_server: RecordingServer) -> None:
        """Blocks that are not JSON give the tools' ok:false answer, with no request sent."""
        backend = SlackChannelBackend()
        backend._client = WebClient(
            token="xoxb-test", base_url=f"{invalid_auth_server.base_url}/", retry_handlers=[]
        )
        bad = '[{"type": "section",}]'
        before = len(invalid_auth_server.requests)
        for result in (
            backend.post_message("C1", "hi", blocks=bad),
            backend.update_message("C1", "1.0", "hi", blocks=bad),
        ):
            answer = json.loads(result)
            assert answer["ok"] is False
            assert answer["error"].startswith("blocks is not valid JSON")
        assert len(invalid_auth_server.requests) == before


class TestSlackAgent:
    """Tests for SlackAgent construction and tool integration."""

    def test_check_auth_unauthenticated(self) -> None:
        """The exact unauthenticated message text (the generic parametrised check in
        test_new_channel_agents only looks for any auth hint)."""
        agent = SlackAgent()
        tools = agent._get_tools()
        check = next(t for t in tools if t.__name__ == "check_slack_auth")
        result = check()
        assert "Not authenticated" in result
        assert "authenticate_slack()" in result

    def test_check_auth_with_invalid_token(
        self, monkeypatch: pytest.MonkeyPatch, invalid_auth_server: RecordingServer
    ) -> None:
        monkeypatch.setenv("KISS_SLACK_BASE_URL", invalid_auth_server.base_url)
        invalid_auth_server.requests.clear()  # the fixture is module-scoped
        _save_token("xoxb-invalid-token")
        agent = SlackAgent()
        tools = agent._get_tools()
        check = next(t for t in tools if t.__name__ == "check_slack_auth")
        result = json.loads(check())
        assert result["ok"] is False
        assert _auth_test_called(invalid_auth_server)

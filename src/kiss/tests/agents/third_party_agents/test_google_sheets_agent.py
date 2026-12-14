# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Google Sheets channel agent.

Runs a REAL local HTTP server (stdlib ``ThreadedHTTPServer``) emulating
the Google Sheets v4 and Drive v3 REST endpoints, called with the access
token of a real sign-in at the local stand-in for Google of
``google_test_utils`` — no mocks or patches.  The server asserts
the ``Authorization: Bearer`` header on every call, returns canned
JSON, and records requests (method, path, query, body) for
verification.

State is isolated per test: ``isolated_kiss_home`` points ``KISS_HOME`` at a
fresh temporary directory and the config paths resolve ``$KISS_HOME`` lazily.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import pytest

from kiss.agents.third_party_agents._google_oauth import service_dir
from kiss.agents.third_party_agents.gsheets.gsheets_sea import (
    _SERVICE,
    GoogleSheetsChannelBackend,
)
from kiss.tests.agents.third_party_agents.google_test_utils import (
    TOKEN,
    read_json,
    sign_in,
)
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    serve_recording,
)

_SPREADSHEET_INFO = {
    "spreadsheetId": "ss1",
    "properties": {"title": "Budget"},
    "sheets": [
        {
            "properties": {
                "sheetId": 0,
                "title": "Sheet1",
                "gridProperties": {"rowCount": 1000, "columnCount": 26},
            }
        },
        {
            "properties": {
                "sheetId": 42,
                "title": "Summary",
                "gridProperties": {"rowCount": 50, "columnCount": 10},
            }
        },
    ],
}

_DRIVE_FILES = [
    {
        "id": "s1",
        "name": "Budget 2026",
        "modifiedTime": "2026-01-01T00:00:00Z",
        "webViewLink": "https://docs.google.com/spreadsheets/d/s1",
    }
]

# What the spreadsheet "big" holds: each is more than a tool result may carry.
_LONG_CELL = 'say "hi" \\' * 801  # 8,010 characters; JSON escapes three in ten of them
_MANY_ROWS = [[f"row {i}", i] for i in range(1500)]
_MANY_SHEETS = [{"properties": {"sheetId": i, "title": f"Sheet {i}"}} for i in range(400)]
_MANY_FILES = [{"id": f"s{i}", "name": f"Budget {i}"} for i in range(600)]


class _SheetsRequestHandler(RecordingHandler):
    """Emulates the Google Sheets v4 + Drive v3 REST APIs and records requests."""

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        path = self.record_request(None)["path"]
        if not self.bearer_ok(TOKEN):
            self._reply(401, json.dumps({"error": {"message": "Unauthorized"}}))
            return
        if path == "/spreadsheets/ss1":
            self._reply(200, json.dumps(_SPREADSHEET_INFO))
        elif path == "/spreadsheets/big":
            self._reply(200, json.dumps({**_SPREADSHEET_INFO, "sheets": _MANY_SHEETS}))
        elif path == "/spreadsheets/big/values/cell":
            self._reply(200, json.dumps({"range": "Sheet1!A1", "values": [[_LONG_CELL]]}))
        elif path == "/spreadsheets/big/values/rows":
            self._reply(200, json.dumps({"range": "Sheet1!A1:B1500", "values": _MANY_ROWS}))
        elif path == "/big/drive/v3/files":
            self._reply(200, json.dumps({"files": _MANY_FILES}))
        elif path == "/spreadsheets/fail500":
            self._reply(500, json.dumps({"error": {"message": "Internal error"}}))
        elif path.startswith("/spreadsheets/ss1/values/"):
            self._reply(
                200,
                json.dumps({"range": "Sheet1!A1:B2", "values": [["a", "b"], ["c", "d"]]}),
            )
        elif path == "/drive/v3/files":
            self._reply(200, json.dumps({"files": _DRIVE_FILES}))
        elif path == "/plain":
            self._reply(200, "just text", content_type="text/plain")
        else:
            self._reply(404, json.dumps({"error": {"message": "Not found"}}))

    def do_PUT(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        body = self._read_body()
        path = self.record_request(body)["path"]
        if not self.bearer_ok(TOKEN):
            self._reply(401, json.dumps({"error": {"message": "Unauthorized"}}))
            return
        if path.startswith("/spreadsheets/ss1/values/"):
            self._reply(200, json.dumps({"updatedRange": "Sheet1!A1:B2", "updatedCells": 4}))
        else:
            self._reply(404, json.dumps({"error": {"message": "Not found"}}))

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        body = self._read_body()
        path = self.record_request(body)["path"]
        if not self.bearer_ok(TOKEN):
            self._reply(401, json.dumps({"error": {"message": "Unauthorized"}}))
            return
        if path == "/spreadsheets":
            sheets = (body or {}).get("sheets", [{"properties": {"title": "Sheet1"}}])
            self._reply(
                200,
                json.dumps(
                    {
                        "spreadsheetId": "newss",
                        "spreadsheetUrl": "https://docs.google.com/spreadsheets/d/newss",
                        "sheets": sheets,
                    }
                ),
            )
        elif path.startswith("/spreadsheets/ss1/values/") and path.endswith(":append"):
            self._reply(
                200,
                json.dumps(
                    {
                        "spreadsheetId": "ss1",
                        "tableRange": "Sheet1!A1:B2",
                        "updates": {"updatedRange": "Sheet1!A3:B3", "updatedCells": 2},
                    }
                ),
            )
        elif path.startswith("/spreadsheets/ss1/values/") and path.endswith(":clear"):
            self._reply(
                200,
                json.dumps({"spreadsheetId": "ss1", "clearedRange": "Sheet1!A1:C10"}),
            )
        elif path == "/spreadsheets/ss1:batchUpdate":
            replies = []
            for request in (body or {}).get("requests", []):
                if "addSheet" in request:
                    title = request["addSheet"].get("properties", {}).get("title", "")
                    replies.append({"addSheet": {"properties": {"sheetId": 77, "title": title}}})
                else:
                    replies.append({})
            self._reply(200, json.dumps({"spreadsheetId": "ss1", "replies": replies}))
        elif path == "/spreadsheets/emptyreply:batchUpdate":
            self._reply(200, json.dumps({"spreadsheetId": "emptyreply"}))
        elif path == "/spreadsheets/fail500:batchUpdate":
            self._reply(500, json.dumps({"error": {"message": "Internal error"}}))
        else:
            self._reply(404, json.dumps({"error": {"message": "Not found"}}))


@pytest.fixture()
def sheets_server():
    """Start the emulated Sheets/Drive server on a free port; yield the recording server."""
    yield from serve_recording(_SheetsRequestHandler)


@pytest.fixture()
def backend(sheets_server, google):
    """A connected backend pointed at the emulated server."""
    server = sheets_server
    base_url = server.base_url
    sign_in(google, _SERVICE)
    b = GoogleSheetsChannelBackend()
    b._base_url = base_url
    b._drive_base_url = f"{base_url}/drive/v3"
    return b, server


pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


def test_a_result_over_the_size_limit_is_cut_inside_its_values(backend) -> None:
    """A result of more than 8,000 characters loses rows or the end of a cell, never a brace.

    Every such result still parses, says ``"truncated": true`` and keeps
    its other keys; what is left of the cut value is its beginning.
    """
    b, _ = backend
    b._drive_base_url = f"{b._base_url}/big/drive/v3"
    # The server answers each addSheet request with the request itself.
    replies = [{"addSheet": {"properties": {"sheetId": 77, "title": f"T{i}"}}} for i in range(300)]
    whole: Sequence[object]  # a list of the answer, or the text of its one cell
    for text, key, whole in (
        (b.gsheets_get_values("big", "rows"), "values", _MANY_ROWS),
        (b.gsheets_get_values("big", "cell"), "values", [[_LONG_CELL]]),
        (b.gsheets_list_spreadsheets(), "files", _MANY_FILES),
        (b.gsheets_batch_update("ss1", json.dumps(replies)), "replies", replies),
    ):
        assert len(text) <= 8000
        result = json.loads(text)
        assert result["ok"] is True and result["truncated"] is True
        kept = result[key]
        if whole == [[_LONG_CELL]]:
            assert result["range"] == "Sheet1!A1"
            assert len(kept) == 1 and len(kept[0]) == 1
            kept, whole = kept[0][0], _LONG_CELL
        assert 0 < len(kept) < len(whole) and kept == whole[: len(kept)]
    info = json.loads(b.gsheets_get_info("big"))
    assert (info["spreadsheet_id"], info["title"], info["truncated"]) == ("ss1", "Budget", True)
    assert 0 < len(info["sheets"]) < 400
    assert info["sheets"][-1]["title"] == f"Sheet {len(info['sheets']) - 1}"


def test_create_spreadsheet_default_sheet(backend) -> None:
    """gsheets_create_spreadsheet with no sheet_titles posts only the title."""
    b, server = backend
    result = json.loads(b.gsheets_create_spreadsheet("Budget"))
    assert result == {
        "ok": True,
        "spreadsheet_id": "newss",
        "url": "https://docs.google.com/spreadsheets/d/newss",
        "sheets": ["Sheet1"],
    }
    req = server.requests[-1]
    assert (req["method"], req["path"]) == ("POST", "/spreadsheets")
    assert req["authorization"] == f"Bearer {TOKEN}"
    assert req["body"] == {"properties": {"title": "Budget"}}


def test_create_spreadsheet_with_sheet_titles(backend) -> None:
    """Comma-separated sheet_titles become initial sheets in the request body."""
    b, server = backend
    result = json.loads(b.gsheets_create_spreadsheet("Budget", "Income, Expenses"))
    assert result["ok"] is True
    assert result["sheets"] == ["Income", "Expenses"]
    req = server.requests[-1]
    assert req["body"] == {
        "properties": {"title": "Budget"},
        "sheets": [
            {"properties": {"title": "Income"}},
            {"properties": {"title": "Expenses"}},
        ],
    }


def test_get_info(backend) -> None:
    """gsheets_get_info returns sheet names, IDs, and grid sizes via a fields mask."""
    b, server = backend
    result = json.loads(b.gsheets_get_info("ss1"))
    assert result == {
        "ok": True,
        "spreadsheet_id": "ss1",
        "title": "Budget",
        "sheets": [
            {"sheet_id": 0, "title": "Sheet1", "rows": 1000, "columns": 26},
            {"sheet_id": 42, "title": "Summary", "rows": 50, "columns": 10},
        ],
    }
    req = server.requests[-1]
    assert (req["method"], req["path"]) == ("GET", "/spreadsheets/ss1")
    assert req["query"]["fields"] == ["spreadsheetId,properties.title,sheets.properties"]


def test_get_values(backend) -> None:
    """gsheets_get_values GETs the URL-encoded range and returns the 2D array."""
    b, server = backend
    result = json.loads(b.gsheets_get_values("ss1", "Sheet1!A1:B2"))
    assert result == {
        "ok": True,
        "range": "Sheet1!A1:B2",
        "values": [["a", "b"], ["c", "d"]],
    }
    req = server.requests[-1]
    assert (req["method"], req["path"]) == (
        "GET",
        "/spreadsheets/ss1/values/Sheet1%21A1%3AB2",
    )
    assert req["authorization"] == f"Bearer {TOKEN}"


def test_get_values_quoted_sheet_name_encoded(backend) -> None:
    """Quoted sheet names with spaces are percent-encoded in the path."""
    b, server = backend
    result = json.loads(b.gsheets_get_values("ss1", "'My Sheet'!A1"))
    assert result["ok"] is True
    assert server.requests[-1]["path"] == ("/spreadsheets/ss1/values/%27My%20Sheet%27%21A1")


def test_update_values(backend) -> None:
    """gsheets_update_values PUTs the parsed 2D array with valueInputOption."""
    b, server = backend
    result = json.loads(b.gsheets_update_values("ss1", "Sheet1!A1:B2", '[["x", 1], ["y", 2]]'))
    assert result == {"ok": True, "updated_range": "Sheet1!A1:B2", "updated_cells": 4}
    req = server.requests[-1]
    assert (req["method"], req["path"]) == (
        "PUT",
        "/spreadsheets/ss1/values/Sheet1%21A1%3AB2",
    )
    assert req["query"]["valueInputOption"] == ["USER_ENTERED"]
    assert req["body"] == {"values": [["x", 1], ["y", 2]]}


def test_update_values_raw_option(backend) -> None:
    """A non-default value_input_option is forwarded as the query parameter."""
    b, server = backend
    result = json.loads(
        b.gsheets_update_values("ss1", "A1", '[["=SUM(1,2)"]]', value_input_option="RAW")
    )
    assert result["ok"] is True
    assert server.requests[-1]["query"]["valueInputOption"] == ["RAW"]
    result = json.loads(b.gsheets_append_values("ss1", "A1", "[[1]]", value_input_option="RAW"))
    assert result == {"ok": True, "updated_range": "Sheet1!A3:B3", "updated_cells": 2}
    assert server.requests[-1]["query"]["valueInputOption"] == ["RAW"]
    assert [r["method"] for r in server.requests] == ["PUT", "POST"]  # one request each


def test_append_values(backend) -> None:
    """gsheets_append_values POSTs to the :append endpoint and condenses updates."""
    b, server = backend
    result = json.loads(b.gsheets_append_values("ss1", "Sheet1!A1", '[["z", 3]]'))
    assert result == {"ok": True, "updated_range": "Sheet1!A3:B3", "updated_cells": 2}
    req = server.requests[-1]
    assert (req["method"], req["path"]) == (
        "POST",
        "/spreadsheets/ss1/values/Sheet1%21A1:append",
    )
    assert req["query"]["valueInputOption"] == ["USER_ENTERED"]
    assert req["body"] == {"values": [["z", 3]]}


def test_clear_values(backend) -> None:
    """gsheets_clear_values POSTs to the :clear endpoint with no body."""
    b, server = backend
    result = json.loads(b.gsheets_clear_values("ss1", "Sheet1!A1:C10"))
    assert result == {"ok": True, "cleared_range": "Sheet1!A1:C10"}
    req = server.requests[-1]
    assert (req["method"], req["path"]) == (
        "POST",
        "/spreadsheets/ss1/values/Sheet1%21A1%3AC10:clear",
    )


def test_add_sheet(backend) -> None:
    """gsheets_add_sheet posts an addSheet batchUpdate and returns the new sheet."""
    b, server = backend
    result = json.loads(b.gsheets_add_sheet("ss1", "Q3"))
    assert result == {"ok": True, "sheet_id": 77, "title": "Q3"}
    req = server.requests[-1]
    assert (req["method"], req["path"]) == ("POST", "/spreadsheets/ss1:batchUpdate")
    assert req["body"] == {"requests": [{"addSheet": {"properties": {"title": "Q3"}}}]}


def test_add_sheet_without_replies(backend) -> None:
    """A batchUpdate response with no replies yields empty sheet properties."""
    b, _ = backend
    result = json.loads(b.gsheets_add_sheet("emptyreply", "Q3"))
    assert result == {"ok": True, "sheet_id": 0, "title": ""}


def test_batch_update(backend) -> None:
    """gsheets_batch_update forwards a caller-supplied request list verbatim."""
    b, server = backend
    requests_json = '[{"deleteSheet": {"sheetId": 42}}]'
    result = json.loads(b.gsheets_batch_update("ss1", requests_json))
    assert result == {"ok": True, "replies": [{}]}
    req = server.requests[-1]
    assert (req["method"], req["path"]) == ("POST", "/spreadsheets/ss1:batchUpdate")
    assert req["body"] == {"requests": json.loads(requests_json)}


def test_batch_update_rejects_bad_json(backend) -> None:
    """Malformed or non-array requests_json is refused without any request."""
    b, server = backend
    result = json.loads(b.gsheets_batch_update("ss1", "{not json"))
    assert result["ok"] is False
    assert "not valid JSON" in result["error"]
    result = json.loads(b.gsheets_batch_update("ss1", '{"addSheet": {}}'))
    assert result == {"ok": False, "error": "requests_json must be a JSON array"}
    assert server.requests == []


def test_values_json_validation(backend) -> None:
    """Bad values_json (invalid JSON, non-list, non-2D) is refused up front."""
    b, server = backend
    for bad in ("{not json", '{"a": 1}', "[1, 2]", '["x", ["y"]]'):
        result = json.loads(b.gsheets_update_values("ss1", "A1", bad))
        assert result["ok"] is False
        assert "values_json" in result["error"]
        result = json.loads(b.gsheets_append_values("ss1", "A1", bad))
        assert result["ok"] is False
        assert "values_json" in result["error"]
    assert server.requests == []


def test_list_spreadsheets(backend) -> None:
    """gsheets_list_spreadsheets queries Drive for Sheets files with a fields mask."""
    b, server = backend
    result = json.loads(b.gsheets_list_spreadsheets())
    assert result == {"ok": True, "files": _DRIVE_FILES}
    req = server.requests[-1]
    assert (req["method"], req["path"]) == ("GET", "/drive/v3/files")
    assert req["query"]["q"] == ["mimeType='application/vnd.google-apps.spreadsheet'"]
    assert req["query"]["pageSize"] == ["20"]
    assert req["query"]["fields"] == ["files(id,name,modifiedTime,webViewLink)"]


def test_list_spreadsheets_escapes_query(backend) -> None:
    """Single quotes in the name filter are backslash-escaped in the Drive q."""
    b, server = backend
    result = json.loads(b.gsheets_list_spreadsheets("Bob's books", max_results=3))
    assert result["ok"] is True
    req = server.requests[-1]
    assert req["query"]["q"] == [
        "mimeType='application/vnd.google-apps.spreadsheet' and name contains 'Bob\\'s books'"
    ]
    assert req["query"]["pageSize"] == ["3"]


def test_path_unsafe_params_rejected(backend) -> None:
    """Path traversal attempts in ids and ranges are refused — no HTTP request."""
    b, server = backend
    for attempt in (
        b.gsheets_get_info("../ss"),
        b.gsheets_get_info("a/b"),
        b.gsheets_get_info("a\\b"),
        b.gsheets_get_values("../ss", "A1"),
        b.gsheets_get_values("ss1", "A1/../B2"),
        b.gsheets_update_values("ss1", "A1\\B2", "[[1]]"),
        b.gsheets_append_values("..", "A1", "[[1]]"),
        b.gsheets_clear_values("ss1", "../A1"),
        b.gsheets_add_sheet("../ss", "T"),
        b.gsheets_batch_update("a/b", "[]"),
    ):
        result = json.loads(attempt)
        assert result["ok"] is False
        assert "invalid" in result["error"]
    assert server.requests == []


def _call_every_tool(b: GoogleSheetsChannelBackend) -> list[str]:
    """Invoke every backend tool once with valid arguments; return the results."""
    return [
        b.gsheets_create_spreadsheet("t"),
        b.gsheets_get_info("ss1"),
        b.gsheets_get_values("ss1", "A1"),
        b.gsheets_update_values("ss1", "A1", "[[1]]"),
        b.gsheets_append_values("ss1", "A1", "[[1]]"),
        b.gsheets_clear_values("ss1", "A1"),
        b.gsheets_add_sheet("ss1", "T"),
        b.gsheets_batch_update("ss1", "[]"),
        b.gsheets_list_spreadsheets(),
    ]


def test_unauthorized_token_returns_ok_false(backend) -> None:
    """A 401 from the server yields ok:false JSON from every tool — no exception."""
    b, _ = backend
    record = service_dir(_SERVICE) / "oauth.json"
    record.write_text(json.dumps({**read_json(record), "access_token": "wrong-token"}))
    for result_str in _call_every_tool(b):
        result = json.loads(result_str)
        assert result["ok"] is False
        assert "401" in result["error"]


def test_server_error_returns_ok_false(backend) -> None:
    """A 500 from the server yields ok:false JSON, not an exception."""
    b, _ = backend
    result = json.loads(b.gsheets_get_info("fail500"))
    assert result["ok"] is False
    assert "500" in result["error"]
    result = json.loads(b.gsheets_add_sheet("fail500", "T"))
    assert result["ok"] is False
    assert "500" in result["error"]


def test_connection_refused_returns_ok_false(backend, refusing_port: int) -> None:
    """Tools return ok:false when the server is unreachable — never raise."""
    b, _ = backend
    b._base_url = f"http://127.0.0.1:{refusing_port}"
    b._drive_base_url = f"http://127.0.0.1:{refusing_port}/drive/v3"
    for result_str in _call_every_tool(b):
        result = json.loads(result_str)
        assert result["ok"] is False
        assert result["error"]


def test_request_returns_plain_text_body(backend) -> None:
    """_request falls back to the raw text body when the response is not JSON."""
    b, _ = backend
    result = b._request("GET", f"{b._base_url}/plain")
    assert result == {"ok": True, "result": "just text"}

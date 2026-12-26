# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for signal_sea's deduplicated send path (G-R3).

``send_signal_message`` used to duplicate ``send_message``'s CLI
invocation and error heuristic verbatim; it now wraps ``send_message``
and JSON-encodes the outcome.  Tested against a REAL executable
``signal-cli`` stand-in program placed on PATH — a real subprocess, not
a mock.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.agents.third_party_agents.signal.signal_sea import SignalChannelBackend
from kiss.core.models.model import Attachment
from kiss.server.task_runner import decode_attachments
from kiss.tests.agents.third_party_agents.conftest import install_cli_on_path
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    recording_server,
)
from kiss.tests.agents.third_party_agents.signal_cli import FAKE_SIGNAL_CLI
from kiss.tests.server.conftest import redirect_persistence, restore_persistence


class TestSendSignalMessage(unittest.TestCase):
    """send_signal_message delegates to send_message and reports JSON."""

    def setUp(self) -> None:
        """Install a real executable signal-cli stub on PATH."""
        install_cli_on_path(self, "signal-cli", FAKE_SIGNAL_CLI)
        self._backend = SignalChannelBackend()
        self._backend._phone_number = "+1BOT"

    def test_success_returns_ok(self) -> None:
        """A successful CLI send yields {"ok": true}."""
        result = json.loads(self._backend.send_signal_message("+1AAA", "hi"))
        self.assertEqual(result, {"ok": True})

    def test_cli_failure_returns_error_json(self) -> None:
        """A CLI failure surfaces send_message's RuntimeError as JSON."""
        result = json.loads(self._backend.send_signal_message("+FAIL", "hi"))
        self.assertFalse(result["ok"])
        self.assertIn("unregistered recipient", result["error"])
        self.assertIn("signal-cli send failed", result["error"])

    def test_stderr_error_heuristic_shared_with_send_message(self) -> None:
        """A zero-exit send whose stderr mentions 'error' also fails.

        This heuristic used to be duplicated; both entry points now share
        the single implementation in ``send_message``.
        """
        result = json.loads(self._backend.send_signal_message("+WARN", "hi"))
        self.assertFalse(result["ok"])
        with self.assertRaises(RuntimeError):
            self._backend.send_message("+WARN", "hi")

    def test_missing_cli_returns_error_json(self) -> None:
        """A missing signal-cli binary is reported as an error, not raised."""
        self._backend._signal_cli = "/nonexistent/signal-cli"
        result = json.loads(self._backend.send_signal_message("+1AAA", "hi"))
        self.assertFalse(result["ok"])
        self.assertTrue(result["error"])


# A signal-cli stand-in that parses ``send`` the way signal-cli does (``-a``
# takes every following word, so a recipient after it is read as a file),
# fails with signal-cli's "No recipients given" when none is left, and keeps
# a copy of the attached file under its own extension (``sent.png``).
_COPYING_SIGNAL_CLI = """#!/usr/bin/env python3
import argparse
import os
import shutil
import sys
parser = argparse.ArgumentParser()
parser.add_argument("-u")
sub = parser.add_subparsers(dest="command")
send = sub.add_parser("send")
send.add_argument("-m")
send.add_argument("-a", nargs="*", default=[])
send.add_argument("recipient", nargs="*")
args = parser.parse_args()
if not args.recipient:
    sys.exit("No recipients given")
here = os.path.dirname(os.path.abspath(__file__))
for attached in args.a:
    shutil.copy(attached, os.path.join(here, "sent" + os.path.splitext(attached)[1]))
sys.exit(0)
"""

_PNG = bytes([137, 80, 78, 71, 13, 10, 26, 10]) + b"pasted-image"
# Every saved file is ``attachments/attachment-<8 characters><suffix>`` in
# the task's temp folder (sorcar_agent's _new_attachment); the temp
# directory above it may hold spaces, commas, dots or any other character,
# so the path ends at that tail.
_SAVED = re.compile(
    r"files are saved at: (.+?/attachments/attachment-\w{8}\.\w+)"
    r"(?: \(a copy of |, |\. Pass these paths)"
)


def _prompt_text(body: dict[str, Any]) -> str:
    """Return the text of every message of a chat-completions request body."""
    texts = []
    for message in body["messages"]:
        content = message.get("content") or ""
        parts = [{"text": content}] if isinstance(content, str) else content
        texts += [part.get("text", "") for part in parts]
    return "\n".join(texts)


def _chat_reply(body: dict[str, Any]) -> dict[str, Any]:
    """Send the saved attachment over Signal, then finish once the tool has answered."""
    if all(message["role"] != "tool" for message in body["messages"]):
        match = _SAVED.search(_prompt_text(body))
        name, args = "send_attachment", {
            "recipient": "+1AAA",
            "message": "here it is",
            "file_path": match.group(1) if match else "",
        }
    else:
        name, args = "finish", {"success": True, "summary_in_html": "sent"}
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": f"call_{name}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }],
    }
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class _ChatHandler(RecordingHandler):
    """An OpenAI chat-completions endpoint driven by :func:`_chat_reply`."""

    def do_POST(self) -> None:  # noqa: N802
        """Answer one chat-completions request."""
        body = self._read_body()
        self.record_request(_prompt_text(body))
        self._json(200, _chat_reply(body))


class TestSendPastedImage(unittest.TestCase):
    """A file pasted into the chat can be sent as a Signal attachment.

    It reaches the model as inline content only; the agent saves it as a
    file and names the path in the prompt, which ``send_attachment``
    then takes.  Real ``SorcarAgent.run`` against a local
    chat-completions server and a real ``signal-cli`` stand-in program.
    """

    def test_pasted_image_is_saved_and_sent(self) -> None:
        """The file signal-cli attaches is a .png holding the pasted image's bytes."""
        self._assert_sent(Attachment(data=_PNG, mime_type="image/png"), ".png")

    def test_file_of_an_unnamed_kind_is_saved_and_sent(self) -> None:
        """A file of a type neither the prompt's count nor ``mimetypes`` knows is saved too."""
        unknown = Attachment(data=b"raw bytes", mime_type="application/x-kiss-unknown")
        self._assert_sent(unknown, ".bin")

    def test_file_dragged_from_the_explorer_names_its_original(self) -> None:
        """A submitted file with a ``path`` is named as a copy of it; an unusable one is not."""
        wire = {"mimeType": "image/png", "data": base64.b64encode(_PNG).decode("ascii")}
        # Absolute on the machine the test runs on, as the path of a dragged
        # file is on the machine of its task: Windows puts the drive before it.
        original = os.path.abspath("/home/u/shot.png")
        attachments = decode_attachments([
            {**wire, "path": original}, {**wire, "path": "shot.png"},
        ])
        assert attachments is not None
        prompt = self._assert_sent(attachments[0], ".png", attachments)
        named = re.escape(original)
        self.assertRegex(
            prompt,
            rf"saved at: .+?\.png \(a copy of {named}\), .+?\.png\. Pass these "
            r"paths .* A request about a file marked as a copy is about the original file "
            r"at the path it names, not about the copy\.",
        )

    def _assert_sent(
        self, attachment: Attachment, suffix: str, attachments: list[Attachment] | None = None,
    ) -> str:
        """Run the task with *attachment* pasted; signal-cli must attach it as a *suffix* file."""
        cli_dir = install_cli_on_path(self, "signal-cli", _COPYING_SIGNAL_CLI)
        tmp = Path(tempfile.mkdtemp(prefix="kiss-signal-paste-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        saved = redirect_persistence(tmp)
        self.addCleanup(restore_persistence, saved)
        backend = SignalChannelBackend()
        backend._phone_number = "+1BOT"

        with recording_server(_ChatHandler) as server:
            result = SorcarAgent("signal-paste").run(
                prompt_template="send the attached image to +1AAA via Signal",
                model_name="gpt-4o-mini",
                model_config={"base_url": f"{server.base_url}/v1", "api_key": "test-key"},
                work_dir=str(tmp),
                web_tools=False,
                max_steps=5,
                tools=[backend.send_attachment],
                attachments=attachments or [attachment],
            )

        self.assertIn("success: true", result)
        self.assertEqual((cli_dir / f"sent{suffix}").read_bytes(), attachment.data)
        return str(server.requests[0]["body"])

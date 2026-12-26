# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: what the machine's log says of a provider's error.

The text of a provider's error can quote the request it answers.  The
model layer logs such an error in eight lines at INFO or WARNING, the
levels a daemon writes to the log of the machine (the eighth is the
prompt-cache keep-alive's, of a ping that failed), and five more log
what the accounting raised, with a traceback that tells an error handled
at that moment first: three of the billing of a failed call, two of the
hooks that charge a description.  One more line names the tool call that
keep-alive pings covered, by the name the provider's answer gave it, and
four print the type of an attachment that a model is not shown, which is
the string the sender's page gave with the file.
Each line has a test here, with the
real adapter or agent against a stand-in provider on localhost; three of
the four lines of an attachment are written before any request is made,
and their test contacts nobody.  All but
one run once for the owner (no context) and once for a guest, and their
stand-in's error says :data:`SAID`: the owner's line carries the error's
text as it always has (the lines with a traceback in it), a guest's
names the kind of the error alone, and nothing the provider said is in
the guest's log or in what the process printed.  A name and a type are
logged for the owner as they came and for a guest as the type of a
string; the types sent here hold a word of :data:`SAID`.

What is not staged here:

* A guest's turn that failed after a hook ended the run
  (``KISSAgent._execute_step``).  Only a model that runs its tools
  itself has such a turn, that is the Codex command line, and no guest
  is given a command-line model: the test of that line is the owner's
  alone.  The fake ``codex`` of ``test_codex_mcp_bridge.py`` plays the
  turn and dies without a word, so the error's text ends empty.
* A guest's audio clip and a guest's picture go to no address of the
  machine's environment: with a key of the guest's own to the provider's
  own host, with the machine's only where its owner shared it, which the
  roster of an installation with guests decides.  Neither is so here, so
  the guest's transcription and the guest's description end before any
  request, and the line names the kind of that error.  The vision bridge
  is entered at ``_describe_one`` for it: asked for its vision model, a
  guest without a key has none and no call is made.  The two hooks that
  charge such a description are shown the same way: a guest's lines name
  the kind of what the hook raised, and have no traceback.
* For the same reason, a guest's line of a transcription reply without
  a usable duration (``model._record_transcription_fee``): it tells the
  type of what the reply holds there, through
  ``user_context.log_value``, which ``test_user_context.py`` shows for
  the owner and for a guest; the owner's line is reached in
  ``test_transcription_fee_billing.py``.
* A fifth line with the type of an attachment, of a picture that the
  vision bridge did describe: a guest gets a description on a key of the
  machine's that its owner shared, so that line's test is with the
  roster, in ``singularity/tests/core/test_vision_bridge_guest_log.py``.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import threading
import time
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx2
import pytest
from google.genai import errors
from openai import APIConnectionError

from kiss.core import config as config_module
from kiss.core import prompt_cache_keepalive as keepalive
from kiss.core import singularity, user_context
from kiss.core.kiss_agent import KISSAgent
from kiss.core.models import vision_bridge
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.core.models.model import Attachment
from kiss.core.models.openai_compatible_model import (
    OPENAI_INPUT_AUDIO_FORMATS,
    OPENAI_INPUT_IMAGE_MIME_TYPES,
    OpenAICompatibleModel,
)
from kiss.core.print_to_console import ConsolePrinter
from kiss.tests.agents.sorcar import local_model_server as chat_server
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.core.models.gemini_sse_harness import serve as serve_gemini
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    chat_chunk,
)
from kiss.tests.core.models.test_gemini_event_level_stall import _QUICK, _make_model
from kiss.tests.core.models.test_openai_cache_levers import (
    CLAUDE,
    FINISH_STEP,
    OPENROUTER,
    WARM_PING,
    _routed_to,
    _set_levers,
)
from kiss.tests.core.models.test_openai_connection_error_repeat import _delta_chunk
from kiss.tests.core.models.test_stream_failure_partial_usage import _CHAT_CHUNKS
from kiss.tests.core.models.test_tool_effort_verdict_per_model import _TOOLS, _ok_body
from kiss.tests.core.models.test_transcription_fee_billing import _clip, _Whisper
from kiss.tests.core.test_codex_mcp_bridge import (
    _end_on_stop,
    _RecordingPrinter,
    _run_fake_codex_agent,
)
from kiss.tests.core.test_user_context import guest
from kiss.tests.core.test_vision_bridge_2026_10_31 import (
    LOCAL_VISION_MODEL,
    TEXT_ONLY_MODEL,
    _blank_every_provider_key,
)

SAID = "quzzlebar wibblefrotz"
"""What only the stand-in provider says, in the error it answers with."""

_STALE = {"error": {"message": f"The block is bound to a different conversation. {SAID}"}}
_EFFORT = {"error": {
    "message": f"Invalid value for reasoning_effort: {SAID}", "code": "invalid_value",
}}
_REASON = f"ended: {SAID}"
"""A finish reason in the provider's own words, where a fixed code belongs."""

_FILM, _SOUND, _PICTURE = (
    f"{kind}; name={SAID.split()[0]}" for kind in ("video/mp4", "audio/wav", "image/x-new")
)
"""Types of attachments as a page can send them: each has a name where only a type belongs."""


@pytest.fixture(params=["owner", "guest"])
def who(
    request: pytest.FixtureRequest, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> Iterator[str]:
    """Run the test for the owner, then for a guest, with the log captured as a daemon writes it.

    A guest's test printed nothing the provider said either.
    """
    caplog.set_level(logging.INFO)
    if request.param == "owner":
        yield "owner"
        return
    if not singularity.installed():
        pytest.skip("a machine of one user has no guest")
    with user_context.use(guest(tmp_path, "ann")):
        yield "guest"
    printed = "".join(capsys.readouterr())
    assert not any(word in printed for word in SAID.split()), printed


def _told(who: str, text: str, kind: str) -> str:
    """Return what the log says of an error: its *text* for the owner, its *kind* for a guest."""
    return text if who == "owner" else f"<{kind} of a guest's task>"


def _logged(caplog: pytest.LogCaptureFixture, who: str, line: str) -> logging.LogRecord:
    """Return the record whose whole message is *line*; a guest's log has no word of the provider's.

    Args:
        caplog: The log of the test, tracebacks included.
        who: ``"owner"`` or ``"guest"``.
        line: The message the log must hold.
    """
    messages = [record.getMessage() for record in caplog.records]
    assert line in messages, messages
    record = caplog.records[messages.index(line)]
    if who == "guest":
        assert not record.exc_info
        assert not any(word in caplog.text for word in SAID.split()), caplog.text
    return record


def _traceback(record: logging.LogRecord) -> str:
    """Return the traceback the log writes under *record*, which has one."""
    assert record.exc_info
    return logging.Formatter().formatException(record.exc_info)


@contextlib.contextmanager
def _serving(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    """Serve *handler* on a free localhost port; yield the address of its ``/v1``."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def note() -> str:
    """Take a note."""
    return "noted"


def _stale_after_a_note(request: Request) -> Reply:
    """Answer as Claude behind a Responses endpoint whose reasoning went stale.

    The first reply is a signed reasoning item and a call of ``note``.  A
    request that sends the item back gets the 400 of a stale signature,
    one without it a call of ``finish``.
    """
    items = request.body["input"]
    if any(item.get("type") == "reasoning" for item in items):
        return Reply(status=400, json_body=_STALE)
    noted = any(item.get("type") == "function_call_output" for item in items)
    name, arguments = ("finish", '{"result": "<p>ok</p>"}') if noted else ("note", "{}")
    output: list[dict[str, Any]] = [{
        "type": "function_call", "id": f"fc_{name}", "call_id": f"call_{name}", "name": name,
        "arguments": arguments,
    }]
    if not noted:
        output.insert(0, {
            "type": "reasoning", "id": "rs_note", "summary": [], "format": "anthropic-claude-v1",
            "signature": "signed",
        })
    return Reply(json_body={
        "id": f"resp_{name}", "object": "response", "created_at": 0, "model": request.body["model"],
        "output": output, "usage": {"input_tokens": 20, "output_tokens": 3, "total_tokens": 23},
    })


def test_a_request_rejected_for_stale_reasoning(
    who: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The agent removes the reasoning, sends the request again and says so (``kiss_agent``)."""
    model = "openrouter/anthropic/claude-fable-5.2"
    with ScriptedOpenAIServer(_stale_after_a_note) as server:
        result = KISSAgent("stale").run(
            model_name=model, prompt_template="Take a note.", tools=[note], max_steps=5,
            max_budget=5.0, verbose=False,
            model_config={"use_responses_api": True, "base_url": server.base_url,
                          "api_key": "local"},
        )
    assert "ok" in result
    error = _told(who, f"Error code: 400 - {_STALE['error']['message']}", "BadRequestError")
    _logged(
        caplog, who,
        f"Removed 1 reasoning blocks after {model} rejected the request for stale reasoning; "
        f"the next step sends it again: agent=stale step=2 error={error}",
    )


def test_a_turn_that_failed_after_a_hook_ended_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex dies after a call whose hook ended the run and the agent says so (``kiss_agent``).

    The owner's line alone: no guest is given the model of such a turn (module docstring).
    """
    caplog.set_level(logging.INFO)
    turn: dict[str, Any] = {
        "mcp_calls": [["shout", {"text": "stop now"}]], "text": "never sent", "die": "after-calls",
    }
    _run_fake_codex_agent(
        tmp_path, monkeypatch, _RecordingPrinter(), [turn], tool_call_hook=_end_on_stop
    )
    _logged(
        caplog, "owner",
        "Step 1: the turn failed after a hook ended the run: "
        "KISS Error: Codex CLI failed (exit 1): ",
    )


class _CutAfterFinish(BaseHTTPRequestHandler):
    """A chat endpoint whose stream breaks after the finish reason, in words of its own.

    The answer goes out whole, in chunks; where the size of the next
    chunk belongs it writes :data:`SAID`, which the client's HTTP parser
    quotes in its error.
    """

    protocol_version = "HTTP/1.1"
    answer: Sequence[bytes] = [
        _delta_chunk({"role": "assistant", "content": "Hello"}), _delta_chunk({}, _REASON),
    ]

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for event in self.answer:
            self.wfile.write(b"%x\r\n%b\r\n" % (len(event), event))
        self.wfile.write(SAID.encode() + b"\r\n")
        self.close_connection = True

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


def _ignore(_token: str) -> None:
    """Take a streamed token; a model with a callback streams."""


def test_a_stream_cut_after_its_finish_reason(who: str, caplog: pytest.LogCaptureFixture) -> None:
    """The complete answer is kept and the lost connection logged (``openai_compatible_model``)."""
    with _serving(_CutAfterFinish) as base_url:
        model = OpenAICompatibleModel(
            "cut-after-finish", base_url=base_url, api_key="test-key", token_callback=_ignore
        )
        model.initialize("Say something.")
        assert model.generate()[0] == "Hello"
    # OpenAI 3 wraps transport errors, even after the stream has started.
    error = _told(who, "Connection error.", "APIConnectionError")
    reason = _REASON if who == "owner" else "<str of a guest's task>"
    _logged(
        caplog, who,
        f"Stream connection lost after finish_reason={reason!r}; keeping the complete response "
        f"instead of retrying: {error}",
    )


class _CutAfterUsage(_CutAfterFinish):
    """The same endpoint, cut once it told what the call used and before any finish reason."""

    answer = _CHAT_CHUNKS


class _CutAfterOddUsage(_CutAfterFinish):
    """The same endpoint, with words where the usage is to count the tokens of the prompt."""

    answer = [_CHAT_CHUNKS[0], chat_chunk({
        "id": "chatcmpl-usage", "object": "chat.completion.chunk", "model": "gpt-4o-mini",
        "choices": [],
        "usage": {"prompt_tokens": "not available", "completion_tokens": 7, "total_tokens": 18},
    })]


class _NoCallRecord(ConsolePrinter):
    """A printer that cannot write the record of a model call."""

    def print(self, content: Any, type: str = "text", **kwargs: Any) -> None:  # noqa: A002
        if type == "llm_call":
            raise OSError("the printer's pipe is closed")
        super().print(content, type, **kwargs)


@pytest.mark.parametrize(("model", "provider", "printer", "line", "told", "error"), [
    ("model-without-a-price", _CutAfterUsage, ConsolePrinter,
     "Billing a failed model call raised", "", "KISSError"),
    ("gpt-4o-mini", _CutAfterUsage, _NoCallRecord,
     "Printing the llm_call event of a model call raised", "", "OSError"),
    ("gpt-4o-mini", _CutAfterOddUsage, ConsolePrinter,
     "Error updating tokens and budget from response: ",
     "unsupported operand type(s) for -: 'str' and 'int'", "TypeError"),
], ids=["no-price", "no-record", "odd-usage"])
def test_a_failed_call_whose_billing_raised(
    who: str, caplog: pytest.LogCaptureFixture, model: str,
    provider: type[BaseHTTPRequestHandler], printer: type[ConsolePrinter], line: str, told: str,
    error: str,
) -> None:
    """What the billing of a call that failed after its usage arrived raised is logged.

    A model without a price cannot be billed, a printer that raises does not print
    the record of the call, and a usage that counts in words cannot be added up.
    Each is logged while the provider's error is handled (``kiss_agent``), so the
    owner's traceback tells that error first.
    """
    with _serving(provider) as base_url, pytest.raises(APIConnectionError) as failure:
        KISSAgent("cut").run(
            model, "Say hi.", is_agentic=False,
            model_config={"base_url": base_url, "api_key": "test-key"},
            printer=printer(file=io.StringIO()),
        )
    cause = failure.value.__cause__
    assert isinstance(cause, httpx2.RemoteProtocolError)
    assert str(cause) == f"illegal chunk header: {bytearray(SAID.encode() + b'\r\n')!r}"
    if who == "owner":  # the provider's error first, then what the billing raised
        raised = _traceback(_logged(caplog, who, line + told))
        assert 0 <= raised.find(SAID) < raised.find(f"{error}: ")
    else:
        _logged(caplog, who, f"{line.removesuffix(': ')}: <{error} of a guest's task>")


def _refuse_xhigh(request: Request) -> Reply:
    """Refuse the effort ``xhigh`` as an invalid value; accept every other request."""
    if request.body.get("reasoning_effort") == "xhigh":
        return Reply(status=400, json_body=_EFFORT)
    return Reply(json_body=_ok_body(str(request.body.get("model", ""))))


def test_a_refused_reasoning_effort(who: str, caplog: pytest.LogCaptureFixture) -> None:
    """The turn is sent again without the effort and the refusal logged (same module).

    The adapter makes the request, and writes this line, on a thread of its
    own (``_await_call``), which works for the guest who started it in a
    daemon that serves guests: such a daemon makes every thread do so, for
    good, and so does the guest's part here.
    """
    if who == "guest":
        user_context.inherit_in_threads()
    with ScriptedOpenAIServer(_refuse_xhigh) as server:
        model = OpenAICompatibleModel(
            "effort-refused", base_url=server.base_url, api_key="test-key",
            model_config={"reasoning_effort": "xhigh"},
        )
        model.initialize("Do the thing.")
        model.generate_and_process_with_tools({}, tools_schema=_TOOLS)
        efforts = [request.body.get("reasoning_effort") for request in server.requests]
    assert efforts == ["xhigh", None]
    error = _told(who, f"Error code: 400 - {_EFFORT['error']['message']}", "BadRequestError")
    _logged(
        caplog, who,
        f"Endpoint {server.base_url} rejected reasoning_effort='xhigh' ({error}); "
        "retrying without it.",
    )


def test_a_gemini_request_sent_again(
    who: str, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal that the retry options name is logged and sent again (``gemini_model``)."""
    retry_options = {"attempts": 2, "http_status_codes": [400], **_QUICK}
    with contextlib.contextmanager(serve_gemini)() as (base_url, script):
        script.refuse_thinking = SAID
        model = _make_model(monkeypatch, base_url, http_options={"retry_options": retry_options})
        with pytest.raises(errors.ClientError):
            model.generate()
        assert len(script.requests) == 2
    refusal = {"error": {"code": 400, "message": SAID, "status": "INVALID_ARGUMENT"}}
    error = _told(who, f"400 INVALID_ARGUMENT. {refusal}", "ClientError")
    _logged(caplog, who, f"Gemini request failed ({error}); sending it again in 0.0s.")


class _DeafWhisper(_Whisper):
    """A transcription endpoint that refuses every clip, in words of its own."""

    reply = {"error": {"message": SAID}}
    status = 400
    bodies: list[bytes] = []


def test_an_audio_clip_that_was_not_transcribed(
    who: str, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the log says of a clip that could not be transcribed (``anthropic_model``)."""
    with _serving(_DeafWhisper) as base_url:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-local")
        model = AnthropicModel("claude-sonnet-4-20250514", api_key="test-key")
        model.initialize("What is said?", attachments=[Attachment(_clip(), _SOUND)])
    if who == "owner":
        error = f"Audio transcription failed: Error code: 400 - {SAID}"
    else:  # no key of the machine's is a guest's here: no request was made
        error = "<ValueError of a guest's task>"
    _logged(
        caplog, who,
        f"Anthropic does not support {_told(who, _SOUND, 'str')} attachments and automatic "
        f"transcription failed ({error}); skipping.",
    )


def test_an_attachment_that_is_left_out(who: str, caplog: pytest.LogCaptureFixture) -> None:
    """The type of an attachment that is left out is logged, a guest's as the type of a string.

    The type of an attachment is the string its sender's page gave with the
    file, and a page can put a name there.  Beside the line of the clip
    above, three lines print it: the Anthropic adapter's and the
    OpenAI-compatible one's of a format they do not send, and the vision
    bridge's of a picture that nobody can describe (``anthropic_model``,
    ``openai_compatible_model``, ``vision_bridge``).
    """
    film = Attachment(b"not a film", _FILM)
    AnthropicModel("claude-sonnet-4-20250514", api_key="test-key").initialize(
        "What is shown?", attachments=[film]
    )
    OpenAICompatibleModel(
        "no-film", base_url="http://127.0.0.1:9/v1", api_key="test-key"
    ).initialize("What is shown?", attachments=[film])
    told = vision_bridge._describe_one(
        Attachment(b"not a picture", _PICTURE), 1, None, TEXT_ONLY_MODEL, "", None, None
    )
    assert "no vision model is configured" in told
    film_type, picture_type = (_told(who, kind, "str") for kind in (_FILM, _PICTURE))
    images, sounds = (
        ", ".join(sorted(kinds))
        for kinds in (OPENAI_INPUT_IMAGE_MIME_TYPES, OPENAI_INPUT_AUDIO_FORMATS)
    )
    for line in (
        f"Anthropic does not support {film_type} attachments; skipping.",
        f"OpenAI does not accept {film_type} attachments (images: {images}; audio: {sounds}; "
        "application/pdf); skipping.",
        f"Vision bridge: no vision model is configured; {picture_type} attachment 1 was not "
        f"described for {TEXT_ONLY_MODEL}, which cannot see images",
    ):
        _logged(caplog, who, line)


def test_a_picture_the_vision_bridge_could_not_describe(
    who: str, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failed description is logged, for the owner with its traceback (``vision_bridge``)."""
    picture = Attachment(b"\x89PNG\r\n\x1a\n not a picture", "image/png")
    _blank_every_provider_key(monkeypatch)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "sk-ant-local-test")
    with anthropic_server.serve([{"error": SAID}]) as (base_url, _requests):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", base_url)
        told = vision_bridge._describe_one(
            picture, 1, LOCAL_VISION_MODEL, TEXT_ONLY_MODEL, "", None, None
        )
    assert f"could not be described: {LOCAL_VISION_MODEL} failed: " in told
    line = f"Vision bridge: {LOCAL_VISION_MODEL} could not describe attachment 1"
    if who == "owner":
        assert SAID in _traceback(_logged(caplog, who, line))
    else:  # no key of the machine's is a guest's here: the call was refused, not made
        _logged(caplog, who, f"{line}: <KISSError of a guest's task>")


class _NoRow:
    """A hook of a task's accounting that cannot write its row; it keeps what it was asked."""

    def __init__(self) -> None:
        self.asked: list[tuple[object, ...]] = []

    def __call__(self, *charge: object) -> None:
        self.asked.append(charge)
        raise OSError("the row cannot be written")


class _Onlooker:
    """A tool that has the vision bridge describe a picture for the model *agent* runs on."""

    def __init__(self, agent: KISSAgent) -> None:
        self.agent = agent

    def look(self) -> str:
        """Look at the picture."""
        return vision_bridge._describe_one(
            Attachment(b"\x89PNG\r\n\x1a\n not a picture", "image/png"), 1, LOCAL_VISION_MODEL,
            TEXT_ONLY_MODEL, "", self.agent.model._credit_helper_usage, None,
        )


def test_a_description_whose_charge_raised(
    who: str, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the hooks that charge a description raised is logged (``kiss_agent``, ``model``).

    A description made during a run is filed with the run's task through one
    hook, one that ends after the run is charged through another, and here
    neither can write its row.  The second is called while the error of the
    description is handled, so the owner's traceback tells that error first;
    the first is called here after its step, with no error to tell (a run
    that an error ends calls it on its way out).
    """
    agent = KISSAgent("onlooker")
    in_run, after_run = _NoRow(), _NoRow()
    agent.helper_charge_hook, agent.late_helper_charge_hook = in_run, after_run
    look = _Onlooker(agent).look
    _blank_every_provider_key(monkeypatch)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "sk-ant-local-test")
    script = [
        chat_server.tool_call_body("look", {}, prompt_tokens=100),
        chat_server.tool_call_body("finish", {"result": "done"}, prompt_tokens=100),
    ]
    with anthropic_server.serve([{"error": SAID}]) as (vision_url, _requests):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", vision_url)
        with chat_server.serve(script) as (url, _chat):
            agent.run(
                model_name=TEXT_ONLY_MODEL, prompt_template="Look, then finish.", tools=[look],
                model_config={"base_url": url, "api_key": "local"}, max_steps=5, verbose=False,
            )
        look()
    # Each hook was asked once, for a description of its own.
    ((helper, _, _, filed),), ((_, _, late, model),) = in_run.asked, after_run.asked
    assert helper == model == LOCAL_VISION_MODEL and filed != late
    lines = [
        f"helper call {filed} on {LOCAL_VISION_MODEL} not filed",
        f"Helper call {late} ($0.0000) ended after its run and was not charged",
    ]
    if who == "owner":
        during, after = (_traceback(_logged(caplog, who, line)) for line in lines)
        assert "the row cannot be written" in during and SAID not in during
        assert "the row cannot be written" in after and SAID in after
    else:
        for line in lines:
            _logged(caplog, who, f"{line}: <OSError of a guest's task>")


def wibblefrotz(timeout_seconds: int) -> str:
    """Wait a second, as a long tool call does; no code of the daemon's has this tool's name.

    Args:
        timeout_seconds: Declared timeout; only its size matters to the keep-alive.
    """
    time.sleep(1.0)
    return "waited"


class _StepsAndTwoPings:
    """A Responses endpoint: the steps of a script in order, and the pings of another."""

    def __init__(self, steps: list[bytes], pings: list[bytes]) -> None:
        self.steps, self.pings = steps, pings

    def __call__(self, request: Request) -> Reply:
        """Answer a request capped at one output token as a ping, any other as a step."""
        bodies = self.pings if request.body.get("max_output_tokens") == 1 else self.steps
        return Reply(json_body=json.loads(bodies.pop(0)))


def test_a_keep_alive_ping_answered_as_failed(
    who: str, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One ping keeps the cache warm, the next is answered as failed, and two lines say so.

    The keep-alive gives up on the failed ping and logs its error
    (``prompt_cache_keepalive``), in a thread of its own, which works for
    the guest whose task started it in a daemon that serves guests.  The
    agent then logs which tool call the pings covered (``kiss_agent``): the
    name of a tool is a field of the provider's answer, and the tool of a
    server that a guest added carries the name the guest gave that server.
    A guest's lines tell the kind of the error and the type of the name.
    """
    if who == "guest":
        user_context.inherit_in_threads()
    _set_levers(monkeypatch)
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.2)
    tool = wibblefrotz.__name__
    assert tool in SAID.split()
    call = chat_server.responses_call_item(tool, {"timeout_seconds": 600}, "call_0")
    failed = {**json.loads(WARM_PING), "status": "failed", "error": {"message": SAID}}
    provider = _StepsAndTwoPings(
        [chat_server.responses_body([call], input_tokens=20_000, output_tokens=50), FINISH_STEP],
        [WARM_PING, json.dumps(failed).encode()],
    )
    with ScriptedOpenAIServer(provider) as server, _routed_to(server.base_url):
        result = KISSAgent("pinged").run(
            model_name=CLAUDE, prompt_template="Call the tool once, then finish.",
            tools=[wibblefrotz], max_steps=4, max_budget=50.0, verbose=False,
            model_config={"base_url": OPENROUTER, "api_key": "local", "use_responses_api": True},
        )
    assert result == "done" and not provider.steps and not provider.pings
    error = _told(who, f"KISS Error: keep-alive ping answered as failed: {SAID}", "PingFailedError")
    _logged(caplog, who, f"Prompt-cache keep-alive ping failed; giving up: {error}")
    _logged(
        caplog, who,
        f"Prompt cache kept warm with 2 billed ping(s) during {_told(who, tool, 'str')}: "
        "agent=pinged step=1",
    )

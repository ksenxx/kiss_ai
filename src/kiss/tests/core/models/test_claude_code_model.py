# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for ClaudeCodeModel — Claude Code CLI backend."""

import json
import os
import shutil
from pathlib import Path

import pytest

from kiss.core.config import DEFAULT_CONFIG
from kiss.core.models.claude_code_model import ClaudeCodeModel, _system_prompt_file
from kiss.core.models.model import (
    SYSTEM_CACHE_BREAK,
    Attachment,
    _build_text_based_tools_prompt,
)
from kiss.core.models.model_info import MODEL_INFO, model
from kiss.tests.core.models.test_cli_subprocess_lifecycle import healthy_turn, install_cli

_has_claude = shutil.which("claude") is not None


requires_claude_cli = pytest.mark.skipif(not _has_claude, reason="claude CLI not installed")


class TestBuildPrompt:

    def test_tool_result_messages(self) -> None:
        m = ClaudeCodeModel("cc/opus")
        m.conversation = [
            {"role": "user", "content": "Do something"},
            {"role": "assistant", "content": "Calling tool"},
            {"role": "tool", "tool_call_id": "call_1", "content": "tool output"},
        ]
        prompt = m._build_prompt()
        assert "[Tool Result]: tool output" in prompt


class TestGenerateAndProcessWithTools:

    def test_system_prompt_restored_when_originally_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install_cli(tmp_path, monkeypatch, "claude", healthy_turn("claude"))
        m = ClaudeCodeModel("cc/opus")
        m.initialize("test")
        calls, content, _ = m.generate_and_process_with_tools(
            {"finish": lambda result: result}
        )
        assert (calls, content) == ([], "hello")
        assert "system_instruction" not in m.model_config


class TestTokenExtraction:

    def test_extract_from_non_dict(self) -> None:
        m = ClaudeCodeModel("cc/opus")
        assert m.extract_input_output_token_counts_from_response("bad") == (
            0, 0, 0, 0, 0,
        )

    def test_extract_split_cache_creation(self) -> None:
        m = ClaudeCodeModel("cc/opus")
        response = {
            "usage": {
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_read_input_tokens": 30,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 40,
                    "ephemeral_1h_input_tokens": 50,
                },
            }
        }
        assert m.extract_input_output_token_counts_from_response(response) == (
            100, 20, 30, 40, 50,
        )

    def test_extract_aggregate_cache_creation_is_conservative_one_hour(self) -> None:
        m = ClaudeCodeModel("cc/opus")
        response = {
            "usage": {
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_read_input_tokens": 30,
                "cache_creation_input_tokens": 50,
            }
        }
        assert m.extract_input_output_token_counts_from_response(response) == (
            100, 20, 30, 0, 50,
        )


class TestModelRouting:
    def test_cc_prefix_creates_claude_code_model(self) -> None:
        m = model("cc/opus")
        assert isinstance(m, ClaudeCodeModel)
        assert m._cli_model == "opus"


class TestBuildCliArgs:
    """Verify CLI argument construction — a bare model, like CodexModel."""

    def test_native_tools_and_customizations_are_off(self) -> None:
        """``--tools ""`` removes the CLI's own tools; ``--safe-mode`` and
        ``--strict-mcp-config`` drop the user's CLAUDE.md, skills, hooks
        and MCP servers, so KISS's tools are the only ones the model has.
        """
        m = ClaudeCodeModel("cc/opus")
        m.initialize("test")
        args = m._build_cli_args()
        assert args[args.index("--tools") + 1] == ""
        assert "--safe-mode" in args
        assert "--strict-mcp-config" in args
        assert "--dangerously-skip-permissions" not in args
        assert "--bare" not in args  # --bare would also disable OAuth login

    def test_system_instruction_replaces_the_cli_system_prompt(self) -> None:
        """KISS's system prompt goes to ``--system-prompt-file`` (replace), not
        ``--append-system-prompt``, and never into the user prompt."""
        m = ClaudeCodeModel("cc/opus", model_config={"system_instruction": "be terse"})
        m.initialize("do it")
        with _system_prompt_file(m.system_instruction_text()) as path:
            args = m._build_cli_args(path)
            with open(args[args.index("--system-prompt-file") + 1], encoding="utf-8") as f:
                assert f.read() == "be terse"
        assert "--append-system-prompt" not in args
        assert m._build_prompt() == "do it"

    def test_no_session_persistence_flag_present(self) -> None:
        """``--no-session-persistence`` keeps each invocation self-contained."""
        m = ClaudeCodeModel("cc/opus")
        m.initialize("test")
        args = m._build_cli_args()
        assert "--no-session-persistence" in args


def _flag(args: list[str], flag: str) -> str | None:
    """Return the value after ``flag`` in a CLI argument list, or None when absent."""
    return args[args.index(flag) + 1] if flag in args else None


class TestEffortFlag:
    """``--effort`` follows the catalog ``thinking`` level; ``reasoning_effort`` outranks it."""

    def test_entry_without_a_level_sends_no_flag_and_keeps_the_env_var(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``cc/opus`` names whichever Opus the CLI picks and carries no level:
        the CLI's own default applies and a ``CLAUDE_CODE_EFFORT_LEVEL`` the
        user set stays in force, whichever way the subscription switch is."""
        from kiss.core.config import DEFAULT_CONFIG

        assert MODEL_INFO["cc/opus"].thinking is None
        monkeypatch.setenv("CLAUDE_CODE_EFFORT_LEVEL", "low")
        m = ClaudeCodeModel("cc/opus")
        m.initialize("test")
        assert "--effort" not in m._build_cli_args()
        monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", True)
        env = m._cli_env()
        assert env is not None and env["CLAUDE_CODE_EFFORT_LEVEL"] == "low"
        monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
        assert m._cli_env()["CLAUDE_CODE_EFFORT_LEVEL"] == "low"  # a copy of the daemon's env

    def test_catalog_level_of_the_base_and_of_an_alias(self) -> None:
        """A base entry runs at the level the catalog stores; a generated
        ``-{level}`` alias runs at its own level on the base's ``--model``."""
        assert MODEL_INFO["cc/claude-opus-5-5"].thinking == "high"
        m = ClaudeCodeModel("cc/claude-opus-5-5")
        m.initialize("test")
        args = m._build_cli_args()
        assert _flag(args, "--model") == "claude-opus-5-5"
        assert _flag(args, "--effort") == "high"

        for level in ("low", "medium", "high", "xhigh", "max"):
            alias = model(f"cc/claude-opus-5-5-{level}")
            assert isinstance(alias, ClaudeCodeModel)
            assert MODEL_INFO[alias.model_name].alias_of == "cc/claude-opus-5-5"
            alias.initialize("test")
            args = alias._build_cli_args()
            assert _flag(args, "--model") == "claude-opus-5-5"
            assert _flag(args, "--effort") == level

    def test_reasoning_effort_outranks_the_catalog_and_the_env_var(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``model_config["reasoning_effort"]`` (what ``KISSAgent._turn_effort``
        sets for one turn) wins over the alias's level, is read at each
        launch, and the flag is not outranked by ``CLAUDE_CODE_EFFORT_LEVEL``:
        the variable is left out of the child environment, whichever way
        the subscription switch is, without touching the daemon's own."""
        from kiss.core.config import DEFAULT_CONFIG

        monkeypatch.setenv("CLAUDE_CODE_EFFORT_LEVEL", "max")
        m = ClaudeCodeModel("cc/claude-opus-5-5-xhigh", model_config={"reasoning_effort": "low"})
        m.initialize("test")
        assert _flag(m._build_cli_args(), "--effort") == "low"
        del m.model_config["reasoning_effort"]
        assert _flag(m._build_cli_args(), "--effort") == "xhigh"

        monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", True)
        env = m._cli_env()
        assert env is not None and "CLAUDE_CODE_EFFORT_LEVEL" not in env
        assert m._use_subscription is True
        monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", False)
        env = m._cli_env()
        assert env is not None and "CLAUDE_CODE_EFFORT_LEVEL" not in env
        assert m._use_subscription is False
        assert os.environ["CLAUDE_CODE_EFFORT_LEVEL"] == "max"


_CLAUDE_RECORDS_ITS_INPUT = """
    import json
    import os
    import sys

    argv = sys.argv[1:]
    system = None
    if "--system-prompt-file" in argv:
        with open(argv[argv.index("--system-prompt-file") + 1], encoding="utf-8") as f:
            system = f.read()
    record = {"argv": argv, "stdin": sys.stdin.read(), "system": system,
              "capabilities": os.environ.get("CLAUDE_CODE_MODEL_CAPABILITIES"),
              "cache_ttl": [os.environ.get("CLAUDE_CODE_PROMPT_CACHE_TTL"),
                            os.environ.get("CLAUDE_CODE_MESSAGES_PROMPT_CACHE_TTL")]}
    with open(os.environ["KISS_TEST_INPUT_LOG"], "a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\\n")
    if "KISS_TEST_KEY_SOURCE" in os.environ:
        print(json.dumps({"type": "system", "subtype": "init",
                          "apiKeySource": os.environ["KISS_TEST_KEY_SOURCE"]}), flush=True)
    print(json.dumps({"type": "assistant",
                      "message": {"id": "m1", "content": [{"type": "text", "text": "seen"}]}}),
          flush=True)
    print(json.dumps({"type": "result", "result": "seen",
                      "usage": {"input_tokens": 10, "output_tokens": 5}}), flush=True)
"""


def _block(kind: str, attachment: Attachment) -> dict[str, object]:
    """Return the Anthropic content block that carries *attachment*."""
    source = {
        "type": "base64",
        "media_type": attachment.mime_type,
        "data": attachment.to_base64(),
    }
    return {"type": kind, "source": source}


def test_user_attachments_reach_the_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Images and PDFs the user attached are handed to ``claude`` as content blocks.

    ``initialize`` dropped them with a log line and the transcript ignored
    the ``attachments`` of later user messages, while Sorcar's prompt told
    the model the files were "included in this message as inline content
    that you can see directly".  The CLI takes them as one
    ``--input-format stream-json`` user message (the shape claude 2.1.308
    forwards to the API unchanged); a type it cannot take is named in the
    prompt as not shown, and a turn without attachments is plain text as
    before.  ``application/pdf; version=1.7`` is such a type: the block
    builder reads only the bare ``application/pdf`` as a PDF, so a label
    for it would name a file the model never gets.  Each file goes in
    front of the transcript block that names it, so one attached later
    leaves the blocks of the earlier turns where the prompt cache has
    them; one that no block names (its message is not part of the
    transcript) leads them all, and is sent too when no message is.
    """
    install_cli(tmp_path, monkeypatch, "claude", _CLAUDE_RECORDS_ITS_INPUT)
    log = tmp_path / "input.jsonl"
    monkeypatch.setenv("KISS_TEST_INPUT_LOG", str(log))
    png = Attachment(b"\x89PNG\r\n\x1a\npng-bytes", "image/png")
    pdf = Attachment(b"%PDF-1.4 pdf-bytes", "application/pdf")
    m = ClaudeCodeModel("cc/opus")
    unread = [
        Attachment(b"mp3-bytes", "audio/mpeg"),
        Attachment(pdf.data, "application/pdf; version=1.7"),
    ]
    m.initialize("describe these", [png, unread[0], pdf, unread[1]])

    assert m.generate()[0] == "seen"
    m.add_message_to_conversation("user", "and this one", attachments=[png])
    m.conversation.append({"role": "developer", "content": "aside", "attachments": [pdf]})
    m.generate()
    plain = ClaudeCodeModel("cc/opus")
    plain.initialize("no files")
    plain.generate()
    wordless = ClaudeCodeModel("cc/opus")
    wordless.conversation = [
        {"role": "system", "content": "rules"},
        {"role": "developer", "content": "aside", "attachments": [png]},
    ]
    wordless.generate()

    first, second, third, fourth = (json.loads(line) for line in log.read_text().splitlines())
    shown = [
        {"type": "text", "text": "[Image #1]"},
        _block("image", png),
        {"type": "text", "text": "[Document #2]"},
        _block("document", pdf),
    ]
    task = (
        "describe these\n[Image #1]\n[Document #2]\n"
        "[2 attachment(s) of this message could not be shown to this model: "
        "audio/mpeg (9 bytes), application/pdf; version=1.7 (18 bytes)]"
    )
    assert _flag(first["argv"], "--input-format") == "stream-json"
    # One line is one turn: a second line would be a second API request.
    assert first["stdin"].endswith("\n") and first["stdin"].count("\n") == 1
    assert json.loads(first["stdin"]) == {
        "type": "user",
        "message": {"role": "user", "content": [*shown, {"type": "text", "text": task}]},
        "parent_tool_use_id": None,
    }
    assert json.loads(second["stdin"])["message"]["content"] == [
        *shown,
        {"type": "text", "text": "[Document #4]"},
        _block("document", pdf),
        {"type": "text", "text": f"[User]: {task}"},
        {"type": "text", "text": "[Image #3]"},
        _block("image", png),
        {"type": "text", "text": "\n\n[Assistant]: seen\n\n[User]: and this one\n[Image #3]"},
    ]
    assert "--input-format" not in third["argv"]
    assert third["stdin"] == "no files"
    assert json.loads(fourth["stdin"])["message"]["content"] == [
        {"type": "text", "text": "[Image #1]"},
        _block("image", png),
    ]


def _probe(query: str) -> str:
    """Look *query* up.

    Args:
        query: What to look up.
    """
    return query


def test_the_per_task_instruction_opens_the_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the part of the system instruction every task shares is the CLI's system prompt.

    The CLI caches its system prompt as one block, so with the work
    directory and the task's settings at its end no task read what another
    had written: the first call of 19 ``cc/`` tasks out of 19 read nothing
    from the cache, where a second ``claude`` process with the same system
    prompt reads all of it (14,107 tokens for $0.003 instead of $0.071,
    Opus 5.5, 2026-11-26).  The text after ``SYSTEM_CACHE_BREAK`` now opens
    the user message, the tools prompt stays with the shared part, and an
    instruction with no marker or no shared part is sent whole, as before.

    The task of a tool loop goes out as the first block of the transcript
    its later turns send (``[User]: ...``): as bare text, the second turn
    wrote the task to the cache again under its label.  A prompt outside a
    tool loop, or one that is not a user's message, stays bare.

    With the ``order`` cache lever on the per-task part ends in the file
    open in the user's editor, and a file name may end in spaces or a
    line break: the model gets the name as it is, where it got one that
    names no file.  With the lever off the part is stripped as before
    the lever.
    """
    install_cli(tmp_path, monkeypatch, "claude", _CLAUDE_RECORDS_ITS_INPUT)
    log = tmp_path / "input.jsonl"
    monkeypatch.setenv("KISS_TEST_INPUT_LOG", str(log))
    tools = {"probe": _probe}
    instruction = f"shared rules\n{SYSTEM_CACHE_BREAK}- Work dir: /w\n"
    split = ClaudeCodeModel("cc/opus", model_config={"system_instruction": instruction})
    split.initialize("task")
    split.generate_and_process_with_tools(tools)
    whole = ClaudeCodeModel("cc/opus", model_config={"system_instruction": "rules"})
    whole.initialize("task")
    whole.generate_and_process_with_tools(tools)
    unshared = ClaudeCodeModel(
        "cc/opus", model_config={"system_instruction": f"{SYSTEM_CACHE_BREAK}- Work dir: /w"}
    )
    unshared.initialize("task")
    unshared.generate()
    aside = ClaudeCodeModel("cc/opus")
    aside.conversation = [{"role": "developer", "content": "aside"}]
    aside.generate_and_process_with_tools(tools)
    editor = "- File open in the editor: /w/a  b.py  \n"
    named = ClaudeCodeModel(
        "cc/opus", model_config={"system_instruction": f"rules{SYSTEM_CACHE_BREAK}\n{editor}\n"}
    )
    named.initialize("task")
    for lever in (True, False):
        monkeypatch.setattr(DEFAULT_CONFIG, "cache_prompt_order", lever)
        named.generate()

    first, second, third, fourth, fifth, sixth = (
        json.loads(line) for line in log.read_text().splitlines()
    )
    tools_prompt = _build_text_based_tools_prompt(tools).strip()
    assert first["system"].startswith("shared rules\n")
    assert first["system"].rstrip().endswith(tools_prompt)
    assert "Work dir" not in first["system"] and SYSTEM_CACHE_BREAK not in first["system"]
    reminder = (
        "<system-reminder>\nThe rest of your system instructions, specific to this task:\n"
        "- Work dir: /w\n</system-reminder>\n"
    )
    assert json.loads(first["stdin"])["message"]["content"] == [
        {"type": "text", "text": reminder},
        {"type": "text", "text": "[User]: task"},
    ]
    assert split.model_config["system_instruction"] == instruction
    assert second["system"] == f"rules\n\n\n{tools_prompt}" and second["stdin"] == "[User]: task"
    assert third["system"] == "- Work dir: /w" and third["stdin"] == "task"
    assert fourth["stdin"] == "aside"
    for turn, line in ((fifth, editor), (sixth, editor.rstrip())):
        (block,) = json.loads(turn["stdin"])["message"]["content"][:1]
        assert block["text"] == reminder.replace("- Work dir: /w", line)


def test_a_turn_appends_one_block_to_the_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later turn sends the earlier turns' text blocks, and one more.

    Anthropic's prompt cache is keyed on content blocks and is read back
    at most twenty blocks from the breakpoint the CLI puts on the last
    one.  The transcript went out as one text block that grew every turn,
    with the breakpoint on a system message the CLI appended after it, so
    a ``cc/`` task read 11-20% of its prompt tokens from the cache where
    a direct Claude task reads 92-97% (history.db, 2026-11-26): every
    turn paid to write the whole transcript again.  Each turn of the
    agent loop is now one block, however many tool results it holds, and
    the capability switch keeps the CLI's breakpoint on the last of them
    while leaving what the user set in the same variable in force.

    The API reads a prompt's last text block without its trailing
    whitespace, so a block is sent that way once another follows it: with
    the space that ends Sorcar's step footer left in place, a real 7-step
    task still read only its system prompt (89.5% of its prompt tokens
    against 97.9% now, Opus 5.5, 2026-11-26).
    """
    install_cli(tmp_path, monkeypatch, "claude", _CLAUDE_RECORDS_ITS_INPUT)
    log = tmp_path / "input.jsonl"
    monkeypatch.setenv("KISS_TEST_INPUT_LOG", str(log))
    monkeypatch.delenv("CLAUDE_CODE_MODEL_CAPABILITIES", raising=False)
    m = ClaudeCodeModel("cc/opus")
    m.initialize("task")
    m.conversation.insert(0, {"role": "developer", "content": "not part of a transcript"})

    prompts = []
    for turn in range(3):
        prompts.append(m._build_prompt())
        m.generate()
        results = [("probe", {"result": f"result {turn}.{i}, "}) for i in range(25)]
        m.add_function_results_to_conversation_and_return(results)
        monkeypatch.setenv("CLAUDE_CODE_MODEL_CAPABILITIES", "claude-opus-5-5=mid_conv_system")

    first, second, third = (json.loads(line) for line in log.read_text().splitlines())
    assert "--input-format" not in first["argv"] and first["stdin"] == "[User]: task"
    sent = [json.loads(turn["stdin"])["message"]["content"] for turn in (second, third)]
    assert all(block["type"] == "text" for content in sent for block in content)
    blocks = [[block["text"] for block in content] for content in sent]
    assert ["".join(texts) for texts in blocks] == prompts[1:]
    assert len(blocks[0]) == 2 and len(blocks[1]) == 3
    assert blocks[0][0] == "[User]: task" and blocks[0][1].endswith("result 0.24, ")
    assert blocks[1][:2] == [text.rstrip() for text in blocks[0]]
    assert blocks[0][1].startswith("\n\n[Assistant]: seen\n\n[Tool Result]: result 0.0, ")
    assert blocks[1][2].startswith(" \n\n[Assistant]: seen\n\n[Tool Result]: result 1.0, ")
    assert first["capabilities"] == "-mid_conv_system"
    assert third["capabilities"] == "-mid_conv_system;claude-opus-5-5=mid_conv_system"


def test_the_ttl_lever_keeps_the_system_prompt_an_hour_and_the_conversation_five_minutes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``ttl`` cache lever reaches the CLI as its two lifetime variables.

    ``CLAUDE_CODE_PROMPT_CACHE_TTL=1h`` alone makes the CLI keep the whole
    conversation for an hour at twice the input price.  With
    ``CLAUDE_CODE_MESSAGES_PROMPT_CACHE_TTL=5m`` beside it only the system
    prompt, the part every task shares, is kept that long: on CLI 2.1.318
    a task then wrote 8,124 tokens for an hour and 1,190 for five minutes,
    and the next one, 330 s later, read the 8,124, where it read nothing
    without the variables (``evidence/E/cc_prefix_ttl_*.json`` in
    ``reports/2026-12-06-prompt-cache-levers/evidence.tar.gz``).  A
    subscription turn is left to the CLI,
    which keeps all of it an hour and bills no token, and so is a
    lifetime the user's environment names for the CLI in one of its three
    variables: ``ENABLE_PROMPT_CACHING_1H`` asks for the hour on the
    conversation too, which the lever's second variable would cut to five
    minutes.

    Who pays is a prediction at a model's first launch: an API key in the
    environment, which the CLI's settings can blank to fall back on the
    login.  The CLI names the credential it used in its init record, and
    the launch after one that the subscription paid for is left alone.
    """
    install_cli(tmp_path, monkeypatch, "claude", _CLAUDE_RECORDS_ITS_INPUT)
    log = tmp_path / "input.jsonl"
    monkeypatch.setenv("KISS_TEST_INPUT_LOG", str(log))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-test")
    names = (
        "CLAUDE_CODE_PROMPT_CACHE_TTL", "CLAUDE_CODE_MESSAGES_PROMPT_CACHE_TTL",
        "ENABLE_PROMPT_CACHING_1H",
    )
    launches = [  # the lever, the subscription switch, the user's own three variables
        (False, False, (None, None, None)),
        (True, True, (None, None, None)),
        (True, False, ("5m", None, None)),
        (True, False, (None, "1h", None)),
        (True, False, (None, None, "1")),
        (True, False, (None, None, None)),
    ]
    models = []
    for lever, subscription, users_own in launches:
        monkeypatch.setattr(DEFAULT_CONFIG, "cache_long_prefix", lever)
        monkeypatch.setattr(DEFAULT_CONFIG, "claude_code_use_subscription", subscription)
        for name, value in zip(names, users_own):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        models.append(ClaudeCodeModel("cc/opus"))
        models[-1].initialize("task")
        models[-1].generate()
    # The last of these models goes on, and the CLI now says who paid for each launch.
    for source in ("none", "none", "ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv("KISS_TEST_KEY_SOURCE", source)
        models[-1].generate()

    sent = [json.loads(line)["cache_ttl"] for line in log.read_text().splitlines()]
    assert sent == [
        [None, None], [None, None], ["5m", None], [None, "1h"], [None, None], ["1h", "5m"],
        ["1h", "5m"], [None, None], [None, None], ["1h", "5m"],
    ]


class TestModelInfoEntries:
    def test_cc_models_in_model_info(self) -> None:
        assert "cc/opus" in MODEL_INFO
        assert "cc/sonnet" in MODEL_INFO
        assert "cc/haiku" in MODEL_INFO

    def test_cc_models_support_function_calling(self) -> None:
        for name in ("cc/opus", "cc/sonnet", "cc/haiku"):
            assert MODEL_INFO[name].is_function_calling_supported


_CLAUDE_OLDER_THAN_SAFE_MODE = """
    import sys

    if sys.argv[1:] == ["--version"]:
        print("2.1.143 (Claude Code)")
    elif "--safe-mode" in sys.argv:
        sys.exit("error: unknown option '--safe-mode'")
"""


def test_a_live_test_skips_on_a_cli_older_than_an_option_of_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """``claude_live_billing`` skips, naming the CLI's version and the option it lacks.

    claude 2.1.143 answers every turn ``error: unknown option
    '--safe-mode'`` (the option came with 2.1.169), which failed the six
    live ``cc/`` tests on a machine with that CLI (2026-12-25).  The
    stand-in answers as that CLI does; with a key exported, nothing else
    of the fixture skips.
    """
    install_cli(tmp_path, monkeypatch, "claude", _CLAUDE_OLDER_THAN_SAFE_MODE)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-test")
    with pytest.raises(pytest.skip.Exception, match=r"2\.1\.143 \(Claude Code\) .* --safe-mode "):
        request.getfixturevalue("claude_live_billing")


@requires_claude_cli
@pytest.mark.slow
@pytest.mark.live_cli
@pytest.mark.usefixtures("claude_live_billing")
class TestGenerateIntegration:
    """Integration tests that actually call the claude CLI."""

    @pytest.mark.timeout(60)
    def test_generate_token_counts(self) -> None:
        m = ClaudeCodeModel("cc/haiku")
        m.initialize("Say 'hi'")
        _, response = m.generate()
        inp, out, _, _, _ = m.extract_input_output_token_counts_from_response(response)
        assert inp > 0
        assert out > 0

    @pytest.mark.timeout(60)
    def test_generate_streaming(self) -> None:
        tokens: list[str] = []
        m = ClaudeCodeModel("cc/haiku", token_callback=tokens.append)
        m.initialize("Reply with exactly the word 'pong'. Nothing else.")
        content, response = m.generate()
        assert "pong" in content.lower()
        assert len(tokens) > 0

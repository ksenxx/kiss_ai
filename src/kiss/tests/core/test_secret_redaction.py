# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the redaction of the key store's secrets in tool output.

Every test has a key store of its own (``KISS_HOME`` points at a temporary
directory) that holds invented values.  A real ``SorcarAgent`` runs against
the scripted Anthropic stand-in and calls the real ``Bash`` tool, real
``UsefulTools`` and ``DockerManager`` run real commands, and the reader reads
the real store file.  Nothing is mocked.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import docker
import pytest

from kiss.agents.sorcar.docker_manager import ATTACH_PREFIX, DockerManager
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.agents.sorcar.useful_tools import _READ_CHARS, UsefulTools
from kiss.core import key_store, secret_redaction, user_context
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.secret_redaction import StreamRedactor, add_secrets, redact_secrets
from kiss.core.tool_verdict import ALLOW, Verdict, refuse
from kiss.core.user_config import api_keys_env_path
from kiss.tests.agents.sorcar.docker_test_containers import IMAGE, is_docker_available
from kiss.tests.conftest import posix_only
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.core.test_failover_other_family_2026_10_31 import CapturePrinter
from kiss.tests.core.test_key_store import writing_end

pytestmark = posix_only("the commands are bash")

KEY = "sk-ant-fake-0123456789abcdef"
LATER = "later-fake-token-0123"
STORE = f"export ANTHROPIC_API_KEY={KEY}\nexport AWS_REGION=us-east-1\n"
REDACTED_STORE = "export ANTHROPIC_API_KEY=ANTHROPIC_API_KEY\nexport AWS_REGION=us-east-1\n"


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The key store of a home of the test's own: one invented key and the region."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "home"))
    path = api_keys_env_path()
    path.parent.mkdir()
    path.write_text(STORE)
    return path


def test_every_long_value_is_replaced_whatever_its_variable_is_called(store: Path) -> None:
    """Only the region and a value under 8 characters stay: a name without a word such as
    KEY (the client id, the lower-case webhook) hides its value all the same.  A value two
    names hold takes the first in sorted order, a value that contains another is replaced
    whole, and an unchanged store is not read again."""
    store.write_text(
        STORE
        + "export KISS_GITHUB_CLIENT_ID=Iv1.0123456789abcdef\n"
        "export SHORT_TOKEN=abc1234\n"
        "export B_TOKEN=shared-value-123\n"
        "export A_TOKEN=shared-value-123\n"
        "export PREFIX_KEY=abcd1234\n"
        "export LONGER_KEY=abcd1234-rest-of-it\n"
        "export my_webhook_url='https://hooks.example/T000/B000'\n"
    )
    text = (
        f"key={KEY} region=us-east-1 client=Iv1.0123456789abcdef short=abc1234 "
        "shared=shared-value-123 prefix=abcd1234 longer=abcd1234-rest-of-it "
        "hook=https://hooks.example/T000/B000\n"
    )
    assert redact_secrets(text) == (
        "key=ANTHROPIC_API_KEY region=us-east-1 client=KISS_GITHUB_CLIENT_ID short=abc1234 "
        "shared=A_TOKEN prefix=PREFIX_KEY longer=LONGER_KEY hook=my_webhook_url\n"
    )
    assert secret_redaction._secrets() is secret_redaction._secrets()


def test_a_store_never_read_holds_no_secrets_and_what_was_read_stays_secret(store: Path) -> None:
    """Nothing is replaced or held back while the store is missing or unreadable from the
    start.  Once read, a value stays a secret for the process: a command that began before
    its key was rotated, or before the store went missing, still prints the old one."""
    text = f"key={KEY} sk-ant"
    store.unlink()
    assert redact_secrets(text) == text
    shown: list[str] = []
    StreamRedactor(shown.append).feed(text)
    assert shown == [text]
    store.mkdir()  # found, but not readable as a file
    assert redact_secrets(text) == text
    store.rmdir()
    store.write_text(STORE)
    assert redact_secrets(text) == "key=ANTHROPIC_API_KEY sk-ant"
    # Rotated between two pieces of one command's output, the first of them held back.
    shown.clear()
    stream = StreamRedactor(shown.append)
    stream.feed(f"old={KEY[:9]}")
    store.write_text(f"export ANTHROPIC_API_KEY={LATER}\n")
    stream.feed(f"{KEY[9:]} new={LATER}\n")
    stream.flush()
    assert shown == ["old=", "ANTHROPIC_API_KEY new=ANTHROPIC_API_KEY\n"]
    both = "key=ANTHROPIC_API_KEY sk-ant ANTHROPIC_API_KEY"
    for unreadable in (store.unlink, store.mkdir):
        unreadable()
        assert redact_secrets(f"{text} {LATER}") == both


def test_a_key_of_the_sealed_store_is_replaced_as_a_plain_one_is(store: Path) -> None:
    """A key that only the sealed store holds goes by the name of its variable.  One sealed
    later, and one written by hand under the loader, are known from the next call on."""
    key_store.seal_plain(store.parent)
    assert KEY not in store.read_text()
    assert redact_secrets(f"key={KEY} region=us-east-1") == "key=ANTHROPIC_API_KEY region=us-east-1"
    key_store.write(store.parent, STORE + f"export LATER_TOKEN={LATER}\n")
    assert redact_secrets(f"old={KEY} new={LATER}") == "old=ANTHROPIC_API_KEY new=LATER_TOKEN"
    with store.open("a") as file:
        file.write("export BY_HAND=written-under-the-loader\n")
    assert redact_secrets("written-under-the-loader") == "BY_HAND"
    # A sealed file that does not open keeps no line of the plain file from a command.
    store.with_name(key_store.SEALED_FILE).write_bytes(b"not what this machine sealed")
    with store.open("a") as file:
        file.write("export SHIPPED=beside-a-seal-that-does-not-open\n")
    assert redact_secrets("beside-a-seal-that-does-not-open") == "SHIPPED"


def test_a_key_sealed_in_the_home_a_store_is_linked_to_is_replaced_too(
    store: Path, tmp_path: Path
) -> None:
    """A store that is a link to the ``api_keys.env`` of a home whose keys are sealed has
    that home's keys, and learns one saved there from the next call on: also beside a
    sealed file of its own, which is not read behind the link, whatever it holds."""
    other = tmp_path / "other"
    key_store.write(other, STORE)
    store.unlink()
    store.symlink_to(other / key_store.PLAIN_FILE)
    assert redact_secrets(f"key={KEY}") == "key=ANTHROPIC_API_KEY"
    key_store.write(other, STORE + f"export LATER_TOKEN={LATER}\n")
    assert redact_secrets(f"new={LATER}") == "new=LATER_TOKEN"
    store.with_name(key_store.SEALED_FILE).write_bytes(b"not what this machine sealed")
    key_store.write(other, STORE + "export NEWEST_TOKEN=sealed-beside-the-link\n")
    assert redact_secrets("sealed-beside-the-link") == "NEWEST_TOKEN"


def test_a_key_saved_twice_between_two_calls_is_known_though_the_file_looks_as_before(
    store: Path,
) -> None:
    """Two saves of values as long as each other can leave a sealed file with the size, the
    inode number and, by a clock that ticks slowly, the time of the one before them.  The
    new value is known all the same: by what the file holds, not by what it looks like."""
    home, sealed = store.parent, store.with_name(key_store.SEALED_FILE)
    key_store.write(home, STORE + "export ROTATED_TOKEN=value-number-one\n")
    before = sealed.stat()
    assert redact_secrets("value-number-one") == "ROTATED_TOKEN"
    key_store.write(home, STORE + "export ROTATED_TOKEN=value-number-two\n")
    key_store.write(home, STORE + "export ROTATED_TOKEN=value-number-333\n")
    os.utime(sealed, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert redact_secrets("value-number-333") == "ROTATED_TOKEN"


def test_the_secrets_kept_for_what_a_store_held_are_those_it_held_then(store: Path) -> None:
    """What is kept for a state of the store is read from that state and not from the files
    again: a save between the look at the files and a second reading of them would leave
    the keys of one state kept for another, and a save that puts the first state back
    would show its key from then on.

    The store is a named pipe when the redactor looks at it and a file with another key
    once the pipe is read: the save in between.  Then a save puts back what the pipe held.
    """
    first = b"export FIRST_TOKEN=value-of-the-first\n"
    other = b"export OTHER_TOKEN=value-of-another\n"
    staged = store.with_name("staged")
    os.mkfifo(staged)
    os.replace(staged, store)
    redacted: list[str] = []
    redactor = threading.Thread(target=_redact_into, args=(redacted,), daemon=True)
    redactor.start()
    end = writing_end(store, redactor)
    try:
        os.write(end, first)
        staged.write_bytes(other)
        os.replace(staged, store)
    finally:
        os.close(end)  # the end of the pipe: the redactor's read returns
        redactor.join(60)
    assert redacted == ["anything"]
    staged.write_bytes(first)
    os.replace(staged, store)
    assert redact_secrets("value-of-the-first value-of-another") == "FIRST_TOKEN OTHER_TOKEN"


def test_a_link_to_what_is_no_file_is_no_part_of_the_store_and_is_not_opened(
    store: Path, tmp_path: Path
) -> None:
    """A link in the place of ``api_keys.env`` that names a pipe names no file.  The store is
    what is sealed, for the redactor as for the reader of the keys, and nobody opens the
    pipe: the redactor of every tool result would wait there for a writer."""
    key_store.seal_plain(store.parent)
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    store.unlink()
    store.symlink_to(pipe)
    redactor = threading.Thread(target=redact_secrets, args=("anything",), daemon=True)
    redactor.start()
    redactor.join(10)
    waits = redactor.is_alive()
    with contextlib.suppress(OSError):  # a writer, for a redactor that waits for one
        os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
    redactor.join(10)
    assert not waits
    assert redact_secrets(f"key={KEY}") == "key=ANTHROPIC_API_KEY"
    assert key_store.read(store.parent) == STORE


def _redact_into(redacted: list[str]) -> None:
    """Add the redaction of a text to *redacted* (a thread's target): nothing if it raised."""
    redacted.append(redact_secrets("anything"))


def _redact_until(done: threading.Event, errors: list[BaseException]) -> None:
    """Redact a text until *done* is set; add what it raised, if anything, to *errors*."""
    try:
        while not done.is_set():
            redact_secrets("output")
    except BaseException as error:  # noqa: BLE001 — reported to the test
        errors.append(error)


def test_readers_at_once_forget_no_secret(store: Path) -> None:
    """Tool calls that find a new store at the same moment keep what each other has read: a
    reader that was slow to read does not put back only the keys known when it began."""
    keys = [f"rotated-fake-key-{number:04d}" for number in range(30)]
    done = threading.Event()
    errors: list[BaseException] = []
    readers: list[threading.Thread] = []
    try:
        for _ in range(4):
            reader = threading.Thread(target=_redact_until, args=(done, errors), daemon=True)
            reader.start()
            readers.append(reader)
        for key in keys:  # saved as the settings are: a new file replaces the store
            fresh = store.with_name("fresh")
            fresh.write_text(f"export ANTHROPIC_API_KEY={key}\n")
            fresh.replace(store)
            assert redact_secrets(key) == "ANTHROPIC_API_KEY"
    finally:
        done.set()
        for reader in readers:
            reader.join(30)
    assert errors == [] and not [reader for reader in readers if reader.is_alive()]
    assert [key for key in keys if redact_secrets(key) != "ANTHROPIC_API_KEY"] == []


def test_a_stream_holds_back_only_what_may_open_a_secret(store: Path) -> None:
    """Pieces are shown as they arrive, except an end that is the beginning of a secret:
    it waits for the next piece or the end of the command.  However the output is cut,
    what is shown adds up to the redaction of the whole."""
    store.write_text(
        STORE
        + "export PREFIX_KEY=abcd1234\n"
        "export LONGER_KEY=abcd1234-rest-of-it\n"
        "export TAIL_SECRET=xyz-ends-in-abcd\n"
    )
    shown: list[str] = []
    stream = StreamRedactor(shown.append)
    for piece in (
        "an ordinary line\n",
        "no newline at the end",
        f" key={KEY[:9]}",  # may open the key
        f"{KEY[9:]} next sk-",  # the key is whole; "sk-" may open it again
        "ip\n",  # it did not
        "p=abcd1234",  # a whole secret that the longer one begins with
        "-rest-of-it q=abcd1234",  # it became the longer one; the next may too
        " t=xyz-ends-in-abcd",  # it did not; a whole secret does not wait for its "abcd"
        " end sk-ant",  # waits for the end of the command
    ):
        stream.feed(piece)
    stream.flush()
    assert shown == [
        "an ordinary line\n",
        "no newline at the end",
        " key=",
        "ANTHROPIC_API_KEY next ",
        "sk-ip\n",
        "p=",
        "LONGER_KEY q=",
        "PREFIX_KEY t=TAIL_SECRET",
        " end ",
        "sk-ant",
    ]
    text = f"a={KEY} b=abcd1234-rest-of-it c=abcd1234 d=xyz-ends-in-abcd1234 sk-"
    for cut in range(len(text) + 1):
        shown.clear()
        stream = StreamRedactor(shown.append)
        stream.feed(text[:cut])
        stream.feed(text[cut:])
        stream.flush()
        assert "".join(shown) == redact_secrets(text), cut
    # A key saved while the command runs is replaced in the output that follows.
    shown.clear()
    stream = StreamRedactor(shown.append)
    stream.feed("before ")
    with store.open("a") as file:
        file.write(f"export LATER_TOKEN={LATER}\n")
    stream.feed(f"{LATER} after")
    stream.flush()
    assert shown == ["before ", "LATER_TOKEN after"]


def test_a_guests_stream_waits_for_the_guests_own_secrets_alone(
    store: Path, tmp_path: Path
) -> None:
    """The machine's key is replaced in a guest's output where it stands whole, and no end
    of that output waits for it: whether a guess was held back would tell the guest how the
    key begins, a character at a time.  The guest's own key is held back and replaced as
    the owner's is in the owner's run.  A value that the owner and the guest both keep
    outside a store goes by the name each of them gave it."""
    ada = user_context.UserContext("ada@example.com", tmp_path / "ada", tmp_path / "ada-home")
    ada.store.mkdir()
    guess = f"guess={KEY[:9]}"
    shown: list[str] = []
    with user_context.use(ada):
        stream = StreamRedactor(shown.append)
        stream.feed(guess)
        assert shown == [guess]
        assert redact_secrets(f"key={KEY}") == "key=ANTHROPIC_API_KEY"
        api_keys_env_path().write_text(f"export OPENAI_API_KEY={LATER}\n")
        stream.feed(f" own={LATER[:9]}")
        stream.feed(f"{LATER[9:]} {KEY} sk-ant")
        stream.flush()
    assert shown == [guess, " own=", "OPENAI_API_KEY ANTHROPIC_API_KEY sk-ant"]
    add_secrets({"B_TOKEN": "a-value-of-two-users"})
    with user_context.use(ada):
        add_secrets({"A_TOKEN": "a-value-of-two-users"})
        assert redact_secrets("a-value-of-two-users") == "A_TOKEN"
    assert redact_secrets("a-value-of-two-users") == "B_TOKEN"


def save_key() -> str:
    """Add a key to the key store, as a save from the Settings panel does mid-run."""
    with api_keys_env_path().open("a") as file:
        file.write(f"export LATER_TOKEN={LATER}\n")
    return "saved"


def fail_with_keys(shift: int) -> str:
    """Fail with a message longer than a result's cut that is copies of the key.

    Args:
        shift: How many characters stand before the first copy.
    """
    raise ValueError("x" * shift + " ".join([KEY] * 300))


def _refuse_exit_7(name: str, args: dict[str, Any]) -> Verdict:
    """Refuse ``Bash("exit 7")`` with a text that quotes the key, as a gate quotes a verifier."""
    if args.get("command") == "exit 7":
        return refuse(f"REFUSED: the verifier printed {KEY}")
    return ALLOW


def _bash(command: str, call_id: str, **arguments: Any) -> dict[str, Any]:
    arguments.update(command=command, description="run")
    return anthropic_server.tool_use_message("Bash", arguments, 1000, call_id)


def _result_sent(request: dict[str, Any]) -> str:
    """The tool result a request to the provider reports."""
    return str(request["messages"][-1]["content"][0]["content"])


def test_a_secret_a_tool_prints_is_neither_stored_nor_sent(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real agent run.  The events ``history.db`` stores and the requests the provider
    receives name the variable where a tool printed its value: in a result, in live
    output cut in two pieces, for a key saved mid-run, in a refusal that quotes one
    and in the error of a tool that failed, which is cut to its head and tail (two
    shifts, so that one of the cuts falls well inside a copy of the key).
    No command or tool argument holds a value, so no request may hold one anywhere.
    The first command runs as a job whose log is followed (the default timeout is above
    the detach grace), the second on a pipe read in pieces of ``_READ_CHARS``."""
    monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
    work = tmp_path / "work"
    work.mkdir()
    pad = _READ_CHARS - 6
    script = [
        _bash('cat "$KISS_HOME/api_keys.env"', "toolu_1"),
        anthropic_server.tool_use_message("save_key", {}, 1000, "toolu_2"),
        # One line the tool reads in two pieces: the first ends with 6 characters of the key.
        _bash(
            f'. "$KISS_HOME/api_keys.env"; printf "%{pad}s%s\\n" "" "$LATER_TOKEN"',
            "toolu_3",
            timeout_seconds=60,
        ),
        _bash("exit 7", "toolu_4"),
        anthropic_server.tool_use_message("fail_with_keys", {"shift": 0}, 1000, "toolu_5"),
        anthropic_server.tool_use_message("fail_with_keys", {"shift": 10}, 1000, "toolu_6"),
        anthropic_server.tool_use_message(
            "finish", {"success": True, "summary_in_html": "<p>done</p>"}, 1000, "toolu_7"
        ),
    ]
    # Streaming, so Bash output reaches the printer as history.db keeps it.
    printer = CapturePrinter(streaming=True)
    with anthropic_server.serve(script) as (url, requests):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        SorcarAgent("redaction").run(
            model_name=anthropic_server.MODEL,
            prompt_template="Print the key store, then finish.",
            tools=[save_key, fail_with_keys],
            tool_call_hook=_refuse_exit_7,
            work_dir=str(work),
            printer=printer,
            web_tools=False,
            use_memory=False,
            max_steps=8,
            max_budget=5.0,
            max_sub_sessions=1,
            verbose=False,
        )
    streamed = [e["content"] for e in printer.events if e["type"] == "bash_stream"]
    results = [e["content"] for e in printer.events if e["type"] == "tool_result"]
    steps = [r for r in requests if r.get("stream")]
    assert "".join(streamed[:-2]) == REDACTED_STORE
    assert streamed[-2:] == [" " * pad, "LATER_TOKEN\n"]
    assert results[0].startswith(REDACTED_STORE)
    assert "LATER_TOKEN\n" in results[2]
    assert "the verifier printed ANTHROPIC_API_KEY" in results[3]
    assert len(steps) == 7
    for failure in results[4:6]:
        assert failure.startswith("Failed to call fail_with_keys")
        assert "ANTHROPIC_API_KEY" in failure
        assert not [at for at in range(len(KEY) - 3) if KEY[at : at + 4] in failure]
    assert _result_sent(steps[1]).startswith(REDACTED_STORE)
    assert "LATER_TOKEN\n" in _result_sent(steps[3])
    assert "the verifier printed ANTHROPIC_API_KEY" in _result_sent(steps[4])
    for text in streamed + results + [json.dumps(step) for step in steps]:
        assert KEY not in text and LATER not in text


def test_output_read_from_a_job_log_is_redacted_across_two_reads(
    store: Path, tmp_path: Path
) -> None:
    """A command run as a job is shown from its growing log: a key the log holds only
    after two reads is shown by name, and the end held back when the command exits is
    shown then.  Unwatched, the command runs the same."""
    pieces: list[str] = []

    def on_piece(piece: str) -> None:
        pieces.append(piece)
        (tmp_path / "release").touch()

    # The wait is bounded well inside the call's 30 s: the command always ends by itself,
    # in the foreground, and leaves no job behind.
    command = f"printf 'k={KEY[:12]}'; {_wait_for('release')}; printf '{KEY[12:]}\\nend sk-ant'"
    watched = UsefulTools(stream_callback=on_piece, work_dir=str(tmp_path))
    try:
        out = watched.Bash(command, "split key", timeout_seconds=30, on_timeout="background")
    finally:
        (tmp_path / "release").touch()
    assert out == "k=ANTHROPIC_API_KEY\nend sk-ant"
    assert pieces == ["k=", "ANTHROPIC_API_KEY\nend ", "sk-ant"]
    unwatched = UsefulTools(work_dir=str(tmp_path))
    out = unwatched.Bash("printf 'k=sk-ant'", "end", timeout_seconds=30, on_timeout="background")
    assert out == "k=sk-ant"


def test_a_result_cut_to_its_budget_keeps_no_part_of_a_secret(store: Path, tmp_path: Path) -> None:
    """A result longer than its budget keeps its head and its tail.  The key is replaced
    before the cut, so neither end holds a part of it, which the agent's pass over the
    finished result would not recognise."""
    command = (
        '. "$KISS_HOME/api_keys.env"; '
        'for i in $(seq 300); do printf "%s " "$ANTHROPIC_API_KEY"; done'
    )
    out = UsefulTools(work_dir=str(tmp_path)).Bash(
        command, "many keys", timeout_seconds=30, max_output_chars=600
    )
    head, marker, tail = re.split(r"(\n\n\.\.\. \[truncated .*\] \.\.\.\n\n)", out)
    assert marker and head and tail and len(out) <= 600
    # A part of the key would bring lower-case letters, digits or hyphens.
    assert set(head + tail) <= set("ANTHROPIC_API_KEY ")


def _wait_for(marker: str) -> str:
    """A shell loop that waits for the file *marker*, for 10 s at most.

    A marker still absent then ends the command with status 3 before
    anything after the loop is printed, so a phase never advances without
    its acknowledgement.
    """
    return (
        f"i=0; while [ ! -e {marker} ] && [ $i -lt 200 ]; do sleep 0.05; i=$((i+1)); done; "
        f"[ -e {marker} ] || {{ echo 'no {marker}' >&2; exit 3; }}"
    )


@pytest.mark.slow
@pytest.mark.skipif(not is_docker_available(), reason="Docker daemon is not running")
def test_container_output_is_redacted_within_each_stream(store: Path) -> None:
    """stdout and stderr arrive interleaved: a key stdout prints around a stderr line is
    shown by name and the end held back is shown when the command ends.  After a Stop
    nothing is shown: neither the output still queued nor the end held back."""
    container = docker.from_env().containers.run(IMAGE, command="sleep infinity", detach=True)
    pieces: list[str] = []
    touched: list[int | None] = []
    stop = threading.Event()

    def release_at(piece: str) -> None:
        # Each part is printed once the one before it is shown: stdout's
        # head, then stderr's line, whatever the scheduling of the streams.
        # A marker never touched ends the command (``_wait_for``).
        pieces.append(piece)
        marker = "/tmp/stdout-shown" if piece == "k=" else "/tmp/stderr-shown"
        if piece == "k=" or "warning" in piece:
            touched.append(container.exec_run(["touch", marker]).exit_code)

    def stop_at(piece: str) -> None:
        pieces.append(piece)
        stop.set()
        time.sleep(0.5)  # the rest of the output queues up meanwhile

    try:
        with DockerManager(f"{ATTACH_PREFIX}{container.id}") as manager:
            manager.stream_callback = release_at
            manager.Bash(
                f"printf 'k={KEY[:12]}'; {_wait_for('/tmp/stdout-shown')}; "
                f"echo warning >&2; {_wait_for('/tmp/stderr-shown')}; "
                f"printf '{KEY[12:]}\\nend sk-ant'",
                "split key",
            )
            assert "".join(pieces) == "k=warning\nANTHROPIC_API_KEY\nend sk-ant"
            assert touched == [0, 0]
            pieces.clear()
            manager.stop_event = stop
            manager.stream_callback = stop_at
            manager.Bash("printf 'k=sk-ant'; yes x | head -c 2000000; sleep 30", "stopped")
            assert len(pieces) == 1 and pieces[0].startswith("k="), pieces
    finally:
        container.remove(force=True)

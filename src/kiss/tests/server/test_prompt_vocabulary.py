# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The composer completes the words and symbols of the prompts the user ran.

End to end: a real sqlite history in a temporary home, written through
persistence's own functions, and the daemon's real completion path
(``AgentServer._complete``, and the ``complete`` command with its
worker thread), whose ``completions`` and ``ghost`` events are what the
chat page receives.  Nothing is replaced: the background thread is held
at its entry with :class:`~kiss.tests.server.pause.Pause`, made to fail
by a database path that is a directory, and kept from starting by a
process limit of one; how much of a table it reads before it has the
first rows is counted by SQLite's own progress handler.

A request answers from the index in hand and the background thread
brings the index up to date, so what is offered follows the history a
moment later: a test asks again until it is offered what it expects
(:meth:`_Composer.offers`) and never waits a fixed time.

Every branch of ``prompt_vocabulary`` is reached.  One is not on every
host: where a process limit does not keep a thread from starting
(Windows, macOS, root), the test of that is skipped and the request's
``except RuntimeError`` stays unreached, since nothing but the limit
makes ``Thread.start`` fail without a test double.
"""

from __future__ import annotations

import random
import threading
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.server import access, prompt_vocabulary
from kiss.server.server import AgentServer
from kiss.tests.conftest import (
    nproc_limit_lowered_to_one,
    thread_start_can_be_starved,
    wait_for,
)
from kiss.tests.server.conftest import (
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.pause import Pause, any_call

_BUILD = prompt_vocabulary.PromptVocabulary._build.__code__
_BATCHES = prompt_vocabulary._batches.__code__


class _Composer:
    """A daemon asked for completions the way the chat page's composer asks."""

    def __init__(self) -> None:
        self.server: AgentServer
        self.events: list[dict[str, Any]]
        self.server, self.events = make_capturing_server()

    def _replies(self, query: str) -> dict[str, dict[str, Any]]:
        return {event["type"]: event for event in self.events if event.get("query") == query}

    def complete(
        self, query: str, content: str | None = None, chat_id: str = "",
    ) -> tuple[list[dict[str, str]], str]:
        """Return the completions and the ghost text of one request made on this thread.

        Args:
            query: The composer's text.
            content: The text of the editor's active file, if one is open.
            chat_id: The chat the composer belongs to, if it has tasks.
        """
        del self.events[:]
        self.server._complete_seq_latest[""] = 1
        self.server._complete(query, 1, snapshot_content=content, chat_id=chat_id)
        replies = self._replies(query)
        return replies["completions"]["completions"], replies["ghost"]["suggestion"]

    def ask(self, query: str) -> tuple[list[dict[str, str]], str]:
        """Return what the ``complete`` command's worker thread answers for *query*."""
        del self.events[:]
        self.server._cmd_complete({"type": "complete", "query": query})
        assert wait_for(lambda: len(self._replies(query)) == 2)
        replies = self._replies(query)
        return replies["completions"]["completions"], replies["ghost"]["suggestion"]

    def words(self, query: str) -> list[str]:
        """Return the vocabulary entries offered for *query*, in order."""
        return [item["text"] for item in self.complete(query)[0] if item["type"] == "word"]

    def offers(self, query: str, expected: list[str]) -> bool:
        """Ask for *query* until the vocabulary entries offered are *expected*; False if never."""
        return wait_for(lambda: self.words(query) == expected)


def _no_build_running() -> bool:
    return all(thread.name != "prompt-vocabulary" for thread in threading.enumerate())


class _ReadingWork:
    """How much SQLite had done for the reading thread each time it asked for more rows.

    Counted in steps of SQLite's virtual machine, not in time.  A
    ``matching`` of :class:`Pause` that never holds the thread: it is
    shown the locals of the reading when it starts, where it has the
    thread's connection count, and when it goes on after each batch.
    """

    def __init__(self) -> None:
        self._steps = 0
        self.by_batch: list[int] = []

    def _count(self) -> int:
        self._steps += 1
        return 0  # the statement goes on

    def __call__(self, reading: dict[str, Any]) -> bool:
        if "batch" in reading:
            self.by_batch.append(self._steps)
        else:
            reading["db"].set_progress_handler(self._count, 100)
        return False


def _word(text: str) -> dict[str, str]:
    return {"type": "word", "text": text}


@pytest.fixture
def composer(tmp_path: Path) -> Iterator[_Composer]:
    """A daemon on an empty history database of its own, with no reading under way."""
    # A thread that a request of an earlier test module started would
    # read this test's database before the test asks.
    assert wait_for(_no_build_running)
    saved = redirect_persistence(tmp_path)
    worker_alive = False
    try:
        composer = _Composer()
        try:
            yield composer
        finally:
            composer.server._stop_complete_worker()
            worker = composer.server._complete_worker
            worker_alive = worker is not None and worker.is_alive()
    finally:
        # A reading still going reads the database put back: it only reads,
        # and the next test's fixture waits for it before it redirects.
        quiet = wait_for(_no_build_running)
        restore_persistence(saved)
    assert quiet and not worker_alive, "a completion thread outlived the test"


def test_word_of_an_old_task_in_another_chat_completes(composer: _Composer) -> None:
    """A word of another chat's task is offered: in a chat with tasks, and in a new tab."""
    th._add_task("refactor the zebrafishTokenizer before the release")
    _, this_chat = th._add_task("an unrelated question")
    assert composer.offers("rename zebraf", ["zebrafishTokenizer"])
    offered = ([_word("zebrafishTokenizer")], "ishTokenizer")
    assert composer.complete("rename zebraf", chat_id=this_chat) == offered
    assert composer.ask("rename zebraf") == offered


def test_hyphenated_dotted_and_flag_symbols_complete(composer: _Composer) -> None:
    """A symbol completes as a whole; what extends only its last word comes after."""
    th._add_task("run check --full --read-only in kiss-web, see os.path.join in user_config.py")
    assert composer.offers("restart kiss-w", ["kiss-web"])
    assert composer.complete("restart kiss-w") == ([_word("kiss-web")], "eb")
    assert composer.complete("call os.pa") == ([_word("os.path.join"), _word("path")], "th.join")
    assert composer.complete("pass --read-o") == ([_word("--read-only")], "nly")
    assert composer.words("pass '--read-o") == ["--read-only"]  # a quote before it is not typed
    assert composer.words("edit user_c") == ["user_config", "user_config.py"]


def test_path_is_completed_one_segment_at_a_time(composer: _Composer) -> None:
    """A slash separates: each segment is an entry, the path as a whole is none."""
    th._add_task("open src/kiss/server/autocomplete.py and ~/.kiss/history.db")
    assert composer.offers("in src/kiss/ser", ["server"])
    assert composer.words("in other/auto") == ["autocomplete", "autocomplete.py"]
    assert composer.words("in sr") == ["src"]
    assert composer.words("in ~/.ki") == ["kiss"]


def test_what_counts_as_a_word_or_symbol(composer: _Composer) -> None:
    """Entries start with a letter, keep their case and are longer than what was typed."""
    th._add_task(
        "The server won't start: see server.py, v2026.11.21, 2026-11-28, 3rdParty, "
        + "Y" * 80 + " and " + "Z" * 81
    )
    assert composer.offers("fix the ser", ["server", "server.py"])
    assert composer.words("fix the server") == ["server.py"]
    assert composer.words("fix the server.") == []  # not in the middle of a word
    assert composer.words("fix the s") == []  # one typed character
    assert composer.words("fix the Ser") == []  # case-sensitive
    assert composer.words("tag v20") == ["v2026", "v2026.11.21"]
    assert composer.words("on 20") == []  # what begins with a digit is not an entry
    assert composer.words("the 3rd") == []
    assert composer.words("the rdP") == []  # nor is the rest of it
    assert composer.words("line YY") == ["Y" * 80]  # the longest entry kept
    assert composer.words("line ZZ") == []  # one character more: a pasted blob
    # Only the last 80 characters of a query are read.  What may go on from before them is not
    # completed, whatever it is; a last word of it is, and so is all that begins after them.
    assert composer.words("so can'" + "Y" * 79) == []
    assert composer.words("so can1'" + "Y" * 79) == []
    assert composer.words("in " + "Y" * 79 + ".ser") == ["server", "server.py"]
    assert composer.words("in " + "Y" * 79 + " server.p") == ["server.py"]
    assert composer.words("in " + "Z" * 81 + " " + "Y" * 79) == ["Y" * 80]
    # What is typed begins where an entry would: a doubled joiner or apostrophe separates,
    # and a symbol goes on from its first word that does not begin with a digit.
    assert composer.words("diff main..server.p") == ["server.py"]
    assert composer.words("the so-called--server.p") == ["server.py"]
    assert composer.words("it isn''ser") == ["server", "server.py"]
    assert composer.words("in 2026-11-28-server.p") == ["server.py"]


def test_word_with_inner_apostrophes_is_offered_whole(composer: _Composer) -> None:
    """An apostrophe between two characters of a word, straight or typographic, belongs to it."""
    th._add_task(
        "It doesn't matter: the user's rock'n'roll and it’s 'quotedMarker' in the kiss-web's log"
    )
    assert composer.offers("it doe", ["doesn't"])
    assert composer.complete("it doe") == ([_word("doesn't")], "sn't")
    assert composer.words("the use") == ["user's"]
    assert composer.words("so it") == ["it’s"]
    assert composer.words("play rock'n") == ["rock'n'roll"]  # typed up to an inner apostrophe
    assert composer.words("it doesn'") == []  # an apostrophe typed last: not in a word
    assert composer.words("the quotedM") == ["quotedMarker"]  # quotes around a word are not its
    assert composer.words("the 'quotedM") == ["quotedMarker"]
    assert composer.words("the kiss-w") == ["kiss-web's"]  # the last word of a symbol holds one
    assert composer.words("the we") == ["web's"]


def test_long_run_of_apostrophes_in_a_prompt_is_read_once(composer: _Composer) -> None:
    """Letters joined by apostrophes cost time in proportion to their number.

    The symbol pattern used to start again after every apostrophe and
    read the rest of the run each time: the 100,001 characters of this
    prompt took 42 s, with the daemon's other threads waiting for the
    interpreter.  Read once, they take a hundredth of a second.

    The time is the processor's, of this whole process, and the test
    takes it itself: the deadline of a wait does not pass for a thread
    that waits for the interpreter, and a busy machine adds nothing.
    """
    th._add_task("tune the ocelotScheduler " + "a'" * 50_000 + "a")
    started = time.process_time()
    assert composer.offers("the ocel", ["ocelotScheduler"])
    assert time.process_time() - started < 5


def test_words_of_every_script_are_offered_whole(composer: _Composer) -> None:
    """A word is letters of any script, with the marks and joiners written inside it."""
    decomposed = "re\u0301sume\u0301"  # each accent a combining mark of its own
    persian = "می\u200cخواهم"  # a zero-width non-joiner inside the word
    th._add_task(
        f"naïveBayes au café, Größe der 数据库, বাংলা লেখা, हिन्दी, {persian}, ไทยแลนด์, {decomposed}"
        ", ٣عربي and Ⅷfold"
    )
    assert composer.offers("use naï", ["naïveBayes"])
    assert composer.words("au ca") == ["café"]
    assert composer.words("die Grö") == ["Größe"]
    assert composer.words("the 数据") == ["数据库"]
    assert composer.words("in বা") == ["বাংলা"]
    assert composer.words("in বাং") == ["বাংলা"]  # typed up to a mark
    assert composer.words("in লে") == ["লেখা"]
    assert composer.words("in हिन्") == ["हिन्दी"]
    assert composer.words("in می") == [persian]
    assert composer.words("in ไทยแลนด") == ["ไทยแลนด์"]  # the entry ends in a mark
    assert composer.words("my re") == [decomposed]
    assert composer.words("my re\u0301s") == [decomposed]
    assert composer.words("the ٣ع") == []  # a decimal digit of any script begins no entry
    assert composer.words("the عر") == []
    assert composer.words("the Ⅷf") == ["Ⅷfold"]  # any other numeral is a letter


def test_subagent_prompts_are_left_out(composer: _Composer) -> None:
    """Only rows without a parent count, a NULL parent (another tool's row) included."""
    first, chat = th._add_task("survey the quokkaAlpha colony")
    other_tool, _ = th._add_task("count the quokkaBeta colony")
    th._get_db().execute(
        "UPDATE task_history SET parent_task_id = NULL WHERE id = ?", (other_tool,),
    )
    th._add_task("map the quokkaGamma colony")
    th._add_task("inspect the quokkaHidden burrow", chat, {"parent_task_id": first})
    assert composer.offers("about quokk", ["quokkaAlpha", "quokkaBeta", "quokkaGamma"])
    assert composer.words("the burr") == []


def test_messages_typed_into_running_tasks_count_while_the_input_history_keeps_them(
    composer: _Composer,
) -> None:
    """They count past the first batch of rows read, and go with their row.

    The input history keeps the newest ``_MAX_STEER_INPUTS`` distinct
    messages: the entries of an older one are no longer offered, those
    of a task's prompt always are.
    """
    th._add_task("keep the wombatBurrow tidy")
    for number in range(300):
        th._record_steer_input(f"also bump wombatVersion{number:03d}")
    assert composer.offers(
        "bump wombatVersion29", [f"wombatVersion29{digit}" for digit in range(10)],
    )
    for number in range(th._MAX_STEER_INPUTS):
        th._record_steer_input(f"then trim koalaBranch{number:04d}")
    assert composer.offers("bump wombatV", [])
    newest = [f"koalaBranch099{digit}" for digit in range(10)]
    assert composer.words("trim koalaBranch099") == newest
    assert composer.words("the wombatB") == ["wombatBurrow"]


def _typed_by(
    vocabulary: prompt_vocabulary.PromptVocabulary, user: str, prefix: str,
) -> list[str]:
    """The entries of the rows *user* typed that extend *prefix*, as *vocabulary* has them."""
    snapshot = vocabulary.current(("AND user = ? ", [user]))
    return snapshot.extending(prefix, 20) if snapshot else []


def test_messages_that_change_hands_below_the_newest_are_told(composer: _Composer) -> None:
    """A message is its last typist's, also when a user gets one for each they lose.

    A repeated message keeps its row: the user's rows are as many as
    before and the newest of them is the same one.
    """
    ann, bob = "ann@example.org", "bob@example.org"
    th._record_steer_input("pat the lemurSkip", ann)
    th._record_steer_input("pat the lemurStart", bob)
    th._record_steer_input("pat the lemurStay", ann)
    anns = prompt_vocabulary.PromptVocabulary()
    assert wait_for(lambda: _typed_by(anns, ann, "lemur") == ["lemurSkip", "lemurStay"])
    assert wait_for(_no_build_running)
    th._record_steer_input("pat the lemurSkip", bob)
    th._record_steer_input("pat the lemurStart", ann)
    assert wait_for(lambda: _typed_by(anns, ann, "lemur") == ["lemurStart", "lemurStay"])
    th._record_steer_input("pat the lemurStroll", ann)  # a row added after the exchange
    assert wait_for(
        lambda: _typed_by(anns, ann, "lemur") == ["lemurStart", "lemurStay", "lemurStroll"],
    )


def test_a_user_has_one_index_however_often_they_ask(
    composer: _Composer, tmp_path: Path,
) -> None:
    """The index is made at a user's first request; the requests after it make none."""
    made: list[object] = []

    def note(index: dict[str, Any]) -> bool:
        made.append(index["self"])
        return False

    guest = access.Viewer(f"{tmp_path.name}@example.org", False)
    with Pause(prompt_vocabulary.PromptVocabulary.__init__.__code__, note):
        for _ in range(3):
            assert prompt_vocabulary.vocabulary_matches("the lem", 20) == []
        owners = len(made)  # none when a request of an earlier test made the owner's
        for _ in range(3):
            assert prompt_vocabulary.vocabulary_matches("the lem", 20, guest) == []
    assert owners <= 1 and len(made) == owners + 1


def test_history_of_more_distinct_words_than_a_reading_remembers_is_indexed_whole(
    composer: _Composer,
) -> None:
    """The words read once no more stretches of text are remembered are entries all the same."""
    th._add_task(" ".join(f"emu{number:05d}" for number in range(prompt_vocabulary._REMEMBERED)))
    th._add_task("then feed the cassowaryChick, and the cassowaryHen twice: cassowaryHen")
    assert composer.offers("the cassow", ["cassowaryChick", "cassowaryHen"])
    assert composer.words("an emu6553") == [f"emu6553{digit}" for digit in range(6)]


def test_long_history_is_handed_over_a_batch_at_a_time_in_any_order(composer: _Composer) -> None:
    """The reading thread has its first rows once those are read, not the whole table.

    The statement used to sort its rows, so every prompt of the history
    was read under one hold of the database's read lock before the
    first was handed over (126 ms at 47 MB of prompts), and this
    process's writers waited that long.  Of four batches of rows, the
    first is now in hand after a quarter of the reading's work.

    Unsorted, the rows come as SQLite finds them: another tool's row (a
    NULL parent) before this product's, whatever its rowid.  It is the
    newest row here, and a later reading that finds nothing new must
    still know it for the newest and not read the table again.
    """
    for number in range(4 * prompt_vocabulary._BATCH_ROWS - 1):
        th._add_task(f"feed the heron{number:04d}")
    other_tool, _ = th._add_task("weigh the heronOfAnotherTool")
    th._get_db().execute(
        "UPDATE task_history SET parent_task_id = NULL WHERE id = ?", (other_tool,),
    )
    work = _ReadingWork()
    with Pause(_BATCHES, work):
        assert composer.offers("the heron000", [f"heron000{digit}" for digit in range(10)])
        assert 2 * work.by_batch[0] < work.by_batch[-1]
        assert wait_for(_no_build_running)
        batches = len(work.by_batch)
        th._record_model_usage("a-model")  # a write that adds no prompt
        assert composer.words("the heronOf") == ["heronOfAnotherTool"]
        assert wait_for(_no_build_running)
    assert len(work.by_batch) == batches


def test_request_never_reads_the_history_itself(composer: _Composer) -> None:
    """A request answers from the index in hand; counting and reading are the thread's.

    That holds for the first request, for one after a new prompt and for
    one after a write that adds no prompt: each only wakes the thread.
    """
    th._add_task("tune the ocelotScheduler")
    with Pause(_BUILD, any_call) as build:
        assert composer.words("the ocel") == []  # no index yet
        assert build.paused.wait(10)
        assert composer.words("the ocel") == []
    assert composer.offers("the ocel", ["ocelotScheduler"])
    assert wait_for(_no_build_running)
    with Pause(_BUILD, any_call) as build:
        th._add_task("tune the ocelotDispatcher too")
        assert composer.words("the ocel") == ["ocelotScheduler"]
        assert build.paused.wait(10)
    assert composer.offers("the ocel", ["ocelotDispatcher", "ocelotScheduler"])
    assert wait_for(_no_build_running)
    with Pause(_BUILD, any_call) as build:
        th._record_model_usage("a-model")
        assert composer.words("the ocel") == ["ocelotDispatcher", "ocelotScheduler"]
        assert build.paused.wait(10)


def test_thread_that_cannot_start_leaves_the_request_answered_and_is_started_by_the_next(
    composer: _Composer,
) -> None:
    """Without a thread to wake, a request still answers from the index in hand."""
    if not thread_start_can_be_starved():
        pytest.skip("RLIMIT_NPROC cannot starve Thread.start on this host")
    th._add_task("tune the ocelotScheduler")
    assert composer.offers("the ocel", ["ocelotScheduler"])
    assert wait_for(_no_build_running)
    th._add_task("tune the ocelotDispatcher too")
    with nproc_limit_lowered_to_one():
        assert composer.words("the ocel") == ["ocelotScheduler"]
        assert _no_build_running()
    assert composer.offers("the ocel", ["ocelotDispatcher", "ocelotScheduler"])


def test_task_added_after_the_index_was_built_is_offered_a_moment_later(
    composer: _Composer,
) -> None:
    """A task another thread commits is offered once the background thread has read it.

    Any request has it read, one with nothing to complete included.
    """
    th._add_task("tune the ocelotScheduler")
    assert wait_for(lambda: composer.ask("the ocel")[0] == [_word("ocelotScheduler")])
    th._add_task("tune the ocelotDispatcher too")
    both = [_word("ocelotDispatcher"), _word("ocelotScheduler")]
    assert wait_for(lambda: composer.ask("the ocel")[0] == both)
    th._add_task("tune the ocelotBalancer as well")
    assert composer.words("so, ") == []
    assert wait_for(_no_build_running)
    assert composer.words("the ocel") == ["ocelotBalancer", "ocelotDispatcher", "ocelotScheduler"]


def test_deleted_task_stops_being_offered(composer: _Composer) -> None:
    """A deleted task's words go, also when a new task takes the deleted row's rowid."""
    oldest, _ = th._add_task("cache the narwhalIndex entries")
    th._add_task("flush the shared entries")
    newest, _ = th._add_task("warm the narwhalBuffer entries")
    assert composer.offers("see narwh", ["narwhalBuffer", "narwhalIndex"])
    rowid = "SELECT rowid FROM task_history WHERE id = ?"
    deleted_rowid = th._get_db().execute(rowid, (newest,)).fetchone()[0]
    th._delete_task(newest)
    replacement, _ = th._add_task("trim the narwhalQueue entries")
    assert th._get_db().execute(rowid, (replacement,)).fetchone()[0] == deleted_rowid
    assert composer.offers("see narwh", ["narwhalIndex", "narwhalQueue"])
    th._delete_task(oldest)
    assert composer.offers("see narwh", ["narwhalQueue"])
    assert composer.words("the entr") == ["entries"]


def test_more_frequent_entries_come_first_under_the_existing_cap(composer: _Composer) -> None:
    """Entries rank by the number of prompts holding them, after the earlier sources."""
    th._add_task("ship the platform with planA")
    assert composer.offers("our pla", ["planA", "platform"])
    th._add_task("test the platform with planA and planB")
    assert composer.offers("our pla", ["planA", "platform", "planB"])
    th._add_task("the platform again, planB then planC planC planC")
    assert composer.offers("our pla", ["platform", "planA", "planB", "planC"])
    assert composer.complete("our pla", content="planB = planetarium\n") == (
        [
            {"type": "identifier", "text": "planetarium"},
            {"type": "identifier", "text": "planB"},
            _word("platform"),
            _word("planA"),
            _word("planC"),
        ],
        "netarium",
    )
    th._add_task(" ".join(f"capybara{number:02d}" for number in range(30)))
    assert composer.offers("some capy", [f"capybara{number:02d}" for number in range(20)])
    assert composer.complete("some capy")[0] == [
        _word(f"capybara{number:02d}") for number in range(20)
    ]


def test_index_merged_prompt_by_prompt_ranks_like_the_whole_history(composer: _Composer) -> None:
    """Entries merged in as prompts come and go rank as a count of the whole history would."""
    choice = random.Random(7)
    pool = [f"yak{first}{second}{third}" for first in "abc" for second in "xyz" for third in "0123"]
    prompts: dict[str, list[str]] = {}
    for number in range(45):
        words = choice.sample(pool, choice.randint(1, 6))
        prompts[th._add_task(" ".join(words))[0]] = words
        if number % 9 == 8:
            gone = choice.choice(sorted(prompts))
            del prompts[gone]
            th._delete_task(gone)
        if number % 2:
            composer.words("a ya")  # a request: the thread merges what came since the last
    counts = Counter(word for words in prompts.values() for word in words)
    for prefix in ("yak", "yaka", "yakbz", "yakcx1"):
        longer = [word for word in counts if word.startswith(prefix) and word != prefix]
        assert composer.offers(f"a {prefix}", sorted(longer, key=lambda w: (-counts[w], w))[:20])


def test_another_database_brings_its_own_words(composer: _Composer, tmp_path: Path) -> None:
    """A swapped history database is indexed anew; its words are never the other one's.

    The worker thread asks before the swap and after the swap back, and
    not in between: its connection, and all it knows of the database's
    state, are the same both times, and the thread is woken all the same.
    """
    th._add_task("feed the alpacaOnly herd")
    assert wait_for(lambda: composer.ask("the alp")[0] == [_word("alpacaOnly")])
    assert wait_for(_no_build_running)
    saved = redirect_persistence(tmp_path / "other")
    th._add_task("feed the alpineOnly herd")
    with Pause(_BUILD, any_call) as build:
        assert composer.words("the alp") == []
        assert build.paused.wait(10)
    assert composer.offers("the alp", ["alpineOnly"])
    assert wait_for(_no_build_running)
    restore_persistence(saved)
    with Pause(_BUILD, any_call) as build:
        assert composer.ask("the alp")[0] == []
        assert build.paused.wait(10)
    assert wait_for(lambda: composer.ask("the alp")[0] == [_word("alpacaOnly")])
    assert composer.words("the alp") == ["alpacaOnly"]


def test_failed_reading_is_tried_again_by_a_later_request(
    composer: _Composer, tmp_path: Path,
) -> None:
    """A thread that cannot open the database leaves the next request to start another.

    The request made while it fails and the next one see the same
    database state: only the failure makes the second wake a thread.
    """
    th._add_task("feed the giraffeMarker")
    assert composer.offers("see giraf", ["giraffeMarker"])
    assert wait_for(_no_build_running)
    th._add_task("feed the giraffeCalf too")
    database = th._DB_PATH
    with Pause(_BUILD, any_call) as build:
        assert composer.words("see giraf") == ["giraffeMarker"]
        assert build.paused.wait(10)
        th._DB_PATH = tmp_path  # a directory: sqlite cannot open it
    try:
        assert wait_for(_no_build_running)
    finally:
        th._DB_PATH = database
    assert composer.offers("see giraf", ["giraffeCalf", "giraffeMarker"])


def test_unreadable_database_gives_no_entries(composer: _Composer, tmp_path: Path) -> None:
    """The vocabulary answers with nothing instead of raising into the other sources.

    Asked directly: ``_complete`` reads the matching tasks first, which
    raises for a database that cannot be opened at all.
    """
    th._add_task("feed the giraffeMarker")
    assert composer.offers("see giraf", ["giraffeMarker"])
    database = th._DB_PATH
    th._DB_PATH = tmp_path  # a directory: sqlite cannot open it
    try:
        assert prompt_vocabulary.vocabulary_matches("see giraf", 20) == []
    finally:
        th._DB_PATH = database
    assert composer.words("see giraf") == ["giraffeMarker"]


def _keep_completing(done: threading.Event, failures: list[BaseException]) -> None:
    """Ask for the llamas until *done*, then until all are offered; record what goes wrong."""
    try:
        mine = _Composer()
        while not done.is_set():
            assert set(mine.words("the lla")) <= {f"llama{n:02d}" for n in range(40)}
        assert mine.offers("the lla", [f"llama{n:02d}" for n in range(20)])
    except BaseException as exc:
        failures.append(exc)
    finally:
        th._close_thread_db()


def test_requests_on_several_threads_come_to_see_every_committed_task(
    composer: _Composer,
) -> None:
    """Concurrent requests never fail, and every thread is offered all of it in the end."""
    failures: list[BaseException] = []
    done = threading.Event()
    readers = [
        threading.Thread(target=_keep_completing, args=(done, failures), daemon=True)
        for _ in range(4)
    ]
    try:
        for reader in readers:
            reader.start()
        for number in range(40):
            th._add_task(f"groom the llama{number:02d}")
    finally:
        done.set()
        deadline = time.monotonic() + 60
        for reader in readers:
            if reader.ident is not None:
                reader.join(max(0.0, deadline - time.monotonic()))
    assert not any(reader.is_alive() for reader in readers)
    assert failures == []

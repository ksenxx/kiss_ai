# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the ``/revise_and_review_paper`` SEA.

The tests exercise the real module: the methods the SEA contract reads,
the slash-command resolution, the task builders as the fan-out guard
classifies them, ``loop_status`` on review files written to disk, and a
``ChatSorcarAgent`` running with the SEA's configuration against the
scripted local chat-completions server.  No mocks: the tool results the
scripted model receives come from the real tools.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kiss.agents.seas.base.base_sea import BaseSea
from kiss.agents.seas.review_paper import review_paper_sea
from kiss.agents.seas.revise_and_review_paper import revise_and_review_paper_sea as sea
from kiss.agents.seas.revise_and_review_paper.revise_and_review_paper_sea import (
    ReviseAndReviewPaperSea,
)
from kiss.agents.seas.write_paper import write_paper_sea
from kiss.agents.sorcar import fanout_guard, sea_commands
from kiss.agents.sorcar.agent_dispatch import (
    DEFAULT_AGENT_PATH,
    DEFAULT_DISPATCH_TIMEOUT_SECONDS,
    resolve_timeout,
)
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.sea_apply import apply_sea
from kiss.agents.sorcar.sea_settings import resolve_settings
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.tests.agents.seas.conftest import registered
from kiss.tests.agents.seas.sea_contract import assert_appending_sea_run, assert_no_removed_getters
from kiss.tests.agents.sorcar.local_model_server import (
    finish_body,
    tool_call_body,
)

_REVIEW_HEAD = """\
Summary
The paper presents Hydra-KV, a log-structured store.

Strengths
Clear design.

Weaknesses
No YCSB numbers.

Detailed review
Section 4 lacks a baseline.
"""


def _review(tmp_path: Path, name: str, tail: str) -> Path:
    """Write a review with the shared head and *tail* as its score block; return its path."""
    path = tmp_path / name
    path.write_text(_REVIEW_HEAD + tail, encoding="utf-8")
    return path


def test_sea_methods_follow_the_user_contract() -> None:
    """The SEA appends the coordinator rules, offers three tools and keeps the caller's model."""
    agent = ReviseAndReviewPaperSea()
    assert agent.system_prompt("ASSEMBLED") == "ASSEMBLED\n\n" + sea.SYSTEM_PROMPT
    prompt = sea.SYSTEM_PROMPT
    assert sea.WRITE_PAPER_SEA in prompt and sea.REVIEW_PAPER_SEA in prompt
    assert Path(sea.WRITE_PAPER_SEA) == Path(write_paper_sea.__file__).resolve()
    assert Path(sea.REVIEW_PAPER_SEA) == Path(review_paper_sea.__file__).resolve()
    assert f'timeout="{sea.WRITER_TIMEOUT_SECONDS}"' in prompt
    assert f'timeout="{sea.REVIEWER_TIMEOUT_SECONDS}"' in prompt
    assert 'use_memory="false"' in prompt and "Never pass `chat_id`" in prompt
    assert "`writer_task(" in prompt and "`reviewer_task(" in prompt and "`loop_status(" in prompt
    assert "ask the user once with `ask_user_question`" in prompt
    # The staged PDFs, the review notes and the progress file are in the coordinator's
    # scratch dir, which the prompt introduces once; nothing goes to a tmp folder.
    assert prompt.count("Scratch dir of Task Settings") == 1
    for phrase in (
        "1. copy the built PDF alone to `<scratch dir>/revise_review/round-<N>/<stem>.pdf` (the\n"
        "   Scratch dir of Task Settings);",
        "2. delete earlier review notes under `<scratch dir>/` (`PAPER-NOTES.md`,",
        "Update `<scratch dir>/PROGRESS.md`\neach round. Git add the paper directory",
    ):
        assert phrase in prompt, phrase
    # (The paths of the two SEAs are this checkout's, which may itself be in one.)
    told = prompt.replace(sea.WRITE_PAPER_SEA, "").replace(sea.REVIEW_PAPER_SEA, "")
    assert "tmp" not in told and "tmp" not in sea._WRITER_RULES
    names = [t.__name__ for t in agent.tools([print])]
    assert names == ["print", "writer_task", "reviewer_task", "loop_status"]
    assert agent.settings({}) == {
        "auto_classify": False,
        "tool_profile": "full",
        "timeout": sea.DISPATCH_TIMEOUT_SECONDS,
    }
    # Web tools are no longer forced off: the base's choice passes through,
    # and so does the caller's model, which the daemon-side loader leaves alone.
    assert agent.settings({"model": "m", "use_web_tools": True}) == {
        "model": "m",
        "use_web_tools": True,
        **agent.settings({}),
    }
    cmd: dict[str, Any] = {"seaPath": sea.__file__, "model": "m"}
    assert apply_sea(cmd) == {"classifyTasks", "prompt", "toolProfile"}
    assert cmd["model"] == "m"
    assert sea.DISPATCH_TIMEOUT_SECONDS == 86400
    # A plain ``BaseSea``: the resolved settings are these three keys and
    # nothing else; the deprecated getters are gone.
    assert type(agent).__bases__ == (BaseSea,)
    assert resolve_settings(agent.settings({})) == agent.settings({})
    assert sea_commands.base_settings([agent]) == agent.settings({})
    assert_no_removed_getters(sea)
    assert "strong accept" in agent.description()
    # One help sentence for every installation: ``sea docs`` prints it in the released pages.
    assert "(with experiments or ablations when the review asks" in agent.description()
    # The task text names the rounds as sub-agents, so the dispatcher lets the
    # coordinator run a writer of its own model family (same_model_conflict).
    shaped = agent.prompt("  Writing: a paper. Review: strict.  ")
    assert shaped.startswith("Writing: a paper. Review: strict.\n\nRun each writing round as a")
    assert sea.WRITE_PAPER_SEA in shaped and sea.REVIEW_PAPER_SEA in shaped
    assert fanout_guard.asks_for_sub_agents(shaped)
    assert not fanout_guard.asks_for_sub_agents("Writing: a paper. Review: strict.")
    assert fanout_guard.same_model_conflict(
        "claude-opus-5-5", "claude-opus-5-5", ["write the paper"], shaped, review=False) == ""


def test_dispatch_timeout_comes_from_the_settings_of_long_running_seas() -> None:
    """``resolve_timeout`` takes ``settings()["timeout"]`` when positive, else the default.

    The paper SEAs declare their own waits; a SEA without ``timeout``
    (the bundled ``sorcar`` SEA) gets :data:`DEFAULT_DISPATCH_TIMEOUT_SECONDS`.
    A malformed ``timeout`` is refused by ``resolve_settings`` (see
    ``tests/server/test_sea_settings_regressions.py``).
    """
    for command, seconds in [("revise_and_review_paper", 86400.0), ("write_paper", 21600.0),
                             ("review_paper", 7200.0)]:
        path = sea_commands.get_command(command)
        assert path is not None
        assert resolve_timeout(None, sea_commands.sea_settings(path)) == seconds, command
    # ``sorcar`` is hidden (no ``/sorcar`` command): it is reached by path.
    assert sea_commands.get_command("sorcar") is None
    sorcar_settings = sea_commands.sea_settings(Path(DEFAULT_AGENT_PATH))
    assert "timeout" not in sorcar_settings
    assert resolve_timeout(None, sorcar_settings) == DEFAULT_DISPATCH_TIMEOUT_SECONDS == 3600.0


def test_writer_task_first_round_and_revision_rounds() -> None:
    """Round 1 writes from the instructions; later rounds answer the review and carry notes."""
    first = sea.writer_task("  Write for NeurIPS 2027 at /w/p/p.tex.\n", 1)
    assert first.startswith("You ARE the paper-writing agent. Writing round 1:")
    assert "Writing instructions from the user:\nWrite for NeurIPS 2027 at /w/p/p.tex.\n" in first
    assert "Notes from the loop coordinator" not in first
    assert "review at" not in first
    # The writer rules end the task; only the block of an installation's private
    # package follows them, where there is one (tested with that package).
    rules_end = "report what is left undone."
    assert first.endswith((rules_end + "\n\n" + sea._SEARCH_BLOCK).rstrip())
    assert first.count(rules_end) == 1
    assert "Do not run a review of your own" in first
    assert "say which in the paper." + sea._SEARCH_RULE + "\n" in first
    assert "ablation" in first
    # The longer report goes to a file the task names in the caller's scratch dir (the
    # agents' temp directory outside a task): the writer's own is deleted when it ends.
    report = "revise_review/writer-report-round<N>.md` on disk, not into the report:"
    assert f"goes to\n  `{kiss_tmp_dir().as_posix()}/{report}" in first
    assert "./tmp" not in first and "<paper dir>" not in first
    caller = ChatSorcarAgent("revise-review-test")
    caller._last_task_id = "c" * 32
    with registered(caller, "revise-review-test"):
        in_task = sea.writer_task("Write for NeurIPS 2027 at /w/p/p.tex.", 1)
    assert f"goes to\n  `{kiss_tmp_dir().as_posix()}/{'c' * 32}/{report}" in in_task

    later = sea.writer_task(
        "Write for NeurIPS 2027.", 3, "/w/reports/p-round2-review.txt", " YCSB allowed. \n"
    )
    assert later.startswith("You ARE the paper-writing agent. Revision round 3: edit the paper")
    assert "answer the review at /w/reports/p-round2-review.txt" in later
    assert "Notes from the loop coordinator:\nYCSB allowed.\n" in later
    assert later.index("Writing instructions") < later.index("Notes from the loop")
    assert later.index("Notes from the loop") < later.index("Rules for this round:")
    # A writer task must keep the full toolset even under a reviewer parent: the fan-out
    # guard reads "edit" and "build" as implementation verbs.
    assert fanout_guard.is_implementation_task(first)
    assert fanout_guard.is_implementation_task(later)


def test_reviewer_task_is_fresh_and_keeps_the_write_tool() -> None:
    """The reviewer task names the staged copy only, forbids earlier notes, asks for the verdict."""
    text = sea.reviewer_task(
        " Review for ICLR 2027, cutoff June 2026. ",
        "/t/kiss-tmp/c1/revise_review/round-2/p.pdf",
        "/w/reports/p-round2-review.txt",
        2,
        word_limit=800,
    )
    assert text.startswith("You ARE the paper review agent. Review the paper at /t/kiss-tmp/c1/")
    assert "write the review to /w/reports/p-round2-review.txt (word_limit=800)" in text
    assert "Review instructions from the user:\nReview for ICLR 2027, cutoff June 2026.\n" in text
    assert "round 2 of a revision cycle; do not mention rounds" in text
    assert "Do not open any other file of the repository, any earlier review" in text
    notes = "/t/kiss-tmp/c1/revise_review/round-2/notes/"
    assert f"research log under {notes}, not under your scratch dir. Run unattended" in text
    assert "./tmp" not in text
    assert "do not ask the user questions" in text
    assert '"strong accept" only for a paper you would argue for at the meeting.' in text
    assert text.endswith(
        "Report back in at most 150 words: the output path, the word count, the score lines "
        "and the Recommendation line. The review text itself stays in the file; do not repeat it."
    )
    assert "Recommendation: <" + " | ".join(sea.VERDICTS) + ">" in text
    default = sea.reviewer_task("Review for ICLR.", "/w/r/1/p.pdf", "/w/reports/r1.txt", 1)
    assert f"(word_limit={sea.DEFAULT_WORD_LIMIT})" in default
    # The text reads as a review task, and its "write the review to" keeps the child on
    # the full tool profile so it can write the review file.
    assert fanout_guard.is_review_task(text)
    assert fanout_guard.is_implementation_task(text)


def test_loop_status_sorts_a_glob_by_the_round_suffix_and_reads_scores(tmp_path: Path) -> None:
    """A glob is ordered by the ``round<N>-review`` suffix (10 after 2, whatever the name has)."""
    _review(
        tmp_path, "p-round1-review.txt", "Rating: 5\nConfidence: 4\nRecommendation: Weak Reject\n"
    )
    _review(
        tmp_path,
        "p-round2-study-round2-review.txt",
        "Rating: 6\nConfidence: 4\nRecommendation: borderline accept\n",
    )
    _review(
        tmp_path,
        "p-round2-study-round10-review.txt",
        "Overall: 4 / 5\nConfidence: 5\nRecommendation: **Accept** (8) after the fixes\n",
    )
    report = sea.loop_status(str(tmp_path / "p-round*-review.txt"), max_rounds=6)
    assert report.splitlines() == [
        "round 1: weak reject (rank 2/6); scores: Rating: 5, Confidence: 4",
        "round 2: borderline (rank 3/6); scores: Rating: 6, Confidence: 4",
        "round 3: accept (rank 5/6); scores: Overall: 4, Confidence: 5",
        "CONTINUE: revise the paper for round 4.",
    ]


def test_loop_status_keeps_the_order_of_a_path_list_and_stops_at_strong_accept(
    tmp_path: Path,
) -> None:
    """Paths separated by commas or newlines keep the given order; strong accept ends the loop."""
    first = _review(tmp_path, "z-first.txt", "Rating: 6\nRecommendation: weak accept\n")
    second = _review(tmp_path, "a-second.txt", "Rating: 10\nRecommendation: Strong accept.\n")
    report = sea.loop_status(f"{first},\n{second}\n")
    assert report.splitlines() == [
        "round 1: weak accept (rank 4/6); scores: Rating: 6",
        "round 2: strong accept (rank 6/6); scores: Rating: 10",
        "STOP: the review says strong accept; the target is reached.",
    ]


def test_loop_status_stops_after_two_rounds_without_progress(tmp_path: Path) -> None:
    """Two rounds in a row that beat no earlier round on verdict, then scores, end the loop."""
    tails = [
        "Recommendation: weak reject\n",
        "Recommendation: accept\n",
        "Recommendation: accept\n",
    ]
    for n, tail in enumerate(tails, 1):
        _review(tmp_path, f"p-round{n}-review.txt", tail)
    pattern = str(tmp_path / "p-round*-review.txt")
    assert sea.loop_status(pattern).endswith("CONTINUE: revise the paper for round 4.")
    _review(tmp_path, "p-round4-review.txt", "Recommendation: weak accept\n")
    four = sea.loop_status(pattern)
    assert "STOP: the last two rounds raised neither the recommendation nor the scores" in four
    assert four.endswith("Report the best round.")
    # A dip and a recovery that does not beat the best round are no progress either.
    _review(tmp_path, "p-round3-review.txt", "Recommendation: reject\n")
    assert "STOP: the last two rounds raised neither" in sea.loop_status(pattern)


def test_loop_status_counts_rising_scores_as_progress_and_ignores_confidence(
    tmp_path: Path,
) -> None:
    """Same verdict with higher paper scores is progress; a higher confidence alone is not."""
    for n, (rating, confidence) in enumerate([(6, 2), (7, 2), (8, 2)], 1):
        tail = f"Rating: {rating}\nConfidence: {confidence}\nRecommendation: accept\n"
        _review(tmp_path, f"p-round{n}-review.txt", tail)
    pattern = str(tmp_path / "p-round*-review.txt")
    assert sea.loop_status(pattern).endswith("CONTINUE: revise the paper for round 4.")
    _review(tmp_path, "p-round4-review.txt", "Rating: 8\nConfidence: 5\nRecommendation: accept\n")
    _review(tmp_path, "p-round5-review.txt", "Rating: 8\nConfidence: 5\nRecommendation: accept\n")
    assert "STOP: the last two rounds raised neither" in sea.loop_status(pattern)


def test_loop_status_stops_at_the_round_cap(tmp_path: Path) -> None:
    """The round cap stops the loop even while the verdict is still rising."""
    _review(tmp_path, "p-round1-review.txt", "Recommendation: reject\n")
    _review(tmp_path, "p-round2-review.txt", "Recommendation: weak accept\n")
    report = sea.loop_status(str(tmp_path / "p-round*-review.txt"), max_rounds=2)
    assert report.endswith("STOP: 2 rounds reached the cap of 2.")


def test_loop_status_asks_for_an_override_when_a_verdict_is_unreadable(tmp_path: Path) -> None:
    """An empty last recommendation, a negated one and a look-alike word give CHECK lines.

    The verdict of an empty ``Recommendation:`` line is not read from the next line, nor
    from an earlier Recommendation line, and the CHECK line asks for every round at once.
    """
    _review(
        tmp_path,
        "p-round1-review.txt",
        "Recommendation: reject\nRating: 8\nConfidence: 3\nRecommendation: \naccept\n",
    )
    _review(
        tmp_path, "p-round2-review.txt", "Recommendation: not strong accept; reject\nRating: 7\n"
    )
    _review(tmp_path, "p-round3-review.txt", "Recommendation: unacceptable\n")
    _review(tmp_path, "p-round4-review.txt", "Recommendation: strong accept\n")
    pattern = str(tmp_path / "p-round*-review.txt")
    lines = sea.loop_status(pattern).splitlines()
    assert lines[0] == "round 1: no readable Recommendation line; scores: Rating: 8, Confidence: 3"
    assert lines[1] == "round 2: no readable Recommendation line; scores: Rating: 7"
    assert lines[2] == "round 3: no readable Recommendation line; scores: none found"
    assert lines[3] == "round 4: strong accept (rank 6/6); scores: none found"
    assert lines[4].startswith("CHECK: round 1, 2, 3 has no readable Recommendation line.")
    assert lines[4].endswith(
        "call loop_status again with all of them: "
        'overrides="1=<verdict>, 2=<verdict>, 3=<verdict>".'
    )
    # With the coordinator's readings the rounds count and the target is reached.
    forced = sea.loop_status(pattern, overrides="1=accept, 2 = Reject,3=weak reject")
    assert forced.splitlines()[0] == (
        "round 1: accept (rank 5/6) (verdict from overrides); scores: Rating: 8, Confidence: 3"
    )
    assert (
        forced.splitlines()[2]
        == "round 3: weak reject (rank 2/6) (verdict from overrides); scores: none found"
    )
    assert forced.endswith("STOP: the review says strong accept; the target is reached.")
    # Overridden rounds count towards the cap like any other round.
    three = ",".join(str(tmp_path / f"p-round{n}-review.txt") for n in range(1, 4))
    assert sea.loop_status(three, max_rounds=3, overrides="1=reject,2=reject,3=reject").endswith(
        "STOP: 3 rounds reached the cap of 3."
    )
    assert sea.loop_status(pattern, overrides="2=maybe") == (
        "error: override '2=maybe' is not <round>=<verdict> with a verdict among "
        + ", ".join(sea.VERDICTS)
    )
    assert sea.loop_status(pattern, overrides="two=accept").startswith(
        "error: override 'two=accept'"
    )


def test_loop_status_reports_missing_files_and_empty_input(tmp_path: Path) -> None:
    """A path that is not a file is reported at once; no matching files is a message, no crash."""
    present = _review(tmp_path, "p-round1-review.txt", "Recommendation: accept\n")
    assert sea.loop_status(str(present)).endswith("CONTINUE: revise the paper for round 2.")
    missing = tmp_path / "p-round2-review.txt"
    assert sea.loop_status(f"{present}\n{missing}") == (
        f"round 2: no such file: {missing}; fix the path and call loop_status again"
    )
    assert sea.loop_status(str(tmp_path / "nothing-*.txt")).startswith("no review files match")
    assert sea.loop_status("  ").startswith("no review files match")


def test_agent_gets_the_rules_and_the_tools_and_the_real_results(tmp_path: Path) -> None:
    """With the SEA's configuration the model sees the three tools, ``run_agent`` and real results.

    The scripted model builds a writer task, reads the loop status of one
    review on disk, and finishes.  The test checks the offered tools,
    that the default system prompt was kept and the coordinator rules
    appended, and that both tool results flowed back through the
    tool-result messages.
    """
    _review(tmp_path, "p-round1-review.txt", "Rating: 10\nRecommendation: strong accept\n")
    results = assert_appending_sea_run(
        ReviseAndReviewPaperSea(),
        "Writing: Write for ICLR 2027 at p.tex. Review: for ICLR 2027.",
        [
            tool_call_body(
                "writer_task",
                {"instructions": "Write for ICLR 2027 at p.tex.", "round_number": 1},
                prompt_tokens=500,
            ),
            tool_call_body(
                "loop_status", {"reviews": str(tmp_path / "p-round*-review.txt")}, prompt_tokens=600
            ),
            finish_body("<pre>STOP: strong accept after round 1</pre>", prompt_tokens=700),
        ],
        tmp_path,
        tools={"writer_task", "reviewer_task", "loop_status", "run_agent", "Bash", "finish"},
        system_prompt=sea.SYSTEM_PROMPT,
        anchors=("# Revise-and-review loop coordinator", sea.REVIEW_PAPER_SEA),
        summary="strong accept after round 1",
    )
    assert len(results) == 2, results
    assert results[0].startswith("You ARE the paper-writing agent. Writing round 1:")
    assert "round 1: strong accept (rank 6/6); scores: Rating: 10" in results[1]

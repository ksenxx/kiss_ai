# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the bundled ``/review_paper`` agent (``review_paper_sea``).

The reader tests run :func:`read_paper` on a small PDF written by hand
into ``tmp_path`` (three pages, margin line numbers like a conference
template, a table column) through the ``pdftotext`` installed on the
machine; they are skipped when poppler is absent, since the tool shells
out to it and there is no substitute.  The gate tests run
:func:`check_review` on real review files.  The agent-level test runs a
real :class:`ChatSorcarAgent` ReAct loop against the scripted local
chat-completions server configured as the daemon configures it from the
SEA's methods; the only replaced boundary is the LLM endpoint, and the
tools really run.

Branches not covered here: ``pdftotext`` exiting non-zero on a file that
``pdfinfo`` accepted, and its timeout; both need a corrupt PDF that
poppler half-reads, which no test double can produce faithfully.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest

from kiss.agents.seas.review_paper import review_paper_sea
from kiss.agents.seas.review_paper.review_paper_sea import ReviewPaperSea
from kiss.agents.seas.write_paper import write_paper_sea
from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.sea_settings import resolve_settings
from kiss.tests.agents.seas.conftest import gate
from kiss.tests.agents.seas.sea_contract import assert_appending_sea_run, assert_no_removed_getters
from kiss.tests.agents.sorcar.local_model_server import (
    finish_body,
    tool_call_body,
)

# read_paper converts a PDF with both Poppler tools: pdfinfo counts the pages.
POPPLER = bool(shutil.which("pdftotext") and shutil.which("pdfinfo"))

# Page one imitates a conference template: 24 margin line numbers in runs of 8 around
# the text, plus a short table column (500, 501, 502) that must survive.
_PAGE_ONE = (
    ["Under review at ICLR 2027"]
    + [f"{n:03d}" for n in range(0, 8)]
    + ["Abstract", "We measure it in real use over 329 tasks."]
    + [f"{n:03d}" for n in range(8, 16)]
    + ["Table 0", "500", "501", "502"]
    + [f"{n:03d}" for n in range(16, 24)]
)
# Page two has no margin numbers: its counting column (100, 101, 102) is data.
_PAGE_TWO = ["Table 1", "runs", "100", "101", "102", "42", "43", "300", "301", "end of table"]
_PAGE_THREE = ["Appendix", "Nothing else."]


def _pdf(pages: list[list[str]]) -> bytes:
    """Return a valid single-font PDF with one text line per list item on each page."""
    objects: list[bytes] = []
    kids = [f"{4 + 2 * i} 0 R" for i in range(len(pages))]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, lines in enumerate(pages):
        content = "BT /F1 12 Tf 14 TL 72 720 Td " + " ".join(f"({t}) Tj T*" for t in lines) + " ET"
        page = 4 + 2 * i
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page + 1} 0 R >>".encode()
        )
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream".encode())
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    out += trailer.encode()
    return bytes(out)


_SLOPPY_REVIEW = """\
Summary
The paper measures a writer/reviewer pairing on a two-month log --- 329 tasks. It is careful.

Strengths
- Real deployment data, 440K events, rather than a benchmark.

Weaknesses
- Table 3 has no spread; the paper would benefit from more baselines.

Detailed review
Overall, this paper is well-written. It delves into a \u201cnew\u201d protocol. It seems that
the numbers hold. The closest prior work is not
named. The closest prior work is not named.

Scores
Originality: 11/10. Off the scale.
Clarity of the writing: 6/10. Readable.
Value to the community: 0/10. None.
"""

_CLEAN_REVIEW = """\
Summary
The paper measures a two-model review protocol on the full event log of a two-month
deployment (329 tasks) and reports 1,115 substantiated reviewer findings. The data is
unusual and the audit of the protocol itself is the main contribution. I lean toward
acceptance once the confidence intervals in Table 3 are added.

Strengths:
- The log is complete: every tool call and per-step cost (Section 3, Table 1).
- The leak analysis (0.14% of reviewer calls) checks the protocol, not only the model.

Weaknesses:
- Table 3 reports medians of 3 runs without spread, so the 4% gap between rows 2 and
  4 may be noise; report the range or add runs.
- The finding taxonomy (Section 4.2) was labeled by one author; a second labeler and
  an agreement statistic would settle the 1,115 count.

Detailed review
Novelty. The closest prior work is Smith and Jones (USENIX ATC 2025), which measured a
reviewer model on a benchmark of 300 synthetic tasks, and Lee (ICSE 2024), which
red-teamed a single model. This paper adds a production log and a leak audit. """ + " ".join(
    f"I checked ratio {i} in Section 5.{i} against Table 2." for i in range(12)
) + """

Scores
Originality: 7/10. The leak audit has no counterpart in Smith and Jones.
Importance of the research question: 6/10. Review protocols run in every agent stack.
Support for the claims: 5/10. Table 3 has no spread.
Soundness of the experiments: 6/10. One deployment, one labeler.
Clarity of the writing: 8/10. Section 3 explains the log in one page.
Value to the community: 7/10. The log and the taxonomy are released.
Contextualization relative to prior work: 5/10. Lee (ICSE) is cited but not compared.
Rating: 6 (marginally above the acceptance threshold)
Confidence: 4
"""


def test_sea_methods_follow_the_user_contract() -> None:
    """The SEA appends the reviewing rules, offers the two tools, browses and fans out."""
    sea = ReviewPaperSea()
    assert sea.system_prompt("ASSEMBLED") == "ASSEMBLED\n\n" + review_paper_sea.SYSTEM_PROMPT
    prompt = review_paper_sea.SYSTEM_PROMPT
    assert "William Strunk Jr. and E. B. White" in prompt
    # The second-opinion pass runs only on a model the task names: no default model.
    assert "When the task names a second model, have it check" in prompt
    assert "gpt-" not in prompt and "With no second model, check on your own model" in prompt
    assert "Run the `check_review` tool with the word limit" in prompt
    assert "`read_paper`" in prompt and "`check_review`" in prompt
    assert "Judge the novelty" in prompt and "at least 20 distinct sources" in prompt
    assert "Em dashes: zero" in prompt
    # The ICLR 2027 alignment: the one-sentence statement and the causal evidence come
    # first and cap the rating; the appendix and artifact are checked; the venue's
    # 2027 form and the observed ratings calibrate the scores.
    assert "1. State the paper in one sentence" in prompt
    assert "2. Check the causal evidence for the central claim" in prompt
    assert "caps the rating at reject" in prompt and "## Calibration (ICLR 2027)" in prompt
    assert "Rating 1 Clear rejection, 2 Weak rejection, 3 Weak acceptance" in prompt
    assert "5. Read the appendix and the artifact" in prompt
    assert "Caps: no controlled comparison for the" in prompt
    assert "numbered questions" in prompt
    # The paperreview.ai process: a sanity check, API-backed related-work queries from
    # three perspectives, and the seven dimension scores under a Scores heading.
    assert "1. Sanity check: `read_paper` page 1." in prompt
    assert "api.semanticscholar.org/graph/v1/paper/search" in prompt
    assert "export.arxiv.org/api/query" in prompt
    assert "\n       Scores\n       Originality: N/10." in prompt
    assert all(f"       {d}: N/10." in prompt for d in review_paper_sea._DIMENSIONS)
    assert review_paper_sea._HEADINGS[-1] == "Scores"
    # The notes, the research log and the downloads are in the task's scratch dir, which
    # the prompt introduces once; nothing goes to a tmp folder of the work tree.
    assert prompt.count("Scratch dir of Task Settings") == 1
    for phrase in (
        "download a URL to `<scratch dir>/`,\nthe Scratch dir of Task Settings, first).",
        "Write\n   `<scratch dir>/PAPER-NOTES.md`: the one-sentence statement of item 1",
        "Write 6 to 9 queries in\n   `<scratch dir>/information-<paper stem>.md`: three",
        "download the PDF to the scratch dir (`curl -L",
        "4. Score the seven dimensions in `<scratch dir>/PAPER-NOTES.md`, 1 to 10 each",
    ):
        assert phrase in prompt, phrase
    assert "tmp" not in prompt
    assert [t.__name__ for t in sea.tools([print])] == ["print", "read_paper", "check_review"]
    # Browse, skip the classifier; a ``run_agent`` dispatch waits two hours.
    assert sea.settings({}) == {
        "use_web_tools": True,
        "auto_classify": False,
        "timeout": 2 * 3600,
    }
    # The caller's model and other base keys pass through.
    assert sea.settings({"model": "m", "use_memory": True}) == {
        "model": "m",
        "use_memory": True,
        **sea.settings({}),
    }
    assert sea_commands.base_settings([sea]) == resolve_settings(sea.settings({})) == (
        sea.settings({})
    )
    # The default system prompt is kept: ``system_prompt`` only appends to
    # it, and the module defines none of the removed getters, which
    # nothing would read.
    assert_no_removed_getters(review_paper_sea)
    # The paper's word gates are reused minus the one about draft talk (a review
    # is allowed to say "reviewer" and "submission").
    names = [gate[0] for gate in review_paper_sea._REVIEW_GATES]
    assert "draft and review talk" not in names
    assert names[: len(write_paper_sea._GATES) - 1] == [
        g[0] for g in write_paper_sea._GATES if g[0] != "draft and review talk"
    ]


@pytest.mark.skipif(not POPPLER, reason="poppler not installed")
def test_read_paper_pages_a_pdf_and_drops_margin_numbers(tmp_path: Path) -> None:
    """Pages come back one at a time with the template's line numbers gone and tables kept."""
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf([_PAGE_ONE, _PAGE_TWO, _PAGE_THREE]))
    whole = review_paper_sea.read_paper(str(pdf))
    assert whole.startswith(f"paper: {pdf} (3 pages)\n=== page 1 ===\n")
    assert "=== page 2 ===" in whole and "=== page 3 ===\nAppendix\nNothing else." in whole
    page_one = whole.split("=== page 2 ===")[0]
    assert "We measure it in real use over 329 tasks." in page_one
    # The three runs of eight continue one another (000-023): a chain of 24
    # margin numbers, dropped.  The table column 500-502 is its own short chain
    # and stays.
    bare = [line.strip() for line in page_one.splitlines() if line.strip().isdigit()]
    assert bare == ["500", "501", "502"], bare
    page_two = whole.split("=== page 2 ===")[1].split("=== page 3 ===")[0]
    # A page without margin numbers keeps every column, the counting run of
    # three (100-102) included.
    for value in ("100", "101", "102", "42", "43", "300", "301"):
        assert f"\n{value}\n" in page_two, page_two

    middle = review_paper_sea.read_paper(str(pdf), first_page=2, last_page=2)
    assert middle.count("=== page") == 1 and "=== page 2 ===" in middle
    assert "Abstract" not in middle and "Appendix" not in middle
    tail = review_paper_sea.read_paper(str(pdf), first_page=3, last_page=99)
    assert tail.count("=== page") == 1 and "Appendix" in tail
    beyond = review_paper_sea.read_paper(str(pdf), first_page=4)
    assert beyond == f"paper: {pdf} (3 pages)"
    # first_page below 1 is clamped to 1.
    assert review_paper_sea.read_paper(str(pdf), first_page=0, last_page=1).count("=== page") == 1


def test_read_paper_handles_text_files_missing_files_and_bad_pdfs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A .tex is one page as is; a missing file, a fake PDF and a missing poppler are errors."""
    tex = tmp_path / "paper.tex"
    tex.write_text("\\section{Intro}\nWe measure.", encoding="utf-8")
    assert review_paper_sea.read_paper(str(tex)) == (
        f"paper: {tex} (1 page)\n=== page 1 ===\n\\section{{Intro}}\nWe measure."
    )
    missing = tmp_path / "gone.pdf"
    assert review_paper_sea.read_paper(str(missing)) == f"error: no such file: {missing}"
    fake = tmp_path / "fake.pdf"
    fake.write_text("not a pdf", encoding="utf-8")
    if POPPLER:
        report = review_paper_sea.read_paper(str(fake))
        assert report.startswith(f"error: pdfinfo could not read {fake}")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert review_paper_sea.read_paper(str(fake)) == (
        "error: pdftotext not found: install poppler (brew install poppler)"
    )


def test_check_review_flags_the_sloppy_review(tmp_path: Path) -> None:
    """Every structure and word gate fires on the sloppy review with the right line numbers."""
    path = tmp_path / "review.txt"
    path.write_text(_SLOPPY_REVIEW, encoding="utf-8")
    report = review_paper_sea.check_review(str(path))
    assert gate(report, "words").startswith("words: ") and report.count("(under 700) PASS") == 1
    assert gate(report, "headings missing") == "headings missing: 0 (limit 0) PASS"
    assert "headings out of order" not in report
    assert gate(report, "summary sentences") == "summary sentences: 2 (2 to 3) PASS"
    assert gate(report, "strengths bullets") == "strengths bullets: 1 (at least 1) PASS"
    assert gate(report, "weaknesses bullets") == "weaknesses bullets: 1 (at least 1) PASS"
    assert gate(report, "detailed review words").endswith("(at least 100) FAIL")
    # 11/10 and 0/10 are out of range; four dimensions have no line at all.
    assert gate(report, "dimensions unscored") == (
        "dimensions unscored: 6 (limit 0) FAIL; one '<dimension>: N/10' line per "
        "dimension, N from 1 to 10"
    )
    assert "    Originality\n    Importance of the research question\n" in report
    assert "    Clarity of the writing\n" not in report
    assert gate(report, "years named").startswith("years named: 0 ")
    assert "CHECK; name the closest prior work with its year" in report
    # "more baselines" is boilerplate under its own gate, but it and "no spread" are
    # evidence words.
    assert gate(report, "evidence words") == (
        "evidence words: 2 (a rough proxy for the causal-evidence check) PASS; baselines, "
        "spread"
    )
    assert gate(report, "em dashes").startswith("em dashes: 1 (limit 0) FAIL")
    assert "    L2: ..." in report
    assert gate(report, "antithesis").startswith("antithesis: 1 (limit 5) PASS")
    assert gate(report, "slop vocabulary") == "slop vocabulary: 1 (limit 0) FAIL"
    assert "    L11: ...Overall, this paper is well-written. It delves into" in report
    assert gate(report, "markdown artifacts") == "markdown artifacts: 2 (limit 0) FAIL"
    boilerplate = gate(report, "reviewer boilerplate")
    assert boilerplate.startswith("reviewer boilerplate: 4 (limit 0) FAIL")
    assert "    L8: ...- Table 3 has no spread; the paper would benefit from" in report
    assert gate(report, "hedging").startswith("hedging: 1 (list only) CHECK")
    assert "It seems that" in report
    assert gate(report, "markdown headings") == (
        "markdown headings: 0 (limit 0) PASS; plain-text headings on their own line"
    )
    # The first copy is split across a hard line break; unwrapping finds it anyway,
    # and both copies are reported at the paragraph's first line.
    assert gate(report, "duplicated sentences") == "duplicated sentences: 1 (limit 0) FAIL"
    assert "    L11, L11: the closest prior work is not named." in report
    assert gate(report, "non-ASCII lines").startswith("non-ASCII lines: 1 (list only) CHECK")
    assert report.endswith("summary: 7 gate(s) failed"), report


def test_check_review_passes_a_clean_review_and_reports_structure_faults(tmp_path: Path) -> None:
    """A clean review fails nothing; a short limit, missing and disordered headings fail."""
    path = tmp_path / "review.txt"
    path.write_text(_CLEAN_REVIEW, encoding="utf-8")
    report = review_paper_sea.check_review(str(path))
    assert report.endswith("summary: 0 gate(s) failed"), report
    assert gate(report, "summary sentences") == "summary sentences: 3 (2 to 3) PASS"
    assert gate(report, "strengths bullets") == "strengths bullets: 2 (at least 1) PASS"
    assert gate(report, "dimensions unscored").startswith("dimensions unscored: 0 (limit 0) PASS")
    assert gate(report, "years named") == (
        "years named: 2 (a rough proxy for named prior work) PASS; 2024, 2025"
    )
    assert gate(report, "evidence words") == (
        "evidence words: 3 (a rough proxy for the causal-evidence check) PASS; agreement, "
        "confidence intervals, spread"
    )
    words = len(_CLEAN_REVIEW.split())
    assert gate(report, "words") == f"words: {words} (under 700) PASS"
    report = review_paper_sea.check_review(str(path), word_limit=words)
    assert gate(report, "words") == f"words: {words} (under {words}) FAIL"
    # A line the report quotes may itself say FAIL: it is no failed gate.
    path.write_text(_CLEAN_REVIEW + "A na\u00efve rerun printed FAIL; twice.\n", encoding="utf-8")
    report = review_paper_sea.check_review(str(path))
    assert "    L32: A na\u00efve rerun printed FAIL; twice." in report
    assert report.endswith("summary: 0 gate(s) failed"), report

    # Markdown headings are still recognized as headings (and flagged); a numbered
    # bullet counts; out-of-order and missing headings are reported.
    path.write_text(
        "## Weaknesses\n1. Table 2 lacks units; add them.\n\n**Strengths**\n* Real data.\n\n"
        "Detailed review:\nOne sentence only.\n",
        encoding="utf-8",
    )
    report = review_paper_sea.check_review(str(path))
    assert gate(report, "headings missing") == "headings missing: 2 (limit 0) FAIL"
    assert "    Summary\n    Scores\n" in report
    # A review that never says whether the claim has a baseline, an ablation or spread
    # is told to, as a CHECK (the proxy cannot know the paper).
    assert gate(report, "evidence words") == (
        "evidence words: 0 (a rough proxy for the causal-evidence check) CHECK; say whether "
        "the central claim has a controlled comparison, an ablation and spread"
    )
    assert "headings out of order: Strengths L4, Weaknesses L1, Detailed review L7 FAIL" in report
    assert "summary sentences" not in report and "dimensions unscored" not in report
    assert gate(report, "strengths bullets") == "strengths bullets: 1 (at least 1) PASS"
    assert gate(report, "weaknesses bullets") == "weaknesses bullets: 1 (at least 1) PASS"
    assert gate(report, "detailed review words") == "detailed review words: 3 (at least 100) FAIL"
    assert gate(report, "markdown headings").startswith("markdown headings: 1 (limit 0) FAIL")
    assert gate(report, "markdown artifacts").startswith("markdown artifacts: 1 (limit 0) FAIL")

    # An empty Summary and a Strengths list without bullets fail their gates; a
    # repeated heading does not start a new part.
    body = "Summary\nStrengths\nnone\nWeaknesses\n- x\nDetailed review\nSummary\n" + "w " * 100
    path.write_text(body, encoding="utf-8")
    report = review_paper_sea.check_review(str(path))
    assert gate(report, "summary sentences") == "summary sentences: 0 (2 to 3) FAIL"
    assert gate(report, "strengths bullets") == "strengths bullets: 0 (at least 1) FAIL"
    assert gate(report, "detailed review words") == (
        "detailed review words: 101 (at least 100) PASS"
    )
    # A paragraph hard-wrapped at every word is unwrapped in linear time, not quadratic.
    path.write_text(body.replace("w ", "w\n"), encoding="utf-8")
    assert gate(review_paper_sea.check_review(str(path)), "detailed review words") == (
        "detailed review words: 101 (at least 100) PASS"
    )
    path.write_text("Detailed review\n" + "w\n" * 50000, encoding="utf-8")
    started = time.thread_time()  # CPU time: a busy runner's stalls are not charged
    report = review_paper_sea.check_review(str(path))
    assert time.thread_time() - started < 5
    assert gate(report, "detailed review words") == (
        "detailed review words: 50000 (at least 100) PASS"
    )
    # Text before the first heading is ignored; parts that are absent have no gate line.
    path.write_text("Reviewer 2\nSummary\nA. B.\nStrengths\n- x\n", encoding="utf-8")
    report = review_paper_sea.check_review(str(path))
    assert gate(report, "headings missing") == "headings missing: 3 (limit 0) FAIL"
    assert "    Weaknesses\n    Detailed review\n    Scores\n" in report
    assert gate(report, "summary sentences") == "summary sentences: 2 (2 to 3) PASS"
    assert "weaknesses bullets" not in report and "detailed review words" not in report
    missing = tmp_path / "nope.txt"
    assert review_paper_sea.check_review(str(missing)) == f"no such file: {missing}"


def test_agent_gets_the_rules_and_the_tools_and_the_real_reports(tmp_path: Path) -> None:
    """With the SEA's configuration the model sees ``read_paper``/``check_review`` and real output.

    The scripted model reads a .tex paper, checks the sloppy review and finishes
    with the gate summary.  The test checks the offered tools, that the default
    system prompt was kept and the rules appended, and that both tool results
    flowed back through the tool-result messages.
    """
    paper = tmp_path / "paper.tex"
    paper.write_text("\\section{Intro}\nWe measure 329 tasks.", encoding="utf-8")
    review = tmp_path / "review.txt"
    review.write_text(_SLOPPY_REVIEW, encoding="utf-8")
    results = assert_appending_sea_run(
        ReviewPaperSea(),
        f"Review {paper} for ICLR 2027; write to {review}.",
        [
            tool_call_body("read_paper", {"paper_path": str(paper)}, prompt_tokens=500),
            tool_call_body("check_review", {"review_path": str(review)}, prompt_tokens=600),
            finish_body("<pre>summary: 7 gate(s) failed</pre>", prompt_tokens=700),
        ],
        tmp_path,
        tools={"read_paper", "check_review", "Bash", "run_parallel", "go_to_url", "finish"},
        system_prompt=review_paper_sea.SYSTEM_PROMPT,
        anchors=("# Paper-reviewing agent", "Judge the novelty"),
        summary="7 gate(s) failed",
    )
    assert len(results) == 2, results
    assert f"paper: {paper} (1 page)\n=== page 1 ===\n\\section{{Intro}}" in results[0]
    assert "summary: 7 gate(s) failed" in results[1]
    assert "reviewer boilerplate: 4 (limit 0) FAIL" in results[1]

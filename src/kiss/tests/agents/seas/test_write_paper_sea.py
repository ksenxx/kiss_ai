# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the bundled ``/write_paper`` agent.

Module under test: :mod:`kiss.agents.seas.write_paper.write_paper_sea`.

The gate tests run :func:`check_paper` on real ``.tex``/``.bib`` files
written to ``tmp_path``.  The build tests run :func:`build_paper`
against the TeX Live installed on the machine and are skipped when
there is none (``build_paper`` shells out to ``pdflatex``; there is no
substitute for it).  The agent-level test runs a real
:class:`ChatSorcarAgent` ReAct loop against the scripted local
chat-completions server configured as the daemon configures it from
the SEA's methods; the only replaced boundary is the LLM endpoint, and
the ``check_paper`` tool really runs on the fixture.
"""

from __future__ import annotations

import gc
import inspect
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.write_paper import write_paper_sea
from kiss.agents.seas.write_paper.write_paper_sea import WritePaperSea
from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.sea_settings import resolve_settings
from kiss.core import tool_interrupt
from kiss.core.file_lock import lock_exclusive
from kiss.core.processes import pid_alive
from kiss.tests.agents.seas.conftest import gate, tex_program
from kiss.tests.agents.seas.sea_contract import assert_appending_sea_run, assert_no_removed_getters
from kiss.tests.agents.seas.test_write_patent_sea import _wait_until_queued
from kiss.tests.agents.sorcar.local_model_server import (
    finish_body,
    tool_call_body,
)
from kiss.tests.conftest import IS_WINDOWS, posix_only, source_pinned_env, wait_for

_ABSTRACT = " ".join(f"word{i}" for i in range(160))

_SLOPPY_TEX = (
    r"""
\documentclass{article}
% We delve into this comment --- comments are not prose.
\newcommand{\Speedup}{2.1}
\newcommand{\Runs}{12}
\usepackage{listings}
\begin{document}
\begin{abstract}
"""
    + _ABSTRACT
    + r""" The store is \Speedup{}x faster over \Runs{} runs and 3.7 GB.
\end{abstract}
\section{Introduction}
The store serves reads from an index of keys. We delve into the design rather than the history.
We use a hash rather than a tree, rather than a trie, rather than a set, rather than a heap.
It is a log, not a table --- it \emph{never} writes. The store serves reads from an index of keys.
We ran \Runs{} runs; see Figure~\ref{fig:missing} and Section~\ref{sec:intro}\label{sec:intro}.
This paper cites Bitcask~\cite{bitcask} and uses \emph{write-ahead log} for the first time.
\begin{lstlisting}
we leverage --- the seamless landscape *not prose* rather than rather than rather than
\end{lstlisting}
\begin{tabular}{ll}
delve --- & rather than \\
\end{tabular}
\bibliographystyle{plain}\bibliography{refs}
\end{document}
"""
)

_SLOPPY_BIB = """
@misc{bitcask, title={Bitcask}, author={Sheehy, Justin}, year={2010}}
@misc{unused, title={Never cited}, author={Nobody}, year={2000}}
"""

_CLEAN_TEX = (
    r"""
\documentclass{article}
\newcommand{\Speedup}{2.1}
\begin{document}
\begin{abstract}
"""
    + _ABSTRACT
    + r""" The store is \Speedup{}x faster.
\end{abstract}
\section{Design}\label{sec:design}
The store keeps one hash index in memory. It is \Speedup{}x faster than the baseline.
Section~\ref{sec:design} explains the index. We cite Bitcask~\cite{bitcask}.
\bibliographystyle{plain}\bibliography{refs}
\end{document}
"""
)

_CLEAN_BIB = "@misc{bitcask, title={Bitcask}, author={Sheehy, Justin}, year={2010}}\n"

_BIBLATEX_TEX = r"""
\documentclass{article}
\usepackage[backend=biber]{biblatex}
\addbibresource{refs.bib}
\begin{document}
We cite Bitcask~\cite{bitcask}.
\printbibliography
\end{document}
"""

_BROKEN_BUILD_TEX = r"""
\documentclass{article}
\begin{document}
\undefinedmacro
See Section~\ref{sec:missing}.
\texttt{aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa}
\end{document}
"""


def _write(tmp_path: Path, tex: str, bib: str | None) -> Path:
    """Write ``paper.tex`` (and ``refs.bib`` when *bib* is given) into *tmp_path*."""
    path = tmp_path / "paper.tex"
    path.write_text(tex, encoding="utf-8")
    if bib is not None:
        (tmp_path / "refs.bib").write_text(bib, encoding="utf-8")
    return path


def _line(tex: str, needle: str) -> int:
    """Return the 1-based line number of the first line of *tex* containing *needle*."""
    return next(i for i, line in enumerate(tex.splitlines(), 1) if needle in line)


def test_sea_methods_follow_the_user_contract() -> None:
    """The SEA appends the template's rules, offers the two tools, browses and fans out."""
    sea = WritePaperSea()
    assert sea.system_prompt("ASSEMBLED") == "ASSEMBLED\n\n" + write_paper_sea.SYSTEM_PROMPT
    prompt = write_paper_sea.SYSTEM_PROMPT
    assert "William Strunk Jr. and E. B. White" in prompt
    assert "Independent review: run the reviewer model read-only" in prompt
    assert "`check_paper`" in prompt and "`build_paper`" in prompt
    assert "Em dashes: zero in prose" in prompt
    assert "Never add .aux" in prompt
    # The ICLR 2027 alignment: a contribution statement before the outline, a controlled
    # comparison for the central claim, no README facts or caveat lists up front, and a
    # reviewer round that scores the venue's form.
    assert "## The contribution" in prompt and "the controlled comparison" in prompt
    assert "Never write the paper around an untested claim" in prompt
    assert "A difference within noise is not a result" in prompt
    assert "Engineering trivia is not evidence" in prompt
    assert "Conventional headings" in prompt and "25. Padding" in prompt
    assert "(f) whether the central claim and the" in prompt and "(j) the appendix" in prompt
    # The plan, the research log and the progress file are in the task's scratch dir,
    # which the prompt introduces once; nothing goes to a tmp folder of the work tree.
    assert prompt.count("Scratch dir of Task Settings") == 1
    for phrase in (
        "write in\n`<scratch dir>/PLAN.md` (the Scratch dir of Task Settings): the research",
        "Log each verification with its URL in\n  `<scratch dir>/information-<paper>.md`.",
        "Write `<scratch dir>/PLAN.md`: the contribution statement (above)",
        "each logged in `<scratch dir>/information-<paper>.md` with a summary",
        "delete the planning and research files under the scratch dir,\n",
        "record the decision in `<scratch dir>/PLAN.md`. If",
        "(zero slack, per\n  `<scratch dir>/PROGRESS.md` or memory)",
        "(an earlier round's tools live in that round's scratch dir), or",
        "Your progress file is `<scratch dir>/PROGRESS.md`, the file you\n  created; never",
        "never `Edit` one in the worktree (it does not exist:",
    ):
        assert phrase in prompt, phrase
    assert "tmp" not in prompt
    assert [t.__name__ for t in sea.tools([print])] == ["print", "check_paper", "build_paper"]
    # Browse, skip the classifier; a ``run_agent`` dispatch waits six hours.
    # ``run_parallel`` is always offered, so nothing turns fan-out on.
    assert sea.settings({}) == {
        "use_web_tools": True,
        "auto_classify": False,
        "timeout": 6 * 3600,
    }
    assert sea.settings({"model": "m"}) == {"model": "m", **sea.settings({})}
    assert (
        sea_commands.base_settings([sea])
        == resolve_settings(sea.settings({}))
        == (sea.settings({}))
    )
    # The default system prompt is kept: ``system_prompt`` only appends to
    # it, and the module defines none of the removed getters, which
    # nothing would read.
    assert_no_removed_getters(write_paper_sea)


def test_check_paper_flags_the_sloppy_prose_and_skips_non_prose(tmp_path: Path) -> None:
    """Every gate fires on the prose hits and ignores comments, listings and table cells."""
    report = write_paper_sea.check_paper(str(_write(tmp_path, _SLOPPY_TEX, _SLOPPY_BIB)))
    # The em dash in the prose counts; the ones in the comment, the listing and
    # the table do not.
    assert gate(report, "em dashes") == (
        "em dashes: 1 (limit 0) FAIL; use commas, parentheses, a colon or a new sentence"
    )
    assert f"    L{_line(_SLOPPY_TEX, '--- it')}: ...It is a log, not a table --- it" in report
    assert gate(report, "antithesis").startswith("antithesis: 6 (limit 5) FAIL")
    assert gate(report, "slop vocabulary") == "slop vocabulary: 1 (limit 0) FAIL"
    assert f"L{_line(_SLOPPY_TEX, 'We delve into the design')}: ..." in report
    assert "keys. We delve into the design rather than the history...." in report
    assert gate(report, "draft and review talk").startswith(
        "draft and review talk: 0 (list only) PASS"
    )
    assert gate(report, "markdown artifacts") == "markdown artifacts: 0 (limit 0) PASS"
    assert gate(report, "abstract words") == "abstract words: 170 (150 to 250) PASS"
    # \Speedup and 3.7 never recur in the body; \Runs does.  Digits inside
    # words (``word10``) are not numbers.
    orphans = gate(report, "abstract numbers or macros unused elsewhere in the body")
    assert orphans.endswith(": 2 (limit 0) FAIL")
    assert "    3.7\n" in report and "    \\Speedup\n" in report
    assert "    \\Runs\n" not in report and "    10\n" not in report
    assert gate(report, "duplicated sentences") == "duplicated sentences: 1 (limit 0) FAIL"
    first, second = _line(_SLOPPY_TEX, "We delve into the design"), _line(_SLOPPY_TEX, "--- it")
    assert f"    L{first}, L{second}: the store serves reads from an index of keys." in report
    assert gate(report, "single-word \\emph").startswith("single-word \\emph: 1 (list only) CHECK")
    assert gate(report, "non-ASCII lines") == (
        "non-ASCII lines: 0 (list only) PASS; none unless intended"
    )
    assert gate(report, "\\ref without \\label") == "\\ref without \\label: 1 (limit 0) FAIL"
    assert "    fig:missing\n" in report
    assert f"bib files: {tmp_path / 'refs.bib'}" in report
    assert gate(report, "\\cite without bib entry") == "\\cite without bib entry: 0 (limit 0) PASS"
    assert gate(report, "bib entries never cited") == "bib entries never cited: 1 (limit 0) FAIL"
    assert "    unused\n" in report
    assert report.endswith("summary: 7 gate(s) failed")
    # Starred verbatim is no prose either, and what follows the \end{document} that ends
    # the paper TeX never reads; one inside a verbatim ends nothing.
    tex = (
        "\\begin{document}\n\\begin{verbatim*}We delve.\\end{verbatim*}\n"
        "\\begin{Verbatim*}We delve.\\end{Verbatim*}\n"
        "\\begin{verbatim}\\end{document}\\end{verbatim}\nWe leverage.\n"
        "\\end{document}\nWe delve. \\ref{missing}\n\\begin{verbatim}x\\end{verbatim}\n"
    )
    report = write_paper_sea.check_paper(str(_write(tmp_path, tex, None)))
    assert gate(report, "slop vocabulary") == "slop vocabulary: 1 (limit 0) FAIL"
    assert f"L{_line(tex, 'We leverage')}: ...We leverage...." in report
    assert gate(report, "\\ref without \\label").endswith(": 0 (limit 0) PASS")


def test_check_paper_passes_clean_prose_and_reports_missing_inputs(tmp_path: Path) -> None:
    """A clean paper fails no gate; a missing bib, abstract or file is reported, not raised."""
    path = _write(tmp_path, _CLEAN_TEX, _CLEAN_BIB)
    report = write_paper_sea.check_paper(str(path))
    assert report.endswith("summary: 0 gate(s) failed"), report
    assert gate(report, "antithesis") == "antithesis: 0 (limit 5) PASS; only technical contrasts"

    # The abstract's non-ASCII character is listed (CHECK), and the bib is found
    # through the explicit ``bib_path`` when the .tex does not name one.
    (tmp_path / "other.bib").write_text(_CLEAN_BIB, encoding="utf-8")
    tex = _CLEAN_TEX.replace(r"\bibliography{refs}", "").replace("one hash", "one \u201chash\u201d")
    path.write_text(tex, encoding="utf-8")
    report = write_paper_sea.check_paper(str(path))
    assert "bib files: none found (pass bib_path to check the citations) CHECK" in report
    assert gate(report, "markdown artifacts") == "markdown artifacts: 2 (limit 0) FAIL"
    assert gate(report, "non-ASCII lines").startswith("non-ASCII lines: 1 (list only) CHECK")
    report = write_paper_sea.check_paper(str(path), bib_path="other.bib")
    assert f"bib files: {tmp_path / 'other.bib'}" in report
    assert gate(report, "\\cite without bib entry") == "\\cite without bib entry: 0 (limit 0) PASS"
    # An absolute bib path works too; a bib path that does not exist is not "found".
    report = write_paper_sea.check_paper(str(path), bib_path=str(tmp_path / "other.bib"))
    assert f"bib files: {tmp_path / 'other.bib'}" in report
    report = write_paper_sea.check_paper(str(path), bib_path=str(tmp_path / "gone.bib"))
    assert "bib files: none found" in report

    # No abstract, and no \begin{document} at all: reported, and the whole text is prose.
    path.write_text("Hi. We delve.", encoding="utf-8")
    report = write_paper_sea.check_paper(str(path))
    assert "abstract: not found FAIL" in report
    assert gate(report, "slop vocabulary") == "slop vocabulary: 1 (limit 0) FAIL"
    missing = tmp_path / "nope.tex"
    assert write_paper_sea.check_paper(str(missing)) == f"no such file: {missing}"
    # A byte that is not UTF-8 is read as a replacement character, not raised; a pipe at
    # the path, which has no writer, is no file to wait on.
    path.write_bytes(b"\\begin{document}\nCaf\xe9. We delve.\n\\end{document}\n")
    report = write_paper_sea.check_paper(str(path))
    assert gate(report, "slop vocabulary") == "slop vocabulary: 1 (limit 0) FAIL"
    assert "    L2: Caf\ufffd. We delve." in report
    if not IS_WINDOWS and os.geteuid():
        path.chmod(0)
        assert write_paper_sea.check_paper(str(path)) == f"no such file: {path}"


def test_check_paper_catches_the_forms_the_rules_name(tmp_path: Path) -> None:
    """Regressions from review: forms the prompt bans but plain word lists missed."""
    tex = (
        "\\documentclass{article}\\newcommand{\\Ten}{10}\\begin{document}\n"
        "\\begin{abstract}" + " ".join(["lorem"] * 148) + " \\emph{ten} \\Ten{} words, 10 GB."
        "\\end{abstract}\n"
        "We optimize not speed but latency. We harness compiler feedback. To be clear, "
        "we do not claim causality, and we say so.\n"
        "Smith et al. show that agents fail under load. Jones et al. show that agents "
        "fail under load. We report the final result.\n"
        "The index holds 100 keys, i.e. \\Tenfold{} more. We report the final result.\n"
        "% \\cite{ghost} \\label{sec:ghost}\n"
        "\\begin{lstlisting}[caption={Agent}, label={lst:agent}]\nx\n\\end{lstlisting}\n"
        "See Listing~\\ref{lst:agent}; we cite~\\cite{real}.\n"
        "\\bibliography{refs}\\end{document}\n"
    )
    path = _write(tmp_path, tex, "@misc{real, title={Real}}\n@misc{ghost, title={Ghost}}\n")
    report = write_paper_sea.check_paper(str(path))
    assert gate(report, "antithesis").startswith("antithesis: 1 (limit 5) PASS")
    assert "...We optimize not speed but latency." in report
    assert gate(report, "performative honesty").startswith("performative honesty: 3 (limit 3)")
    assert gate(report, "slop vocabulary") == "slop vocabulary: 1 (limit 0) FAIL"
    assert "We harness compiler feedback" in report
    # \emph{ten} counts as a word; a macro's expansion is not counted (148 + ten,
    # words, 10, GB).
    assert gate(report, "abstract words") == "abstract words: 152 (150 to 250) PASS"
    # ``10`` is not reused by ``100``; ``\Ten`` is not reused by ``\Tenfold``.
    orphans = gate(report, "abstract numbers or macros unused elsewhere in the body")
    assert orphans.endswith(": 2 (limit 0) FAIL")
    assert "    10\n" in report and "    \\Ten\n" in report
    # ``et al.`` does not end a sentence; the four-word sentence is a duplicate.
    duplicates = gate(report, "duplicated sentences")
    assert duplicates == "duplicated sentences: 1 (limit 0) FAIL"
    assert "    L4, L5: we report the final result." in report
    # The commented \cite and \label do not count; the listings label does.
    assert gate(report, "\\ref without \\label") == "\\ref without \\label: 0 (limit 0) PASS"
    assert gate(report, "bib entries never cited") == "bib entries never cited: 1 (limit 0) FAIL"
    assert "    ghost\n" in report


_TELLS_TEX = (
    "\\documentclass{article}\\begin{document}\n"
    "In today's rapidly evolving world, agents have garnered significant attention.\n"
    "Agent memory has emerged as a promising direction. It is not just a cache.\n"
    "The cache holds 3 GB, highlighting its value, reflecting broader trends, ensuring "
    "speed, and contributing to adoption. This marks a pivotal shift.\n"
    "Let us dive into the design. Importantly, the index is small. The result? Speed.\n"
    "Studies show that caches help. It is widely believed that caching is free.\n"
    "Despite these challenges, the approach remains promising. It opens new avenues and "
    "holds great promise.\n"
    "The index is truly robust. As an AI language model, I hope this helps.\n"
    "See https://example.com/?utm_source=chatgpt.com for the cache \u2192 disk path.\n"
    "\\bibliography{refs}\\end{document}\n"
)

_TELLS_BIB = """
@article{fake1, author={John Doe and Jane Smith}, title={Webvoyager}, journal={arXiv
preprint arXiv:2305.XXXX}, year={2024}}
@inproceedings{fake2, author={A. Sahoo and et al.}, title={Inatk}, pages={1234-1243},
note={URL or arXiv ID to be updated}, year={2024}}
@misc{real, author={Sheehy, Justin}, title={Bitcask}, year={2010}}
"""


def _evidence(report: str, name: str) -> str:
    """Return the indented lines gate *name* of *report* lists under its header."""
    lines = report.splitlines()
    start = lines.index(gate(report, name)) + 1
    end = start
    while end < len(lines) and lines[end].startswith("    "):
        end += 1
    return "\n".join(lines[start:end])


def test_check_paper_flags_the_researched_slop_tells(tmp_path: Path) -> None:
    """Each gate added from the 2024-2026 AI-writing studies fires on its own examples."""
    path = _write(tmp_path, _TELLS_TEX, _TELLS_BIB)
    report = write_paper_sea.check_paper(str(path))
    assert gate(report, "scope-inflation openers") == (
        "scope-inflation openers: 4 (limit 0) FAIL; open on the problem and a number"
    )
    assert "In today's rapidly evolving world" in report
    assert gate(report, "antithesis").startswith("antithesis: 1 (limit 5) PASS")
    # Three comma-led participle clauses (", and contributing" is not one) and
    # "marks a pivotal shift": four, over the limit of 3.
    puffery = gate(report, "significance puffery")
    assert puffery.startswith("significance puffery: 4 (limit 3) FAIL")
    assert gate(report, "slop vocabulary") == "slop vocabulary: 2 (limit 0) FAIL"
    assert gate(report, "signposting and throat-clearing").startswith(
        "signposting and throat-clearing: 3 (limit 0) FAIL"
    )
    assert gate(report, "vague attribution").startswith("vague attribution: 2 (list only) CHECK")
    assert gate(report, "motivational closers").startswith("motivational closers: 3 (limit 0) FAIL")
    assert gate(report, "intensifiers and marketing").startswith(
        "intensifiers and marketing: 2 (list only) CHECK"
    )
    assert gate(report, "leaked LLM output").startswith("leaked LLM output: 3 (limit 0) FAIL")
    assert gate(report, "markdown artifacts") == "markdown artifacts: 1 (limit 0) FAIL"
    # Placeholder authors, an XXXX arXiv id, "et al." in an author field, pages
    # 1234, "to be updated"; the real entry is not flagged.
    assert gate(report, "fabricated-reference signatures").startswith(
        "fabricated-reference signatures: 6 (limit 0) FAIL"
    )
    evidence = _evidence(report, "fabricated-reference signatures")
    assert "    refs.bib L2: ...@article{fake1, author={John Doe and Jane Smith}" in evidence
    assert "Sheehy" not in evidence

    # The same facts written plainly pass every one of these gates, and so do
    # technical uses of the same words: a workload that changes rapidly, a caveat
    # that is not waved away, a non-chatbot tracking tag, a real page range and
    # "et al." in a title.
    plain = (
        "\\documentclass{article}\\begin{document}\n"
        "Agents forget earlier steps once the context fills. The cache holds 3 GB, so reads "
        "are fast. We ensure the index fits in memory. The work has one limitation: it "
        "costs 2 GB of RAM. Smith et al. show that caches help.\n"
        "The index tracks keys in rapidly changing graphs. Despite these limitations, the "
        "bound holds for finite graphs. Links carry \\texttt{utm_source=email}.\n"
        "\\bibliography{refs}\\end{document}\n"
    )
    bib = (
        "@misc{real, author={Sheehy, Justin}, year={2010}}\n"
        "@article{reply, author={Brown, Alice}, title={A reply to Jones et al.},\n"
        "pages={1234--1249}, url={https://example.com/?utm_source=email}}\n"
    )
    path = _write(tmp_path, plain, bib)
    report = write_paper_sea.check_paper(str(path))
    for name in (
        "scope-inflation openers",
        "significance puffery",
        "signposting and throat-clearing",
        "motivational closers",
        "vague attribution",
        "leaked LLM output",
        "fabricated-reference signatures",
    ):
        assert gate(report, name).startswith(f"{name}: 0 "), gate(report, name)


_README_TEX = (
    "\\documentclass{article}\\newcommand{\\LocFive}{4,449}\\begin{document}\n"
    "\\begin{abstract}" + " ".join(["lorem"] * 150) + " The agent is five Python modules and "
    "\\LocFive{} significant lines under a 3,851-word prompt. Each case study is one run "
    "without a baseline agent. The gap is within sampling error, at a cost we cannot tell "
    "apart.\\end{abstract}\n"
    "\\section{Introduction}\n"
    "It logs ideas to \\texttt{./tmp/ideas.md} and the first task cost \\$81 over 17 "
    "wall-clock hours with two steering messages. We do not claim causality.\n"
    "\\section{Result, and what it does not show}\\label{sec:result}\n"
    "\\subsection[Why]{Why does \\emph{the schedule} not drift?}\n"
    "\\paragraph{One task, two vendors.} The store spans 4,449 lines in tmp/notes.md and "
    "cost \\$12; the run is a single run with no ablation of the procedure.\n"
    "\\section{Threats to validity}\n"
    "\\end{document}\n"
)


def test_check_paper_flags_the_iclr_2027_reviewer_tells(tmp_path: Path) -> None:
    """The gates added from the ICLR 2027 reviews fire where those reviewers pointed.

    The fixture is the KS Gov abstract and introduction in miniature: module and
    line counts and a prompt word count up front, a file path and a dollar cost
    in the introduction, a caveat list in the abstract, hedged headings, and
    concessions in the body.  The same README facts in a later section are not
    front matter and pass; a body concession is listed, not failed.
    """
    path = _write(tmp_path, _README_TEX, None)
    report = write_paper_sea.check_paper(str(path))
    abstract_line = _line(_README_TEX, "begin{abstract}")
    # Two sentences concede (the second holds two phrases and counts once).
    concessions = gate(report, "concessions in the abstract")
    assert concessions == (
        "concessions in the abstract: 2 (limit 1) FAIL; one scope sentence at most; a "
        "comparison within noise is not a result"
    )
    assert f"    L{abstract_line}: Each case study is one run without a baseline agent." in report
    assert "The gap is within sampling error, at a cost we cannot tell apart." in report
    # Three facts in the abstract (the macro line count included), four in the
    # introduction; the 4,449 lines, the path and the \$12 of the later section are
    # not counted.
    trivia = gate(report, "engineering trivia in the abstract and introduction")
    assert trivia.startswith(
        "engineering trivia in the abstract and introduction: 7 (limit 0) FAIL"
    )
    block = report.split("engineering trivia", 1)[1].split("hedged or question", 1)[0]
    for needle in (
        "five Python modules",
        "LocFive{} significant lines",
        "3,851-word",
        "./tmp/ideas.md",
        "$81",
        "wall-clock",
        "steering messages",
    ):
        assert needle in block, needle
    assert "tmp/notes.md" not in block and "$12" not in block
    headings = gate(report, "hedged or question headings")
    assert headings.startswith("hedged or question headings: 3 (limit 0) FAIL")
    result_line = _line(_README_TEX, "what it does not show")
    heading_evidence = _evidence(report, "hedged or question headings")
    assert f"    L{result_line}: Result, and what it does not show" in heading_evidence
    assert "Why does \\emph{the schedule} not drift?" in heading_evidence
    assert "One task, two vendors." in heading_evidence
    assert "Threats to validity" not in heading_evidence
    # The abstract's own concessions are not repeated under the body; the body's two
    # sentences are listed for review (CHECK), with "We do not claim" among them.
    body = gate(report, "concessions in the body")
    assert body.startswith("concessions in the body: 2 (list only) CHECK")
    assert "We do not claim causality" in report and "single run with no ablation" in report
    assert "abstract: not found" not in report

    # A paper that states the same facts where they belong passes all four gates: the
    # counts in an appendix section, one scope sentence in the abstract (two phrases,
    # one sentence), plain headings.  Ordinary prose that shares the words is not
    # flagged: a 256-word document, 3 lines per image, a README inside a URL, math
    # with \not, an enumeration heading with a comma; a concession split across lines,
    # even right after an inline command, is still one sentence.
    plain = (
        "\\documentclass{article}\\begin{document}\n"
        "\\begin{abstract}" + " ".join(["lorem"] * 150) + " We do not claim causality "
        "from \\emph{this experiment}\non a single run.\\end{abstract}\n"
        "\\section{Introduction}\nThe agent sustains 5.50 Mops/s against 4.1 for the baseline "
        "rerun on the same machine (3 runs, spread 0.1). Each input is a 256-word document; "
        "we reconstruct 3 lines per image. Code: "
        "\\url{https://github.com/org/project/blob/main/README.md}.\n"
        "\\section{Datasets, metrics and baselines}\nTable 2 lists the 40 problems and the "
        "12 we lost.\n\\subsection{Learning when $x \\not= y$}\nThe gap is within\nsampling "
        "error for the 12.\n"
        "\\section{Artifact}\nThe agent is five Python modules and 4,449 lines of code; the "
        "run cost \\$81.\n\\end{document}\n"
    )
    path.write_text(plain, encoding="utf-8")
    report = write_paper_sea.check_paper(str(path))
    assert gate(report, "concessions in the abstract").startswith(
        "concessions in the abstract: 1 (limit 1) PASS"
    )
    for name in (
        "engineering trivia in the abstract and introduction",
        "hedged or question headings",
    ):
        assert gate(report, name).startswith(f"{name}: 0 "), gate(report, name)
    assert gate(report, "concessions in the body").startswith(
        "concessions in the body: 1 (list only) CHECK"
    )
    assert "    L9: The gap is within sampling error for the 12.\n" in report
    # Without any \section the whole paper is front matter; an absolute path is a path.
    path.write_text(
        "\\begin{document}Five modules, 4,449 lines of code, \\texttt{/home/user/train.py}."
        "\\end{document}",
        encoding="utf-8",
    )
    report = write_paper_sea.check_paper(str(path))
    assert gate(report, "engineering trivia in the abstract and introduction").startswith(
        "engineering trivia in the abstract and introduction: 3 (limit 0) FAIL"
    )
    assert "/home/user/train.py" in report


def test_section_truncates_long_hit_lists() -> None:
    """A gate lists at most 25 hits and says how many more there are."""
    lines = write_paper_sea._section("em dashes", [f"L{i}: x" for i in range(30)], 0)
    assert lines[0] == "em dashes: 30 (limit 0) FAIL"
    assert len(lines) == 27 and lines[-1] == "    ... 5 more"


def test_summarize_log_keeps_only_boxes_over_ten_points() -> None:
    """A 5 pt overfull box is tolerated; a 20 pt one is reported with its line range."""
    log = (
        "Overfull \\hbox (5.0pt too wide) in paragraph at lines 3--4\n"
        "Overfull \\hbox (20.5pt too wide) in paragraph at lines 8--9\n"
        "Overfull \\vbox (30.0pt too high) has occurred while \\output is active\n"
        "Output written on paper.pdf (2 pages, 100 bytes).\n"
    )
    errors, undefined, overfull, pages = write_paper_sea._summarize_log(log)
    assert (errors, undefined, pages) == ([], [], "2")
    assert overfull == ["20.5pt at lines 8--9", "30.0pt at lines ?"]


def test_hits_show_context_around_long_paragraph_lines() -> None:
    """A hit inside a one-line paragraph shows 50 characters of context on each side."""
    text = "x" * 200 + " rather than " + "y" * 200
    (hit,) = write_paper_sea._hits(text, r"rather than")
    assert hit.startswith("L1: ...x") and hit.endswith("y...")
    assert "x" * 45 + " rather than " + "y" * 45 in hit
    assert len(hit) < 130
    (hit,) = write_paper_sea._hits("short --- line", r"---")
    assert hit == "L1: ...short --- line..."


def test_build_paper_reports_a_missing_file_and_a_missing_tex_install(tmp_path: Path) -> None:
    """Both failure modes come back as a message instead of an exception."""
    missing = tmp_path / "nope.tex"
    assert write_paper_sea.build_paper(str(missing)) == f"no such file: {missing}"
    path = _write(tmp_path, _CLEAN_TEX, _CLEAN_BIB)
    assert write_paper_sea.build_paper(str(path), tex_bin=str(tmp_path)) == (
        "pdflatex not found: install TeX Live or pass tex_bin"
    )
    assert write_paper_sea._run(["", "x"], tmp_path) == (127, "program: not found")


def test_build_paper_builds_a_clean_paper_with_bibtex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tex_bin: str
) -> None:
    """pdflatex, bibtex, pdflatex, pdflatex produce a PDF with no errors, refs or overfull boxes."""
    if not shutil.which("bibtex", path=tex_bin):
        pytest.skip("bibtex is not installed beside pdflatex")
    path = _write(tmp_path, _CLEAN_TEX, _CLEAN_BIB)
    # The paper and the TeX directory are named from a directory that is not the paper's:
    # the programs found from here run there.
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    report = write_paper_sea.build_paper("../paper.tex", tex_bin=os.path.relpath(tex_bin))
    lines = report.splitlines()
    assert lines[0] == "pdflatex 1: exit 0"
    assert lines[1] == "bibtex: exit 0"
    assert "pdflatex 3: exit 0" in lines
    assert gate(report, "errors") == "errors: 0 (limit 0) PASS"
    assert gate(report, "undefined references or citations").endswith(": 0 (limit 0) PASS")
    assert gate(report, "overfull boxes over 10pt") == "overfull boxes over 10pt: 0 (limit 0) PASS"
    assert "pages: 1" in lines
    assert f"pdf: {tmp_path / 'paper.pdf'}" in lines
    assert (tmp_path / "paper.pdf").read_bytes().startswith(b"%PDF-")
    # Without a bib request the bibliography pass is skipped; pdflatex is found on PATH.
    monkeypatch.setenv("PATH", tex_bin + os.pathsep + os.environ.get("PATH", ""))
    assert os.path.samefile(Path(shutil.which("pdflatex") or "").parent, tex_bin)
    path.write_text(_CLEAN_TEX.replace(r"\bibliography{refs}", "").replace(r"~\cite{bitcask}", ""))
    report = write_paper_sea.build_paper(str(path))
    assert "no bibliography requested; bibtex skipped" in report
    assert gate(report, "errors") == "errors: 0 (limit 0) PASS"
    # A stale biblatex control file alone does not select biber ...
    (tmp_path / "paper.bcf").write_text("", encoding="utf-8")
    report = write_paper_sea.build_paper(str(path))
    assert "no bibliography requested; bibtex skipped" in report
    # ... a biblatex paper does.  TeX Live may or may not ship biber; either way
    # the pass is reported by name, and a non-zero exit is marked FAIL.
    kpsewhich = shutil.which("kpsewhich", path=tex_bin)
    sty = kpsewhich and subprocess.run(
        [kpsewhich, "biblatex.sty"], capture_output=True, text=True, timeout=60
    ).stdout.strip()
    if not sty:
        pytest.skip("the biblatex package is not installed")
    path.write_text(_BIBLATEX_TEX, encoding="utf-8")
    report = write_paper_sea.build_paper(str(path))
    assert re.search(r"^biber: exit (?:0|[1-9]\d* FAIL)$", report, flags=re.MULTILINE), report


_FLOATS_TEX = r"""
\documentclass{article}
\begin{document}
\section{A}\label{sec:a}
Table~\ref{tab:one} and Figure~\ref{fig:two}.
\begin{table}[h]\centering\begin{tabular}{c}x\end{tabular}\caption{T}\label{tab:one}\end{table}
\newpage
\begin{figure}[h]\centering\rule{1cm}{1cm}\caption{F}\label{fig:two}\end{figure}
Short last page.
\end{document}
"""


def test_build_paper_reports_last_page_fill_and_float_pages(tmp_path: Path, tex_bin: str) -> None:
    """The layout numbers the SEA treats as the gate: page count, last-page fill, float pages."""
    if not shutil.which("pdftotext"):
        pytest.skip("pdftotext is not installed")
    path = _write(tmp_path, _FLOATS_TEX, None)
    report = write_paper_sea.build_paper(str(path), tex_bin=tex_bin)
    assert "pages: 2" in report.splitlines()
    fill = re.search(r"^last page fill: (\d+)%$", report, flags=re.MULTILINE)
    assert fill is not None and 0 < int(fill.group(1)) < 100, report
    assert gate(report, "floats (label: number on page)") == (
        "floats (label: number on page): 2 (list only) CHECK"
    )
    assert "    tab:one: number 1 on page 1" in report
    assert "    fig:two: number 1 on page 2" in report
    # A paper without floats lists none; a missing PDF or aux is reported, not raised.
    assert write_paper_sea.float_pages(tmp_path / "nope.aux") == []
    assert write_paper_sea.last_page_fill(tmp_path / "nope.pdf") == "?"
    # Nor are the floats of the .aux an earlier build left (a \nofiles paper writes none).
    path.write_text(
        "\\documentclass{article}\\nofiles\\begin{document}Hi.\\end{document}\n",
        encoding="utf-8",
    )
    report = write_paper_sea.build_paper(str(path), tex_bin=tex_bin)
    assert gate(report, "floats (label: number on page)") == (
        "floats (label: number on page): 0 (list only) PASS"
    )
    # A page numbered in roman is a page too.
    aux = tmp_path / "roman.aux"
    aux.write_text("\\newlabel{fig:probe}{{1}{i}{}{}{}}\n", encoding="utf-8")
    assert write_paper_sea.float_pages(aux) == ["fig:probe: number 1 on page i"]


_READ_PIPES = """
import sys
from pathlib import Path
from kiss.agents.seas.write_paper import write_paper_sea
print(write_paper_sea.check_paper(sys.argv[1]))
print(write_paper_sea.float_pages(Path(sys.argv[2])))
"""


@posix_only("a named pipe")
def test_a_pipe_with_no_writer_is_no_file_to_read(tmp_path: Path) -> None:
    """A pipe named as the paper or as its .aux is not read, so nothing waits for a writer.

    The reads run in a child with a deadline: one that blocks fails the test, not hangs it.
    """
    tex, aux = tmp_path / "paper.tex", tmp_path / "paper.aux"
    os.mkfifo(tex)
    os.mkfifo(aux)
    child = subprocess.run(
        [sys.executable, "-c", _READ_PIPES, str(tex), str(aux)],
        env=source_pinned_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert child.returncode == 0, child.stderr
    assert child.stdout.splitlines() == [f"no such file: {tex}", "[]"]


def test_build_paper_summarizes_errors_undefined_refs_and_overfull_boxes(
    tmp_path: Path, tex_bin: str
) -> None:
    """The log summary names the error, the dangling reference and the wide box with its lines."""
    path = _write(tmp_path, _BROKEN_BUILD_TEX, None)
    report = write_paper_sea.build_paper(str(path), tex_bin=tex_bin)
    assert gate(report, "errors").endswith(" FAIL")
    assert "Undefined control sequence" in report
    assert gate(report, "undefined references or citations") == (
        "undefined references or citations: 1 (limit 0) FAIL"
    )
    assert "    sec:missing" in report
    assert gate(report, "overfull boxes over 10pt").startswith(
        "overfull boxes over 10pt: 1 (limit 0) FAIL"
    )
    assert "pt at lines 5--7" in report, report
    assert f"pdf: {tmp_path / 'paper.pdf'}" in report
    # TeX wraps the warning about a long label; the key is read across the line break.
    path.write_text(
        "\\documentclass{article}\\begin{document}\n"
        "See \\ref{fig:measurements-on-the-longitudinal-results}.\n\\end{document}\n",
        encoding="utf-8",
    )
    report = write_paper_sea.build_paper(str(path), tex_bin=tex_bin)
    assert "    fig:measurements-on-the-longitudinal-results" in report
    # A paper without pages writes no PDF: the one the build before left is not this build's.
    path.write_text("\\documentclass{article}\\begin{document}\\end{document}\n", encoding="utf-8")
    lines = write_paper_sea.build_paper(str(path), tex_bin=tex_bin).splitlines()
    assert (tmp_path / "paper.pdf").is_file() and "pdflatex 3: exit 0" in lines
    assert "pages: ?" in lines and "last page fill: ?" in lines
    assert "pdf: not written FAIL" in lines
    # Nor does a paper typeset to a DVI: its page is not a page of the PDF left on disk.
    earlier = (tmp_path / "paper.pdf").read_bytes()
    path.write_text(
        "\\pdfoutput=0\n\\documentclass{article}\\begin{document}Other.\\end{document}\n",
        encoding="utf-8",
    )
    lines = write_paper_sea.build_paper(str(path), tex_bin=tex_bin).splitlines()
    assert (tmp_path / "paper.dvi").is_file() and "pdflatex 3: exit 0" in lines
    assert (tmp_path / "paper.pdf").read_bytes() == earlier
    assert "pages: ?" in lines and "last page fill: ?" in lines
    assert "pdf: not written FAIL" in lines
    # Nor is a line the paper prints the record of that PDF, which has not the size it says.
    path.write_text(
        "\\documentclass{article}\\begin{document}"
        "\\typeout{Output written on paper.pdf (3 pages, 123 bytes).}\\end{document}\n",
        encoding="utf-8",
    )
    lines = write_paper_sea.build_paper(str(path), tex_bin=tex_bin).splitlines()
    assert (tmp_path / "paper.pdf").read_bytes() == earlier and "pdflatex 3: exit 0" in lines
    assert "pages: ?" in lines and "last page fill: ?" in lines
    assert "pdf: not written FAIL" in lines
    # Nor is one that names another file, even with the size of the PDF on disk.
    path.write_text(
        "\\documentclass{article}\\begin{document}\\typeout{Output written on "
        f"OTHER.pdf (17 pages, {len(earlier)} bytes).}}\\end{{document}}\n",
        encoding="utf-8",
    )
    lines = write_paper_sea.build_paper(str(path), tex_bin=tex_bin).splitlines()
    assert "pages: ?" in lines and "pdf: not written FAIL" in lines


def test_summarize_log_reads_wrapped_and_quoted_undefined_keys(tmp_path: Path) -> None:
    """TeX breaks its output lines at 79 characters; a key is read across the break."""
    log = (
        "LaTeX Warning: Reference `fig:measurements-on-the-longitudinal-results' on page\n"
        " 1 undefined on input line 3.\n\n"
        "LaTeX Warning: Citation `a-key-that-is-wrapped-in-the-middle-of-its-own-very-long-na\n"
        "me' on page iv undefined on input line 4.\n\n"
        "LaTeX Warning: Citation 'biblatex-key' on page 2 undefined on input line 5.\n\n"
        "LaTeX Warning: Reference `fig:measurements-on-the-longitudinal-results' on page 2 u\n"
        "ndefined on input line 9.\n"
    )
    assert write_paper_sea._summarize_log(log)[1] == [
        "a-key-that-is-wrapped-in-the-middle-of-its-own-very-long-name",
        "biblatex-key",
        "fig:measurements-on-the-longitudinal-results",
    ]
    # The closing warning alone, with no key that could be read, still fails the gate.
    log = "LaTeX Warning: There were undefined references.\n"
    assert write_paper_sea._summarize_log(log)[1] == ["not named in the build output: see the log"]
    # The pages are those of the PDF the run wrote, its record wrapped and quoted as TeX
    # prints it; a DVI has none to report, and a width that is no number is no overfull box.
    pages = "Output written on " + "a-very-long-job-name-" * 4 + "paper.pdf (3 pages, 99 bytes)."
    wrapped = "\n".join(pages[i : i + 79] for i in range(0, len(pages), 79))
    log = f"Overfull \\hbox (1.2.3pt too wide) in paragraph\n{wrapped}\nTranscript written.\n"
    assert write_paper_sea._summarize_log(log)[2:] == ([], "3")
    log = 'Output written on "my paper.pdf" (1 page, 9 bytes).\n'
    assert write_paper_sea._summarize_log(log)[3] == "1"
    log = "Output written on paper.dvi (1 page, 260 bytes).\nTranscript written on paper.log.\n"
    assert write_paper_sea._summarize_log(log)[3] == "?"
    # Windows ends the lines with CR LF: the wrapped record and warning still read whole.
    log = wrapped.replace("\n", "\r\n") + "\r\nLaTeX Warning: Reference `a-b' on page 1 u\r\n"
    assert write_paper_sea._summarize_log(log + "ndefined.\r\n")[1::2] == (["a-b"], "3")
    # With the PDF given, the record must name that file, with its size: a line the
    # document printed about another file is not the record of the PDF on disk.
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-" + bytes(95))
    for name, pages in (
        ("paper.pdf", "3"),
        ("./paper.pdf", "3"),
        ("OTHER.pdf", "?"),
        ("elsewhere/paper.pdf", "?"),
        ('""', "?"),
    ):
        log = f"Output written on {name} (3 pages, 100 bytes).\n"
        assert write_paper_sea._summarize_log(log, pdf)[3] == pages, name
    assert write_paper_sea._summarize_log('Output written on "" (1 page, 9 bytes).\n')[3] == "?"
    log = "Output written on gone.pdf (3 pages, 100 bytes).\n"
    assert write_paper_sea._summarize_log(log, tmp_path / "gone.pdf")[3] == "?"
    # A file name that holds a page count of its own is read to its end.
    for suffix, pages in (("dvi", "?"), ("pdf", "1")):
        log = f'Output written on "draft.pdf (2 pages).{suffix}" (1 page, 252 bytes).\n'
        assert write_paper_sea._summarize_log(log)[3] == pages
    # A log full of lines that only begin like the record, or like a warning whose quote
    # never closes, or a box width of digits without end, is read once: searching on from
    # each of them takes seconds, not hundredths.
    for log in (
        "Output written on draft\n" * 8000,
        "LaTeX Warning: Reference `x on page 1 undefined\n" * 8000,
        "Overfull \\hbox (" + "9" * 40000 + "x",
    ):
        started = time.process_time()
        summary = write_paper_sea._summarize_log(log)
        assert time.process_time() - started < 1.0, log[:40]
        assert summary == ([], [], [], "?")


def test_a_percent_after_a_line_break_starts_a_comment(tmp_path: Path) -> None:
    """``%`` is text after an odd number of backslashes and starts a comment after an even one."""
    for backslashes in range(5):
        tex = (
            "\\begin{document}\nA" + "\\" * backslashes + "% delve and \\ref{dead}\n"
            "\\end{document}\n"
        )
        report = write_paper_sea.check_paper(str(_write(tmp_path, tex, None)))
        live = backslashes % 2
        assert gate(report, "slop vocabulary").startswith(f"slop vocabulary: {live} "), tex
        assert gate(report, "\\ref without \\label").startswith(
            f"\\ref without \\label: {live} "
        ), tex
    # An \end{document} quoted in an inline \verb (or \verb*) ends nothing, with a % after
    # it in the quote and with the letter \verb* may be delimited by.
    for verb in (
        "\\verb|\\end{document}|",
        "\\verb*+\\end{document}+",
        "\\verb|\\end{document}%|\n",
        "\\verb*|\\end{document}%|\n",
        "\\verb*X\\end{document}X",
    ):
        tex = f"\\begin{{document}}{verb} We delve. \\ref{{missing}}\\end{{document}}\n"
        report = write_paper_sea.check_paper(str(_write(tmp_path, tex, None)))
        assert gate(report, "slop vocabulary").startswith("slop vocabulary: 1 "), tex
        assert gate(report, "\\ref without \\label").startswith("\\ref without \\label: 1 ")


def test_abstract_counts_words_and_whole_numbers_not_punctuation(tmp_path: Path) -> None:
    """The period a dropped command leaves is no word; a number that ends a sentence is reused."""
    head, tail = "\\begin{document}\\begin{abstract}", "\\end{abstract}\nBody.\n\\end{document}\n"
    for count, last, verdict in (
        (149, "\\cite{x}.", "FAIL"),
        (150, "\\emph{w}.", "PASS"),
        (250, "w \\cite{x}.", "PASS"),
        (251, "w \\emph{w}.", "FAIL"),
    ):
        words = " ".join(["w"] * (149 if count < 200 else 249))
        report = write_paper_sea.check_paper(
            str(_write(tmp_path, f"{head}{words} {last}{tail}", None))
        )
        assert gate(report, "abstract words") == f"abstract words: {count} (150 to 250) {verdict}"
    numbers = "abstract numbers or macros unused elsewhere in the body"
    abstract = head + "We counted 12 samples.\\end{abstract}\n"
    tex = abstract + "We counted 12.\n\\end{document}\n"
    report = write_paper_sea.check_paper(str(_write(tmp_path, tex, None)))
    assert gate(report, numbers) == f"{numbers}: 0 (limit 0) PASS"
    tex = abstract + "We counted 120 and 12.5 and 3.12.\n\\end{document}\n"
    report = write_paper_sea.check_paper(str(_write(tmp_path, tex, None)))
    assert gate(report, numbers) == f"{numbers}: 1 (limit 0) FAIL" and "\n    12\n" in report
    # Nor is a number a part of a comma-grouped one.
    tex = head + "We counted 10 and 000 and 2,500.\\end{abstract}\n10,000 and 2,500.\n"
    report = write_paper_sea.check_paper(str(_write(tmp_path, tex + "\\end{document}\n", None)))
    assert gate(report, numbers) == f"{numbers}: 2 (limit 0) FAIL"
    assert "\n    000\n    10\n" in report
    # Nor of a grouped or decimal number glued to its unit.
    for body in ("10,000ms", "10.5x"):
        tex = f"{head}We counted 10.\\end{{abstract}}\n{body}\n\\end{{document}}\n"
        report = write_paper_sea.check_paper(str(_write(tmp_path, tex, None)))
        assert gate(report, numbers) == f"{numbers}: 1 (limit 0) FAIL", body
    # A macro defined after the end of the document, or in a comment, defines nothing.
    tex, define = f"{head}Typeset with \\LaTeX.{tail}", "\\newcommand{\\LaTeX}{x}\n"
    for source, orphans in ((define + tex, 1), (tex + define, 0), (f"%{define}{tex}", 0)):
        report = write_paper_sea.check_paper(str(_write(tmp_path, source, None)))
        assert gate(report, numbers).startswith(f"{numbers}: {orphans} "), source
    # A biblatex citation's key is no word of the abstract, nor is one cited in a note,
    # nor a key after a note with a brace-protected ] or ).
    words = " ".join(["w"] * 150)
    tex = (
        f"{head}{words} \\textcite[p.~3]{{a}} \\parencite{{b}} \\textcites[p.~1]{{c}}\n"
        f"[p.~2]{{d,e}} \\fullcite{{f}} \\footfullcite{{g}} \\textcite {{h}}"
        f" \\cite[see \\cite{{i}}]{{j}} \\textcites[see {{chapter [1]}}]{{k}}{{l}}"
        f" \\textcites(see {{p. (1)}})(){{m}}{{n}}.{tail}"
    )
    report = write_paper_sea.check_paper(str(_write(tmp_path, tex, None)))
    assert gate(report, "abstract words") == "abstract words: 150 (150 to 250) PASS"
    # A long comma-grouped number glued to a unit is read once, not once per comma.
    tex = f"{head}We counted 1.\\end{{abstract}}\n{'1,' * 50000}1s\n\\end{{document}}\n"
    started = time.process_time()
    report = write_paper_sea.check_paper(str(_write(tmp_path, tex, None)))
    assert time.process_time() - started < 5
    assert gate(report, numbers) == f"{numbers}: 1 (limit 0) FAIL"


def test_bib_names_keep_their_dots_and_a_file_named_twice_is_read_once(tmp_path: Path) -> None:
    """``refs.v1`` is ``refs.v1.bib``, not ``refs.bib``; *bib_path* may name the paper's own bib."""
    (tmp_path / "refs.v1.bib").write_text(
        "@misc{real, title={T}, author={John Doe}}\n", encoding="utf-8"
    )
    tex = "\\begin{document}\\cite{real}\\bibliography{refs.v1}\\end{document}\n"
    path = _write(tmp_path, tex, "@misc{wrong, title={T}}\n")
    for bib_path in ("", "refs.v1.bib"):
        report = write_paper_sea.check_paper(str(path), bib_path)
        assert f"bib files: {tmp_path / 'refs.v1.bib'}" in report.splitlines()
        assert gate(report, "\\cite without bib entry").endswith(": 0 (limit 0) PASS")
        assert gate(report, "bib entries never cited").endswith(": 0 (limit 0) PASS")
        assert gate(report, "fabricated-reference signatures").startswith(
            "fabricated-reference signatures: 1 (limit 0) FAIL"
        )
    # biblatex's citation commands cite too, with their optional arguments.
    tex = (
        "\\begin{document}\\textcite{real} \\parencite[see][p.~2]{gone} \\autocite{real}"
        "\\addbibresource{refs.v1.bib}\\end{document}\n"
    )
    report = write_paper_sea.check_paper(str(_write(tmp_path, tex, None)))
    assert gate(report, "\\cite without bib entry") == "\\cite without bib entry: 1 (limit 0) FAIL"
    assert "    gone\n" in report
    assert gate(report, "bib entries never cited").endswith(": 0 (limit 0) PASS")
    # So do the multicite, full and spaced forms, every source of a multicite.
    (tmp_path / "many.bib").write_text(
        "".join(f"@misc{{{k}, title={{T}}}}\n" for k in "abcde"), encoding="utf-8"
    )
    tex = (
        "\\begin{document}\\textcites(see)()[p.~1]{a}\n  {b} \\fullcite{c} \\textcite {d}"
        " \\footfullcite[p.~2]{e}\\bibliography{many}\\end{document}\n"
    )
    report = write_paper_sea.check_paper(str(_write(tmp_path, tex, None)))
    assert gate(report, "bib entries never cited").endswith(": 0 (limit 0) PASS"), report
    assert gate(report, "\\cite without bib entry").endswith(": 0 (limit 0) PASS")
    # And the keys after a note that holds a ] or a ) in braces, and one cited in a note.
    tex = (
        "\\begin{document}\\textcites[see {chapter [1]}]{a}{b} \\textcites(see {p. (1)})()"
        "{c}{d} \\cite[see \\cite{e}]{a}\\bibliography{many}\\end{document}\n"
    )
    report = write_paper_sea.check_paper(str(_write(tmp_path, tex, None)))
    assert gate(report, "bib entries never cited").endswith(": 0 (limit 0) PASS"), report
    assert gate(report, "\\cite without bib entry").endswith(": 0 (limit 0) PASS")


def test_each_bib_file_is_read_once_and_one_gone_since_keeps_the_others(tmp_path: Path) -> None:
    """A bib named twice is opened once; one removed after its read drops no later bib."""
    (tmp_path / "a.bib").write_text("@misc{ka, title={T}}\n", encoding="utf-8")
    (tmp_path / "b.bib").write_text("@misc{kb, title={T}}\n", encoding="utf-8")
    tex = "\\begin{document}\\cite{ka,kb}\\bibliography{a,b}\\end{document}\n"
    path = _write(tmp_path, tex, None)
    _BIB_WATCH.opens = [str(tmp_path)]
    try:
        report = write_paper_sea.check_paper(str(path), "a.bib")
    finally:
        opened = _BIB_WATCH.opens[1:]
        _BIB_WATCH.opens = []
    assert opened == ["a.bib", "b.bib"], opened
    assert not (tmp_path / "a.bib").exists()
    assert gate(report, "\\cite without bib entry").endswith(": 0 (limit 0) PASS"), report
    assert gate(report, "bib entries never cited").endswith(": 0 (limit 0) PASS")
    # a.bib, the same file as b.bib when looked at, is another one when opened: the file
    # read is the one marked read, and b.bib is still read.
    (tmp_path / "a.bib").hardlink_to(tmp_path / "b.bib")
    (tmp_path / "c.bib").write_text("@misc{kc, title={T}}\n", encoding="utf-8")
    path = _write(tmp_path, tex.replace("ka,kb", "kb,kc"), None)
    _BIB_WATCH.opens = [str(tmp_path), "swap"]
    try:
        report = write_paper_sea.check_paper(str(path))
    finally:
        _BIB_WATCH.opens = []
    assert (tmp_path / "a.bib").read_text(encoding="utf-8") == "@misc{kc, title={T}}\n"
    assert gate(report, "\\cite without bib entry").endswith(": 0 (limit 0) PASS"), report
    assert gate(report, "bib entries never cited").endswith(": 0 (limit 0) PASS")


_BIB_WATCH = threading.local()
"""``opens``, while the thread that reads the bibs has armed it: the folder of the bibs
watched, then the names of the bibs opened there (``swap`` first: a.bib is swapped for
c.bib as it opens, instead of b.bib removing it).  Other threads' opens are not looked at."""


def _watch_bib_opens(event: str, args: tuple[Any, ...]) -> None:
    """Audit hook: record each bib opened in the armed folder; remove ``a.bib`` as ``b.bib`` opens.

    An audit hook cannot be removed, so it is installed once and does nothing unless
    :data:`_BIB_WATCH` names a folder for the opening thread.
    """
    if event != "open" or not isinstance(args[0], (str, os.PathLike)):
        return
    opens = getattr(_BIB_WATCH, "opens", None)
    if not opens:
        return
    name = Path(args[0])
    if str(name.parent) == opens[0] and name.suffix == ".bib":
        swap = opens[1:2] == ["swap"]
        opens.append(name.name)
        if swap and name.name == "a.bib" and (name.parent / "c.bib").exists():
            os.replace(name.parent / "c.bib", name)
        elif not swap and name.name == "b.bib":
            (name.parent / "a.bib").unlink(missing_ok=True)


sys.addaudithook(_watch_bib_opens)


def test_summary_counts_failed_gates_and_concessions_are_found_in_linear_time(
    tmp_path: Path,
) -> None:
    """A quoted line that says FAIL is no failed gate; each conceding sentence is listed once."""
    tex = "\\begin{document}\nThis is a CHECK VERDICT sample with \u2014.\n\\end{document}\n"
    report = write_paper_sea.check_paper(
        str(_write(tmp_path, tex.replace("VERDICT", "FAIL;"), None))
    )
    # Two gates fail (the em dash and the missing abstract); both quote the line.
    assert "This is a CHECK FAIL; sample" in report
    assert report.endswith("summary: 2 gate(s) failed"), report
    report = write_paper_sea.check_paper(
        str(_write(tmp_path, tex.replace("VERDICT", "PASS;"), None))
    )
    assert report.endswith("summary: 2 gate(s) failed"), report
    text = (
        "We report one run and no baseline\nfor this claim. Another sentence.\n\n\\section{X}\n"
        "This holds within noise. We do not claim more, and we cannot tell why.\n"
    )
    assert write_paper_sea._concessions(text) == [
        "L1: We report one run and no baseline for this claim.",
        "L5: This holds within noise.",
        "L5: We do not claim more, and we cannot tell why.",
    ]
    # 6000 conceding sentences: scanning every sentence boundary for each hit takes seconds
    # of processor time, looking the boundary up takes hundredths.
    started = time.process_time()
    found = write_paper_sea._concessions("One run.\n" * 6000)
    assert time.process_time() - started < 1.0
    assert len(found) == 6000 and found[-1] == "L6000: One run."
    # So are 40000 hits of a word and of a hedged heading (counting the lines from the
    # start for each took seconds), and 6000 tables that never close (looking for the
    # close from each did).
    started = time.process_time()
    hits = write_paper_sea._hits("delve\n" * 40000, "delve")
    headings = write_paper_sea._hedged_headings("\\section{Why not?}\n" * 40000)
    _, prose = write_paper_sea._live_and_prose("\\begin{tabular}\n" * 6000 + "We delve.")
    assert time.process_time() - started < 1.0
    assert hits[-1] == "L40000: ...delve..." and headings[-1] == "L40000: Why not?"
    assert prose.endswith("\\begin{tabular}\nWe delve.")


def _build_as_tool_call(
    abort: threading.Event, outcome: list[str], tex_path: str, tex_bin: str
) -> None:
    """Thread body: run ``build_paper`` as the agent runs a tool call, so a Stop reaches it."""
    token = tool_interrupt.new_tool_call("build_paper")
    tool_interrupt.register_tool_call(token)
    try:
        if abort.is_set():  # teardown may have begun before the tool was registered
            raise tool_interrupt.ToolCallInterrupted
        report = write_paper_sea.build_paper(tex_path, tex_bin)
        tool_interrupt.end_tool_call(token)
        outcome.append(report)
    except tool_interrupt.ToolCallInterrupted:
        outcome.append("stopped")
    finally:
        tool_interrupt.unregister_tool_call(token)


def test_build_paper_stops_with_the_task_and_fails_a_program_it_cannot_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A silent TeX ends with the task's Stop; a flood of output or a file that cannot run fails.

    The programs are Python programs in the ``tex_bin`` directory.  A program that runs longer
    than ``_PASS_SECONDS`` (and a pdftotext longer than its two minutes) is killed like the
    one that floods; no test waits that long, and only a patch could shorten the constants.
    """
    docs = tmp_path / "docs"
    docs.mkdir()
    path = _write(docs, "\\documentclass{article}\\begin{document}Hi.\\end{document}\n", None)
    # Stop reaches a build that waits for a program printing nothing, and kills the program.
    quiet = tex_program(
        tmp_path / "quiet",
        "import os, time\nwith open('pid.tmp', 'w') as out:\n    out.write(str(os.getpid()))\n"
        "os.replace('pid.tmp', 'pid')\ntime.sleep(30)\n",
    )
    outcome: list[str] = []
    abort = threading.Event()
    worker = threading.Thread(target=_build_as_tool_call, args=(abort, outcome, str(path), quiet))
    worker.start()
    try:
        assert wait_for((docs / "pid").exists, timeout=60), "the build never ran its pdflatex"
        pid = int((docs / "pid").read_text())
        assert worker.ident is not None and tool_interrupt.interrupt_tool_call(worker.ident)
        worker.join(10)
    finally:
        abort.set()
        try:
            if worker.is_alive() and worker.ident is not None:
                tool_interrupt.interrupt_tool_call(worker.ident)
        finally:
            worker.join(60)
            assert not worker.is_alive(), "the build worker did not drain"
    assert outcome == ["stopped"]
    # ``pid_alive``: ``os.kill(pid, 0)`` ends a process on Windows, where the program is
    # the last of the build's job to go, a moment after the kill.
    deadline = time.monotonic() + 10
    while pid_alive(pid):
        assert time.monotonic() < deadline, "the Stop left the pdflatex running"
        time.sleep(0.02)
    # A program that floods its output, on either stream, is killed and the build ends there.
    for stream in ("stdout", "stderr"):
        flood = tex_program(
            tmp_path / "flood", f"import sys\nsys.{stream}.buffer.write(bytes(20_000_000))\n"
        )
        lines = write_paper_sea.build_paper(str(path), tex_bin=flood).splitlines()
        assert lines[:4] == [
            "pdflatex 1: exit 124 FAIL",
            "no bibliography requested; bibtex skipped",
            "errors: 1 (limit 0) FAIL",
            "    ! pdflatex killed: more than 16777216 bytes of output",
        ], stream
        assert "pdf: not written FAIL" in lines
    # The two streams are one log: an error on stderr is listed where the program wrote it.
    mixed = tex_program(
        tmp_path / "mixed",
        "import sys\nprint('a.tex:1: first', flush=True)\n"
        "print('! second', file=sys.stderr, flush=True)\nprint('a.tex:3: third', flush=True)\n"
        "sys.exit(1)\n",
    )
    report = write_paper_sea.build_paper(str(path), tex_bin=mixed)
    listed = "errors: 3 (limit 0) FAIL\n    a.tex:1: first\n    ! second\n    a.tex:3: third\n"
    assert "pdflatex 3: exit 1 FAIL\n" + listed in report
    # A file that is no program fails every pass instead of raising: one without the
    # executable bit, which on Windows is one without the extension of a program.
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "pdflatex").write_text("no program\n", encoding="utf-8")
    report = write_paper_sea.build_paper(str(path), tex_bin=str(plain))
    assert report.startswith("pdflatex 1: exit 126 FAIL\n")
    assert "pdflatex 3: exit 126 FAIL" in report
    refused = "is not a valid Win32 application" if IS_WINDOWS else "Permission denied"
    assert gate(report, "errors") == "errors: 1 (limit 0) FAIL" and refused in report
    # A pdftotext that floods gives no last-page figure.
    poppler = tex_program(
        tmp_path / "poppler",
        "import sys\nsys.stdout.buffer.write(bytes(20_000_000))\n",
        "pdftotext",
    )
    monkeypatch.setenv("PATH", poppler + os.pathsep + os.environ.get("PATH", ""))
    assert write_paper_sea.last_page_fill(path) == "?"
    # A last page without text is 0% full, not the fill of the page before it; a
    # pdftotext that fails, or finds no text on any page, gives no figure.
    for script, fill in (
        ("sys.stdout.write('a\\nb\\n\\fa\\n\\f\\f')", "0%"),
        ("sys.stdout.write('a\\nb\\n\\fa\\n\\f')", "50%"),
        ("sys.stdout.write('a\\n\\f'); sys.exit(1)", "?"),
        ("sys.stdout.write('\\f\\f')", "?"),
    ):
        tex_program(tmp_path / "poppler", f"import sys\n{script}\n", "pdftotext")
        assert write_paper_sea.last_page_fill(path) == fill, script


def _build_into(reports: list[str], tex_path: str, tex_bin: str) -> None:
    """Thread body: append the report of ``build_paper(tex_path, tex_bin)`` to *reports*."""
    reports.append(write_paper_sea.build_paper(tex_path, tex_bin))


def test_build_paper_reads_the_source_once_it_holds_the_build_lock(tmp_path: Path) -> None:
    """A source removed while the build waited for another one is reported, not raised."""
    path = _write(tmp_path, "\\begin{document}Hi.\\end{document}\n", None)
    tex_bin = tex_program(tmp_path / "bin", "open('ran', 'w').close()\n")
    reports: list[str] = []
    queued = threading.Thread(target=_build_into, args=(reports, str(path), tex_bin))
    try:
        with write_paper_sea._build_lock(tmp_path):
            queued.start()
            _wait_until_queued(queued)
            path.unlink()
    finally:
        if queued.ident is not None:
            queued.join(60)
            assert not queued.is_alive(), "the queued build did not drain"
    assert reports == [f"no such file: {path}"]
    assert not (tmp_path / "ran").exists()
    if IS_WINDOWS:  # making a link takes a privilege there
        return
    # A name that comes to lead to the old bibliography control file meanwhile is not
    # built: the cleanup would remove the source.
    path = _write(tmp_path, "\\begin{document}Hi.\\end{document}\n", None)
    (tmp_path / "paper.bcf").write_text("kept", encoding="utf-8")
    queued = threading.Thread(target=_build_into, args=(reports, str(path), tex_bin))
    try:
        with write_paper_sea._build_lock(tmp_path):
            queued.start()
            _wait_until_queued(queued)
            path.unlink()
            path.symlink_to("paper.bcf")
    finally:
        if queued.ident is not None:
            queued.join(60)
            assert not queued.is_alive(), "the queued build did not drain"
    assert reports[1] == f"not built: {path} no longer leads to {path}; build again"
    assert (tmp_path / "paper.bcf").read_text(encoding="utf-8") == "kept"
    assert not (tmp_path / "ran").exists()


_HOLD_BUILD_LOCK = """\
import os, sys, time
from pathlib import Path
from kiss.agents.seas.write_paper import write_paper_sea
with write_paper_sea._build_lock(Path(sys.argv[1])):
    open(sys.argv[2], "w").close()
    deadline = time.monotonic() + 120
    while not os.path.exists(sys.argv[3]):
        if time.monotonic() >= deadline:
            raise TimeoutError("the test never released the build lock")
        time.sleep(0.05)
"""


def test_a_build_waits_for_one_of_another_kiss_home(tmp_path: Path) -> None:
    """The build lock is the folder's own: a process with another KISS home holds it too.

    The other process holds the lock until the test releases it; the build started meanwhile
    is watched until it polls the lock and has run nothing by then.  The folder gets no file
    but where folders cannot be locked (Windows), the lock file every build takes there.
    """
    docs, other = tmp_path / "docs", tmp_path / "other"
    docs.mkdir()
    other.mkdir()
    path = _write(docs, "\\begin{document}Hi.\\end{document}\n", None)
    tex_bin = tex_program(tmp_path / "bin", "open('ran', 'w').close()\n")
    held, release = tmp_path / "held", tmp_path / "release"
    # Looked at before the holder locks the folder: the lock file the builds take where
    # the file system locks no folder.
    lock = [] if _folder_lockable(docs) else [write_paper_sea._FOLDER_LOCK_FILE]
    env = source_pinned_env(KISS_HOME=str(other), TMPDIR=str(other))
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_BUILD_LOCK, str(docs), str(held), str(release)], env=env
    )
    reports: list[str] = []
    queued = threading.Thread(target=_build_into, args=(reports, str(path), tex_bin))
    try:
        deadline = time.monotonic() + 60
        while not held.exists():
            assert holder.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        queued.start()
        _wait_until_queued(queued)
        assert sorted(p.name for p in docs.iterdir()) == [*lock, "paper.tex"]
    finally:
        try:
            try:
                release.touch()
                holder.wait(60)
            finally:
                holder.kill()  # nothing once it has exited
                holder.wait(timeout=60)
        finally:
            if queued.ident is not None:
                queued.join(60)
                assert not queued.is_alive(), "the queued build did not drain"
    assert holder.returncode == 0
    assert len(reports) == 1 and reports[0].startswith("pdflatex 1: exit 0\n")
    assert (docs / "ran").exists()


class _StopAtLine:
    """A trace function that raises ``KeyboardInterrupt`` at the *n*-th line the build lock runs.

    Only the lines of :func:`write_paper_sea._build_lock` and those of the descriptor's
    ``close`` while it has a descriptor left to close count (not the call of the object's
    collection that finds it closed), and it raises once at most: the way a Stop lands at
    any step of the release.
    """

    def __init__(self, n: int) -> None:
        self.left = n
        self.raised = False
        self.codes = {
            inspect.unwrap(write_paper_sea._build_lock).__code__,
            write_paper_sea._Descriptor.close.__code__,
        }

    def trace(self, frame: Any, event: str, arg: Any) -> Any:
        """``sys.settrace`` hook: trace only the watched code, and stop at its *n*-th line."""
        if frame.f_code not in self.codes:
            return None
        closed = "self" in frame.f_locals and not frame.f_locals["self"].fds
        if event == "line" and not self.raised and not closed:
            if self.left == 0:
                self.raised = True
                raise KeyboardInterrupt
            self.left -= 1
        return self.trace


def _folder_lockable(folder: Path) -> bool:
    """Whether *folder*'s file system locks a folder's descriptor (Windows and NFS do not)."""
    if IS_WINDOWS:
        return False
    fd = os.open(folder, os.O_RDONLY)
    try:
        return lock_exclusive(fd, blocking=False)
    except OSError:
        return False
    finally:
        os.close(fd)


@pytest.mark.skipif(IS_WINDOWS, reason="Windows opens no folder to lock")
def test_a_stop_while_the_build_lock_is_released_frees_the_folder(tmp_path: Path) -> None:
    """A Stop at any line of leaving the build lock leaks no lock on the folder.

    For every *n* until a release runs to its end, a Stop lands at the *n*-th line of the
    release; another descriptor of the folder then takes the lock at once.
    """
    if not _folder_lockable(tmp_path):
        pytest.skip("the file system locks no folder")
    saved = sys.gettrace()
    n = 0
    while True:
        stop = _StopAtLine(n)
        try:
            with write_paper_sea._build_lock(tmp_path):
                sys.settrace(stop.trace)
        except KeyboardInterrupt:
            if not stop.raised:  # a real one, not the Stop the trace injected
                raise
        finally:
            sys.settrace(saved)
        gc.collect()
        fd = os.open(tmp_path, os.O_RDONLY)
        try:
            assert lock_exclusive(fd, blocking=False), f"the folder stayed locked after line {n}"
        finally:
            os.close(fd)
        if not stop.raised:
            break
        n += 1
    assert n >= 2


def test_build_paper_keeps_its_source_and_never_reports_files_it_did_not_write(
    tmp_path: Path,
) -> None:
    """A source named as a build file, an old .aux that cannot go, a stale PDF: no false build.

    A ``.tex`` that is a link to ``paper.bcf`` would be removed as the old bibliography
    control file; an ``.aux`` left in a folder that refuses its removal would feed this build
    an earlier build's labels and bibliography; a ``pdflatex`` that prints the record of the
    PDF already there, size and all, without writing it, did not write it.
    """
    tex_bin = tex_program(tmp_path / "bin", "open('ran', 'w').close()\n")
    docs = tmp_path / "docs"
    docs.mkdir()
    source = "\\documentclass{article}\\begin{document}Hi.\\end{document}\n"
    (docs / "paper.bcf").write_text(source, encoding="utf-8")
    names = ["paper.bcf"]
    if not IS_WINDOWS:  # making a link takes a privilege there
        (docs / "paper.tex").symlink_to("paper.bcf")
        names.append("paper.tex")
    for name in names:
        assert write_paper_sea.build_paper(str(docs / name), tex_bin) == (
            f"not built: {docs / 'paper.bcf'} has the name of a file the build removes or "
            "writes (paper.bcf); rename the source to paper.tex"
        )
    assert (docs / "paper.bcf").read_text(encoding="utf-8") == source
    assert not (docs / "ran").exists()

    if not IS_WINDOWS and os.geteuid() != 0:  # root removes files from any folder
        (docs / "paper.tex").unlink()
        path = _write(docs, source, None)
        # A folder this process cannot open may be locked by another: no build.
        docs.chmod(0o333)
        try:
            report = write_paper_sea.build_paper(str(path), tex_bin)
        finally:
            docs.chmod(0o755)
        assert report.startswith("not built: [Errno 13] "), report
        (docs / "paper.aux").write_text("\\bibdata{old}\n", encoding="utf-8")
        docs.chmod(0o555)
        try:
            report = write_paper_sea.build_paper(str(path), tex_bin)
        finally:
            docs.chmod(0o755)
        assert report.startswith("not built: the paper.aux of an earlier build stays: "), report
        assert not (docs / "ran").exists()

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.5 old")
    size = "{os.path.getsize('paper.pdf')}"
    record = f'import os\nprint(f"Output written on paper.pdf (17 pages, {size} bytes).")\n'
    stale = tex_program(tmp_path / "stale", record)
    path = _write(tmp_path, source, None)
    lines = write_paper_sea.build_paper(str(path), stale).splitlines()
    assert "pages: ?" in lines and "pdf: not written FAIL" in lines
    fresh = tex_program(tmp_path / "fresh", f"open('paper.pdf', 'wb').write(b'x')\n{record}")
    lines = write_paper_sea.build_paper(str(path), fresh).splitlines()
    assert "pages: 17" in lines and f"pdf: {pdf}" in lines


def test_agent_gets_the_rules_and_the_tools_and_the_real_gate_report(tmp_path: Path) -> None:
    """With the SEA's configuration the model sees ``check_paper``/``build_paper`` and real output.

    The scripted model calls ``check_paper`` on the fixture and finishes
    with what the tool returned.  The test checks the offered tools, that
    the default system prompt was kept and the rules appended, and that
    the real gate report flowed through the tool-result message.
    """
    path = _write(tmp_path, _SLOPPY_TEX, _SLOPPY_BIB)
    results = assert_appending_sea_run(
        WritePaperSea(),
        f"Review {path} for AI slop; do not edit.",
        [
            tool_call_body("check_paper", {"tex_path": str(path)}, prompt_tokens=500),
            finish_body("<pre>summary: 7 gate(s) failed</pre>", prompt_tokens=600),
        ],
        tmp_path,
        tools={"check_paper", "build_paper", "Bash", "run_parallel", "go_to_url", "finish"},
        system_prompt=write_paper_sea.SYSTEM_PROMPT,
        anchors=("# Paper-writing agent", "Em dashes: zero in prose"),
        summary="7 gate(s) failed",
    )
    assert len(results) == 1, results
    assert "summary: 7 gate(s) failed" in results[0]
    assert "antithesis: 6 (limit 5) FAIL" in results[0]

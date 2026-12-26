# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the bundled ``/write_patent`` agent.

Module under test: :mod:`kiss.agents.seas.write_patent.write_patent_sea`.  The gate
tests run ``check_patent`` on real Markdown drafts; the build tests run pdflatex when it
is installed and skip otherwise; the agent test runs the SEA against a scripted model
server (``conftest.run_sea``) so the rules, the tools and the real gate report are what
the agent sees.
"""

import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from kiss.agents.seas.write_paper import write_paper_sea
from kiss.agents.seas.write_patent import definiteness, write_patent_sea
from kiss.core import file_lock
from kiss.tests.agents.seas.conftest import claim_findings, gate, tex_program
from kiss.tests.agents.seas.sea_contract import assert_appending_sea_run, assert_no_removed_getters
from kiss.tests.agents.sorcar.local_model_server import finish_body, tool_call_body
from kiss.tests.conftest import posix_only

_CLEAN_DRAFT = """\
# Log-Structured Key-Value Store With Tiered Compaction

## TECHNICAL FIELD

This description relates to storage engines, and more particularly to key-value stores
that keep records in sorted runs on a drive.

## BACKGROUND

A log-structured store appends incoming records to a log and later merges sorted runs.
Merging every run into one level amplifies writes by the number of levels.

## SUMMARY

In some embodiments, a storage node 102 receives a write request 104 that includes a
record 106, appends the record 106 to a write-ahead log 108, and stores the record 106 in
a first sorted run 110 of a plurality of sorted runs 110, 112 held on a drive 114. A
compaction scheduler 116 merges at most two sorted runs 110, 112 at a time when a size
ratio between them is below a threshold.

## BRIEF DESCRIPTION OF THE DRAWINGS

FIG. 1 is a block diagram of a storage node according to some embodiments.

FIG. 2 is a flow chart of a compaction method according to some embodiments.

## DETAILED DESCRIPTION

Referring to FIG. 1, a storage node 102 includes a drive 114 and a compaction scheduler
116. In some embodiments, the storage node 102 receives a write request 104 over a
network and appends the record 106 of the write request 104 to a write-ahead log 108
before it stores the record 106 in a first sorted run 110. The compaction scheduler 116
is configured to compare the size of the first sorted run 110 with the size of a second
sorted run 112 and to merge the two sorted runs 110, 112 when the size ratio is below a
threshold, for example a threshold between 4 and 16.

![FIG. 1](figures/fig1.png)

Referring to FIG. 2, a method 200 includes receiving 202 the write request 104, appending
204 the record 106 to the write-ahead log 108, storing 206 the record 106 in the first
sorted run 110, and scheduling 208 a compaction that merges at most two sorted runs at a
time. In other embodiments the storage node 102 is a virtual machine; the drive 114 may be
a solid-state drive or a network block device.

![FIG. 2](figures/fig2.png)

## CLAIMS

What is claimed is:

1. A method comprising:
    receiving, at a storage node, a write request that includes a record;
    appending the record to a write-ahead log;
    storing the record in a first sorted run of a plurality of sorted runs held on a drive; and
    scheduling a compaction that merges the first sorted run with a second sorted run of the
    plurality of sorted runs when a size ratio between the first sorted run and the second
    sorted run is below a threshold.

2. The method of claim 1, wherein the threshold is between 4 and 16.

3. The method of claim 1 or 2, wherein the compaction merges at most two sorted runs at a time.

4. A storage node comprising:
    a drive that holds a plurality of sorted runs; and
    a compaction scheduler configured to merge a first sorted run of the plurality of sorted
    runs with a second sorted run of the plurality of sorted runs when a size ratio between
    the first sorted run and the second sorted run is below a threshold.

## ABSTRACT

A storage node receives a write request that includes a record, appends the record to a
write-ahead log and stores the record in a first sorted run held on a drive. A compaction
scheduler merges the first sorted run with a second sorted run when a size ratio between
the two runs is below a threshold, so that at most two runs are merged at a time.
"""

_SLOPPY_DRAFT = (
    """\
# An Improved Widget

## SUMMARY

The present invention provides a widget 102 — it is well known that widgets are conventional.
It is essential that the widget 102 must always spin.
The widget 102 must always spin. The widget 102 must always spin.

## BACKGROUND

Figure 1 shows a prior art widget. The widget 102 must always spin.

BACKGROUND

Repeated heading.

## DETAILED DESCRIPTION

FIG. 2 shows a frame 104 of the widget 102. The gear 102 engages the frame 104, as shown
in Fig. 3. The spindle is hollow steel.

![FIG. 2](figures/fig2.png)

## ABSTRACT

Said widget comprises means for spinning. """
    + "The widget spins. " * 75
    + """

A second paragraph of the abstract.

## CLAIMS

1. A widget comprising a spindle substantially aligned with the gadget. The spindle spins
3. The widget of claim 1, wherein said spindle includes means for spinning.
4. The widget of claims 1 and 3, wherein the spindle is made of steel.
5. The widget of claim 4 or 3, wherein the spindle is hollow.
6. The widget of claim 7, wherein the spindle is red.
7. The widget of claim 1.
8. A frame.
9. A gear with teeth.
10. A base having a foot.
"""
)


def _write(tmp_path: Path, text: str, figures: int = 0) -> Path:
    """Write *text* as ``draft.md`` under *tmp_path* with *figures* 1-bit PNG figures."""
    path = tmp_path / "draft.md"
    tmp_path.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    (tmp_path / "figures").mkdir(exist_ok=True)
    for n in range(1, figures + 1):
        Image.new("1", (200, 100), 1).save(tmp_path / "figures" / f"fig{n}.png")
    return path


def _names(folder: Path) -> list[str]:
    """The sorted names in *folder*, less the lock file of a build on Windows or NFS."""
    lock = write_paper_sea._FOLDER_LOCK_FILE
    return sorted(p.name for p in folder.iterdir() if p.name != lock)


def test_check_patent_passes_the_clean_draft(tmp_path: Path) -> None:
    """A draft laid out per 37 CFR 1.77 with sound claims gets zero FAIL lines."""
    path = _write(tmp_path, _CLEAN_DRAFT, figures=2)
    report = write_patent_sea.check_patent(str(path))
    assert "FAIL" not in report, report
    assert report.endswith("summary: 0 gate(s) failed")
    assert gate(report, "sections missing") == "sections missing: 0 (limit 0) PASS; 37 CFR 1.77(b)"
    for name in ("claims repeating an earlier claim", "antecedent basis problems"):
        assert gate(report, name).startswith(f"{name}: 0 (limit 0) PASS")
    # A candidate is listed, not failed: the scan cannot tell that the plurality of claim 1
    # holds the first sorted run and the second.
    assert gate(report, "antecedent basis to check").startswith(
        "antecedent basis to check: 1 (list only) CHECK"
    )
    assert gate(report, "figure cross-references").startswith("figure cross-references: 0 ")
    assert gate(report, "claim numbering").startswith("claim numbering: 0 ")
    assert gate(report, "excess-claim fees").startswith("excess-claim fees: 1 (list only) CHECK")
    assert "    multiple dependent claims [3]: 37 CFR 1.16(j) fee" in report
    assert "    'hold' (claims [4])" in report
    assert gate(report, "words") == "words: 334 description, 67 abstract; 4 claims"
    # The EP rules expect two-part claims and only list multiple dependencies.
    ep = write_patent_sea.check_patent(str(path), "EP")
    assert gate(ep, "independent claims not in two-part form").startswith(
        "independent claims not in two-part form: 2 (list only) CHECK; EPC Rule 43(1)"
    )
    assert gate(ep, "excess-claim fees") == (
        "excess-claim fees: 0 (list only) PASS; 37 CFR 1.16(h)-(j) or EPO Rule 45"
    )
    assert write_patent_sea.check_patent(str(tmp_path / "gone.md")) == (
        f"no such file: {tmp_path / 'gone.md'}"
    )


def test_check_patent_flags_every_defect_of_the_sloppy_draft(tmp_path: Path) -> None:
    """Every section, claim, figure and prose gate fires on the sloppy draft."""
    path = _write(tmp_path, _SLOPPY_DRAFT)
    report = write_patent_sea.check_patent(str(path))
    assert report.endswith("summary: 19 gate(s) failed")
    assert "    BRIEF DESCRIPTION OF THE DRAWINGS (figures are mentioned)" in report
    assert gate(report, "sections out of order").startswith(
        "sections out of order: 1 (limit 0) FAIL"
    )
    assert (
        "    SUMMARY L3, BACKGROUND L9, BACKGROUND L13, DETAILED DESCRIPTION L17, ABSTRACT L24, "
        "CLAIMS L30" in report
    )
    assert gate(report, "sections repeated") == "sections repeated: 1 (limit 0) FAIL"
    assert gate(report, "title wording") == "title wording: 1 (limit 0) FAIL; MPEP 606"
    assert gate(report, "abstract words over limit") == (
        "abstract words over limit: 1 (limit 0) FAIL; 237 words (limit 150, 37 CFR 1.72(b))"
    )
    assert "    2 paragraphs" in report
    assert gate(report, "abstract wording").startswith("abstract wording: 2 (limit 0) FAIL")
    assert "    no 'What is claimed is:' line" in report
    assert (
        "    claims numbered [1, 3, 4, 5, 6, 7, 8, 9, 10], expected [1, 2, 3, 4, 5, 6, 7, 8, 9]"
        in report
    )
    assert "    claim 1 (L32): 2 sentences" in report
    assert "    claim 1 (L32): no terminal period" in report
    assert "    claim 6 depends from claim 7" in report
    assert "    claim 4: refer to the claims in the alternative ('claim 1 or 2')" in report
    assert "    claim 5 is a multiple dependent claim depending from one" in report
    assert "    4 independent claims (3 in the basic fee)" in report
    assert "    multiple dependent claims [4, 5]: 37 CFR 1.16(j) fee" in report
    # No claim introduces a gadget, and claim 6 depends from no earlier claim: candidates.
    assert gate(report, "antecedent basis problems").startswith(
        "antecedent basis problems: 0 (limit 0) PASS"
    )
    assert gate(report, "antecedent basis to check").startswith(
        "antecedent basis to check: 3 (list only) CHECK"
    )
    assert "    claim 1 (L32): 'the gadget' has no antecedent\n" in report
    assert "    claim 6 (L36): 'The widget' has no antecedent\n" in report
    assert "'said spindle'" not in report  # claim 1 introduced "a spindle substantially aligned"
    assert "    claim 1: substantially" in report
    assert "    claim 3: means for" in report
    assert "    claim 3: said" in report
    assert gate(report, "independent claims without a transition").startswith(
        "independent claims without a transition: 2 (list only) CHECK"
    )
    assert "    claim 7" in report.split("dependent claims without a further limitation")[1]
    assert (
        "    'gadget' (claims [1])" in report
        and "'mean'" not in report
        and "'include'" not in report
    )
    assert "    FIG. 3 in DETAILED DESCRIPTION but not in BRIEF DESCRIPTION" in report
    assert "    figures numbered [2, 3], expected 1..2" in report
    assert "    FIG. 3 is described but has no image" in report
    # The text under the first BACKGROUND heading is checked too (the repeated heading does
    # not replace it), and every hit names its line of the draft.
    assert gate(report, "figure wording") == "figure wording: 2 (limit 0) FAIL; write 'FIG. N'"
    assert "    L11: ...Figure 1 shows a prior art widget. The widget 102 must alw..." in report
    assert "    L20: ...in Fig. 3. The spindle is hollow steel...." in report
    assert "    L26: ...Said widget comprises means for spinning. The widget s..." in report
    assert "    102: gear, widget" in report
    assert gate(report, "invention talk").startswith("invention talk: 1 (limit 0) FAIL")
    assert gate(report, "prior-art admissions").startswith("prior-art admissions: 3 (limit 0) FAIL")
    assert gate(report, "absolute terms").startswith("absolute terms: 9 (list only) CHECK")
    assert gate(report, "em dashes").startswith("em dashes: 1 (limit 0) FAIL")
    assert "    L7, L7, L11: the widget 102 must always spin." in report
    assert gate(report, "words") == "words: 80 description, 237 abstract; 9 claims"
    # Under the EP rules the multiple-dependency gates only list and two-part form is expected.
    ep = write_patent_sea.check_patent(str(path), "EP")
    assert gate(ep, "multiple dependent claims not in the alternative").endswith(
        "CHECK; 37 CFR 1.75(c)"
    )
    assert gate(ep, "multiple dependent claim depending from another").endswith(
        "CHECK; 37 CFR 1.75(c)"
    )
    assert gate(ep, "independent claims not in two-part form").startswith(
        "independent claims not in two-part form: 4 (list only) CHECK"
    )
    assert "4 independent claims" not in ep


def test_check_patent_title_abstract_and_claim_count_edge_cases(tmp_path: Path) -> None:
    """A missing title, an over-long title, 21 claims and a claim set with no independent claim."""
    claims = ["1. A method comprising a step of mixing."] + [
        f"{n}. The method of claim 1, wherein the step further comprises stirring {n} times."
        for n in range(2, 22)
    ]
    path = _write(
        tmp_path,
        "## DETAILED DESCRIPTION\n\nA method mixes and stirs.\n\n## CLAIMS\n\n"
        "What is claimed is:\n\n" + "\n".join(claims) + "\n\n## ABSTRACT\n\nA method mixes.\n",
    )
    report = write_patent_sea.check_patent(str(path))
    assert "    TITLE (a '# <title>' line before the first section)" in report
    assert "    21 claims counted for fees (20 in the basic fee)" in report
    assert (
        gate(report, "title characters")
        == "title characters: 0 (limit 0) PASS; 0 characters (limit 500, 37 CFR 1.72(a))"
    )
    long_title = "# " + "Word " * 120
    path = _write(
        tmp_path,
        long_title + "\n\n## CLAIMS\n\n1. The method of claim 2.\n2. The method of claim 1.\n",
    )
    report = write_patent_sea.check_patent(str(path))
    assert gate(report, "title characters").startswith(
        "title characters: 1 (limit 0) FAIL; 599 characters"
    )
    assert "    no independent claim" in report
    assert "    claim 1 depends from claim 2" in report
    assert gate(report, "sections missing").startswith("sections missing: 4 (limit 0) FAIL")
    path = _write(tmp_path, "# Title\n\n## CLAIMS\n\nWhat is claimed is:\n")
    assert "    no claims" in write_patent_sea.check_patent(str(path))
    assert write_patent_sea.check_patent(str(path), "EP").count("two-part form: 0 ") == 1


def test_draft_parsing_sections_claims_and_dependencies() -> None:
    """Heading forms, body text, claim continuation lines and every dependency wording parse."""
    section_name = write_patent_sea.section_name
    assert section_name("**Detailed Description:**") == "DETAILED DESCRIPTION"
    assert section_name("WHAT IS CLAIMED IS:") == "CLAIMS"
    assert section_name("## Notes") is None
    assert section_name("Background") is None
    assert section_name("") is None
    # A line indented by four spaces or a tab is text, here of a display block, not a heading.
    assert section_name("   FIELD") == "TECHNICAL FIELD" and section_name("\tFIELD") is None
    draft = write_patent_sea.Draft("## DETAILED DESCRIPTION\n\n    HEADER\n    FIELD\n    CLAIMS\n")
    assert draft.order == [("DETAILED DESCRIPTION", 1)]
    assert write_patent_sea.blocks(draft)[2:] == [("display", "HEADER\nFIELD\nCLAIMS")]
    draft = write_patent_sea.Draft(
        "## BACKGROUND\n# not a title\n\n## CLAIMS\n1. A method comprising:\n"
        "    a step; and\n\n    another step.\n2. The method of claim 1, wherein the step runs.\n"
    )
    assert draft.title == ""
    assert draft.text("BACKGROUND") == "# not a title\n"
    assert [(n, line) for n, line, _ in draft.claims] == [(1, 5), (2, 9)]
    assert draft.claims[0][2] == "A method comprising:\na step; and\nanother step."
    assert draft.figures == []
    # The claims a claim names are (low, high) ranges, joined where they overlap or touch.
    parents = write_patent_sea.claim_parents
    assert parents("The widget of claims 1 and 3, wherein") == ([(1, 1), (3, 3)], False)
    assert parents("The widget of claim 4 or 3, wherein") == ([(3, 4)], True)
    assert parents("The method of any one of claims 1 to 3,") == ([(1, 3)], True)
    assert parents("The system according to one of claims 1 to 3,") == ([(1, 3)], True)
    assert parents("The method of claims 1-3,") == ([(1, 3)], False)
    assert parents("The method of claim 1, 2 or 3,") == ([(1, 3)], True)
    assert parents("A frame.") == ([], True)
    # Under its heading the preamble in capitals is text of the section, not a second CLAIMS
    # heading that would render the claims twice; without a heading it still opens the section.
    claims = "WHAT IS CLAIMED IS:\n\n1. A method comprising a step.\n"
    draft = write_patent_sea.Draft("# T\n\n## CLAIMS\n\n" + claims)
    assert draft.order == [("CLAIMS", 3)]
    assert write_patent_sea.blocks(draft)[2:] == [
        ("free", "WHAT IS CLAIMED IS:"),
        ("claim", "1. A method comprising a step."),
    ]
    assert write_patent_sea.Draft("# T\n\n" + claims).order == [("CLAIMS", 3)]
    # The item after a range is its own, not the end of a second range.
    assert parents("The system of any of claims 1-2, 5 or 7,") == ([(1, 2), (5, 5), (7, 7)], True)
    assert parents("The system of claims 1-2, 5-6, or 8,") == ([(1, 2), (5, 6), (8, 8)], True)
    # A range is never expanded, however wide, however often repeated and whichever end is
    # written first; digits too many to be a number read as one no claim has.
    assert parents("The method of claims 1 to 2000000,") == ([(1, 2000000)], False)
    assert parents("The method of any of claims 2000000-1,") == ([(1, 2000000)], True)
    repeated = ", ".join(["1-1000"] * 50)
    assert parents(f"The method of any one of claims {repeated},") == ([(1, 1000)], True)
    assert parents(f"The method of claim {'7' * 5000},") == ([(10**9, 10**9)], True)
    sentences = write_patent_sea._sentence_count
    assert sentences("A circuit comprising a signal. Another circuit responds.") == 2
    assert sentences("A motor having a terminal. It revs. Then it stops.") == 3
    assert sentences("The node of FIG. 2 of Doe et al. weighing 1.5 kg, i.e. a light node.") == 1
    assert write_patent_sea._tex("A & B % $5 #1 x_y {z} ~ ^ \\ 50%") == (
        "A \\& B \\% \\$5 \\#1 x\\_y \\{z\\} \\textasciitilde{} \\textasciicircum{} "
        "\\textbackslash{} 50\\%"
    )
    singular = write_patent_sea._singular
    assert [singular(w) for w in ("entries", "batches", "nodes", "bus", "class", "ies")] == [
        "entry",
        "batch",
        "node",
        "bus",
        "class",
        "ies",
    ]


def test_antecedent_scan_resolves_quantifiers_modifiers_and_skips() -> None:
    """Introductions with quantifiers and modifiers resolve later definite phrases."""
    draft = write_patent_sea.Draft(
        "## CLAIMS\nWhat is claimed is:\n"
        "1. A method comprising: receiving a plurality of nodes and at least one sorted run; "
        "merging the nodes with the run; and sending the same run to the gadget.\n"
        "2. The method of claim 1, wherein the gadget stores the sorted run and the "
        "following step repeats.\n"
    )
    # "the nodes", "the run", "the same run" and "the sorted run" have their antecedents and
    # "the following step" names none; "the gadget" is reported once, where it is first said.
    assert claim_findings(draft) == [(1, "antecedent basis", "'the gadget' has no antecedent")]


@pytest.mark.usefixtures("tex_bin")
def test_build_patent_writes_docx_and_pdfs(tmp_path: Path) -> None:
    """The clean draft builds a numbered DOCX, a specification PDF and a drawings PDF."""
    path = _write(tmp_path, _CLEAN_DRAFT, figures=2)
    # Names that the PDFs are published under are links to another file: the build puts
    # its files in their place and writes nothing through them (nor into the draft, had
    # one become a link to it after the build looked).  A draft.log is not the build's.
    kept = tmp_path / "kept.txt"
    kept.write_text("kept", encoding="utf-8")
    for name in ("draft.pdf", "draft_drawings.pdf", "draft.log"):
        os.link(kept, tmp_path / name)
    report = write_patent_sea.build_patent(str(path))
    assert report.splitlines() == [
        f"docx: {tmp_path / 'draft.docx'}",
        "draft.tex errors: 0 (limit 0) PASS",
        f"pdf: {tmp_path / 'draft.pdf'} (4 pages)",
        "draft_drawings.tex errors: 0 (limit 0) PASS",
        f"pdf: {tmp_path / 'draft_drawings.pdf'} (2 pages)",
        "paragraphs numbered: 7; claims: 4; abstract words: 67",
    ]
    assert kept.read_text(encoding="utf-8") == "kept"
    assert (tmp_path / "draft.pdf").read_bytes().startswith(b"%PDF-")
    # Each document leaves its source and its PDF: pdflatex's .aux and .log are not kept,
    # and the draft.log that was there is neither replaced nor deleted.
    suffixes = (".tex", ".pdf")
    built = [f"{stem}{suffix}" for stem in ("draft", "draft_drawings") for suffix in suffixes]
    assert _names(tmp_path) == sorted(
        ["draft.docx", "draft.log", "draft.md", "figures", "kept.txt", *built]
    )
    assert (tmp_path / "draft.log").samefile(kept)
    with zipfile.ZipFile(tmp_path / "draft.docx") as archive:
        document = archive.read("word/document.xml").decode()
    assert "[0001]" in document and "[0007]" in document and "[0008]" not in document
    assert "What is claimed is:" in document and "ABSTRACT" in document
    tex = (tmp_path / "draft.tex").read_text(encoding="utf-8")
    assert "\\begin{center}CLAIMS\\end{center}" in tex and "1. A method comprising:" in tex
    assert "\\textbf{[0001]}" in tex and "\\textbf{[0008]}" not in tex
    drawings = (tmp_path / "draft_drawings.tex").read_text(encoding="utf-8")
    assert "figures/fig2.png" in drawings and "FIG. 2" in drawings
    # A stem as long as a file name may be with ``_drawings.tex`` after it builds as well:
    # the name pdflatex works under does not grow with it.
    long = path.with_name("x" * 210 + ".md")
    long.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    report = write_patent_sea.build_patent(str(long))
    assert f"pdf: {long.with_name('x' * 210 + '_drawings.pdf')} (2 pages)" in report.splitlines()
    # A draft without figures builds no drawings PDF; a missing image file fails that build.
    path = _write(
        tmp_path / "plain",
        "# T\n\n## CLAIMS\n\nWhat is claimed is:\n\n1. A method comprising a step.\n\n"
        "## ABSTRACT\n\nA method.\n",
    )
    report = write_patent_sea.build_patent(str(path))
    assert "drawings: none (no ![FIG. N](path) images in the draft)" in report
    assert report.endswith("paragraphs numbered: 0; claims: 1; abstract words: 2")
    path = _write(
        tmp_path / "broken",
        "# T\n\n## DETAILED DESCRIPTION\n\nFIG. 1 shows a step 102.\n\n![](figures/missing.png)\n\n"
        "## CLAIMS\n\n1. A method comprising a step.\n",
    )
    report = write_patent_sea.build_patent(str(path))
    assert "draft_drawings.tex errors: 1 (limit 0) FAIL" in report
    assert f"pdf: {tmp_path / 'broken' / 'draft_drawings.pdf'} not written FAIL" in report
    assert "FIG. 1" in (tmp_path / "broken" / "draft_drawings.tex").read_text(encoding="utf-8")
    # The error line of the failed run is reported from pdflatex's output; its log and the
    # PDF it made without the image are not left in the directory.
    assert "File `figures/missing.png'" in report
    files = " ".join(_names(tmp_path / "broken"))
    assert files == "draft.docx draft.md draft.pdf draft.tex draft_drawings.tex figures"


_TABLE_DRAFT = (
    "# T\n\n## DETAILED DESCRIPTION\n\nTable 1 lists the weights & thresholds.\n\n"
    "| Modality type | Event type of the hypothesis | w | v |\n|---|---|---|---|\n"
    "| **RGB camera** | fire | 0.40 | 0.40 |\n| Thermal camera | fire | 0.90 |\n\n"
    "| a | b |\n|:--|--:|\n| 1 | 2 |\n\nA paragraph after the tables.\n\n"
    "| not a table\nbecause this line has no pipe |\n\n"
    "## CLAIMS\n\nWhat is claimed is:\n\n1. A method comprising a step.\n\n"
    "## ABSTRACT\n\nA method.\n"
)


def test_build_patent_renders_markdown_tables(tmp_path: Path) -> None:
    """Pipe tables become bordered DOCX tables and LaTeX tabularx; prose is still numbered."""
    path = _write(tmp_path, _TABLE_DRAFT)
    kinds = [kind for kind, _ in write_patent_sea.blocks(write_patent_sea.Draft(_TABLE_DRAFT))]
    assert kinds == ["title", "heading", "para", "table", "table", "para", "para", "heading"] + [
        "free",
        "claim",
        "heading",
        "free",
    ]
    rows = write_patent_sea.table_rows(
        "| Modality type | Event type of the hypothesis | w | v |\n|---|---|---|---|\n"
        "| **RGB camera** | fire | 0.40 | 0.40 |\n| Thermal camera | fire | 0.90 |"
    )
    assert rows == [
        ["Modality type", "Event type of the hypothesis", "w", "v"],
        ["RGB camera", "fire", "0.40", "0.40"],
        ["Thermal camera", "fire", "0.90", ""],
    ]
    assert write_patent_sea.table_rows("| one line only |") == []
    assert write_patent_sea.table_rows("not a | table\nno separator | here") == []
    assert write_patent_sea.table_rows("A | B\n--- | ---\n1 | 2") == [["A", "B"], ["1", "2"]]
    assert write_patent_sea.table_rows("| A | B |\n|---|---|\n| left\\|right | end |") == [
        ["A", "B"],
        ["left|right", "end"],
    ]
    assert write_patent_sea.table_rows("| A | B | C |\n|:--|:-:|--:|\n||middle||") == [
        ["A", "B", "C"],
        ["", "middle", ""],
    ]
    assert write_patent_sea.table_rows("| A | B |\n|---|---|\n| - | - |\n| 1 |") == [
        ["A", "B"],
        ["-", "-"],
        ["1", ""],
    ]
    # One ragged row would pad 200 rows with 99 empty cells each: past the cap the build
    # refuses the draft and writes nothing.  A table as wide as it is dense is built.
    ragged = "| A |\n|---|\n" + "| a |\n" * 199 + "|" * 101
    with pytest.raises(ValueError, match="lacks 19800 cells of its widest row"):
        write_patent_sea.table_rows(ragged)
    dense = "| h " * 10 + "|\n" + "|---" * 10 + "|\n" + ("| c " * 10 + "|\n") * 1000
    section = "# T\n\n## DETAILED DESCRIPTION\n\n"
    big = _write(tmp_path / "big", f"{section}Table 1.\n\n{dense}\nEnd.\n")
    assert write_patent_sea.build_patent(str(big), tex_bin=str(tmp_path)).endswith(
        "paragraphs numbered: 2; claims: 0; abstract words: 0"
    )
    with zipfile.ZipFile(tmp_path / "big" / "draft.docx") as archive:
        assert archive.read("word/document.xml").decode().count("<w:tr>") == 1001
    bad = _write(tmp_path / "ragged", f"{section}{ragged}\n")
    assert write_patent_sea.build_patent(str(bad), tex_bin=str(tmp_path)) == (
        "not built: the table headed '| A |' lacks 19800 cells of its widest row (limit 10000); "
        "give each row the same cells"
    )
    assert _names(tmp_path / "ragged") == ["draft.md", "figures"]
    # A paragraph whose every line is indented is a display block, whatever its pipes: a
    # table would drop its second line as the separator.
    indented = write_patent_sea.Draft("## SUMMARY\n\n    A | B\n    - | -\n\t5 | 3\n")
    assert write_patent_sea.blocks(indented)[2:] == [("display", "A | B\n- | -\n5 | 3")]
    report = write_patent_sea.build_patent(str(path), tex_bin=str(tmp_path))
    assert report.endswith("paragraphs numbered: 3; claims: 1; abstract words: 2")
    with zipfile.ZipFile(tmp_path / "draft.docx") as archive:
        document = archive.read("word/document.xml").decode()
    assert document.count("<w:tbl>") == 2 and document.count("<w:tr>") == 5
    assert "<w:b/>" in document and "RGB camera" in document
    assert "weights &amp; thresholds" in document
    tex = (tmp_path / "draft.tex").read_text(encoding="utf-8")
    assert "\\usepackage{tabularx}" in tex and tex.count("\\begin{tabularx}") == 2
    assert "\\begin{tabularx}{\\textwidth}{|X|X|l|l|}" in tex  # long cells wrap, short ones do not
    assert "\\begin{tabularx}{\\textwidth}{|X|l|}" in tex  # at least one column wraps
    assert "\\textbf{Modality type} & \\textbf{Event type of the hypothesis}" in tex
    assert "Thermal camera & fire & 0.90 &  \\\\" in tex
    # A tab inside a cell is a space of that cell, not a column boundary of the rendered row.
    assert write_patent_sea.table_rows("| Test\tname | ID |\n|---|---|\n| Map\t1 | 2 |") == [
        ["Test name", "ID"],
        ["Map 1", "2"],
    ]
    path = _write(tmp_path / "tab", _TABLE_DRAFT.replace("| a | b |", "| a\tz | b |"))
    write_patent_sea.build_patent(str(path), tex_bin=str(tmp_path))
    tex = (tmp_path / "tab" / "draft.tex").read_text(encoding="utf-8")
    assert "\\textbf{a z} & \\textbf{b}" in tex and tex.count("\\begin{tabularx}") == 2


@pytest.mark.usefixtures("tex_bin")
def test_build_patent_compiles_markdown_tables(tmp_path: Path) -> None:
    """The tabularx tables of a Markdown draft compile with no LaTeX error."""
    path = _write(tmp_path, _TABLE_DRAFT)
    assert "draft.tex errors: 0 (limit 0) PASS" in write_patent_sea.build_patent(str(path))


@pytest.mark.usefixtures("tex_bin")
def test_build_patent_keeps_the_lines_of_an_indented_block(tmp_path: Path) -> None:
    """An indented block (one equation per line) keeps its lines, unnumbered, in DOCX and PDF.

    The PDF also shows the draft's Greek letters, mathematical signs and the sub- and
    superscripts of digits, Latin letters and signs, which pdflatex rejects as text, and
    ``<<`` and ``--``, which its fonts would join into one sign.  An apostrophe prints as the
    fonts' curly one, two of them as two; a subscript schwa has no LaTeX and fails the build.
    """
    if not shutil.which("pdftotext"):
        pytest.skip("pdftotext is not installed")
    block = "    S  = 1 - w_i * c_i      (support term)\n\tP  = 1 - v_j * d_j\n    FC = S * P\n"
    path = _write(
        tmp_path,
        f"# T\n\n## DETAILED DESCRIPTION\n\nThe terms are fused. Then\n\n{block}\n"
        "where w_i is a weight.\n\n    Not a block:\nits second line is not indented.\n\n"
        "Shift x << 2 when θ ≤ α₂ -- never for x ∈ ℝ; it's ''so'' for tₙ and 10⁻⁴ Β.\n\n"
        + _SHORT_DRAFT.removeprefix("# T\n\n"),
    )
    report = write_patent_sea.build_patent(str(path))
    assert "draft.tex errors: 0 (limit 0) PASS" in report and "paragraphs numbered: 4;" in report
    with zipfile.ZipFile(tmp_path / "draft.docx") as archive:
        document = archive.read("word/document.xml").decode()
    docx = re.sub("<[^>]+>", "", document.replace("<w:br/>", "\n").replace("</w:p>", "\n"))
    pdftotext = ["pdftotext", str(tmp_path / "draft.pdf"), "-"]
    pdf = subprocess.run(
        pdftotext, capture_output=True, encoding="utf-8", check=True, timeout=120
    ).stdout
    for line in ("S = 1 - w_i * c_i (support term)", "P = 1 - v_j * d_j", "FC = S * P"):
        assert f"    {line}" in docx.splitlines() and line in pdf.splitlines()
    assert "[0003]    Not a block: its second line is not indented." in docx.splitlines()
    shown = "[0004] Shift x << 2 when θ ≤ α2 -- never for x ∈ R; it’s ’’so’’ for tn and 10−4 B."
    assert shown in pdf.splitlines()
    path.write_text(path.read_text(encoding="utf-8").replace("α₂", "αₔ"), encoding="utf-8")
    assert "Unicode character ₔ (U+2094)" in write_patent_sea.build_patent(str(path))


def test_build_patent_without_pdflatex_and_missing_draft(tmp_path: Path) -> None:
    """Without pdflatex the DOCX and LaTeX sources are still written; a missing draft errors."""
    path = _write(tmp_path, _CLEAN_DRAFT, figures=2)
    report = write_patent_sea.build_patent(str(path), tex_bin=str(tmp_path))
    assert (
        f"draft.pdf: pdflatex not found ({tmp_path / 'pdflatex'}), "
        f"LaTeX source written to {tmp_path / 'draft.tex'}" in report
    )
    assert (tmp_path / "draft.docx").is_file() and (tmp_path / "draft_drawings.tex").is_file()
    assert not (tmp_path / "draft.pdf").exists()
    assert (
        write_patent_sea.build_patent(str(tmp_path / "gone.md"))
        == f"no such file: {tmp_path / 'gone.md'}"
    )
    # A title-only draft and an empty CLAIMS section still build (the gates report them).
    path = _write(tmp_path / "title", "# Only a title\n")
    report = write_patent_sea.build_patent(str(path), tex_bin=str(tmp_path))
    assert report.endswith("paragraphs numbered: 0; claims: 0; abstract words: 0")
    path = _write(tmp_path / "empty", "# T\n\n## CLAIMS\n\nWhat is claimed is:\n")
    write_patent_sea.build_patent(str(path), tex_bin=str(tmp_path))
    tex = (tmp_path / "empty" / "draft.tex").read_text(encoding="utf-8")
    assert "What is claimed is:" in tex and "CLAIMS" in tex


@posix_only("a 230-character name under a temp dir exceeds Windows' MAX_PATH")
def test_build_patent_of_a_draft_with_a_230_character_stem(tmp_path: Path) -> None:
    """Every output of such a draft has a valid name, the staged DOCX too."""
    long = tmp_path / "long" / f"{'d' * 230}.md"
    long.parent.mkdir()
    long.write_text("# T\n", encoding="utf-8")
    write_patent_sea.build_patent(str(long), tex_bin=str(tmp_path))
    assert _names(long.parent) == [
        f"{'d' * 230}.{suffix}" for suffix in ("docx", "md", "tex")
    ]


def test_sea_description_prompt_tools_and_settings() -> None:
    """The SEA appends its rules, exposes both tools, browses and skips the classifier."""
    sea = write_patent_sea.WritePatentSea()
    assert sea.description().startswith("Writes or revises a utility patent application")
    prompt = sea.system_prompt("DEFAULT")
    assert prompt.startswith("DEFAULT\n\n# Patent-drafting agent")
    for rule in (
        "37 CFR 1.77",
        "150 words",
        "Antecedent basis",
        "patents.google.com",
        "Alice",
        "candor",
        write_patent_sea.PRIOR_ART_SOURCES,
        write_patent_sea.CLAIM_GATE_NOTE,
    ):
        assert rule in prompt, rule
    assert [tool.__name__ for tool in sea.tools([])] == ["check_patent", "build_patent"]
    settings = sea.settings({"model": "x"})
    assert settings["use_web_tools"] is True and settings["auto_classify"] is False
    assert (
        settings["timeout"] == write_patent_sea.DISPATCH_TIMEOUT_SECONDS
        and settings["model"] == "x"
    )
    assert_no_removed_getters(write_patent_sea)


def test_agent_gets_the_rules_and_the_tools_and_the_real_gate_report(tmp_path: Path) -> None:
    """With the SEA's configuration the model sees ``check_patent``/``build_patent`` and real gates.

    The scripted model calls ``check_patent`` on the sloppy draft and finishes with what the
    tool returned; the test checks the offered tools, that the default system prompt was
    kept with the rules appended, and that the real gate report flowed back to the model.
    """
    path = _write(tmp_path, _SLOPPY_DRAFT)
    results = assert_appending_sea_run(
        write_patent_sea.WritePatentSea(),
        f"Check {path} for US filing; do not edit.",
        [
            tool_call_body("check_patent", {"draft_path": str(path)}, prompt_tokens=500),
            finish_body("<pre>summary: 19 gate(s) failed</pre>", prompt_tokens=600),
        ],
        tmp_path,
        tools={"check_patent", "build_patent", "Bash", "run_agent", "go_to_url", "finish"},
        system_prompt=write_patent_sea.SYSTEM_PROMPT,
        anchors=("# Patent-drafting agent", "What is claimed is:"),
        summary="19 gate(s) failed",
    )
    assert len(results) == 1, results
    assert "summary: 19 gate(s) failed" in results[0]
    assert "antecedent basis to check: 3 (list only) CHECK" in results[0]


_CHAIN_CLAIMS = """\
What is claimed is:

1. An apparatus comprising a motor.
2. An apparatus comprising a sensor.
3. The apparatus of claim 1 or 2, wherein the motor comprises a shaft.
4. The apparatus of claim 3, wherein the shaft is steel.
5. The apparatus of claim 1 or 4, wherein the outer surface of the motor is smooth.
"""


def test_claim_gates_follow_chains_alternatives_and_fee_weights(tmp_path: Path) -> None:
    """Indirect multiple-dependent chains, per-alternative antecedents and 1.75(c) fee weights."""
    path = _write(
        tmp_path,
        "# T\n\n## DETAILED DESCRIPTION\n\nA motor, a sensor, a steel shaft and a "
        "smooth outer surface.\n\n## CLAIMS\n\n" + _CHAIN_CLAIMS + "\n## ABSTRACT\n\nA motor.\n",
    )
    report = write_patent_sea.check_patent(str(path))
    # Claim 5 depends from 4, which depends from the multiple dependent claim 3 (MPEP 608.01(n)).
    assert "    claim 5 is a multiple dependent claim depending from one" in report
    assert "claim 4 is a multiple" not in report
    # "the motor" has its antecedent in the claim-1 alternative only; "the outer surface of
    # the motor" is an inherent feature and needs no introduction (MPEP 2173.05(e)).
    assert (
        "    claim 3 (L13): 'the motor' has no antecedent via claim 2: claim 1 introduces it\n"
        in report
    )
    assert "'the motor' has no antecedent via claim 1" not in report
    assert "outer surface" not in report
    assert gate(report, "antecedent basis problems").startswith(
        "antecedent basis problems: 1 (limit 0) FAIL"
    )
    assert gate(report, "antecedent basis to check").startswith(
        "antecedent basis to check: 0 (list only) PASS"
    )
    # Fees: claims 3 and 4 count twice each, claim 5 counts 1 + 2: 1+1+2+2+3 = 9 under 20.
    assert "claims counted for fees" not in report
    many = _CHAIN_CLAIMS + "".join(
        f"{n}. The apparatus of claim 1, wherein the motor has {n} poles.\n" for n in range(6, 18)
    )
    path = _write(tmp_path / "many", "# T\n\n## CLAIMS\n\n" + many)
    report = write_patent_sea.check_patent(str(path))
    # 17 numbered claims weigh 1+1+2+2+3 + 12 = 21 for the USPTO fee.
    assert "    21 claims counted for fees (20 in the basic fee)" in report
    # The EPO counts the claims as numbered (Rule 45): 17 claims, 15 in the basic fee.
    ep = write_patent_sea.check_patent(str(path), "EP")
    assert "    17 claims counted for fees (15 in the basic fee)" in ep
    # /review_patent documents "EPO"; any case of either spelling is the same jurisdiction.
    assert write_patent_sea.check_patent(str(path), "epo") == ep
    assert write_patent_sea.check_patent(str(path), "us") == report
    # Each weight is computed once.  35 claims that each name every earlier one weigh 2**34
    # (walking each dependency path would take that many steps), and a chain of 1100 claims
    # is deeper than a recursive walk can go.
    triangle = "1. A system.\n" + "".join(
        f"{n}. The system of any one of claims 1 to {n - 1}.\n" for n in range(2, 36)
    )
    path = _write(tmp_path / "triangle", "# T\n\n## CLAIMS\n\n" + triangle)
    report = write_patent_sea.check_patent(str(path))
    assert "    claim 4 is a multiple dependent claim depending from one" in report
    assert f"    {2**34} claims counted for fees (20 in the basic fee)" in report
    chain = "1. A system.\n" + "".join(
        f"{n}. The system of claim {n - 1}.\n" for n in range(2, 1101)
    )
    path = _write(tmp_path / "chain", "# T\n\n## CLAIMS\n\n" + chain)
    report = write_patent_sea.check_patent(str(path))
    assert "    1100 claims counted for fees (20 in the basic fee)" in report


_CLAIMS_HEAD = "# T\n\n## CLAIMS\n\nWhat is claimed is:\n\n"


def test_claim_ranges_are_checked_against_the_claims_of_the_draft(tmp_path: Path) -> None:
    """A range names the claims of the draft inside it: none is made up, lost or counted up to."""
    dependency = "dependency on a later, missing or own claim"
    # One line names a stretch the claim cannot depend from, however wide the range, however
    # often it is repeated, and when its digits are too many to be a number.
    for named, rest in (
        ("claims 1 to 2000000", "claims 2 to 2000000"),
        ("any one of claims " + ", ".join(["1-1000"] * 50), "claims 2 to 1000"),
        ("claim " + "7" * 5000, "claim <more than 9 digits>"),
        ("claims 1 to " + "7" * 5000, "claims 2 to <more than 9 digits>"),
    ):
        path = _write(tmp_path, f"{_CLAIMS_HEAD}1. A system.\n2. The system of {named}.\n")
        report = write_patent_sea.check_patent(str(path))
        assert gate(report, dependency).startswith(f"{dependency}: 1 (limit 0) FAIL"), named
        assert f"    claim 2 depends from {rest}\n" in report
    # The two ends of a wide range exist and the claims between them do not: the gate fails.
    path = _write(
        tmp_path,
        f"{_CLAIMS_HEAD}1. A device.\n1001. A frame.\n1002. The device of any of claims 1-1001.\n",
    )
    assert "    claim 1002 depends from claims 2 to 1000\n" in write_patent_sea.check_patent(
        str(path)
    )
    # Every claim of a wide range exists: none is missing, and each weighs in the fee count.
    claims = "".join(f"{n}. A device.\n" for n in range(1, 1002))
    path = _write(tmp_path, f"{_CLAIMS_HEAD}{claims}1002. The device of any of claims 1-1001.\n")
    report = write_patent_sea.check_patent(str(path))
    assert gate(report, dependency).startswith(f"{dependency}: 0 (limit 0) PASS")
    assert "    2002 claims counted for fees (20 in the basic fee)" in report
    # A claim number too long to be one fails the numbering gate at its line, and the build
    # refuses the draft instead of printing a number the draft does not have.
    path = _write(tmp_path, f"{_CLAIMS_HEAD}1. A system.\n{'2' * 5000}. The system of claim 1.\n")
    report = write_patent_sea.check_patent(str(path))
    assert gate(report, "claim numbering").startswith("claim numbering: 2 (limit 0) FAIL")
    assert "    claim number of more than 9 digits (L8)\n" in report
    assert "    claims numbered [1, <more than 9 digits>], expected [1, 2]\n" in report
    assert write_patent_sea.build_patent(str(path), str(tmp_path / "bin")) == (
        "not built: claim number of more than 9 digits (L8); number the claims 1, 2, 3"
    )
    assert _names(tmp_path) == ["draft.md", "figures"]


def test_claim_gates_stop_at_their_limits_and_say_so(tmp_path: Path) -> None:
    """More dependencies, or more claim text per dependency, than the gates follow fails a gate."""
    # 200 claims that each name every earlier one have 19,900 dependencies; one claim more
    # passes ``_MAX_LINKS`` and the gates that would follow them all are not run.
    limit = "claim dependencies beyond what the gates follow"
    for count in (200, 201):
        triangle = "1. A system comprising the gadget.\n" + "".join(
            f"{n}. The system of any one of claims 1 to {n - 1}.\n" for n in range(2, count + 1)
        )
        report = write_patent_sea.check_patent(str(_write(tmp_path, _CLAIMS_HEAD + triangle)))
        if count == 200:
            found = claim_findings(write_patent_sea.Draft(_CLAIMS_HEAD + triangle))
            assert limit not in report
            assert f"    {2**199} claims counted for fees (20 in the basic fee)" in report
            assert f"multiple dependent claim depending from another: {200 - 3} " in report
            assert found == [(1, "antecedent basis", "'the gadget' has no antecedent")]
        else:
            assert gate(report, limit) == f"{limit}: 1 (limit 0) FAIL; the claim gates stop here"
            assert "    more than 20000 by claim 201: name fewer claims in each claim\n" in report
            assert "antecedent basis" not in report and "excess-claim fees" not in report
    # A long claim is read once for each of its 200 parents: past ``_MAX_ANTECEDENT_WORK``
    # characters the antecedent gate says from where it did not look, and fails: a scan
    # that did not run is no pass.
    # It says so first: the 198 claims whose lid only claim 1 introduces do not push the
    # notice off the list of the gate.
    long_claim = "wherein " + "the system has a part and " * 500 + "a base"
    plain = "".join(f"{n}. A system.\n" for n in range(1, 201))
    lids = "1. A system comprising a lid.\n2. A system.\n" + "".join(
        f"{n}. The system of claim 2, wherein the lid is shut.\n" for n in range(3, 201)
    )
    problems = "antecedent basis problems"
    for claims, hits in ((plain, 1), (lids, 199)):
        path = _write(
            tmp_path,
            f"{_CLAIMS_HEAD}{claims}201. The system of any one of claims 1 to 200, {long_claim}.\n"
            "202. The system of claim 201, wherein the lid is shut.\n",
        )
        report = write_patent_sea.check_patent(str(path))
        assert gate(report, problems).startswith(f"{problems}: {hits} (limit 0) FAIL")
        assert report.split(f"\n{problems}: ")[1].splitlines()[1] == (
            "    the scan did not run on claim 201 (L207) and the claims after it: more than "
            "2000000 characters of claims and their parents' chains"
        )
        assert "claim 202 (" not in report
    # The characters of a parent's chains count, not its words: digits are no word, and
    # each claim under a claim of 700,000 of them reads them again.
    digits = f"1. A method comprising transmitting code {'1' * 700_000}.\n" + "".join(
        f"{n}. The method of claim 1, wherein a measurement is {n}.\n" for n in range(2, 6)
    )
    report = write_patent_sea.check_patent(str(_write(tmp_path, _CLAIMS_HEAD + digits)))
    assert "    the scan did not run on claim 3 (L9) and the claims after it" in report
    # Each claim of a chain carries the phrases of all the claims above it: 120 claims of
    # 4,000 characters are far under the cap, but what the scan copies and reads is not.
    phrase = " ".join(["the part is red and"] * 200)
    chain = f"1. A system comprising a part, {phrase}.\n" + "".join(
        f"{n}. The system of claim {n - 1}, wherein {phrase}.\n" for n in range(2, 121)
    )
    report = write_patent_sea.check_patent(str(_write(tmp_path, _CLAIMS_HEAD + chain)))
    assert gate(report, problems).startswith(f"{problems}: 1 (limit 0) FAIL")
    assert "    the scan did not run on claim " in report


def test_claims_named_as_the_preceding_ones_are_parents(tmp_path: Path) -> None:
    """``the preceding claim(s)`` names the claims before a claim that gives no number."""
    claims = (
        "1. A method comprising a step.\n"
        "2. The method of the preceding claim, wherein the step runs.\n"
        "3. The method according to any of the preceding claims, wherein the step repeats.\n"
        "4. The method of the preceding claims, wherein the step ends.\n"
    )
    report = write_patent_sea.check_patent(str(_write(tmp_path, _CLAIMS_HEAD + claims)))
    # Claim 2 depends from claim 1, claim 3 from claim 1 or 2, claim 4 from claims 1 to 3
    # together: each finds "the step" there, and only claim 4 is not in the alternative.
    assert "has no antecedent" not in report
    assert "    multiple dependent claims [3, 4]: 37 CFR 1.16(j) fee\n" in report
    assert gate(report, "multiple dependent claims not in the alternative").startswith(
        "multiple dependent claims not in the alternative: 1 (limit 0) FAIL"
    )
    assert "    claim 4: refer to the claims in the alternative ('claim 1 or 2')\n" in report


def test_antecedent_gaps_fail_where_a_claim_outside_the_chain_introduces_the_term(
    tmp_path: Path,
) -> None:
    """A term that only a claim outside the chain introduces fails; other gaps are listed."""
    claims = (
        "1. A method comprising receiving a signal and keeping a stored value.\n"
        "2. The method of claim 1, further comprising applying a filter to the signal and "
        "writing a log.\n"
        "3. The method of claim 1, wherein the filter is tuned and the log is kept.\n"
        "4. A system comprising the filter and a memory.\n"
        "5. The system of claim 4, wherein the memory holds the gadget.\n"
        "6. The method of claim 2, wherein the stored signal is sent.\n"
        "7. The method of claim 2, wherein the one is stored.\n"
        "8. The method of claim 2, wherein populating the log comprises reading the stored "
        "value.\n"
        "9. The method of claim 2 or 3, wherein the memory is erased.\n"
    )
    report = write_patent_sea.check_patent(str(_write(tmp_path, _CLAIMS_HEAD + claims)))
    sections = report.split("\nantecedent basis problems: ")[1].split("\nindefinite terms")[0]
    assert sections.splitlines() == [
        "3 (limit 0) FAIL; the claim does not depend from the claim that introduces the term: "
        "change the dependency or introduce the term (MPEP 2173.05(e))",
        # Claim 3 depends from claim 1 and takes two terms of claim 2; claim 9 depends from
        # claims 2 and 3, which both depend from claim 1, and takes a term of claim 4.
        "    claim 3 (L9): 'the filter' has no antecedent: claim 2 introduces it",
        "    claim 3 (L9): 'the log' has no antecedent: claim 2 introduces it",
        "    claim 9 (L15): 'the memory' has no antecedent: claim 4 introduces it",
        "antecedent basis to check: 5 (list only) CHECK; introduce with 'a'/'an' first, unless "
        "the thing is inherent in a recited one or already named in other words "
        "(MPEP 2173.05(e))",
        # An independent claim; a term no claim introduces; words that the chain itself
        # introduces (claim 1); a phrase of stop words; a step that no claim recites.
        "    claim 4 (L10): 'the filter' has no antecedent",
        "    claim 5 (L11): 'the gadget' has no antecedent",
        "    claim 6 (L12): 'the stored signal' has no antecedent",
        "    claim 7 (L13): 'the one' has no antecedent",
        "    claim 8 (L14): 'wherein populating the log' has no antecedent: no earlier claim "
        "recites populating",
    ]
    # A parent that is no claim of the set (the gates resolve theirs, another caller may
    # not) depends from nothing: the chain ends there and claim 1 stands outside it.
    pair = [(1, 1, "A method comprising a filter."), (2, 2, "The method of claim 9.")]
    gaps: list[tuple[int, str, list[int]]] = [(2, "'the filter' has no antecedent", [])]
    assert definiteness.introducing_claims(pair, {1: [], 2: [9]}, gaps) == [1]


def test_antecedent_gap_through_several_parents_is_one_line(tmp_path: Path) -> None:
    """A gap that a multiple dependent claim has through several parents names them together."""
    claims = (
        "1. A device comprising a motor.\n"
        "2. A device comprising a sensor.\n"
        "3. A device comprising a pump and a valve.\n"
        "4. A device comprising a heater.\n"
        "5. The device of any one of claims 1 to 4, wherein the valve is closed.\n"
    )
    path = _write(tmp_path, _CLAIMS_HEAD + claims)
    # Claim 3 has the valve: the findings hold the gap once for each of the other parents.
    draft = write_patent_sea.Draft(path.read_text(encoding="utf-8"))
    assert claim_findings(draft) == [
        (5, "antecedent basis", f"'the valve' has no antecedent via claim {parent}")
        for parent in (1, 2, 4)
    ]
    report = write_patent_sea.check_patent(str(path))
    assert gate(report, "antecedent basis problems").startswith(
        "antecedent basis problems: 1 (limit 0) FAIL"
    )
    assert (
        "    claim 5 (L11): 'the valve' has no antecedent via claims 1 to 2, 4: "
        "claim 3 introduces it\n" in report
    )


def test_claims_worded_as_an_earlier_claim_fail(tmp_path: Path) -> None:
    """A claim that repeats an earlier one, whatever its case and line breaks, fails a gate."""
    claims = (
        "1. A device comprising a motor.\n"
        "2. The device of claim 1, wherein the motor is electric.\n"
        "3. The  DEVICE of claim 1,\n    wherein the motor is electric.\n"
        "4. A device comprising a motor.\n"
        "5. The device of claim 4, wherein the motor is electric.\n"
        "6. A sign reading Straße.\n"
        "7. A sign reading STRASSE.\n"
    )
    report = write_patent_sea.check_patent(str(_write(tmp_path, _CLAIMS_HEAD + claims)))
    # Claim 5 says of claim 4 what claim 2 says of claim 1: it repeats neither.  The case
    # is folded, not lowered: ``ß`` is the ``SS`` of the capitals.
    section = report.split("\nclaims repeating an earlier claim: ")[1].split("\ndependency on")[0]
    assert section.splitlines() == [
        "3 (limit 0) FAIL; claims must differ substantially from each other "
        "(37 CFR 1.75(b), MPEP 706.03(k))",
        "    claim 3 (L9) repeats claim 2",
        "    claim 4 (L11) repeats claim 1",
        "    claim 7 (L14) repeats claim 6",
    ]


def test_figure_identifiers_empty_abstract_and_front_sections(tmp_path: Path) -> None:
    """Partial-view figures match by identifier, an empty abstract fails, front sections build."""
    draft = (
        "# T\n\n## CROSS-REFERENCE TO RELATED APPLICATIONS\n\nThis application claims priority to "
        "U.S. Provisional Application No. 63/123456.\n\n## STATEMENT REGARDING FEDERALLY SPONSORED "
        "RESEARCH\n\nNone.\n\n## BRIEF DESCRIPTION OF THE DRAWINGS\n\nFIG. 1A is a view. "
        "FIG. 1B is "
        "another view.\n\n## DETAILED DESCRIPTION\n\nFIGS. 1A and 1B show a motor 102.\n\n"
        "![FIG. 1A](figures/fig1.png)\n\n![FIG. 1B](figures/fig2.png)\n\n## CLAIMS\n\n"
        "What is claimed is:\n\n1. A motor.\n\n## ABSTRACT\n\n"
    )
    path = _write(tmp_path, draft, figures=2)
    report = write_patent_sea.check_patent(str(path))
    assert gate(report, "figure cross-references").startswith("figure cross-references: 0 ")
    assert (
        gate(report, "abstract paragraphs")
        == "abstract paragraphs: 1 (limit 0) FAIL; exactly one paragraph"
    )
    assert "    0 paragraphs" in report
    assert gate(report, "sections out of order").startswith("sections out of order: 0 ")
    parts = write_patent_sea.blocks(write_patent_sea.Draft(draft))
    assert ("heading", "CROSS-REFERENCE TO RELATED APPLICATIONS") in parts
    assert any("63/123456" in text for _, text in parts)
    # A wrongly captioned image and a range of figures.
    draft = draft.replace("![FIG. 1B](figures/fig2.png)", "![FIG. 9](figures/fig2.png)")
    report = write_patent_sea.check_patent(str(_write(tmp_path, draft)))
    assert "    FIG. 1B is described but has no image" in report
    assert "    image captioned FIG. 9 is not described" in report
    assert write_patent_sea._figure_ids("FIGS. 2-4 and FIG. 6A, Figures 7 to 8") == {
        "2",
        "3",
        "4",
        "6A",
        "7",
        "8",
    }
    # A serial comma, a range of partial views, a reversed range, and ranges that are no
    # list to expand: views of two figures, and a typo two million figures wide.
    ids = write_patent_sea._figure_ids
    assert ids("FIGS. 1, 2, and 3") == {"1", "2", "3"}
    assert ids("FIGS. 1A-1C and 4a") == {"1A", "1B", "1C", "4A"}
    assert ids("FIGS. 4-2") == {"2", "3", "4"}
    assert ids("FIGS. 1A to 2B") == {"1A", "2B"}
    assert ids("FIGS. 1 through 2000000") == {"1-2000000"}
    # The ranges of one text expand to 1000 numbers between them, those they share once:
    # 900 here, and the range that no longer fits, like each of 49 more of 1000, stays one.
    assert len(ids("FIGS. 1-600, 500-900 and 2000-2500") - {"2000-2500"}) == 900
    thousands = ", ".join(f"{2000 * n + 1}-{2000 * n + 1000}" for n in range(50))
    assert len(ids(f"FIGS. {thousands}")) == 1000 + 49
    # Ranges of partial views share that room: 38 figures of 26 views fit and the 39th
    # stays one identifier, as does a range of views after numbers that took the room.
    views = ids("FIGS. " + ", ".join(f"{n}A-{n}Z" for n in range(1, 40)))
    assert len(views) == 38 * 26 + 1 and "9A-9Z" in views
    assert ids("FIGS. 1-1000 and 2A-2C") == {str(n) for n in range(1, 1001)} | {"2A-2C"}
    listed = (
        "# T\n\n## BRIEF DESCRIPTION OF THE DRAWINGS\n\nFIGS. 1, 2, and 3 are views. FIGS. 4A-4C "
        "are details.\n\n## DETAILED DESCRIPTION\n\nFIG. 1 shows a node, FIG. 2 a link and "
        "FIG. 3 a hub. FIG. 4A, FIG. 4B and FIG. 4C show details.\n"
    )
    report = write_patent_sea.check_patent(str(_write(tmp_path, listed)))
    assert gate(report, "figure cross-references").startswith("figure cross-references: 0 ")
    report = write_patent_sea.check_patent(
        str(_write(tmp_path, listed.replace("FIGS. 1, 2, and 3", "FIGS. 1 through 2000000")))
    )
    assert "    FIG. 1-2000000 in BRIEF DESCRIPTION but not in DETAILED DESCRIPTION" in report
    # The same wide range in both descriptions is no match to pass, and digits too many to
    # be a figure number fail the gate too; neither is counted up to or converted.
    for wide, shown in (("2000000", "2000000"), ("8" * 5000, "<more than 9 digits>")):
        both = listed.replace("1, 2, and 3", f"1 through {wide}").replace(
            "FIG. 1 shows a node, FIG. 2 a link and FIG. 3 a hub", f"FIGS. 1 through {wide} show it"
        )
        report = write_patent_sea.check_patent(str(_write(tmp_path, both)))
        assert f"    FIGS. 1-{shown}: a range not checked figure by figure" in report
        assert "in BRIEF DESCRIPTION but not" not in report
    report = write_patent_sea.check_patent(
        str(
            _write(tmp_path, listed.replace("FIGS. 1, 2, and 3", f"FIGS. 1, 2, 3 and {'7' * 5000}"))
        )
    )
    assert "    FIG. <more than 9 digits> in BRIEF DESCRIPTION but not in DETAILED" in report
    assert "    figures numbered [1, 2, 3, 4, <more than 9 digits>], expected 1..5\n" in report
    assert "7" * 10 not in report
    assert write_patent_sea._figure_ids(
        f"FIGS. {'7' * 10}A-{'7' * 10}B, {'8' * 10}-{'9' * 10}"
    ) == {
        "<more than 9 digits>A",
        "<more than 9 digits>B",
        "<more than 9 digits>",
    }
    # An image without a FIG. caption falls back to the count comparison.
    draft = draft.replace("![FIG. 9](figures/fig2.png)", "![](figures/fig2.png)").replace(
        "![FIG. 1A](figures/fig1.png)\n\n", ""
    )
    report = write_patent_sea.check_patent(str(_write(tmp_path, draft)))
    assert "    1 image(s) embedded for 2 figure identifier(s)" in report


def test_gate_hits_name_their_line_of_the_draft_and_the_summary_counts_gates(
    tmp_path: Path,
) -> None:
    """A hit is listed at its line of the draft; text it quotes is not a failed gate."""
    text = (
        "Intro line.\n\n# A New Widget\n\n## BACKGROUND\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n"
        "## DETAILED DESCRIPTION\n\n![FIG. 1](f.png)\n"
        "The conventional method must always delve in FIG. 1.\n\n"
        "## CLAIMS\n\nWhat is claimed is:\n\n1. A method comprising a step.\n\n"
        "## ABSTRACT\n\nThe said widget is novel.\n"
    )
    report = write_patent_sea.check_patent(str(_write(tmp_path, text)))
    # The title is on line 3, the sentence under the table and the image on line 14 (four
    # gates quote it) and the abstract on line 24.
    assert "    L3: ...A New Widget..." in report
    assert report.count("    L14: ...The conventional method must always delve in FIG. 1....") == 4
    assert report.count("    L24: ...The said widget is novel....") == 3
    assert {line[:8].strip(" :") for line in report.splitlines() if line.startswith("    L")} == {
        "L3",
        "L14",
        "L24",
    }
    # An image among the claims leaves the claims after it on their lines, and out of the text.
    claims = "1. A device.\n\n![FIG. 1](fig.png)\n\n2. A frame. Two parts.\n"
    report = write_patent_sea.check_patent(str(_write(tmp_path, _CLAIMS_HEAD + claims)))
    assert "    claim 2 (L11): 2 sentences" in report
    assert write_patent_sea.blocks(write_patent_sea.Draft(_CLAIMS_HEAD + claims))[2:] == [
        ("free", "What is claimed is:"),
        ("claim", "1. A device."),
        ("claim", "2. A frame. Two parts."),
    ]
    # The summary counts verdict lines: a quoted sentence that says FAIL is not one.
    quoting = (
        "# T\n\n## DETAILED DESCRIPTION\n\nThe conventional gate said {}\n\n## CLAIMS\n\n"
        "What is claimed is:\n\n1. A method comprising a step.\n\n## ABSTRACT\n\nA method.\n"
    )
    report = write_patent_sea.check_patent(str(_write(tmp_path, quoting.format("FAIL; and FAIL"))))
    assert "    L5: ...The conventional gate said FAIL; and FAIL..." in report
    assert report.endswith("summary: 2 gate(s) failed")
    report = write_patent_sea.check_patent(str(_write(tmp_path, quoting.format("PASS; and PASS"))))
    assert report.endswith("summary: 2 gate(s) failed")


def test_duplicated_sentences_gate_reads_no_claims(tmp_path: Path) -> None:
    """Mirrored independent claims repeat their limitations; a repeat in the description fails."""
    steps = "    grouping the records of a monitored zone; and\n    issuing a zone ticket.\n"
    summary = (
        "## SUMMARY\n\nA method comprises\ngrouping the records of a monitored zone; and\n"
        "a later step. The ticket names the zone. The ticket names the zone.\n\n"
    )
    claims = f"1. A method comprising:\n{steps}\n2. A medium storing instructions for:\n{steps}"
    draft = _CLAIMS_HEAD.replace("## CLAIMS", summary + "## CLAIMS") + claims
    report = write_patent_sea.check_patent(str(_write(tmp_path, draft)))
    assert gate(report, "duplicated sentences") == "duplicated sentences: 1 (limit 0) FAIL"
    assert "    L7, L7: the ticket names the zone." in report
    # A bare ``WHAT IS CLAIMED IS:`` that heads the claims is theirs too, not a sentence
    # that repeats one of the description.
    bare = (
        "## SUMMARY\nWhat is claimed is:\nThe system uses a laminated lens.\n\n"
        "WHAT IS CLAIMED IS:\n1. A system comprising a laminated lens."
    )
    report = write_patent_sea.check_patent(str(_write(tmp_path, bare)))
    assert gate(report, "duplicated sentences") == "duplicated sentences: 0 (limit 0) PASS"


_SHORT_DRAFT = (
    "# T\n\n## CLAIMS\n\nWhat is claimed is:\n\n1. A method comprising a step.\n\n"
    "## ABSTRACT\n\nA method.\n"
)


def test_build_patent_refuses_its_own_draft_and_repeated_sections(tmp_path: Path) -> None:
    """Nothing is written over the draft, for a repeated section, or into a published file."""
    path = _write(tmp_path, _SHORT_DRAFT)
    no_tex = str(tmp_path / "bin")
    # A .docx that is a symbolic link to the draft, a .tex that is a hard link to it, and a
    # draft that is itself a .tex: each time the build would write an output over the draft.
    (tmp_path / "draft.docx").symlink_to(path)
    assert write_patent_sea.build_patent(str(path), no_tex) == (
        f"not built: the build writes {tmp_path / 'draft.docx'}, which is the draft itself"
    )
    (tmp_path / "draft.docx").unlink()
    os.link(path, tmp_path / "draft.tex")
    assert write_patent_sea.build_patent(str(path), no_tex) == (
        f"not built: the build writes {tmp_path / 'draft.tex'}, which is the draft itself"
    )
    (tmp_path / "draft.tex").unlink()
    tex = tmp_path / "spec.tex"
    tex.write_text(_SHORT_DRAFT, encoding="utf-8")
    assert write_patent_sea.build_patent(str(tex), no_tex) == (
        f"not built: the build writes {tex}, which is the draft itself"
    )
    assert path.read_text(encoding="utf-8") == tex.read_text(encoding="utf-8") == _SHORT_DRAFT
    assert _names(tmp_path) == ["draft.md", "figures", "spec.tex"]
    # A repeated section would be rendered twice, both times with its last text.
    path.write_text("# T\n\n## SUMMARY\n\nOriginal.\n\n## SUMMARY\n\nRevision.\n", encoding="utf-8")
    assert write_patent_sea.build_patent(str(path), no_tex) == (
        "not built: sections repeated (SUMMARY L3, SUMMARY L7); keep one of each"
    )
    assert not (tmp_path / "draft.docx").exists()
    # A rebuild puts a complete new .docx and .tex in the place of the published ones: the
    # file a reader has open (the hard link) keeps its bytes, and no staging file is left.
    path.write_text(_SHORT_DRAFT, encoding="utf-8")
    write_patent_sea.build_patent(str(path), no_tex)
    published = {}
    for suffix in (".docx", ".tex"):
        published[suffix] = (tmp_path / f"draft{suffix}").read_bytes()
        os.link(tmp_path / f"draft{suffix}", tmp_path / f"open{suffix}")
    path.write_text(
        _SHORT_DRAFT + "\n## SUMMARY\n\nA method with a longer revision.\n", encoding="utf-8"
    )
    assert "paragraphs numbered: 1;" in write_patent_sea.build_patent(str(path), no_tex)
    for suffix in (".docx", ".tex"):
        rebuilt = (tmp_path / f"draft{suffix}").read_bytes()
        assert (tmp_path / f"open{suffix}").read_bytes() == published[suffix] != rebuilt
    assert b"longer revision" in (tmp_path / "draft.tex").read_bytes()
    with zipfile.ZipFile(tmp_path / "draft.docx") as archive:
        assert archive.testzip() is None and b"longer revision" in archive.read("word/document.xml")
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def _build_into(reports: list[str], draft_path: str, tex_bin: str) -> None:
    """Thread body: append the report of ``build_patent`` to *reports*."""
    reports.append(write_patent_sea.build_patent(draft_path, tex_bin))


def _wait_until_queued(build: threading.Thread) -> None:
    """Return once the build on thread *build* waits for the build lock of its directory.

    It waits when the thread is found inside ``file_lock.lock_exclusive`` ten times in a row
    over 0.2 s: a free lock is taken in microseconds, a held one is polled.  A build that
    ends instead, or never gets there, fails the test.
    """
    deadline = time.monotonic() + 60
    looks = 0
    while looks < 10:
        assert build.is_alive(), "the build did not wait for the build lock"
        assert time.monotonic() < deadline, "the build never reached the build lock"
        frame = sys._current_frames().get(build.ident or 0)
        while frame is not None and frame.f_code is not file_lock.lock_exclusive.__code__:
            frame = frame.f_back
        looks = looks + 1 if frame is not None else 0
        time.sleep(0.02)


def test_builds_in_one_directory_run_one_at_a_time(tmp_path: Path) -> None:
    """A build waits for the build another task runs in the same directory.

    The first build is a paper whose ``pdflatex`` waits for a ``release`` file; the patent
    build started meanwhile is watched until it polls the build lock, and has written
    nothing by then.  The report of a build that waited ``_BUILD_LOCK_SECONDS`` in vain
    (``_busy``) is not exercised: it takes the ten minutes of that constant, which only a
    patch could shorten.
    """
    docs = tmp_path / "docs"
    path = _write(docs, _SHORT_DRAFT)
    paper = docs / "paper.tex"
    paper.write_text("\\documentclass{article}\\begin{document}Hi.\\end{document}\n", "utf-8")
    slow = tex_program(
        tmp_path / "bin",
        "import os, time\nopen('started', 'w').close()\nend = time.monotonic() + 60\n"
        "while not os.path.exists('release') and time.monotonic() < end:\n"
        "    time.sleep(0.05)\n",
    )
    reports: list[str] = []
    second = threading.Thread(target=_build_into, args=(reports, str(path), str(tmp_path)))
    try:
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(write_paper_sea.build_paper, str(paper), slow)
            try:
                deadline = time.monotonic() + 60
                while not (docs / "started").exists():
                    assert time.monotonic() < deadline, "the first build never ran its pdflatex"
                    time.sleep(0.02)
                second.start()
                _wait_until_queued(second)
                assert reports == [] and not (docs / "draft.docx").exists()
            finally:
                (docs / "release").touch()  # if this fails, the stub ends on its own in 60 s
            assert first.result(60).startswith("pdflatex 1: exit 0\n")
    finally:
        # The executor has ended, so the first build released the lock: the queued build
        # can finish, and is joined and checked even when the release or a check failed.
        if second.ident is not None:
            second.join(60)
            assert not second.is_alive(), "the queued patent build never ended"
    assert len(reports) == 1 and reports[0].startswith(f"docx: {docs / 'draft.docx'}\n")


def test_a_queued_build_refuses_a_draft_that_became_one_of_its_outputs(tmp_path: Path) -> None:
    """The draft is compared with the build's files once the build has the directory.

    The test holds the build lock, so the build is queued; only then does the ``.tex`` the
    build would write become a hard link to the draft.
    """
    path = _write(tmp_path, _SHORT_DRAFT)
    no_tex = str(tmp_path / "bin")
    write_patent_sea.build_patent(str(path), no_tex)
    docx = (tmp_path / "draft.docx").read_bytes()
    reports: list[str] = []
    queued = threading.Thread(target=_build_into, args=(reports, str(path), no_tex))
    try:
        with write_paper_sea._build_lock(tmp_path):
            queued.start()
            _wait_until_queued(queued)
            (tmp_path / "draft.tex").unlink()
            os.link(path, tmp_path / "draft.tex")
    finally:
        if queued.ident is not None:
            queued.join(60)
            assert not queued.is_alive(), "the queued patent build never ended"
    assert reports == [
        f"not built: the build writes {tmp_path / 'draft.tex'}, which is the draft itself"
    ]
    assert path.read_text(encoding="utf-8") == _SHORT_DRAFT
    assert (tmp_path / "draft.docx").read_bytes() == docx
    assert _names(tmp_path) == [
        "draft.docx",
        "draft.md",
        "draft.tex",
        "figures",
    ]


def test_build_patent_runs_a_relative_tex_bin_in_the_drafts_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tex_bin: str
) -> None:
    """A ``tex_bin`` relative to the working directory is still found from the draft's."""
    _write(tmp_path / "docs", _SHORT_DRAFT)
    monkeypatch.chdir(tmp_path)
    report = write_patent_sea.build_patent("docs/draft.md", tex_bin=os.path.relpath(tex_bin))
    pdf = tmp_path / "docs" / "draft.pdf"
    assert report.splitlines()[1:3] == [
        "draft.tex errors: 0 (limit 0) PASS",
        f"pdf: {pdf} (3 pages)",
    ]
    assert pdf.read_bytes().startswith(b"%PDF-")

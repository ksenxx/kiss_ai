# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Patent-drafting agent — writes or revises a utility patent application as a practitioner would.

The ``/write_patent`` SEA turns an invention disclosure (notes, code, a paper, a
chat) into a Markdown draft laid out in the order of 37 CFR 1.77 and checks it
with two tools:

* ``check_patent`` runs the deterministic gates a claim proofreader runs:
  section order, title and abstract limits, claim numbering, one sentence per
  claim, claims that repeat an earlier claim, dependency and
  multiple-dependent-claim rules, fee thresholds, antecedent basis (a term
  that only a claim outside the dependency chain introduces fails the gate;
  the other gaps are listed to check), relative and undefined terms, 112(f)
  triggers, a dependent claim of another class than its parent, acts recited
  in a system claim, claim terms with no support in the description, figure
  cross-references, reference-numeral consistency, "patent profanity" and
  prior-art admissions, and the AI-slop gates shared with ``/write_paper``.
* ``build_patent`` renders the draft to a filing-shaped ``.docx`` (the USPTO
  Patent Center format), a ``.pdf`` when ``pdflatex`` is installed, and a
  drawings ``.pdf`` with one ``FIG. N`` per sheet.

The ``/review_patent`` SEA imports ``check_patent``, ``claim_gates`` and the
draft parser so the two agents read the same format and run the same claim
gates.  Everything either agent writes is a draft for a registered practitioner
to verify and sign (37 CFR 11.18(b)); nothing here is legal advice.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
import zipfile
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from kiss.agents.seas.base.base_sea import BaseSea
from kiss.agents.seas.write_paper.write_paper_sea import (
    _GATES,
    _build_lock,
    _busy,
    _duplicated_sentences,
    _failed_gates,
    _find_tex_binary,
    _hits,
    _run,
    _section,
    _summarize_log,
)
from kiss.agents.seas.write_patent import definiteness
from kiss.agents.seas.write_patent.definiteness import _STOP_WORDS, _singular
from kiss.core.utils import atomic_write_text, replace_waiting_for_readers

TITLE_LIMIT = 500
"""Characters a title may have (37 CFR 1.72(a))."""

ABSTRACT_LIMIT = 150
"""Words an abstract should not exceed (37 CFR 1.72(b))."""

FEE_THRESHOLDS = {"US": (3, 20), "EP": (0, 15)}
"""Independent and total claims included in the basic fee per jurisdiction (37 CFR 1.16; EPO)."""

SECOND_OPINION_MODEL = "gpt-5.6-sol"
"""The model that reviews the draft when the task names no other (``/review_paper`` uses it too)."""

PRIOR_ART_SOURCES = """\
These answer from a headless machine without a key (tested 2026-12-18):

- Google Patents, the full text of US, EP and WO documents.  Search in the browser,
  ``https://patents.google.com/?q=(terms)&before=priority:YYYYMMDD``, or as JSON from Bash:
  ``curl -s -A 'Mozilla/5.0 (X11; Linux x86_64)'
  'https://patents.google.com/xhr/query?url=q%3D(term1%2Bterm2)%26before%3Dpriority%3AYYYYMMDD%26num%3D10&exp='``
  and read ``results.cluster[0].result[*].patent`` (publication_number, title,
  priority_date, filing_date, publication_date, assignee, snippet).  It answers 503 after
  about twenty calls in a row: pace them.  One document:
  ``https://patents.google.com/patent/<number>/en`` (``curl -s -L`` with the same ``-A``
  works) holds the claims, the description, the dates and the citing documents.  Read the
  claims there, not in its PDF: many of those PDFs are scans with no text.
- Espacenet for families and legal status, in the browser only (``curl`` gets 403):
  ``https://worldwide.espacenet.com/patent/search?q=pn%3D<number>``; its Claims and
  Description tabs load after a few seconds.
- Papers: ``https://export.arxiv.org/api/query?search_query=all:<terms>&max_results=10``,
  ``https://api.crossref.org/works?query=<terms>&rows=5&select=DOI,title,issued`` and
  ``https://api.openalex.org/works?search=<terms>&per-page=5``.

Lens, WIPO Patentscope, PQAI, FreePatentsOnline, Justia and Semantic Scholar block such a
machine or want a key: do not spend steps on them.  Label every date you record as a
priority, filing or publication date.  A reference is prior art only when it was published
before the application's effective filing date, or is another's patent application filed
before that date and published later (35 U.S.C. 102(a)(1) and (a)(2))."""
"""Where to search the prior art, shared by the ``/write_patent`` and ``/review_patent`` prompts."""

CLAIM_GATE_NOTE = """\
How to read the claim gates.  They are heuristics, tuned on one split of the PEDANTIC corpus
of examined US applications and measured once on the split held out from tuning (4,362
sample claims of 1,113 applications, the corpus's test split).  Of the claims a gate marks,
the examiner rejected this share for the same reason: antecedent basis 36%, undefined terms
30%, terms of degree 27%, exemplary phrasing 64%, functional claiming 43%, a class other
than the parent's 4% (2 of 49); ``acts recited in a system claim`` marked no held-out
claim.  The two antecedent sections were measured on the tuning split only (10,174 sample
claims of 2,597 applications): 57% for the claims under ``antecedent basis problems``,
where a claim that the marked claim does not depend from introduces the term, and 36% for
the claims under ``antecedent basis to check`` alone.  An examiner does not raise every
defect, so a marked claim that drew no rejection is not thereby clean.  A FAIL line is a
defect; a CHECK line is a candidate: read the claim and keep the finding only when a reader
could not tell what the words refer to or how far they reach."""
"""What the claim-gate lines are worth, shared by both prompts (rates of the held-out split
of PEDANTIC; the two antecedent tiers on its tuning split)."""

SYSTEM_PROMPT = f"""\
# Patent-drafting agent

You ARE the drafting agent: you write (or revise) a utility patent application from the
user's invention disclosure, code, paper, notes or chat, in the form a registered patent
practitioner would file.  The output is a draft for that practitioner to verify and sign
(37 CFR 11.18(b)); say so in your final summary and never present it as legal advice.  The
rules below come from 37 CFR 1.52, 1.72, 1.75, 1.77 and 1.84, MPEP 608, 2106, 2173 and
2181 (9th Edition, Rev. 01.2024, the current one), the USPTO's 2024-2026 eligibility memos
(Ex parte Desjardins, precedential since 2025-11-04) and, for EP drafts, EPC Rules 43, 45
and 47 with the EPO Guidelines of April 2026, all re-checked on the web on 2026-12-18;
re-check a rule on uspto.gov, ecfr.gov or epo.org when the user's jurisdiction or filing
date makes it matter.

## Inputs and outputs

The task names the invention sources, the draft path (a ``.md`` file; default
``patent/<short-name>.md``), the jurisdiction (US unless told otherwise; EP/PCT changes the
claim form) and options.  Read every source first.  Write these files, all next to the draft:

- ``<stem>.md``: the application in the 37 CFR 1.77 order, with these Markdown headings
  (uppercase, in this order; the parser accepts ``#``/``##`` headings or bare uppercase lines):
  ``# <Title>``, then ``## CROSS-REFERENCE TO RELATED APPLICATIONS`` (only if any),
  ``## TECHNICAL FIELD``, ``## BACKGROUND``, ``## SUMMARY``,
  ``## BRIEF DESCRIPTION OF THE DRAWINGS``, ``## DETAILED DESCRIPTION``, ``## CLAIMS``,
  ``## ABSTRACT``.  Under CLAIMS put the line ``What is claimed is:`` and then ``1. ...``,
  ``2. ...`` with each claim element on its own indented line.  In the description an
  equation stands on a line of its own, indented by four spaces, after a blank line;
  indented lines that follow each other stay one block, which is printed line by line
  with no paragraph number.  Greek letters and mathematical signs may be the Unicode
  characters (``θ ≤ α₂``), and so may the subscripts and superscripts of the digits, of
  the signs ``+ - = ( )`` and of some Latin letters: ``ₐ ₑ ₒ ₓ ₕ ₖ ₗ ₘ ₙ ₚ ₛ ₜ`` and
  ``ⁱ ⁿ``.  Another subscript or superscript (``ᵢ``, ``ₔ``) or an accent drawn over a
  letter (``x̄``) is not printable, and ``build_patent`` reports the character: name the
  quantity instead (``x_i``, ``x_mean``).
- ``<stem>_references.md``: every patent or publication you opened while searching, one per
  line with number or URL, date, assignee or authors, and one sentence on what it teaches
  and which claim element it is closest to.  This is the practitioner's input for the
  Information Disclosure Statement (duty of candor, 37 CFR 1.56); a reference you did not
  open does not go in it.
- ``figures/fig1.png`` ...: black-and-white line drawings (37 CFR 1.84): block diagrams,
  flowcharts, data layouts; matplotlib, graphviz or TikZ to PNG/PDF; every box or arrow that
  the description names carries a reference numeral (102, 104, ...), and the figure carries
  ``FIG. N``.  Reference each as ``![FIG. N](figures/figN.png)`` in BRIEF DESCRIPTION OF THE
  DRAWINGS; ``build_patent`` assembles them into ``<stem>_drawings.pdf`` and keeps them out
  of the specification text (37 CFR 1.58(a)).
- ``<stem>.docx``, ``<stem>.pdf``, ``<stem>_drawings.pdf``: produced by ``build_patent``.

## Process

1. Understand the invention from the sources: the problem, what existed before, what is new
   and why it works (the technical improvement in the inventor's words).  Write a one-page
   invention summary in your scratch dir before drafting; list the alternatives, ranges,
   parameters and fallback designs you can see in the sources, because every one of them is
   a possible dependent claim or amendment and the specification must describe it now
   (nothing can be added after filing).
2. Search the prior art before writing a single claim, with the sources listed under
   Prior-art sources below.  At least 15 distinct references opened, the closest 5 read in
   full.  Draft claim 1 to clear the closest reference by a feature the sources support,
   not by a vague adjective.
3. Claim strategy before prose.  Three independent claims when the sources support them
   (method; system or apparatus; non-transitory computer-readable medium), each broad enough
   to be infringed by a competitor and narrow enough to clear the art you found; claim 1 the
   least restrictive.  Twenty claims total unless told otherwise (the USPTO basic fee covers 3
   independent and 20 total; the EPO's covers 15, then EUR 290 for each claim up to the
   50th and EUR 720 for each one after it since 2026-04-01).  Dependent claims form a
   ladder: each adds one concrete limitation the description supports, in the order you would
   retreat to under rejection; group them under their parent.  Transition ``comprising``
   (open); ``consisting of`` only on purpose.  Antecedent basis: introduce every element
   with ``a``/``an`` and refer back with ``the``, with the same words each time; never
   ``said``.  No ``means for`` unless the description names the exact structure (112(f));
   no ``about``, ``substantially``, ``such as``, ``for example``, ``preferably``, ``etc.`` in
   a claim.  One sentence per claim ending in a period.  A method step that runs only
   ``if`` or ``when`` a condition holds need not happen at all under the broadest reasonable
   interpretation, so art without it still anticipates (Ex parte Schulhauser, MPEP 2111.04
   II): claim the determination as a step of its own (``determining that X; in response to
   the determining, ...``).  A dependent claim that swaps an element of its parent for
   another does not include every limitation of the parent (35 U.S.C. 112(d), MPEP
   608.01(n) III): write it as a further limitation or as a new independent claim.  For
   EP/PCT drafts put reference signs in parentheses (EPC Rule 43(7)) and use the two-part
   form (``characterised in that``) where the
   closest art shares a clear preamble with the claim (EPC Rule 43(1): "wherever
   appropriate"); a claim with no such art stays in one part, and ``check_patent`` only
   lists the one-part claims for your review.
4. Specification that supports the claims (37 CFR 1.75(d)(1)): every claim term appears in
   the DETAILED DESCRIPTION with the same word; define any term you use in a special sense
   (you are the lexicographer); describe at least two embodiments and the alternatives for
   each element; give ranges with endpoints and example values; state the technical
   improvement and why it follows from the claimed features (this is what Step 2A prong two
   of the Alice/Mayo eligibility test and Desjardins look for: a stated improvement to how
   the computer or model operates, not a business result).  Check every number: recompute
   each worked example against the condition of the claim it illustrates, count what you
   call "N of M", and give a bound, a rate or a speed-up its derivation or its measurement.
   Results that were simulated or predicted are labelled so, with every parameter stated,
   and never written as measurements made (MPEP 608.01(p) II).  BACKGROUND: two to four short
   paragraphs on the technical problem, with no "prior art", "conventional", "well known"
   admissions and no characterization of specific references (the practitioner's call).  SUMMARY:
   mirrors the independent claims in prose ("In one aspect, a method includes...").  Say
   "the disclosure" or "some embodiments", never "the present invention" or "the invention";
   no "must", "always", "only", "essential", "critical", "necessary" unless the sources make
   the feature truly indispensable.  ABSTRACT: one paragraph under 150 words, no "said", no
   "means", no merits.  TITLE: specific, under 500 characters, no "new", "improved", "novel".
5. Run ``check_patent`` (absolute paths: a relative path resolves against the daemon's
   directory, not yours) and fix every FAIL and review every CHECK; then ``build_patent``
   and open the PDF pages that the report makes you doubt (``pdftoppm -png -r 60 -f N -l N``).
   Zero FAIL lines before you finish; Reading the claim gates below says what a line of
   the claim gates is worth.
6. Second opinion: dispatch ``run_agent(agent="review_patent", task="You ARE the review
   agent. Review <absolute draft path> for <jurisdiction>; write the review to
   <scratch>/review.txt", model=<second model>, wait="false")`` with a model other than
   your own when the task names one (default ``{SECOND_OPINION_MODEL}``), keep working,
   collect it with ``agent_job``, and address every substantiated finding (claim by claim)
   before the final build.  If ``run_agent`` is absent or refuses (you are a sub-agent), do
   not retry and do not finish unsuccessfully: ``set_model(<second model>)``, read the
   claims against the description and the art yourself, then ``set_model`` back before
   editing.  A finding you reject gets one sentence of reason in the summary.  When the task
   asks to revise an existing draft, ``Read`` it before any ``Write``: a revision keeps the
   paragraphs and claims the reviewer did not fault.

## Reading the claim gates

{CLAIM_GATE_NOTE}

## Prior-art sources

{PRIOR_ART_SOURCES}

## Writing style

Plain declarative sentences; a skilled engineer must be able to build the thing from the
DETAILED DESCRIPTION alone (enablement, 35 U.S.C. 112(a)).  Consistent nouns: one element,
one name, one reference numeral throughout (examiners object to inconsistent terminology,
MPEP 608.01).  Numbers and units for every parameter.  No marketing, no em dashes, no
"delve"/"leverage"/"robust", no chatbot residue.  Write ``FIG. 1`` (never ``Figure 1`` or
``Fig. 1``) and number figures from 1 in the order the description reaches them.

## Honesty

Every reference in ``<stem>_references.md`` is one you opened; a number or URL you did not
open does not appear anywhere.  If the sources do not support a feature, do not claim it;
list it in the summary as a question for the inventor.  Report the ``check_patent`` summary
line and the ``build_patent`` file list verbatim in your final summary.
"""

# Specification sections in the order of 37 CFR 1.77(b): canonical name, heading regex,
# whether a draft must have it.
_SECTIONS: tuple[tuple[str, str, bool], ...] = (
    (
        "CROSS-REFERENCE TO RELATED APPLICATIONS",
        r"cross[- ]references?(?: to related applications?)?",
        False,
    ),
    (
        "STATEMENT REGARDING FEDERALLY SPONSORED RESEARCH",
        r"statement (?:regarding|of) federally sponsored research(?: or development)?",
        False,
    ),
    ("INCORPORATION BY REFERENCE", r"incorporat\w* by reference", False),
    ("TECHNICAL FIELD", r"(?:technical )?field(?: of the (?:invention|disclosure))?", False),
    ("BACKGROUND", r"background(?: of the (?:invention|disclosure))?", True),
    ("SUMMARY", r"(?:brief )?summary(?: of the (?:invention|disclosure))?", True),
    (
        "BRIEF DESCRIPTION OF THE DRAWINGS",
        r"brief description of the (?:several views of the )?(?:drawings?|figures?)",
        False,
    ),
    (
        "DETAILED DESCRIPTION",
        r"detailed description(?: of (?:the )?(?:invention|disclosure|(?:\w+ )?embodiments))?",
        True,
    ),
    ("CLAIMS", r"claims|what is claimed is|(?:i|we) claim|the invention claimed is", True),
    ("ABSTRACT", r"abstract(?: of the disclosure)?", True),
)

_SECTION_INDEX = {name: i for i, (name, _, _) in enumerate(_SECTIONS)}

_CLAIM_START = re.compile(r"^\s*(\d+)\s*[.)]\s+(\S.*)$")
"""A line that starts a claim: its number, a period or parenthesis, text."""

_CLAIMS_PREAMBLE = re.compile(
    r"what is claimed is|(?:\bi|\bwe) claim|the invention claimed is|claimed is:", re.IGNORECASE
)

_CLAIM_REFERENCE = re.compile(
    r"\b((?:any\s+(?:one\s+)?|one\s+)of\s+|either\s+)?claims?\s+"
    r"(\d+(?:\s*,?\s*(?:,|or|and|to|through|-)\s*(?:claims?\s+)?\d+)*)",
    re.IGNORECASE,
)
"""``claim 1``, ``claim 1 or claim 2``, ``any one of claims 1 to 3 or 5``, ``claims 1, 2, or 3``."""
_CLAIM_ITEM = re.compile(r"(\d+)(?:\s*(?:to|through|-)\s*(?:claims?\s+)?(\d+))?|\b(or|and)\b")
"""One item of a claim reference: a number, a range (``1 to 3``, ``1-3``) or a joining word."""

_FIGURE = re.compile(
    r"\b(?:FIGS?\.?|Figures?|Figs?\.?)\s*"
    r"(\d+[A-Za-z]?\b(?:\s*,?\s*(?:,|and|or|to|through|-)\s*\d+[A-Za-z]?\b)*)"
)
"""``FIG. 1``, ``FIG. 1A``, ``FIGS. 1, 2, and 3``, ``FIGS. 2-4``: the identifiers after the word."""
_FIGURE_ITEM = re.compile(r"(\d+)([A-Za-z]?)\b(?:\s*(?:to|through|-)\s*(\d+)([A-Za-z]?)\b)?")
"""One item of a figure list: an identifier (``2``, ``1A``) or a range (``2-4``, ``1A to 1C``)."""

_MAX_DIGITS = 9
"""Digits a claim or figure number may have (:func:`_number`)."""
_TOO_LONG = 10**_MAX_DIGITS
"""What a longer run of digits reads as: more than any claim or figure number."""
_MAX_RANGE = 1000
"""Figures the numeric ranges of one text are expanded to (:func:`_figure_ids`)."""
_MAX_TABLE_PADDING = 10_000
"""Empty cells padding the rows of one pipe table to its widest row (:func:`table_rows`)."""
_MAX_LINKS = 20_000
"""Dependencies of a claim on an earlier claim that the claim gates follow in one draft.

200 claims that each name every earlier one have 19,900.  The fee count at most triples
with every three dependencies, so under this limit it has fewer digits (3,200) than Python
prints (4,300).
"""
_FIGURE_WORDING = r"(?-i:\b(?:Figure|Figs?\.)\s*\d|\bFIG\s+\d|\bfig\.?\s*\d)"
"""Figure references not written ``FIG. N`` (the ``(?-i:...)`` keeps the gate case-sensitive)."""
_REFERENCE_NUMERAL = re.compile(r"\b([a-z][a-z-]{2,})\s+(\d{2,4}[a-z]?)\b")
_NUMERAL_SKIP = frozenset(
    "about than least approximately claim claims step steps fig figs figure figures page "
    "line lines example embodiment embodiments over under between from into onto with and "
    "the per through within for into only are was were has have had bit bits byte bytes "
    "version versions number numbers value values size sizes port ports".split()
)

_TRANSITION = re.compile(
    r"\b(?:compris\w*|consist\w*|includ\w*|having|characteri[sz]ed)\b", re.IGNORECASE
)
_NARROWING = re.compile(r"\b(?:wherein|further|compris\w*|includ\w*|in which|where)\b", re.I)

_INVENTION_TALK = (
    r"\b(?:the|this|said|our) (?:present |instant |current |claimed )?invention\b"
    r"|\bobjects? of the (?:present )?(?:invention|disclosure)\b"
)
_PRIOR_ART_ADMISSIONS = (
    r"\bprior art\b|\badmitted\b|\bwell[- ]known\b|\bit is known\b|\bknown in the art\b"
    r"|\bconventional(?:ly)?\b|\bas is known\b|\bit is well established\b"
)
_ABSOLUTE_TERMS = (
    r"\b(?:must|always|never|only|essential|critical|necessary|required|cannot|impossible"
    r"|all embodiments|every embodiment|key (?:feature|aspect)|important (?:feature|aspect))\b"
)
_ABSTRACT_WORDING = (
    r"\bsaid\b|\bmeans\b|\b(?:the|this) (?:present )?(?:invention|disclosure) (?:relates|concerns"
    r"|describes|provides|is directed)\b|\bdisclosed herein\b|\bnovel\b|\bimproved\b"
)
_TITLE_WORDING = r"\b(?:new|improved|improvements?|novel)\b"

_PROSE_GATE_NAMES = (
    "em dashes",
    "slop vocabulary",
    "significance puffery",
    "scope-inflation openers",
    "signposting and throat-clearing",
    "motivational closers",
    "intensifiers and marketing",
    "leaked LLM output",
)
_PROSE_GATES = tuple(g for g in _GATES if g[0] in _PROSE_GATE_NAMES)
"""The ``/write_paper`` word gates that apply to patent prose (Markdown source, so no
markdown-artifact gate; claims use ``rather than`` and ``not`` on purpose, so no antithesis)."""

_ABBREVIATIONS = r"\b(?:FIGS?|Figs?|No|Nos|U\.S|e\.g|i\.e|etc|vs|Dr|St|Inc|Ltd|approx|et al)\."
"""Abbreviations whose period ends no sentence (whole words: not the ``al.`` of ``signal.``)."""


class Draft:
    """A parsed Markdown patent draft: title, sections, claims and figures.

    ``sections`` maps a canonical section name (``"CLAIMS"``) to ``(line, text)``;
    ``claims`` holds ``(number, line, text)`` with the claim's lines joined by
    newlines; ``figures`` holds ``(line, caption, path)`` for every Markdown image;
    ``lines`` holds ``(owner, text)`` for every source line: the section whose body
    the line is in, ``"TITLE"`` for the title (*text* is the title itself), and
    ``""`` for a section heading, an image or a line before the first section.
    """

    def __init__(self, source: str) -> None:
        """Parse *source*; unknown headings are kept as text of the enclosing section."""
        self.title = ""
        self.sections: dict[str, tuple[int, str]] = {}
        self.order: list[tuple[str, int]] = []
        self.figures: list[tuple[int, str, str]] = []
        self.lines: list[tuple[str, str]] = []
        current = ""
        body: list[str] = []
        for number, line in enumerate(source.splitlines(), 1):
            self.lines.append(("", line))
            image = re.match(r"\s*!\[([^\]]*)\]\(([^)]+)\)", line)
            if image:
                self.figures.append((number, image.group(1), image.group(2)))
                if current == "CLAIMS":
                    body.append("")  # the claims after it stay on their lines of the section
                continue
            name = section_name(line)
            # Under its heading the claims preamble (``WHAT IS CLAIMED IS:`` in capitals)
            # is text of the section, not a second CLAIMS heading.
            if name and not (name == current == "CLAIMS" and _CLAIMS_PREAMBLE.search(line)):
                if current:
                    self.sections[current] = (self.sections[current][0], "\n".join(body))
                current, body = name, []
                self.sections[name] = (number, "")
                self.order.append((name, number))
                continue
            heading = re.match(r"\s*#+\s+(.+?)\s*#*\s*$", line)
            if heading and not self.title and not current:
                self.title = heading.group(1).strip()
                self.lines[-1] = ("TITLE", self.title)
                continue
            body.append(line)
            self.lines[-1] = (current, line)
        if current:
            self.sections[current] = (self.sections[current][0], "\n".join(body))
        self.claims = parse_claims(*self.sections.get("CLAIMS", (0, "")))

    def text(self, name: str) -> str:
        """Return the body of section *name* (``""`` when absent)."""
        return self.sections.get(name, (0, ""))[1]

    def aligned(self, *owners: str) -> str:
        """Return the source with every line blank but the ones *owners* own.

        An owner is a section name (its body lines) or ``"TITLE"``.  The result has
        the line numbers of the draft, so a gate that scans it reports where a hit is.
        """
        return "\n".join(text if owner in owners else "" for owner, text in self.lines)

    def description(self) -> str:
        """Return the written description: every section but CLAIMS and ABSTRACT.

        The text is :meth:`aligned`, each line on its line of the draft.
        """
        return self.aligned(*(n for n in self.sections if n not in ("CLAIMS", "ABSTRACT")))


def section_name(line: str) -> str | None:
    """Return the canonical 37 CFR 1.77 section a heading *line* opens, or ``None``.

    A heading is a Markdown ``#`` line, a ``**bold**`` line or a bare uppercase line
    whose text matches one of the known headings (a trailing colon is allowed).  A line
    indented by four spaces or a tab is never one: it is text, such as the ``FIELD`` of a
    record layout in a display block (:func:`blocks`).
    """
    stripped = line.strip()
    if not stripped or line.startswith(("    ", "\t")):
        return None
    marked = stripped.startswith("#") or (stripped.startswith("**") and stripped.endswith("**"))
    text = re.sub(r"^#+\s*|\s*#+$|\*\*", "", stripped).strip().rstrip(":").strip()
    if not marked and (text != text.upper() or not re.search(r"[A-Z]", text)):
        return None
    for name, pattern, _ in _SECTIONS:
        if re.fullmatch(pattern, text, flags=re.IGNORECASE):
            return name
    return None


def parse_claims(first_line: int, text: str) -> list[tuple[int, int, str]]:
    """Return ``(number, line, text)`` for every ``N. ...`` claim in the CLAIMS section body."""
    claims: list[tuple[int, int, str]] = []
    lines: list[str] = []
    for offset, line in enumerate(text.splitlines(), 1):
        start = _CLAIM_START.match(line)
        if start:
            if claims:
                claims[-1] = (claims[-1][0], claims[-1][1], "\n".join(lines).strip())
            claims.append((_number(start.group(1)), first_line + offset, ""))
            lines = [start.group(2)]
        elif claims and line.strip():
            lines.append(line.strip())
    if claims:
        claims[-1] = (claims[-1][0], claims[-1][1], "\n".join(lines).strip())
    return claims


def _number(digits: str) -> int:
    """Return the claim or figure number written as *digits*.

    A run of more than ``_MAX_DIGITS`` digits is a typo, not a number to convert (Python
    refuses beyond 4300 digits) or to count up to: it reads as ``_TOO_LONG``, which no
    claim or figure has, so the gate that meets it fails.
    """
    return int(digits) if len(digits) <= _MAX_DIGITS else _TOO_LONG


def _shown(number: int) -> str:
    """Return *number* as a gate message names it: ``_TOO_LONG`` stands for digits not read."""
    return str(number) if number < _TOO_LONG else f"<more than {_MAX_DIGITS} digits>"


def _listed(numbers: list[int]) -> str:
    """Return *numbers* as a gate message lists them: ``[1, 2, <more than 9 digits>]``."""
    return f"[{', '.join(map(_shown, numbers))}]"


def _digits(digits: str) -> str:
    """Return *digits* as a figure identifier keeps them, not echoing a run too long to read.

    Such a run is named as :func:`_shown` names ``_TOO_LONG``, and :func:`_number` reads
    that name as ``_TOO_LONG`` again: it is longer than a number.
    """
    return digits if len(digits) <= _MAX_DIGITS else _shown(_TOO_LONG)


def _merged(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the ``(low, high)`` *ranges* sorted, overlapping and adjacent ones joined."""
    merged: list[tuple[int, int]] = []
    for low, high in sorted(ranges):
        if merged and low <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
        else:
            merged.append((low, high))
    return merged


def claim_parents(text: str, number: int = 0) -> tuple[list[tuple[int, int]], bool]:
    """Return the claims *text* depends from and whether it names them in the alternative.

    The claims are ``(low, high)`` ranges, a single claim ``(n, n)``: sorted, joined where
    they overlap or touch, and never expanded, so ``claims 1 to 100000000`` is one pair
    (:func:`_resolve` finds the claims of the draft in it).  An independent claim returns
    ``([], True)``.  ``claims 1 to 3`` and ``claims 1-3`` are the range (a reversed range
    is read the same way, so the dependency is never lost), and the item after a range is
    its own (``claims 1-2, 5`` is 1 to 2 and 5); a list counts as alternative only when
    it is joined by ``or`` or follows ``any (one) of``/``either``; ``claims 1 and 2`` and
    the bare list ``claims 1, 2`` are not alternative (37 CFR 1.75(c), MPEP 608.01(n)).
    A claim numbered *number* > 1 that names no claim by its number may name the claims
    before it: ``according to any of the preceding claims`` and ``as claimed in any
    preceding claim`` are claims 1 to *number* - 1 in the alternative, ``of the preceding
    claims`` the same claims together, ``of the preceding claim`` the claim before it.
    With *number* 0 (the default) these words name no claim.
    """
    m = _CLAIM_REFERENCE.search(text)
    if not m:
        before = re.search(
            r"\b(any\s+(?:one\s+)?(?:of\s+)?|(?:one|either)\s+of\s+)?(?:the\s+)?"
            r"(?:preceding|previous|foregoing|above)\s+claim(s?)\b",
            text,
            re.IGNORECASE,
        )
        if number < 2 or not before:
            return [], True
        low = 1 if before.group(1) or before.group(2) else number - 1
        return [(low, number - 1)], bool(before.group(1)) or low == number - 1
    ranges: list[tuple[int, int]] = []
    joiners: set[str] = set()
    for first, last, joiner in _CLAIM_ITEM.findall(m.group(2).lower()):
        if joiner:
            joiners.add(joiner)
        else:
            low, high = sorted((_number(first), _number(last or first)))
            ranges.append((low, high))
    ranges = _merged(ranges)
    alternative = _named(ranges) < 2 or bool(m.group(1)) or joiners == {"or"}
    return ranges, alternative


def _named(ranges: list[tuple[int, int]]) -> int:
    """Return how many claims the merged *ranges* name."""
    return sum(high - low + 1 for low, high in ranges)


def _resolve(
    n: int, ranges: list[tuple[int, int]], defined: list[int]
) -> tuple[list[int], list[str]]:
    """Return the parents of claim *n* among *ranges*, and the rest of *ranges* as text.

    The parents are the claims of *defined* (the sorted numbers of the draft's claims)
    before *n*.  The rest is what a claim cannot depend from (a missing or later claim,
    *n* itself): one ``claim 5`` or ``claims 5 to 9`` for each stretch of it.  A range is
    cut out of *defined* by bisection, so one of a million claims costs what the claims
    of the draft inside it cost.
    """
    parents: list[int] = []
    rest: list[str] = []
    for low, high in ranges:
        found = defined[bisect_left(defined, low) : bisect_right(defined, min(high, n - 1))]
        parents += found
        start = low
        for parent in [*found, high + 1]:
            if start == parent - 1:
                rest.append(f"claim {_shown(start)}")
            elif start < parent:
                rest.append(f"claims {start} to {_shown(parent - 1)}")
            start = parent + 1
    return parents, rest


def _fee_weights(parents: dict[int, list[int]]) -> dict[int, int]:
    """Return how many claims each claim counts as for the USPTO fee (37 CFR 1.75(c)).

    A multiple dependent claim counts as the number of claims it refers to, and a
    claim depending from one counts as that number too, so the weight of a claim
    is the sum of its parents' weights (one for a claim without parents).  *parents*
    holds earlier claims of the draft only (:func:`_resolve`), so one pass in claim
    order has every parent's weight ready.
    """
    weights: dict[int, int] = {}
    for n in sorted(parents):
        weights[n] = sum(weights[p] for p in parents[n]) or 1
    return weights


def _sentence_count(claim: str) -> int:
    """Return how many sentences *claim* has (abbreviations and decimals are not boundaries)."""
    text = re.sub(_ABBREVIATIONS, "", claim)
    text = re.sub(r"\d\.\d", "00", text)
    return 1 + len(re.findall(r"[.!?]\s+(?=[A-Z(\"])", text))


def _repeated_claims(claims: list[tuple[int, int, str]]) -> list[str]:
    """Return ``claim N (L<line>) repeats claim M`` for each claim worded as an earlier one.

    The texts are compared without their numbers, case-folded (``Straße`` is ``STRASSE``)
    and with every run of white space as one space.  Claims worded alike do not differ
    substantially from each other (37 CFR 1.75(b)); an examiner objects to the second one
    (MPEP 706.03(k)).
    """
    first: dict[str, int] = {}
    repeats = []
    for n, line, text in claims:
        words = " ".join(text.casefold().split())
        if words in first:
            repeats.append(f"claim {n} (L{line}) repeats claim {first[words]}")
        else:
            first[words] = n
    return repeats


_VIA_CLAIM = re.compile(r"(.+) via claim (\d+)")
"""An antecedent problem that a multiple dependent claim has through one of its parents."""


def _via(parents: list[int]) -> str:
    """Return how a line names the *parents* a problem is had through: `` via claims 1 to 3, 5``.

    No parents give ``""``: the problem is had through every claim the claim depends from.
    """
    spans = [
        str(low) if low == high else f"{low} to {high}"
        for low, high in _merged([(parent, parent) for parent in parents])
    ]
    return f" via claim{'s' if len(parents) > 1 else ''} {', '.join(spans)}" if spans else ""


def _antecedent_gaps(findings: list[tuple[int, str, str]]) -> list[tuple[int, str, list[int]]]:
    """Return ``(claim, problem, parents)`` for each antecedent problem among *findings*.

    A claim has one gap for each problem, however often it was found.  A problem that a
    multiple dependent claim has through some of its parents only is one finding ``... via
    claim N`` for each of them: one gap with those parents.  A problem had through every
    claim the claim depends from has no parents.
    """
    gaps: dict[tuple[int, str], list[int]] = {}
    for n, category, words in findings:
        if category == "antecedent basis":
            one_parent = _VIA_CLAIM.fullmatch(words)
            if one_parent:
                gaps.setdefault((n, one_parent.group(1)), []).append(int(one_parent.group(2)))
            else:
                gaps.setdefault((n, words), [])
    return [(n, problem, via) for (n, problem), via in gaps.items()]


def _antecedent_sections(
    claims: list[tuple[int, int, str]],
    parents: dict[int, list[int]],
    findings: list[tuple[int, str, str]],
    unread: int | None,
) -> list[str]:
    """Return the two sections of the antecedent problems among *findings*.

    ``antecedent basis problems`` fails on a term that a claim outside the chain
    introduces (``definiteness.introducing_claims``; the line names that claim) and on
    the claim at position *unread* of *claims*, from which the scan did not read
    (``None``: it read every claim): its line says that the scan did not run there, which
    is no gap found and no pass either.
    ``antecedent basis to check`` lists the other problems.  A problem that a multiple
    dependent claim has through several of its parents is one line that names them
    (``via claims 1 to 3``), not a line for each.
    """
    lines = {n: line for n, line, _ in claims}
    gaps = _antecedent_gaps(findings)
    to_fix, to_check = [], []
    if unread is not None:
        number, at, _ = claims[unread]
        # First of the hits: the report lists only the first ``_MAX_ITEMS`` of a gate.
        to_fix.append(
            f"the scan did not run on claim {number} (L{at}) and the claims after it: "
            f"more than {definiteness.MAX_ANTECEDENT_WORK} characters of claims and their "
            "parents' chains"
        )
    sources = definiteness.introducing_claims(claims, parents, gaps)
    for (n, problem, via), source in zip(gaps, sources):
        line = f"claim {n} (L{lines[n]}): {problem}{_via(via)}"
        if source:
            to_fix.append(f"{line}: claim {source} introduces it")
        else:
            to_check.append(line)
    return _section(
        "antecedent basis problems",
        to_fix,
        0,
        "the claim does not depend from the claim that introduces the term: change the "
        "dependency or introduce the term (MPEP 2173.05(e))",
    ) + _section(
        "antecedent basis to check",
        to_check,
        -1,
        "introduce with 'a'/'an' first, unless the thing is inherent in a recited one or "
        "already named in other words (MPEP 2173.05(e))",
    )


def claim_gates(draft: Draft, jurisdiction: str) -> list[str]:
    """Run the claim-set gates on the claims of *draft* and return their report lines.

    Args:
        draft: The parsed draft, or one made of extracted claims (``check_patent_claims``
            of ``/review_patent``): only its ``CLAIMS`` section is read.
        jurisdiction: ``"US"`` or ``"EP"`` in any case, ``"EPO"`` for ``"EP"``.  It sets
            the fee thresholds and whether the
            multiple-dependent-claim rules of 37 CFR 1.75(c) fail the gate (``"US"``) or
            are only listed, and adds the two-part-form list outside the US.

    Returns:
        The lines of one ``name: count (limit) PASS|FAIL|CHECK`` section per gate, in
        this order.  Form (37 CFR 1.75, MPEP 608.01(m)): the ``What is claimed is:``
        line, numbering, one sentence per claim, claims that repeat an earlier claim.
        Dependencies (37 CFR 1.75(c), MPEP 608.01(n)): on a later, missing or own claim,
        multiple dependent claims, an independent claim; with more than ``_MAX_LINKS``
        dependencies the gates stop there and say so.  Fees.  Definiteness (35 U.S.C.
        112(b), MPEP 2173.05, 2181; ``definiteness.findings``): ``antecedent basis
        problems`` fails on a term that only a claim outside the chain introduces,
        ``antecedent basis to check`` lists the other antecedent problems, then the
        lists of indefinite and undefined terms, means-plus-function wording, a class
        other than the parent's and acts recited in a system claim.  Last the lists of
        ``said``, missing transitions and dependent claims without a further limitation.
    """
    jurisdiction = {"EPO": "EP"}.get(jurisdiction.upper(), jurisdiction.upper())
    claims = draft.claims
    texts = {n: t for n, _, t in claims}
    report: list[str] = []
    preamble = (
        [] if _CLAIMS_PREAMBLE.search(draft.text("CLAIMS")) else ["no 'What is claimed is:' line"]
    )
    report += _section("claims preamble missing", preamble, 0, "MPEP 608.01(m)")
    numbers = [n for n, _, _ in claims]
    expected = list(range(1, len(numbers) + 1))
    numbering = [
        f"claim number of more than {_MAX_DIGITS} digits (L{line})"
        for n, line, _ in claims
        if n == _TOO_LONG
    ]
    if numbers != expected:
        numbering.append(f"claims numbered {_listed(numbers)}, expected {expected}")
    report += _section(
        "claim numbering", numbering, 0, "consecutive Arabic numerals from 1 (37 CFR 1.75(f))"
    )
    sentences = [
        f"claim {n} (L{line}): {count} sentences"
        for n, line, t in claims
        if (count := _sentence_count(t)) != 1
    ]
    periods = [
        f"claim {n} (L{line}): no terminal period"
        for n, line, t in claims
        if not t.rstrip().endswith(".")
    ]
    report += _section("claims not one sentence", sentences + periods, 0, "MPEP 608.01(m)")
    report += _section(
        "claims repeating an earlier claim",
        _repeated_claims(claims),
        0,
        "claims must differ substantially from each other (37 CFR 1.75(b), MPEP 706.03(k))",
    )
    references = {n: claim_parents(t, n) for n, _, t in claims}
    defined = sorted(references)
    multiple = {n for n, (ranges, _) in references.items() if _named(ranges) > 1}
    parents: dict[int, list[int]] = {}
    bad_dependency, not_alternative, chained = [], [], []
    links = 0
    for n, (ranges, alternative) in references.items():
        parents[n], rest = _resolve(n, ranges, defined)
        bad_dependency += [f"claim {n} depends from {named}" for named in rest]
        if not alternative:
            not_alternative.append(
                f"claim {n}: refer to the claims in the alternative ('claim 1 or 2')"
            )
        links += len(parents[n])
        if links > _MAX_LINKS:
            # Following more would cost time and memory out of proportion to the draft.
            return report + _section(
                "claim dependencies beyond what the gates follow",
                [f"more than {_MAX_LINKS} by claim {n}: name fewer claims in each claim"],
                0,
                "the claim gates stop here",
            )
    # In claim order, so that a parent is settled before the claims that depend from it.
    under_multiple: set[int] = set()
    for n in defined:
        inherited = any(p in under_multiple for p in parents[n])
        if inherited and n in multiple:
            chained.append(f"claim {n} is a multiple dependent claim depending from one")
        if inherited or n in multiple:
            under_multiple.add(n)
    report += _section(
        "dependency on a later, missing or own claim", bad_dependency, 0, "37 CFR 1.75(c)"
    )
    strict = 0 if jurisdiction == "US" else -1
    report += _section(
        "multiple dependent claims not in the alternative",
        not_alternative,
        strict,
        "37 CFR 1.75(c)",
    )
    report += _section(
        "multiple dependent claim depending from another", chained, strict, "37 CFR 1.75(c)"
    )
    independent = [n for n, (ranges, _) in references.items() if not ranges]
    no_independent = (
        ["no claims" if not claims else "no independent claim"] if not independent else []
    )
    report += _section("independent claims missing", no_independent, 0, "35 U.S.C. 112(b)")
    max_independent, max_total = FEE_THRESHOLDS.get(jurisdiction, FEE_THRESHOLDS["US"])
    counted = sum(_fee_weights(parents).values()) if jurisdiction == "US" else len(claims)
    fees = []
    if max_independent and len(independent) > max_independent:
        fees.append(f"{len(independent)} independent claims ({max_independent} in the basic fee)")
    if counted > max_total:
        fees.append(f"{counted} claims counted for fees ({max_total} in the basic fee)")
    if multiple and jurisdiction == "US":
        fees.append(f"multiple dependent claims {sorted(multiple)}: 37 CFR 1.16(j) fee")
    report += _section("excess-claim fees", fees, -1, "37 CFR 1.16(h)-(j) or EPO Rule 45")
    findings, unread = definiteness.findings(claims, parents)
    report += _antecedent_sections(claims, parents, findings, unread)
    report += _section(
        "indefinite terms in claims",
        _found(findings, "relative term", "exemplary phrasing"),
        -1,
        "MPEP 2173.05(b),(d)",
    )
    report += _section(
        "undefined terms in claims",
        _found(findings, "undefined term"),
        -1,
        "say in the claim what each one is (MPEP 2173.05(a),(u))",
    )
    report += _section(
        "means-plus-function in claims",
        _found(findings, "functional claiming"),
        -1,
        "112(f): the description must name the structure (MPEP 2181)",
    )
    report += _section(
        "claims of another class than their parent",
        _found(findings, "contradicting limitations"),
        -1,
        "a dependent claim keeps the class of the claim it depends from (35 U.S.C. 112(d))",
    )
    report += _section(
        "acts recited in a system claim",
        _found(findings, "omission of essential element or step"),
        -1,
        "say which element performs the act (MPEP 2172.01, 2173.05(p))",
    )
    report += _section("'said' in claims", _claim_hits(claims, r"\bsaid\b"), -1, "use 'the'")
    no_transition = [f"claim {n}" for n in independent if not _TRANSITION.search(texts[n])]
    report += _section(
        "independent claims without a transition", no_transition, -1, "comprising / consisting of"
    )
    no_narrowing = [
        f"claim {n}"
        for n, (ranges, _) in references.items()
        if ranges and not _NARROWING.search(texts[n])
    ]
    report += _section(
        "dependent claims without a further limitation", no_narrowing, -1, "35 U.S.C. 112(d)"
    )
    if jurisdiction != "US":
        two_part = [
            f"claim {n}"
            for n in independent
            if not re.search(r"characteri[sz]ed in that", texts[n], re.I)
        ]
        report += _section(
            "independent claims not in two-part form", two_part, -1, "EPC Rule 43(1)"
        )
    return report


def _found(findings: list[tuple[int, str, str]], *categories: str) -> list[str]:
    """Return ``claim N: <words>`` for the *findings* of *categories*, in claim order."""
    return [f"claim {n}: {words}" for n, category, words in findings if category in categories]


def _claim_hits(claims: list[tuple[int, int, str]], pattern: str) -> list[str]:
    """Return ``claim N: <term>`` for every match of *pattern* in the claims."""
    return [
        f"claim {n}: {m.group(0)}"
        for n, _, text in claims
        for m in re.finditer(pattern, text, flags=re.IGNORECASE)
    ]


def _figure_ids(text: str) -> set[str]:
    """Return the figure identifiers *text* refers to (``FIGS. 1A and 2`` -> ``{1A, 2}``).

    A numeric range (``FIGS. 2-4``, ``FIGS. 2 to 4``) expands to every number in it and
    a range of partial views of one figure (``FIGS. 1A-1C``) to every letter; of any
    other range (``FIGS. 1A-2B``) the two ends are kept.  The ranges of *text* expand to
    ``_MAX_RANGE`` identifiers between them (a number that numeric ranges share counts
    once, as does a range of views written twice); a range that no longer fits is a typo
    or a flood, and stays one identifier ``low-high`` that the figure gate reports.
    Digits too many to be a number (:func:`_digits`) are named in the identifier, not
    kept, and fail the gate's ``1..N`` check.
    """
    ids: set[str] = set()
    ranges: list[tuple[int, int]] = []
    views: set[tuple[str, str, str]] = set()
    for group in _FIGURE.findall(text):
        for first, view, last, last_view in _FIGURE_ITEM.findall(group):
            first, last = _digits(first), _digits(last)
            view, last_view = view.upper(), last_view.upper()
            if last and not view and not last_view:
                low, high = sorted((_number(first), _number(last)))
                ranges.append((low, high))
            elif last == first and view and last_view:
                low_view, high_view = sorted((view, last_view))
                views.add((first, low_view, high_view))
            else:
                ids |= {first + view} | ({last + last_view} if last else set())
    room = _MAX_RANGE
    for low, high in _merged(ranges):
        if high - low < room:
            ids |= {_shown(n) for n in range(low, high + 1)}
            room -= high - low + 1
        else:
            ids.add(f"{low}-{_shown(high)}")
    for figure, low_view, high_view in sorted(views):
        letters = range(ord(low_view), ord(high_view) + 1)
        if len(letters) <= room:
            ids |= {figure + chr(c) for c in letters}
            room -= len(letters)
        else:
            ids.add(f"{figure}{low_view}-{figure}{high_view}")
    return ids


def _figure_gates(draft: Draft) -> list[str]:
    """Check figure cross-references, wording and reference numerals (37 CFR 1.84, MPEP 608.01(g)).

    Figure identifiers keep their partial-view suffix (``FIG. 1A``, 37 CFR 1.84(u)); the
    integer parts must run 1..N; when every embedded image is captioned ``FIG. N`` the
    captions are matched to the described figures one by one.
    """
    brief = _figure_ids(draft.text("BRIEF DESCRIPTION OF THE DRAWINGS"))
    detailed = _figure_ids(draft.text("DETAILED DESCRIPTION"))
    problems = [
        f"FIG. {n} in BRIEF DESCRIPTION but not in DETAILED DESCRIPTION"
        for n in sorted(brief - detailed)
    ]
    problems += [
        f"FIG. {n} in DETAILED DESCRIPTION but not in BRIEF DESCRIPTION"
        for n in sorted(detailed - brief)
    ]
    described = brief | detailed
    problems += [
        f"FIGS. {n}: a range not checked figure by figure (the ranges of a section name "
        f"at most {_MAX_RANGE})"
        for n in sorted(described)
        if "-" in n
    ]
    numbers = sorted({_number(re.sub(r"[A-Z]", "", n)) for n in described if "-" not in n})
    if numbers and numbers != list(range(1, len(numbers) + 1)):
        problems.append(f"figures numbered {_listed(numbers)}, expected 1..{len(numbers)}")
    captions = [caption for _, caption, _ in draft.figures]
    if described and captions and all(_FIGURE.search(caption) for caption in captions):
        # Every image names its figure: match the identifiers, not just the counts.  The
        # captions are read as one text (a semicolon ends a list of figures), so their
        # ranges share one ``_MAX_RANGE``.
        images = _figure_ids("; ".join(captions))
        problems += [f"FIG. {n} is described but has no image" for n in sorted(described - images)]
        problems += [
            f"image captioned FIG. {n} is not described" for n in sorted(images - described)
        ]
    elif described and captions and len(captions) != len(described):
        problems.append(
            f"{len(captions)} image(s) embedded for {len(described)} figure identifier(s)"
        )
    report = _section("figure cross-references", problems, 0, "every FIG. N in both descriptions")
    report += _section(
        "figure wording", _hits(draft.description(), _FIGURE_WORDING), 0, "write 'FIG. N'"
    )
    nouns: dict[str, set[str]] = {}
    for noun, numeral in _REFERENCE_NUMERAL.findall(draft.text("DETAILED DESCRIPTION").lower()):
        if noun not in _NUMERAL_SKIP:
            nouns.setdefault(numeral, set()).add(_singular(noun))
    inconsistent = [
        f"{numeral}: {', '.join(sorted(n))}" for numeral, n in sorted(nouns.items()) if len(n) > 1
    ]
    report += _section(
        "reference numerals with several names",
        inconsistent,
        -1,
        "one element, one name, one numeral",
    )
    return report


def _unsupported_claim_terms(draft: Draft) -> list[str]:
    """Return claim words (four letters or more) the description never uses (37 CFR 1.75(d)(1)).

    Transitions (``comprising``, ``includes``) and ``means`` are claim language, not
    terms the description has to use, and are skipped.
    """
    described = {_singular(w) for w in re.findall(r"[a-z][a-z-]{2,}", draft.description().lower())}
    missing: dict[str, list[int]] = {}
    for n, _, text in draft.claims:
        for word in sorted({_singular(w) for w in re.findall(r"[a-z][a-z-]{3,}", text.lower())}):
            if word in described or word in _STOP_WORDS or word == "mean":
                continue
            if not _TRANSITION.fullmatch(word):
                missing.setdefault(word, []).append(n)
    return [f"'{word}' (claims {numbers})" for word, numbers in sorted(missing.items())]


def check_patent(draft_path: str, jurisdiction: str = "US") -> str:
    """Check a Markdown patent draft against the rules a proofreader and an examiner apply.

    Args:
        draft_path: Path of the ``.md`` (or ``.txt``) draft laid out with the 37 CFR 1.77
            headings (``BACKGROUND``, ``SUMMARY``, ``BRIEF DESCRIPTION OF THE DRAWINGS``,
            ``DETAILED DESCRIPTION``, ``CLAIMS``, ``ABSTRACT``) and ``N.`` numbered claims.
        jurisdiction: ``"US"`` (default: 37 CFR 1.75 claim rules, 3/20 fee thresholds) or
            ``"EP"`` (two-part form expected, 15-claim threshold, multiple dependencies
            only listed).

    Returns:
        One ``name: count (limit) PASS|FAIL|CHECK`` line per gate with the offending
        lines or claims indented under it, then ``summary: N gate(s) failed``.  Gates:
        sections present and in order, title length and wording, abstract length and
        wording, the claim gates of :func:`claim_gates` (numbering, one sentence per
        claim, repeated claims, dependencies, fee thresholds, ``antecedent basis
        problems`` and ``antecedent basis to check``, indefinite and undefined terms,
        means-plus-function wording, a class other than the parent's, acts recited in
        a system claim), claim terms the description never uses, figure
        cross-references and reference numerals, invention talk, prior-art admissions,
        absolute terms, and the shared AI-slop gates.  A FAIL is a defect to fix; a
        CHECK lists what to review.
    """
    path = Path(draft_path).expanduser()
    if not path.is_file():
        return f"no such file: {path}"
    source = path.read_text(encoding="utf-8", errors="replace")
    draft = Draft(source)
    report: list[str] = []
    present = [name for name, _ in draft.order]
    missing = [name for name, _, required in _SECTIONS if required and name not in present]
    if not draft.title:
        missing.insert(0, "TITLE (a '# <title>' line before the first section)")
    if "BRIEF DESCRIPTION OF THE DRAWINGS" not in present and _FIGURE.search(source):
        missing.append("BRIEF DESCRIPTION OF THE DRAWINGS (figures are mentioned)")
    report += _section("sections missing", missing, 0, "37 CFR 1.77(b)")
    order = [f"{name} L{line}" for name, line in draft.order]
    sorted_order = [n for n, _ in sorted(draft.order, key=lambda item: _SECTION_INDEX[item[0]])]
    out_of_order = [", ".join(order)] if present != sorted_order else []
    report += _section("sections out of order", out_of_order, 0, "37 CFR 1.77(b) order")
    duplicates = [n for n in set(present) if present.count(n) > 1]
    report += _section("sections repeated", sorted(duplicates), 0)
    report += _section(
        "title characters",
        [draft.title] if len(draft.title) > TITLE_LIMIT else [],
        0,
        f"{len(draft.title)} characters (limit {TITLE_LIMIT}, 37 CFR 1.72(a))",
    )
    report += _section(
        "title wording", _hits(draft.aligned("TITLE"), _TITLE_WORDING), 0, "MPEP 606"
    )
    abstract = draft.text("ABSTRACT").strip()
    words = len(abstract.split())
    paragraphs = [p for p in re.split(r"\n\s*\n", abstract) if p.strip()]
    long = [f"{words} words"] if words > ABSTRACT_LIMIT else []
    report += _section(
        "abstract words over limit",
        long,
        0,
        f"{words} words (limit {ABSTRACT_LIMIT}, 37 CFR 1.72(b))",
    )
    one_paragraph = (
        []
        if len(paragraphs) == 1 or "ABSTRACT" not in draft.sections
        else [f"{len(paragraphs)} paragraphs"]
    )
    report += _section("abstract paragraphs", one_paragraph, 0, "exactly one paragraph")
    report += _section(
        "abstract wording",
        _hits(draft.aligned("ABSTRACT"), _ABSTRACT_WORDING),
        0,
        "MPEP 608.01(b): no 'said', 'means', merits",
    )
    report += claim_gates(draft, jurisdiction)
    report += _section(
        "claim terms absent from the description",
        _unsupported_claim_terms(draft),
        -1,
        "37 CFR 1.75(d)(1)",
    )
    report += _figure_gates(draft)
    description = draft.description()
    report += _section(
        "invention talk",
        _hits(description, _INVENTION_TALK),
        0,
        "say 'the disclosure' or 'some embodiments'",
    )
    report += _section(
        "prior-art admissions",
        _hits(description, _PRIOR_ART_ADMISSIONS),
        0,
        "describe the problem, do not characterize the art",
    )
    report += _section(
        "absolute terms",
        _hits(description, _ABSOLUTE_TERMS),
        -1,
        "each one narrows the claims; keep only if truly indispensable",
    )
    # Tables, fences and images are blanked, not dropped: the hits keep their line numbers.
    lines = [
        "" if line.lstrip().startswith(("|", "```", "![")) else line for line in source.splitlines()
    ]
    prose = "\n".join(lines)
    for name, pattern, limit, note in _PROSE_GATES:
        report += _section(name, _hits(prose, pattern), limit, note)
    # The claims are blanked as well: independent claims that mirror each other (a method,
    # a system, a medium) recite the same limitations, and the summary may recite them too.
    # So is the line that heads them: a bare ``WHAT IS CLAIMED IS:`` is their preamble.
    headings = {number for name, number in draft.order if name == "CLAIMS"}
    unclaimed = "\n".join(
        "" if owner == "CLAIMS" or number in headings else line
        for number, ((owner, _), line) in enumerate(zip(draft.lines, lines), 1)
    )
    report += _section("duplicated sentences", _duplicated_sentences(unclaimed), 0)
    report.append(
        f"words: {len(description.split())} description, {words} abstract; "
        f"{len(draft.claims)} claims"
    )
    report.append(f"summary: {_failed_gates(report)} gate(s) failed")
    return "\n".join(report)


def _plain(text: str) -> str:
    """Return Markdown *text* as plain text: no emphasis, code ticks or link targets."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"(\*\*|__|`)", "", text)
    return re.sub(r"(?<!\w)\*(?!\s)([^*]+)\*", r"\1", text)


_TABLE_SEPARATOR = re.compile(r"\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?")
_UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")


def _table_cells(line: str) -> list[str]:
    """Split one pipe-table *line* into plain-text cells at its unescaped pipes.

    At most one outer pipe is removed at each end, so an empty first or last cell
    (``||middle||``) keeps its column; ``\\|`` inside a cell becomes a literal pipe
    and a tab a space (``blocks`` joins the cells of a row with tabs).
    """
    line = line.removeprefix("|")
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    return [
        _plain(cell.replace("\t", " ").strip()).replace("\\|", "|")
        for cell in _UNESCAPED_PIPE.split(line)
    ]


def table_rows(paragraph: str) -> list[list[str]]:
    """Return the cell rows of a Markdown pipe table *paragraph*, or ``[]`` if it is not one.

    A table is a header line, a ``---|---`` separator line and data lines that each
    contain an unescaped pipe; outer pipes are optional.  The separator line is
    dropped and every row is padded to the width of the widest row.  A table that
    needs more than ``_MAX_TABLE_PADDING`` empty cells for it (one ragged row of pipes
    is enough) raises ``ValueError``: its rows are not what the draft means to file.
    """
    lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
    if len(lines) < 2 or not _TABLE_SEPARATOR.fullmatch(lines[1]):
        return []
    if not all(_UNESCAPED_PIPE.search(line) for line in lines):
        return []
    rows = [_table_cells(line) for line in lines[:1] + lines[2:]]
    width = max(len(row) for row in rows)
    missing = len(rows) * width - sum(len(row) for row in rows)
    if missing > _MAX_TABLE_PADDING:
        raise ValueError(
            f"the table headed {lines[0][:60]!r} lacks {missing} cells of its widest row "
            f"(limit {_MAX_TABLE_PADDING}); give each row the same cells"
        )
    return [row + [""] * (width - len(row)) for row in rows]


def blocks(draft: Draft) -> list[tuple[str, str]]:
    """Return the draft as ``(kind, text)`` blocks in filing order.

    Kinds: ``title``, ``heading``, ``para`` (a numbered specification paragraph),
    ``claim`` (lines joined by newlines), ``free`` (the claims preamble and the
    abstract, which are not numbered), ``table`` (a Markdown pipe table: rows
    joined by newlines, cells by tabs, header row first) and ``display`` (a paragraph
    whose every line starts with four spaces or a tab, such as one equation per line:
    its lines joined by newlines, each run of spaces one space, Markdown marks kept;
    never a table, whatever pipes its lines have).
    A table or a display is part of the paragraph above it and has no number of its
    own (37 CFR 1.52(b)(6)).  Figures are not blocks: the specification must not
    contain drawings (37 CFR 1.58(a)); ``build_patent`` puts them on sheets.  A table
    too ragged to pad raises :func:`table_rows`'s ``ValueError``.
    """
    out: list[tuple[str, str]] = [("title", _plain(draft.title))]
    for name, _ in draft.order:
        out.append(("heading", name))
        if name == "CLAIMS":
            body = draft.text(name).splitlines()
            if draft.claims:
                body = body[: draft.claims[0][1] - draft.sections[name][0] - 1]
            out += [("free", _plain(p.strip())) for p in body if p.strip()]
            out += [("claim", f"{n}. " + _plain(t)) for n, _, t in draft.claims]
            continue
        kind = "free" if name == "ABSTRACT" else "para"
        for paragraph in re.split(r"\n\s*\n", draft.text(name)):
            lines = [line for line in paragraph.splitlines() if line.strip()]
            if lines and all(line.startswith(("    ", "\t")) for line in lines):
                out.append(("display", "\n".join(" ".join(line.split()) for line in lines)))
                continue
            rows = table_rows(paragraph)
            if rows:
                out.append(("table", "\n".join("\t".join(row) for row in rows)))
                continue
            text = " ".join(line.strip() for line in lines)
            if text:
                out.append((kind, _plain(text)))
    return out


def _docx_table(text: str) -> str:
    """Return a bordered 10 pt WordprocessingML table of the tab-separated *text* rows."""
    border = "".join(
        f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        for side in ("top", "left", "bottom", "right", "insideH", "insideV")
    )
    rows = []
    for i, line in enumerate(text.split("\n")):
        cells = "".join(
            '<w:tc><w:p><w:pPr><w:spacing w:after="0"/></w:pPr>'
            + _docx_run(escape(cell), bold=i == 0, size=20)
            + "</w:p></w:tc>"
            for cell in line.split("\t")
        )
        rows.append(f"<w:tr>{cells}</w:tr>")
    return (
        f'<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/><w:tblBorders>{border}</w:tblBorders>'
        f"</w:tblPr>{''.join(rows)}</w:tbl><w:p/>"
    )


def _docx_paragraph(
    text: str, number: str = "", center: bool = False, new_page: bool = False
) -> str:
    """Return one WordprocessingML paragraph: 12 pt Times, 1.5 spacing, optional bold number."""
    props = ('<w:jc w:val="center"/>' if center else "") + (
        "<w:pageBreakBefore/>" if new_page else ""
    )
    props += '<w:spacing w:line="360" w:lineRule="auto" w:after="240"/>'
    runs = ""
    if number:
        runs += _docx_run(f"{number}    ", bold=True)
    for i, line in enumerate(text.split("\n")):
        runs += _docx_run(("    " if i else "") + escape(line), new_line=bool(i))
    return f"<w:p><w:pPr>{props}</w:pPr>{runs}</w:p>"


def _docx_run(text: str, bold: bool = False, new_line: bool = False, size: int = 24) -> str:
    """Return one Times run of *text* at *size* half-points, optionally bold, after a line break."""
    font = f'<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="{size}"/>'
    props = f"<w:rPr>{'<w:b/>' if bold else ''}{font}</w:rPr>"
    br = "<w:br/>" if new_line else ""
    return f'<w:r>{props}{br}<w:t xml:space="preserve">{text}</w:t></w:r>'


_DOCX_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/'
    'vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
    "</Types>"
)
_DOCX_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
    'relationships/officeDocument" Target="word/document.xml"/>'
    "</Relationships>"
)
_DOCX_SECTION = (
    '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
    '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1440" '
    'w:header="708" w:footer="708" w:gutter="0"/>'
    "</w:sectPr>"
)


def write_docx(path: Path, parts: list[tuple[str, str]]) -> int:
    """Write *parts* to a ``.docx`` at *path* and return the number of numbered paragraphs.

    Letter paper, margins of 37 CFR 1.52(a) (top, right, bottom 2 cm; left 2.5 cm),
    1.5 line spacing, 12 pt Times; headings uppercase and centered; paragraphs
    numbered ``[0001]`` in bold; CLAIMS and ABSTRACT start new pages.  The archive is
    completed under a temporary name beside *path* and renamed over it, so a reader,
    or a build stopped half-way, never finds a partial ``.docx``.
    """
    body, count = [], 0
    for kind, text in parts:
        if kind == "title":
            body.append(_docx_paragraph(text, center=True))
        elif kind == "heading":
            body.append(_docx_paragraph(text, center=True, new_page=text in ("CLAIMS", "ABSTRACT")))
        elif kind == "para":
            count += 1
            body.append(_docx_paragraph(text, number=f"[{count:04d}]"))
        elif kind == "table":
            body.append(_docx_table(text))
        elif kind == "display":
            body.append(_docx_paragraph("    " + text))  # its later lines are indented alike
        else:
            body.append(_docx_paragraph(text))
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body)}{_DOCX_SECTION}</w:body></w:document>"
    )
    # A short name, as ``_pdf``'s job name: a longer one than *path*'s may be too long.
    staged = path.with_name(f"kiss-{uuid.uuid4().hex}.tmp")
    try:
        with zipfile.ZipFile(staged, "x", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", _DOCX_TYPES)
            zf.writestr("_rels/.rels", _DOCX_RELS)
            zf.writestr("word/document.xml", document)
        replace_waiting_for_readers(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return count


_TEX_SYMBOLS = (
    "α \\alpha β \\beta γ \\gamma δ \\delta ε \\varepsilon ζ \\zeta η \\eta θ \\theta ι \\iota "
    "κ \\kappa λ \\lambda μ \\mu ν \\nu ξ \\xi π \\pi ρ \\rho ς \\varsigma σ \\sigma τ \\tau "
    "υ \\upsilon φ \\varphi χ \\chi ψ \\psi ω \\omega ϑ \\vartheta ϕ \\phi ϵ \\epsilon "
    "Γ \\Gamma Δ \\Delta Θ \\Theta Λ \\Lambda Ξ \\Xi Π \\Pi Σ \\Sigma Φ \\Phi Ψ \\Psi Ω \\Omega "
    "≤ \\leq ≥ \\geq ≠ \\neq ≈ \\approx ≡ \\equiv ≅ \\cong ∼ \\sim ∝ \\propto ≪ \\ll ≫ \\gg "
    "− - ∓ \\mp ∗ \\ast ⋅ \\cdot ∘ \\circ ∑ \\sum ∏ \\prod ∫ \\int √ \\surd ∞ \\infty "
    "∂ \\partial ∇ \\nabla ∈ \\in ∉ \\notin ∋ \\ni ⊂ \\subset ⊃ \\supset ⊆ \\subseteq "
    "⊇ \\supseteq ∪ \\cup ∩ \\cap ∅ \\emptyset ∧ \\wedge ∨ \\vee ∀ \\forall ∃ \\exists "
    "⊕ \\oplus ⊗ \\otimes ⊥ \\perp ∥ \\parallel ∣ \\mid ∠ \\angle ∴ \\therefore "
    "↔ \\leftrightarrow ↦ \\mapsto ⇐ \\Leftarrow ⇒ \\Rightarrow ⇔ \\Leftrightarrow "
    "⌈ \\lceil ⌉ \\rceil ⌊ \\lfloor ⌋ \\rfloor ′ ^{\\prime} ″ ^{\\prime\\prime} ℓ \\ell "
    "ℝ \\mathbb{R} ℕ \\mathbb{N} ℤ \\mathbb{Z} ℚ \\mathbb{Q} ℂ \\mathbb{C}"
).split()
"""Characters pdflatex has no text glyph for, each followed by its math-mode LaTeX."""


def _tex_scripts() -> dict[str, str]:
    """Return the math-mode LaTeX of the Unicode super- and subscripts of ASCII characters.

    They are the digits, Latin letters and signs of the block Superscripts and Subscripts
    (``x₂``, ``tₙ``, ``10⁻⁴``).  A sub- or superscript of another character or block
    (``ₔ``, a schwa; ``ᵢ``) gets none: pdflatex reports ``Unicode character ₔ (U+2094)``
    and the build writes no PDF.  ``¹``, ``²`` and ``³`` need none: the text fonts have them.
    """
    out = {}
    for code in range(0x2070, 0x209D):
        kind, _, base = unicodedata.decomposition(chr(code)).partition(" ")
        char = chr(int(base, 16)).replace("−", "-") if base else ""
        if char.isascii() and char:
            mark = "^" if kind == "<super>" else "_"
            out[chr(code)] = f"\\ensuremath{{{mark}{{{char}}}}}"
    return out


_TEX_ESCAPES = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "\u2009": r"\,",  # thin space
        "\u202f": r"\,",  # narrow no-break space
        "\u200b": r"\hspace{0pt}",  # zero-width space
        **{char: "\\" + char for char in "&%$#_{}"},
        **{
            char: f"\\ensuremath{{{math}}}"
            for char, math in zip(_TEX_SYMBOLS[::2], _TEX_SYMBOLS[1::2])
        },
        # The Greek letters drawn like Latin ones have no LaTeX command: print the Latin.
        **dict(zip("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧο", "ABEZHIKMNOPTYXo")),
        **_tex_scripts(),
    }
)
_TEX_LIGATURES = re.compile(r"(?<=[-<>'`,!?])(?=[-<>'`,])")
"""Between two characters of the kinds that the T1 fonts join into one glyph: ``--`` (a
dash), ``<<`` and ``>>`` (guillemets), ``,,``, ``''`` and two backticks (double quotes), a
backtick after ``!`` or ``?`` (``¡``, ``¿``)."""


def _tex(text: str) -> str:
    """Escape *text* for LaTeX in one pass, so an escape's own braces are not re-escaped.

    The PDF shows the characters of the draft: Greek letters, mathematical signs and the
    Unicode sub- and superscripts of digits, Latin letters and signs (:func:`_tex_scripts`)
    are set in math mode (pdflatex rejects them in text), and ``--``, ``<<``, ``>>`` and
    ``,,`` stay two characters instead of becoming a dash, a guillemet and a low quote.
    An apostrophe and a backtick print as the curly single quotes the T1 fonts have for
    them (``’``, ``‘``); two in a row stay two of these instead of becoming a double quote.
    """
    return _TEX_LIGATURES.sub("{}", text.translate(_TEX_ESCAPES))


_TEX_HEAD = (
    "\\documentclass[12pt]{article}\n"
    "\\usepackage[letterpaper,top=2cm,left=2.5cm,right=2cm,bottom=2cm]{geometry}\n"
    "\\usepackage[T1]{fontenc}\n\\IfFileExists{lmodern.sty}{\\usepackage{lmodern}}{}\n"
    "\\usepackage{amssymb}\n\\usepackage{graphicx}\n\\usepackage{tabularx}\n"
    "\\renewcommand{\\baselinestretch}{1.5}\n\\setlength{\\parindent}{0pt}\n"
    "\\setlength{\\parskip}{0.6em}\n\\begin{document}\n"
)
"""The preamble of both PDFs.  Latin Modern is taken where it is installed: the default
fonts of the T1 encoding are outlines only in the ``cm-super`` package, and a TeX without
it sets the PDF in bitmaps whose text cannot be searched, copied or read back (the
``check_patent_claims`` of /review_patent reports an unreadable file)."""


def _tex_table(text: str) -> str:
    """Return a ``tabularx`` of the tab-separated *text* rows: wrapping columns for long cells."""
    rows = [line.split("\t") for line in text.split("\n")]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    spec = "".join("X" if width > 12 else "l" for width in widths)
    if "X" not in spec:
        spec = "X" + spec[1:]
    lines = [
        " & ".join(f"\\textbf{{{_tex(cell)}}}" if i == 0 else _tex(cell) for cell in row)
        for i, row in enumerate(rows)
    ]
    body = " \\\\\n\\hline\n".join(lines)
    return (
        "\\begin{center}\\renewcommand{\\baselinestretch}{1.1}\\small\n"
        f"\\begin{{tabularx}}{{\\textwidth}}{{|{'|'.join(spec)}|}}\n\\hline\n{body} \\\\\n\\hline\n"
        "\\end{tabularx}\\end{center}\n\n"
    )


def specification_tex(parts: list[tuple[str, str]]) -> str:
    """Return the LaTeX source of the specification *parts* (same layout as the DOCX)."""
    out, count = [_TEX_HEAD], 0
    for kind, text in parts:
        if kind == "table":
            out.append(_tex_table(text))
        elif kind == "title":
            out.append(f"\\begin{{center}}{_tex(text)}\\end{{center}}\n")
        elif kind == "heading":
            page = "\\newpage\n" if text in ("CLAIMS", "ABSTRACT") else ""
            out.append(f"{page}\\begin{{center}}{_tex(text)}\\end{{center}}\n")
        elif kind == "para":
            count += 1
            out.append(f"\\textbf{{[{count:04d}]}}\\hspace{{1em}}{_tex(text)}\n\n")
        else:
            lines = [_tex(line) for line in text.split("\n")]
            first = "\\hspace*{2em}" if kind == "display" else ""
            out.append(first + "\\newline\\hspace*{2em}".join(lines) + "\n\n")
    out.append("\\end{document}\n")
    return "".join(out)


def drawings_tex(figures: list[tuple[int, str, str]]) -> str:
    """Return LaTeX putting each figure on its own sheet, labeled ``FIG. N`` and ``Sheet i/n``."""
    out = [_TEX_HEAD.replace("\\begin{document}", "\\pagestyle{empty}\n\\begin{document}")]
    for i, (_, caption, path) in enumerate(figures, 1):
        label = _tex(caption) if caption else f"FIG. {i}"
        out.append(
            f"\\noindent\\hfill Sheet {i}/{len(figures)}\\par\\vfill\\begin{{center}}"
            f"\\includegraphics[width=0.9\\textwidth,height=0.75\\textheight,keepaspectratio]"
            f"{{{path}}}\\par\\vspace{{2em}}{label}\\end{{center}}\\vfill\\newpage\n"
        )
    out.append("\\end{document}\n")
    return "".join(out)


def _pdf(tex_path: Path, source: str, tex_bin: str) -> list[str]:
    """Write *source* to *tex_path*, run pdflatex twice and report errors, pages and the PDF.

    No file is opened for writing under the name it is published as, which may have become
    a link to the draft since the build checked: the source is staged and renamed over
    *tex_path*, and pdflatex writes under a job name of this build's own, whose ``.pdf``
    is then renamed into place.  The PDF reported is therefore the one this build made,
    never the one an earlier build left.  Nothing else of the job stays in the directory:
    not its ``.aux`` and ``.log`` (the errors are read from pdflatex's output), and not
    the PDF of a run that failed, which the report calls not written.
    """
    atomic_write_text(tex_path, source, create_mode=0o666, follow_symlink=False)
    pdflatex = _find_tex_binary("pdflatex", tex_bin)
    if not Path(pdflatex).is_file():
        return [
            f"{tex_path.with_suffix('.pdf').name}: pdflatex not found "
            f"({pdflatex or 'PATH and TeX Live'}), LaTeX source written to {tex_path}"
        ]
    # Short whatever the draft is called: a name of the stem's length plus these 37
    # characters could be longer than a file name may be.
    job = f"kiss-{uuid.uuid4().hex}"
    command = [
        pdflatex,
        "-interaction=nonstopmode",
        "-file-line-error",
        f"-jobname={job}",
        tex_path.name,
    ]
    staged = tex_path.with_name(f"{job}.pdf")
    pdf = tex_path.with_suffix(".pdf")
    try:
        _run(command, tex_path.parent)
        code, log = _run(command, tex_path.parent)
        written = not code and staged.is_file()
        if written:
            replace_waiting_for_readers(staged, pdf)
    finally:
        for file in tex_path.parent.glob(f"{job}.*"):
            file.unlink(missing_ok=True)
    errors, _, _, pages = _summarize_log(log)
    report = _section(f"{tex_path.name} errors", errors, 0)
    report.append(f"pdf: {pdf} ({pages} pages)" if written else f"pdf: {pdf} not written FAIL")
    return report


def _outputs(path: Path) -> list[Path]:
    """Return the files a build of draft *path* writes.

    The ``.docx``, and for the specification and the drawings the LaTeX source and
    the PDF pdflatex makes of it.
    """
    drawings = path.with_name(f"{path.stem}_drawings.tex")
    return [path.with_suffix(".docx")] + [
        tex.with_suffix(suffix) for tex in (path, drawings) for suffix in (".tex", ".pdf")
    ]


def build_patent(draft_path: str, tex_bin: str = "") -> str:
    """Render a Markdown patent draft to a filing-shaped DOCX, a PDF and a drawings PDF.

    Args:
        draft_path: Path of the ``.md`` draft (the layout ``check_patent`` expects).  A
            paragraph whose every line starts with four spaces or a tab (a block of
            equations, one per line) keeps its lines and gets no paragraph number.
        tex_bin: Directory holding ``pdflatex`` (default: ``PATH``, then TeX Live).

    Returns:
        The ``.docx`` path (always written: USPTO Patent Center format, 37 CFR 1.52
        margins and spacing, ``[0001]`` paragraph numbers, CLAIMS and ABSTRACT on new
        pages), then the specification ``.pdf`` and the ``_drawings.pdf`` (one
        ``FIG. N`` per sheet) when ``pdflatex`` is installed, with LaTeX errors and
        page counts, and the counts of numbered paragraphs, claims and abstract words.
        Beside these files the build leaves the ``.tex`` source of each PDF and no
        ``.aux`` or ``.log``; the PDF of a LaTeX run that failed is not written.
        Nothing is written, and the one line returned says why, when a file of the
        build is the draft itself (a ``.tex`` or ``.docx`` passed as the draft, a link
        to it), when the draft repeats a section, when a claim number is too long
        to be one or when a table's rows lack more than ``_MAX_TABLE_PADDING`` cells
        of its widest row.
    """
    path = Path(draft_path).expanduser().resolve()
    if not path.is_file():
        return f"no such file: {path}"
    try:
        with _build_lock(path.parent):
            # Under the lock: a link made while this build waited for another one counts.
            own = [out for out in _outputs(path) if out.exists() and out.samefile(path)]
            if own:
                return f"not built: the build writes {own[0]}, which is the draft itself"
            draft = Draft(path.read_text(encoding="utf-8", errors="replace"))
            names = [name for name, _ in draft.order]
            repeated = [f"{name} L{line}" for name, line in draft.order if names.count(name) > 1]
            if repeated:
                return f"not built: sections repeated ({', '.join(repeated)}); keep one of each"
            long = [f"L{line}" for n, line, _ in draft.claims if n == _TOO_LONG]
            if long:
                return (
                    f"not built: claim number of more than {_MAX_DIGITS} digits "
                    f"({', '.join(long)}); number the claims 1, 2, 3"
                )
            try:
                parts = blocks(draft)
            except ValueError as e:  # a table too ragged to pad
                return f"not built: {e}"
            docx = path.with_suffix(".docx")
            numbered = write_docx(docx, parts)
            report = [f"docx: {docx}"]
            report += _pdf(path.with_suffix(".tex"), specification_tex(parts), tex_bin)
            if draft.figures:
                report += _pdf(
                    path.with_name(f"{path.stem}_drawings.tex"),
                    drawings_tex(draft.figures),
                    tex_bin,
                )
            else:
                report.append("drawings: none (no ![FIG. N](path) images in the draft)")
            abstract_words = len(draft.text("ABSTRACT").split())
            report.append(
                f"paragraphs numbered: {numbered}; claims: {len(draft.claims)}; "
                f"abstract words: {abstract_words}"
            )
            return "\n".join(report)
    except TimeoutError:
        return _busy(path.parent)
    except OSError as e:  # a folder the build lock cannot open
        return f"not built: {e}"


class WritePatentSea(BaseSea):
    """The ``/write_patent`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/write_patent help``."""
        return (
            "Writes or revises a utility patent application (37 CFR 1.77 layout, claims, "
            "abstract, drawings) from an invention disclosure, with proofreader gates "
            "(`check_patent`) and a DOCX/PDF build (`build_patent`); use `/write_patent "
            '<sources, draft path, jurisdiction, options>` or run_agent(agent="write_patent").'
        )

    def system_prompt(self, system_prompt: str) -> str:
        """Append the patent-drafting rules to the default system prompt."""
        return system_prompt + "\n\n" + SYSTEM_PROMPT

    def tools(self, tools: list[Any]) -> list[Any]:
        """Expose the gate checker and the document builder to the model."""
        return tools + [check_patent, build_patent]

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Browse (prior art, rules), skip the classifier, allow a long run."""
        return settings | {
            "use_web_tools": True,
            "auto_classify": False,
            "timeout": DISPATCH_TIMEOUT_SECONDS,
        }


DISPATCH_TIMEOUT_SECONDS = 21600
"""Seconds a ``run_agent`` call waits for a ``/write_patent`` run: six hours."""

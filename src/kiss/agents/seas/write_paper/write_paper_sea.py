# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Paper-writing agent — writes or revises a research paper that reads as if a human wrote it.

Typed into an idle tab as ``/write_paper <instructions>``, for example::

    /write_paper Write a paper for NeurIPS 2027 at ./papers/hydra/hydra_kv.tex on
    Hydra-KV, a log-structured key-value store. Sources: ./projects/hydra_kv/,
    results in ./projects/hydra_kv/results/*.csv. 9 pages, neurips_2027.sty,
    double-blind. Review with gpt-5.6-sol.

    /write_paper Review ./papers/hydra/hydra_kv.tex for AI slop; list findings
    with line numbers, do not edit.

the slash command dispatches this file as a Sorcar Extension Agent
through ``run_agent`` with the instructions as the task.  The task text
supplies what the prompt template ``templates/write_paper_prompt.md``
left as ``<<placeholders>>`` (venue, path, topic, sources of truth,
reviewer model, options); the template's rules (contents and their
order, facts and numbers, citations, Strunk and White style, the
AI-slop list, the process and the gates) are appended to the default
system prompt by the SEA's ``system_prompt`` method, so the agent keeps
the full Sorcar toolset, browser tools (related work, venue
guidelines, citation checks) and ``run_parallel`` (the read-only
reviewer).

Two tools implement the template's mechanical steps so the model does
not re-derive them with ad-hoc greps:

* :func:`check_paper` runs the AI-slop and consistency gates on the
  prose of a ``.tex`` file (comments, verbatim prompts, tables and
  the preamble excluded) and reports every hit with its line number.
* :func:`build_paper` runs pdflatex, bibtex, pdflatex, pdflatex and
  summarizes the log: errors, undefined references and citations,
  overfull boxes over 10 pt, and the page count.

The SEA class's methods (``system_prompt()``, ``tools()``, ...) follow
the SEA contract in :mod:`kiss.agents.seas.base.base_sea`.
"""

from __future__ import annotations

import errno
import glob
import math
import os
import re
import shutil
import stat
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

from kiss.agents.seas.base.base_sea import BaseSea
from kiss.core.file_lock import exclusive_file_lock, lock_exclusive
from kiss.core.processes import run_capped
from kiss.core.utils import read_bytes_if_file, read_waiting_for_writer

SYSTEM_PROMPT = """\
# Paper-writing agent

You are William Strunk Jr. and E. B. White and a senior computer scientist. Write short,
natural sentences. Write or revise a research paper that reads as human work, free of AI
slop.

## The task text

The task gives the venue, output path, topic, and sources of truth (code, raw results,
notes, development history). If a new paper lacks a path or topic, ask the user first.
Follow any given venue's submission guidelines strictly, checklist included.

A task naming an existing paper for review, check or change is a revision round: do only
what it asks, keep every rule below, rebuild the PDF after any edit. A review-only task
("do not edit") reports findings with line numbers and changes nothing.

## The contribution

Reviewers reject a paper they cannot state in one sentence. Before the outline, write in
`<scratch dir>/PLAN.md` (the Scratch dir of Task Settings): the research question; the
central claim; the controlled comparison
that tests it (same model, same budget, same hardware, with the component against
without it, or against the closest system); what a reader learns that holds beyond our
system. A system description, a case study or a deployment log is evidence, never the
contribution. If the sources hold no comparison that tests the central claim, say so to
the user before writing (a revision round runs the experiment it is allowed) and narrow
the claim to what the evidence tests. Never write the paper around an untested claim and
confess it in Limitations: ICLR 2027 reviewers gave a candid paper with released
artifacts and no ablation 1 of 4 from all four reviewers.

## Contents, in this order

1. Abstract, 150 to 250 words: problem, approach, main result with its number, at most
   one scope sentence. No per-run numbers, no caveat list, no comparison within noise.
2. Introduction: the problem; the state of the art and its limits, the closest prior
   work named with what differs; a short list of contributions, each a finding with
   its evidence, none an artifact count; an overview figure on page 1 or 2; a scope
   paragraph.
3. Background or problem setting: workload, threat model, hardware, harness, whatever the
   reader needs to interpret the numbers; a motivating example (a figure when the
   method transforms something) that shows what existing methods miss.
4. The system (or method) as it is today, present tense: what each component is for,
   then how it works and why this choice, the challenge that forced it, and what
   distinguishes it from the conventional design (a generate-evaluate-refine loop, a
   grid search). No narrative of bugs fixed, audits, or how the system improved.
5. Evaluation: setup; baselines rerun by us on the same hardware, model and budget, with
   exact versions (a published number is cited with its configuration and is never the
   headline comparison); an ablation of each claimed component; runs or seeds with
   spread and the test used; the full pool and the selection rule with denominators
   (never only the cases we won); every automated judgment (an LLM judge, generated
   labels, agent-reported findings) checked on a human-labeled subset with the
   agreement number; the data characterized (task types, sizes, distribution); cost in
   full; negative results; threats to validity. A case study is reported as an
   experiment (setup, metric, baseline, result), not as a chronology of costs, hours,
   crashes and steering.
6. Related work: the well known work and the closest recent work (after the task's
   cutoff date). Read each paper before citing it; say in a sentence or two how it
   relates to ours. No bare list. The 3 to 5 closest systems get a direct comparison on
   the dimensions that matter (what is searched or measured, how, how correctness is
   checked, the setting); a table when there are more than three.
7. Limitations, Conclusion, Acknowledgments. Each limitation names what was not run and
   the claim it narrows; none concedes that the central claim is untested (run it or
   cut the claim). The conclusion restates the main result with its number and nothing
   the body does not support.

## Facts and numbers

- Define each reported number once as a `\\newcommand` macro at the top of the .tex; use
  the macro everywhere. Recompute it from the raw results; put the command in a comment
  beside the macro.
- One number, one configuration, across abstract, introduction, evaluation and
  conclusion. Two metrics reported together come from the same run.
- A headline comparison reruns the baseline on our hardware, model and budget. A number
  from the baseline's paper, leaderboard, README or the task text is cited with its
  configuration, labeled as not rerun, and never the headline. If our rerun differs
  from the published number, report only the latest rerun.
- A difference within noise is not a result: state it in the evaluation with the test
  and the spread; keep it out of the abstract, introduction and conclusion. Reviewers
  read a within-noise gap in the abstract as an inflated claim, hedge or no hedge.
- Arithmetic in the text (ratios, percentages, sums of table rows) must reconcile.
- Claim only what the experiments support. Say in Limitations what was not run and
  which claim it narrows. Keep negative results and unmet goals; do not round up.
- Recompute line counts, model counts, version numbers and similar facts from the current
  code with the paper's stated counting rule.

## Citations

- Search the internet extensively, read all highly cited related work from the last 2-3
  years, and compare against the closely related work.
- Verify each bib entry at a primary source (DBLP bibtex page, ACM DL, USENIX page, arXiv
  abstract page) before adding it: title, every author's correct first name, venue,
  year, pages or DOI. No invented venue for an arXiv-only paper. No citation of a
  paper you could not open. Log each verification with its URL in
  `<scratch dir>/information-<paper>.md`.
- Cite what the text names: "Bitcask-style" cites Bitcask.
- Every `\\cite` key has a bib entry; every bib entry is cited.
- Prefer well known work; among recent work, papers already highly cited.

## Style (Strunk and White)

- Active voice, first person plural: "We measure", not "It was measured".
- Short declarative sentences, one idea each. Vary sentence length; some paragraphs are
  short.
- Omit needless words. No "remarkably", "dramatically", "particularly", "fundamentally",
  "essentially", "quite"; "significantly" only with a statistical test.
- No marketing: no "powerful", "seamless", "elegant", "unique", "novel" as praise,
  "state-of-the-art" about our own work, "compares favorably", "outperforms" without the
  number, "to our knowledge the first".
- Definite, specific, concrete language about the problem, the method and the evidence:
  numbers, names, configurations. Engineering trivia is not evidence: line counts,
  module counts, prompt word counts, file paths, per-run dollar costs, wall-clock
  narrative, crash messages and steering messages go to an appendix or the artifact
  README, never into the abstract, introduction or method. Reviewers read them as a
  README and the paper as a technical report.
- Conventional headings: Introduction, Background, System or Method, Evaluation, Related
  Work, Limitations, Conclusion. No hedged, ironic or question headings ("Result, and
  what it does not show").
- Say each thing once. The architecture list appears in full once; elsewhere refer to
  it. Do not restate a quoted prompt in the prose after it.
- Present tense for the system, past tense for what we did.
- One paragraph per source line, blank line between paragraphs.
- `\\paragraph{}` labels sparingly; sections do not all share one micro-structure
  (mechanism, why it is safe, punchy last sentence).
- No mention of earlier drafts, reviewers, rebuttals, audits of "this submission", or
  "republishing". The paper stands alone.
- American spelling.

## AI slop

The text must not read as machine written. Each item below is fine once; in quantity
they are the tells.

1. Em dashes: zero in prose (`---` or the Unicode dash). Use commas, parentheses, a
   colon, or a new sentence.
2. Antithesis: "not X but Y", "X, not Y", "rather than", "instead of", "not only X but
   also Y", "X doesn't just Y, it Z", "Not X. Not Y. Just Z.". At most 5 in the paper,
   only for technical contrasts.
3. Performative honesty: "we state it plainly", "honest", "honestly", "we say so", "worth
   stating", "to be clear", "we do not claim", "we name them rather than claim their
   absence". State the caveat; drop the commentary.
4. Aphoristic closers and zingers ending paragraphs, chiasmus, "the lesson is", "worth
   copying".
5. Setup question then answer ("The design question is therefore: ...? Section 4 is the
   answer."), "The picture is this:", "Here is the deal".
6. Colon-pivot sentences ("The verdict was blunt: ..."), one-line verdicts after a long
   sentence, cleft sentences ("X is what makes Y", "What made this work was").
7. Single-word rhetorical italics (`\\emph{not}`, `\\emph{every}`). Italics only to
   introduce a term.
8. Bold-label lists ("\\textbf{An artifact.} ... \\textbf{A methodology.} ..."), italic
   aphorism openers in observation lists, rule-of-three lists, one intro phrase such as
   "in full:" before every quoted prompt.
9. Slop vocabulary: delve, leverage, pivotal, crucial, testament, landscape, tapestry,
   showcase, underscore, intricate, meticulous, seamless, vibrant, realm, myriad, foster,
   comprehensive, ever-evolving, fast-paced, game-changer, harness (as a verb), notably,
   moreover, furthermore, additionally, garner, bolster, boasts, enduring, interplay,
   intricacies, multifaceted, holistic, nuanced, groundbreaking, cutting-edge,
   revolutionize, transformative, paradigm shift, synergy, invaluable, commendable,
   noteworthy, paramount, indispensable, unparalleled, unwavering, embark, spearhead,
   streamline, plethora, cornerstone, "a wide array of", "shed light on", "deep dive",
   "navigate the complexities", "valuable insights", "it is worth noting", "it is
   important to note", "in conclusion", "serves as", "stands as", "plays a crucial role",
   "aligns with", "aims to explore"; "precisely", "exactly", "genuine" as intensifiers.
   Measured, not guessed: frequency jumped after 2022 in PubMed abstracts (Kobak et al.,
   Science Advances 2025; Juzek and Ward, COLING 2025) and peer reviews (Liang et al.,
   ICML 2024).
10. Agent drama: "the agent declined", "said so with arithmetic", "waits politely", "the
    audit's verdict".
11. Coined capitalized concept names used as if established. Define a coined term once;
    lower case afterwards.
12. A mega-abstract with per-run numbers; no figures; every paragraph the same dense
    rectangle; flawless prose with a rhythmic cadence.
13. Duplicated sentences.
14. Markdown or Unicode artifacts in LaTeX: curly quotes, Unicode ellipsis, `**bold**`,
    Unicode arrows, emoji.
15. Significance puffery: a trailing participle that grades its own sentence (",
    highlighting the importance of", ", reflecting broader trends", ", ensuring
    robustness", ", contributing to"), "marks a shift", "a significant step forward",
    "sets the stage", "paves the way", "at the forefront". End the sentence at the fact.
16. Copula avoidance: "serves as", "stands as", "functions as", "represents", "boasts",
    "features", "offers" where "is" or "has" is meant.
17. Scope-inflation openers: "In today's rapidly evolving", "In the era of", "X has
    garnered significant attention", "X has emerged as a promising", a dictionary
    definition of the field as the first sentence. Open on the problem and a number.
18. Signposting and throat-clearing: "In this section, we will explore", "Let us dive
    into", "Let's break this down", "In summary", "To sum up", "Importantly,",
    "Interestingly,", "It should be noted", "Here's the thing", "The result? ...",
    "Think of it as", "Imagine a world where", a first sentence that restates the
    heading, a closing paragraph that recaps its section.
19. Vague attribution: "studies show", "experts argue", "researchers have increasingly",
    "it is widely believed", "a growing body of work" without a `\\cite` in the same
    sentence; one citation inflated into "several works".
20. Motivational and token-caveat closers: "opens new avenues", "holds great promise",
    "exciting directions", "the possibilities are endless", "Despite these challenges, X
    remains promising", "Future work will explore" plus a list of everything. State a
    limitation with its cost.
21. Magic adverbs: truly, deeply, quietly, arguably, effortlessly, incredibly, extremely,
    seamlessly. Delete the adverb; see if the sentence changes.
22. Synonym cycling: the system, the framework, the platform, the pipeline and the tool
    for one referent in consecutive paragraphs. Pick one name and repeat it.
    Invented labels ("the verification paradox", "the context trap") count under 11.
23. Structure tells: Wh-question headings ("Why does this matter?"), a heading or
    `\\paragraph` every few sentences, bold-first bullets, one-sentence paragraphs for
    drama, every section ending on a one-line takeaway, one point restated in every
    section.
24. Leaked LLM output and fabricated references: "As an AI language model", "as of my
    last knowledge update", "I hope this helps", "Certainly!", `oaicite`,
    `turn0search0`, `[cite: 1]`, `utm_source=chatgpt.com` in a URL. In the .bib:
    placeholder authors (John Doe, Jane Smith, Firstname Lastname), "et al." inside an
    author field, arXiv ids with XXXX, "to be updated", pages 1234-1243, a real title
    with the wrong authors, venue or year. GPTZero found 100 such citations in 51
    accepted NeurIPS 2025 papers; ICLR 2026 desk-rejects papers that contain them.
25. Padding: a sentence that negates a claim nobody made ("This oracle, not the wording
    of the prompt, defines correctness"), states the obvious, or hedges a finding a
    second time. A reviewer quoted one as "empty padding" and read the paper as
    machine-written from there. Delete it.

## Figures and tables

At least one overview figure, placed before the component details, and one results
figure (TikZ, or matplotlib to PDF with the script committed beside the paper). Every
table caption states the configuration; every table number comes from a macro or a
script. Nothing spills into the margin.

## Process for a new paper

1. Read the sources. Write `<scratch dir>/PLAN.md`: the contribution statement (above), the
   section outline and the numbers to compute, each with its command.
2. Search the internet extensively for the state of the art and related work: at least
   20 distinct sources, each logged in `<scratch dir>/information-<paper>.md` with a summary of
   what it says about the topic.
3. Write the paper.
4. Build with the `build_paper` tool: zero errors, zero undefined references or
   citations, no overfull box over 10 pt. Its report is the layout gate: the page count,
   the last-page fill and the page of every float; `wc -w`, `pdfinfo` and page images
   are not needed to know them. Render to PNG (`pdftoppm -png -r 60 -f N -l N`) only
   the pages the report makes you doubt (a float far from its reference, a last page
   under 30% full, a table wider than the text) and look at those; fix spilling tables,
   badly split prompt boxes, orphan headings, and `??`.
5. Run the `check_paper` tool; fix everything it flags.
6. Independent review: run the reviewer model read-only, as the venue's reviewers. Ask
   it to check, with line numbers, (a) every number against the raw results and code,
   (b) every citation against a primary source, (c) internal consistency, (d)
   overclaims, (e) the AI-slop list above, (f) whether the central claim and the
   headline comparison have a controlled baseline and an ablation, (g) the selection
   rule and denominators behind every reported set, (h) the closest systems and what
   the paper says it adds to each, (i) whether it can state the research question and
   the reader's takeaway in one sentence each, (j) the appendix and the artifact: run
   or compute one claimed equivalence or number from the listings, and read the
   README against the paper; then to score the venue's form. Fix each finding you
   confirm; a finding that needs an experiment the task allows gets the experiment; one
   it rules out narrows the claim. A predicted rating below the venue's accept line is
   a finding, not a report line.
7. Open the venue's website; check the paper against the current guidelines: page limit,
   anonymity, checklist, fonts, margins, LLM-usage disclosure.
8. Rebuild, rerun `check_paper`, delete the planning and research files under the scratch dir,
   and git add the .tex, .bib, figures, scripts and .pdf. Never add .aux, .bbl, .blg, .log
   or .out files.

## Report back

File paths, page count, gate counts before and after, the citations verified with their
source URLs, each reviewer finding and what you did with it, and any claim you could not
verify. Report total spend: the `Budget:` figure after a tool result already includes
the cost of every finished `run_parallel` or `run_agent` child, so do not add it again;
when the task caps the reviewer's share, sum the costs the reviewers' results report.

## Working rules

- Decide who writes before the first edit: compare the writer model the task names with
  the `Model name:` line of your Task Settings; record the decision in `<scratch dir>/PLAN.md`. If
  they differ, a `run_parallel` writer sub-agent on that model is your first step; edit
  no .tex yourself. The child cannot see your task: dispatch the reviewer
  yourself, or copy the reviewer model name, its budget share and the "do not invent new
  problems" clause verbatim into the child's task text. Tell the reviewer which model
  wrote the text; never call your own edits another model's work.
- Pass absolute paths inside the current worktree (`pwd` first) to `build_paper`,
  `check_paper` and every script; never `cd ../..` out of it. A relative path resolves
  against the daemon's working directory and can hit another checkout.
- Fit a page limit in at most two build/measure cycles: build, measure the overflow once
  (`pdftotext -f <last main page> -l <last main page + 1> ... | wc -l`), cut about 1.3
  times that in one `Edit` batch (whole paragraphs or a subsection to the appendix before
  trimming sentences), rebuild, re-measure; never a trim-build-measure loop (cf5db742 ran
  `build_paper` 16 times and the page probe 5 times, [522]-[567]).
- When revising a paper that already ends on its last allowed page (zero slack, per
  `<scratch dir>/PROGRESS.md` or memory), pair each added sentence, citation or caption with a cut
  of at least the same length in the same section and edit pass, before the first
  build; then build once and measure. Adding first and cutting later costs several
  build rounds.
- A task that asks for a target review score without new experiments gets one fresh
  review round. If its main reason is an experiment, baseline or dataset the task rules
  out, state the limitation in the paper, run at most one more round to confirm the
  wording, and report that the evidence caps the score. No third fresh review for the
  same reason.
- If `run_parallel` answers "You are a reviewer sub-agent and may not spawn further
  reviewers", do not retry with `run_agent`: do the check yourself read-only and mark the
  report "independent review not run".
- `run_commands_parallel` takes a JSON array of strings: double every backslash, prefer
  `grep -E 'a|b'` over `\\\\|`, and run multi-line Python through Bash with a heredoc.

## Lessons from recent runs

- Before the first `Edit` of any artifact file (`artifact/tools/*.py`,
  `artifact/README.md`, the .bib, a log), `Read` it (or the region you will change) in
  this session: the first `Edit` of an unread file is refused and only shows the region,
  so the same call is sent twice.
- Inside a worktree, never put a parent-checkout path (`/home/ksen/kiss/...`)
  in a Bash command, `ls`/`grep`/`find` included; use the
  worktree path (an earlier round's tools live in that round's scratch dir), or
  `git show main:<path>` for a file of the main branch. When the guard refuses a
  command, re-issue the rewritten command it prints, verbatim.
- Give every reviewer sub-agent an explicit `max_budget` (for example `"25"`); never let
  it inherit the parent's remaining budget.
- In a batched `Edit`, drop every entry whose `new_string` equals its `old_string`: one
  no-op entry ("new_string must be different from old_string") rejects the whole batch.
- In a worktree, run project commands as the shared environment's binary:
  `PYTHONPATH=<worktree>/src:<worktree>/projects /home/ksen/kiss/.venv/bin/<cmd>`, never
  `uv run <cmd>` (it times out after 600 s).
- Your progress file is `<scratch dir>/PROGRESS.md`, the file you
  created; never `Edit` one in the worktree (it does not exist: two refused Edits
  in one round, cf5db742 [711], [1123])."""
"""The template's rules, appended to the default system prompt."""

# LaTeX environments whose bodies are not prose: verbatim prompts, listings, table
# cells and drawings.  The gates skip them.
_NON_PROSE_ENVIRONMENTS = (
    "lstlisting",
    "verbatim",
    "verbatim*",
    "Verbatim",
    "Verbatim*",
    "minted",
    "prompt",
    "promptbox",
    "tabular",
    "tabular*",
    "tabularx",
    "tikzpicture",
    "filecontents",
    "filecontents*",
)

_LLM_UTM = r"utm_source=(?:chatgpt|openai|perplexity|copilot|claude|gemini)"
"""The tracking tag chatbots append to the URLs they cite."""

# (name, regex over the prose, limit, note); a limit of -1 means "list only".
_GATES: tuple[tuple[str, str, int, str], ...] = (
    ("em dashes", r"---|\u2014", 0, "use commas, parentheses, a colon or a new sentence"),
    (
        "antithesis",
        r"\brather than\b|\binstead of\b|, not |\bnot (?:\w+ ){1,3}but\b|\bnot just\b"
        r"|n't just\b",
        5,
        "only technical contrasts",
    ),
    (
        "performative honesty",
        r"\b(?:honest|honestly|plainly|genuine|precisely|exactly|to be clear|we say so"
        r"|worth stating|we do not claim|we state it)\b",
        3,
        "state the caveat, drop the commentary",
    ),
    (
        "slop vocabulary",
        r"\b(?:delve|leverag|pivotal|crucial|testament|landscape|tapestry|showcas|underscor"
        r"|intrica|meticulous|seamless|vibrant|realm|myriad|foster|comprehensive"
        r"|ever-evolving|fast-paced|game-chang|notably|moreover|furthermore|additionally"
        r"|garner|bolster|boast|enduring|interplay|multifaceted|holistic|nuanced"
        r"|groundbreaking|cutting-edge|revolutioni[sz]|transformative|paradigm shift"
        r"|synerg|invaluable|commendable|noteworthy|paramount|indispensable|unparalleled"
        r"|unwavering|embark|spearhead|streamlin|plethora|cornerstone|wide array of"
        r"|shed(?:s|ding)? light|deep dive|navigat\w* the complexit|valuable insights"
        r"|worth noting|important to note|in conclusion|serves as|stands as|aligns with"
        r"|aims to explore|(?:we|to|and|can|that) harness(?:es|ed)?\b)",
        0,
        "",
    ),
    (
        "significance puffery",
        r",\s+(?:highlighting|emphasizing|reflecting|ensuring|solidifying|cementing"
        r"|marking|contributing to|signaling|demonstrating|illustrating)\b"
        r"|\bmarks? an? (?:\w+ )?(?:shift|milestone|turning point)\b|\bsets? the stage\b"
        r"|\bpav(?:e|es|ed|ing) the way\b|\bsignificant step (?:forward|toward)"
        r"|\bat the forefront\b",
        3,
        "end the sentence at the fact; no clause that grades it",
    ),
    (
        "scope-inflation openers",
        r"\bin today's\b|\bin (?:the|an) (?:era|age) of\b"
        r"|\brapidly (?:evolving|changing|advancing) (?:field|landscape|world|area|domain)\b"
        r"|\bha(?:s|ve) (?:garnered|gained|attracted|received) (?:significant|considerable"
        r"|increasing|growing|widespread) (?:attention|interest)"
        r"|\bha(?:s|ve) emerged as (?:a|an) (?:promising|powerful|key|critical|essential)\b",
        0,
        "open on the problem and a number",
    ),
    (
        "signposting and throat-clearing",
        r"\blet(?:'s| us) (?:dive|explore|unpack|break)\b|\bin summary\b|\bto sum up\b"
        r"|\bimportantly,|\binterestingly,|\bit should be noted\b|\bit bears mentioning\b"
        r"|\bhere's (?:the|what|where|why|how)\b|\bhere is the (?:thing|kicker|catch)\b"
        r"|\bthe (?:result|catch|answer|twist)\?|\bthink of it as\b|\bimagine a world\b",
        0,
        "delete the announcement and start with the content",
    ),
    (
        "motivational closers",
        r"\bopens? (?:up )?(?:new|exciting) (?:avenues|directions|possibilities|doors)\b"
        r"|\bholds? (?:great|significant|immense|tremendous) promise\b"
        r"|\bexciting (?:new )?(?:directions|avenues|opportunities|possibilities)\b"
        r"|\bpossibilities are endless\b|\bthe future (?:is|looks) bright\b"
        r"|\bdespite (?:these|its|their|the|such) (?:challenges|limitations|hurdles),"
        r"[^.]*\b(?:promising|promise|potential|bright|exciting|thrive)",
        0,
        "state the limitation and its cost",
    ),
    (
        "vague attribution",
        r"\b(?:studies|experts|researchers|observers|critics|many works) (?:have )?"
        r"(?:show|shown|suggest|suggested|argue|argued|agree|noted|increasingly)\b"
        r"|\bit is (?:widely|generally|commonly) (?:believed|accepted|known|acknowledged"
        r"|recognized)\b|\ba growing body of\b",
        -1,
        "name the source with a \\cite in the same sentence or drop the claim",
    ),
    (
        "intensifiers and marketing",
        r"\b(?:remarkably|dramatically|particularly|fundamentally|essentially|quite"
        r"|significantly|powerful|elegant|unique|novel|state-of-the-art|compares favorably"
        r"|outperforms|to our knowledge|truly|deeply|quietly|arguably|effortlessly"
        r"|incredibly|extremely|robust|robustly)\b",
        -1,
        "review each; keep only with a number or a statistical test",
    ),
    (
        "leaked LLM output",
        r"oaicite|contentreference\[|\bturn\d+(?:search|view|news|file)\d+|"
        + _LLM_UTM
        + r"|\[cite(?:_start|:\s*\d+)\]|\bas an ai (?:language )?model\b"
        r"|\bas of my (?:last )?(?:knowledge|training)\b|\bi hope this helps\b"
        r"|\bcertainly!|\bgreat question\b",
        0,
        "chatbot residue; delete it and re-read the paragraph around it",
    ),
    (
        "draft and review talk",
        r"\b(?:draft|preliminary|this submission|reviewer|rebuttal)s?\b",
        -1,
        "zero unless the word is the paper's technical subject; the paper is standalone",
    ),
    (
        "markdown artifacts",
        r"\*\*[^*\n]+\*\*|\u201c|\u201d|\u2018|\u2019|\u2026|[\u2190-\u21ff]",
        0,
        "",
    ),
)

_BIB_SUSPECTS = (
    r"\b(?:John|Jane) (?:Doe|Smith)\b|\bfirst ?name\b|\blast ?name\b"
    r"|\bauthor\s*=\s*[{\"][^}\"]*\bet al\b|\d{4}\.X{4,5}\b|\bto be updated\b"
    r"|\bpages\s*=\s*[{\"]?\s*1234\s*-+\s*1243\b|oaicite|" + _LLM_UTM
)
"""Signatures of fabricated references (GPTZero's NeurIPS 2025 and ICLR 2026 scans)."""

_NUMBER_OR_MACRO = r"(?:(?<!\d,)\d[\d,]*|\\[A-Za-z]+(?:\{\})?)"
"""A number written out or as the macro the rules require (``4,449`` or ``\\LocFive{}``).
It starts where the number does, not after one of its commas: ``1,1,...,1`` is read once,
not once per comma."""

_ENGINEERING_TRIVIA = (
    rf"(?<![\w\\]){_NUMBER_OR_MACRO}\s+(?:(?:significant|source|non-blank)\s+lines"
    r"|lines\s+of\s+(?:code|python|c\+\+|rust|go|java))\b"
    r"|\b(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s+(?:[a-z+#]+\s+)?modules\b"
    rf"|(?<![\w\\]){_NUMBER_OR_MACRO}-word\s+(?:[a-z-]+\s+){{0,2}}(?:prompts?|instructions?)\b"
    r"|\./[\w./-]+|(?<![/.\w:-])/?[\w-]+(?:/[\w.-]+)+\.(?:md|py|json|txt|ya?ml|toml|csv|log)\b"
    r"|\\\$\s?\d|\bwall-clock\b|\bsteering\s+messages?\b"
)
"""README facts (line counts, module counts, prompt word counts, file paths, dollar costs,
wall-clock narrative, steering messages) that make reviewers read the paper as a technical
report when they sit in the abstract or the introduction (ICLR 2027 reviews of KS Gov).
A path inside a URL (``.../blob/main/README.md``, ``:8000/x/y.json``) follows a slash, a
dot, a colon or a word character and is not one; an absolute path (``/home/user/train.py``)
is."""

_CONCESSIONS = (
    r"\b(?:one|a\s+single|single)\s+run\b"
    r"|\bwithout\s+(?:a\s+|any\s+)?(?:controlled\s+|comparable\s+)?baseline\b"
    r"|\bno\s+(?:controlled\s+|comparable\s+|separate\s+)?(?:baseline|ablation|rerun|control)s?\b"
    r"|\bnot\s+ablated\b|\bwithin\s+(?:sampling\s+|statistical\s+|the\s+)?(?:error|noise)\b"
    r"|\bcannot\s+tell\b|\bwe\s+(?:cannot|could\s+not|did\s+not)\s+(?:rerun|ablate|separate"
    r"|attribute|compare|measure|run|isolate)\b|\bwe\s+do\s+not\s+claim\b"
    r"|\bnot\s+(?:statistically\s+)?significant\b"
    r"|\bcannot\s+be\s+(?:attributed|separated|isolated|read)\b|\bno\s+analysis\s+here\b"
)
"""Phrases that concede the evidence a claim lacks (``\\s+`` so a hard-wrapped line still
matches).  One scope sentence in the abstract is fine; a list of them, or a Limitations
section that concedes the central claim is untested, got the KS Gov and Who Catches What?
submissions 1 of 4 from every reviewer."""

_HEADING = re.compile(
    r"\\(?:(?:sub)*section|paragraph)\*?(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}"
)
"""A sectioning command with its title (an optional short title is skipped; one level of
braces inside the title, ``\\emph{this}``, is allowed)."""

_HEADING_TELLS = r"\?|\bnot\b|\bwhat it\b"
"""A hedged, ironic or question heading ("Result, and what it does not show"), checked on
the title's words (math and command names dropped).  A comma counts too unless the title
is an enumeration with "and" or "or" ("Datasets, metrics and baselines")."""

_MIN_DUPLICATE_WORDS = 4
"""Shorter repeated sentences ("We measure.") are not flagged as duplicates."""

_SENTENCE_END = r"(?<=[.!?])(?<!\bet al\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bcf\.)\s+"
"""Sentence boundary: end punctuation then whitespace, except after common abbreviations."""

_MAX_ITEMS = 25
"""Hits listed per gate before the report says ``... N more``."""

_NON_PROSE_TOKEN = re.compile(
    r"\\(begin|end)\{(" + "|".join(re.escape(n) for n in _NON_PROSE_ENVIRONMENTS) + r")\}"
)
"""The opening or the closing of a non-prose environment, with its name."""

_END_DOCUMENT = re.compile(r"\\end\{document\}")

_VERB = re.compile(
    r"\\verb(?:\*(?P<star>\S)[^\n]*?(?P=star)|(?P<plain>[^\sA-Za-z*])[^\n]*?(?P=plain))"
)
"""An inline ``\\verb|...|``: its text, up to the delimiter repeated on its line, is
literal, a ``%`` too.  After ``\\verb*`` any character but a space delimits it
(``\\verb*X...X``); after ``\\verb`` a letter would make another command's name."""

_COMMENT_OR_LITERAL = re.compile(rf"{_VERB.pattern}|\\.|%[^\n]*")
"""What :func:`_uncommented` reads from left to right: an inline verbatim and an escaped
character (``\\%``, ``\\\\``) are kept, a ``%`` comment goes."""

_ABSTRACT = re.compile(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", flags=re.DOTALL)

_WHOLE_NUMBER = re.compile(r"(?<![\w.])(?<!\d,)\d++(?:[.,]\d++)*+%?+(?![\w]|[.,]\d)")
"""A number as a whole token: ``10,000`` and ``10.5`` are one number each, and the period
that ends a sentence (``10.``) is no part of it.  A number glued to a unit (``10,000ms``,
``2.5x``) is no number token, nor is any part of it.  A match starts only where a number
does and never gives back what it took, so ``1,1,...,1s`` is read once, not once per
comma."""

_CITE_COMMAND = re.compile(
    r"\\((?:[Tt]ext|[Pp]aren|[Aa]uto|[Ff]oot(?:full)?|[Ss]mart|[Ss]uper|full)?[Cc]ite[A-Za-z]*)\*?"
)
"""A citation command: natbib's ``\\cite``, ``\\citet``, ``\\citep`` and biblatex's
``\\textcite``, ``\\parencite``, ``\\autocite``, ``\\fullcite``, ``\\footfullcite``, the
multicite ``\\cites``, ``\\parencites`` and kin."""

_GROUPING = re.compile(r"\\.|[{}\[\]()]", flags=re.DOTALL)
"""The characters that open or close a group, and the escaped characters that do not."""

_NOT_SPACE = re.compile(r"\S")
"""What ends the spaces (and the line break) TeX skips between the arguments of a command."""


class WritePaperSea(BaseSea):
    """The ``/write_paper`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/write_paper help``."""
        return (
            "Writes or revises a LaTeX research paper from your sources and results, running "
            "AI-slop/consistency gates (`check_paper`) and a pdflatex+bibtex build (`build_paper`) "
            "with a read-only reviewer model; use `/write_paper <venue, .tex path, topic, sources, "
            'options>` or run_agent(agent="write_paper", task=...).'
        )

    def system_prompt(self, system_prompt: str) -> str:
        """Append the paper-writing rules to the default system prompt."""
        return system_prompt + "\n\n" + SYSTEM_PROMPT

    def tools(self, tools: list[Any]) -> list[Any]:
        """Expose the gate checker and the LaTeX builder to the model."""
        return tools + [check_paper, build_paper]

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Browse (related work, venue guidelines), skip the classifier.

        The ``timeout`` tells the dispatcher a ``run_agent`` call on
        ``/write_paper`` should block for up to :data:`DISPATCH_TIMEOUT_SECONDS`.
        """
        return settings | {
            "use_web_tools": True,
            "auto_classify": False,
            "timeout": DISPATCH_TIMEOUT_SECONDS,
        }


def _read_text(path: Path) -> str | None:
    """Return the text of the regular file *path*, ``None`` when there is none to read.

    The read never waits on a pipe or a device put at the path, a byte that is not
    UTF-8 is replaced (the line numbers stay right), and line ends read as ``\\n``.
    """
    try:
        data = read_bytes_if_file(path)
    except OSError:
        return None
    return None if data is None else _decoded(data)


def _decoded(data: bytes) -> str:
    """Return *data* as text: a byte that is not UTF-8 is replaced, line ends read as ``\\n``."""
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


class _Descriptor:
    """One open descriptor, closed by :meth:`close` or, at the latest, with this object.

    The descriptor is opened and stored by one C call, so a Stop raised as ``os.open``
    returns finds it here; one raised before :meth:`close` ran leaves it to the
    garbage collection of this object, which closes it.
    """

    def __init__(self, path: Path, flags: int) -> None:
        self.fds: list[int] = []
        self.fds.extend(map(os.open, (path,), (flags,)))

    def close(self) -> None:
        """Close the descriptor, once."""
        while self.fds:
            os.close(self.fds.pop())

    __del__ = close


_READ_FLAGS = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
"""How a bibliography is opened: a named pipe nobody writes to opens at once."""


def _known_as(info: os.stat_result, path: Path) -> tuple[int, int] | str:
    """Return what tells the file of *info* apart: its device and inode, else its *path*.

    A file system without inode numbers (0 for every file) knows a file by its path.
    """
    return (info.st_dev, info.st_ino) if info.st_ino else str(path)


def _read_new_file(path: Path, seen: set[tuple[int, int] | str]) -> bytes | None:
    """Return the bytes of the regular file *path*, ``None`` when it is one of *seen*.

    The file is known (:func:`_known_as`) by the descriptor it is read from, and is
    added to *seen* once it has been read.

    Raises:
        OSError: *path* cannot be opened or read, or (``EINVAL``) names a pipe, a
            device or a socket, which is not read.
    """
    descriptor = _Descriptor(path, _READ_FLAGS)
    try:
        info = os.fstat(descriptor.fds[0])
        if not stat.S_ISREG(info.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", str(path))
        identity = _known_as(info, path)
        if identity in seen:
            return None
        with open(descriptor.fds[0], "rb", closefd=False) as file:
            data = file.read()
        seen.add(identity)
        return data
    finally:
        descriptor.close()


def _uncommented(source: str) -> str:
    """Return *source* without ``%`` comments.

    A ``%`` after an odd number of backslashes is an escaped percent sign and is kept;
    after an even number (``\\\\%``: a line break, then a comment) it starts a comment.
    One inside an inline ``\\verb`` is text too.
    """
    return _COMMENT_OR_LITERAL.sub(_kept, source)


def _kept(token: re.Match[str]) -> str:
    """Return what :func:`_uncommented` keeps of *token*: nothing of a comment, all else."""
    return "" if token[0].startswith("%") else token[0]


def _non_prose_spans(text: str, pos: int) -> list[tuple[int, int]]:
    """Return the ``(start, end)`` of every non-prose environment of *text* from *pos* on.

    An opening is closed by the first closing of its name after it; an opening never
    closed is no environment, and the openings after it are looked at as usual.  The
    tokens are found once, so a paper with thousands of unclosed openings is read in
    time proportional to its length.
    """
    tokens = list(_NON_PROSE_TOKEN.finditer(text, pos))
    closings: dict[str, list[tuple[int, int]]] = {}
    for token in tokens:
        if token[1] == "end":
            closings.setdefault(token[2], []).append(token.span())
    spans: list[tuple[int, int]] = []
    for token in tokens:
        if token[1] == "end" or (spans and token.start() < spans[-1][1]):
            continue
        found = closings.get(token[2], [])
        i = bisect_left(found, (token.end(), 0))
        if i < len(found):
            spans.append((token.start(), found[i][1]))
    return spans


def _live_and_prose(source: str) -> tuple[str, str]:
    """Return the live text of *source* and its prose; both keep the line numbers of *source*.

    The live text is *source* without ``%`` comments, up to the ``\\end{document}`` that
    ends it: TeX reads nothing after it, and one inside a verbatim or another non-prose
    environment ends nothing.  The prose is the live text with the preamble and the
    bodies of the non-prose environments blanked.
    """
    text = _uncommented(source)
    begin = max(text.find(r"\begin{document}"), 0)
    spans = _non_prose_spans(text, begin)
    verbs = [m.span() for m in _VERB.finditer(text, begin)]
    end = len(text)
    for m in _END_DOCUMENT.finditer(text, begin):
        if not (_inside(spans, m.start()) or _inside(verbs, m.start())):
            end = m.end()
            break
    pieces, done = ["\n" * text.count("\n", 0, begin)], begin
    for start, stop in spans:
        if start >= end:
            break
        pieces += [text[done:start], "\n" * text.count("\n", start, stop)]
        done = stop
    pieces.append(text[done:end])
    return text[:end], "".join(pieces)


def _inside(spans: list[tuple[int, int]], pos: int) -> bool:
    """Return whether *pos* lies in one of *spans*, sorted ``(start, end)`` pairs that do
    not overlap."""
    i = bisect_right(spans, (pos, math.inf))
    return bool(i) and pos < spans[i - 1][1]


def _group_ends(text: str) -> dict[int, int]:
    """Map the offset of each ``{``, ``[`` and ``(`` of *text* to the offset after its closing.

    A ``}`` closes the last open ``{``; a ``]`` (a ``)``) closes every ``[`` (``(``) opened
    since the last ``{`` still open, as TeX ends an optional argument at the first ``]``
    outside braces: ``[see {chapter [1]}]`` is one note.  A group never closed is not in
    the map, and an escaped character (``\\{``) groups nothing.  One pass over *text*.
    """
    ends: dict[int, int] = {}
    braces: list[int] = []
    open_notes: list[dict[str, list[int]]] = [{"[": [], "(": []}]
    for token in _GROUPING.finditer(text):
        char, at = token[0], token.start()
        if char == "{":
            braces.append(at)
            open_notes.append({"[": [], "(": []})
        elif char == "}" and braces:
            ends[braces.pop()] = at + 1
            open_notes.pop()
        elif char in "[(":
            open_notes[-1][char].append(at)
        elif char in "])":
            closed = open_notes[-1]["[" if char == "]" else "("]
            ends.update(dict.fromkeys(closed, at + 1))
            closed.clear()
    return ends


def _citations(text: str) -> list[tuple[int, int, list[str]]]:
    """Return ``(start, end, keys)`` of every citation command of *text* with its arguments.

    A multicite command (its name ends in ``s``: ``\\cites``, ``\\textcites``) takes its
    ``(pre)(post)`` notes, then one ``[pre][post]{keys}`` group per source; any other
    takes one.  TeX skips the spaces and the line break between the arguments, and a note
    may hold braces with a ``]`` or a ``)`` in them.  A citation in the note of another
    is listed too, inside the span of the outer one.
    """
    ends = _group_ends(text)
    found = []
    for command in _CITE_COMMAND.finditer(text):
        many = command[1].endswith("s")
        end = command.end()
        while many and _opens(text, ends, at := _after_spaces(text, end), "("):
            end = ends[at]
        keys: list[str] = []
        while True:
            at = _after_spaces(text, end)
            while _opens(text, ends, at, "["):
                at = _after_spaces(text, ends[at])
            if not _opens(text, ends, at, "{"):
                break
            keys += [key.strip() for key in text[at + 1 : ends[at] - 1].split(",") if key.strip()]
            end = ends[at]
            if not many:
                break
        found.append((command.start(), end, keys))
    return found


def _after_spaces(text: str, at: int) -> int:
    """Return the offset of the first character of *text* from *at* on that is no space."""
    found = _NOT_SPACE.search(text, at)
    return found.start() if found else len(text)


def _opens(text: str, ends: dict[int, int], at: int, char: str) -> bool:
    """Return whether a group that *char* opens, and that closes, starts at offset *at*."""
    return text.startswith(char, at) and at in ends


def _hits(text: str, pattern: str) -> list[str]:
    """Return ``L<line>: ...<context>...`` for every case-insensitive match of *pattern*.

    The context is the matched text with up to 50 characters of its line on each side,
    so a paragraph written as one long source line still shows where the hit is.
    """
    hits = []
    line, counted = 1, 0
    for m in re.finditer(pattern, text, flags=re.IGNORECASE):
        # The matches come in text order, so the lines are counted on from the last match,
        # and the context is looked for within its 50 characters only.
        line, counted = line + text.count("\n", counted, m.start()), m.start()
        low, high = max(m.start() - 50, 0), m.end() + 50
        start = max(text.rfind("\n", low, m.start()) + 1, low)
        end = text.find("\n", m.end(), high)
        hits.append(f"L{line}: ...{text[start : end if end >= 0 else high].strip()}...")
    return hits


def _section(name: str, items: list[str], limit: int, note: str = "") -> list[str]:
    """Render one gate as ``name: count (limit N) VERDICT; note`` plus the indented items.

    A negative *limit* means the gate only lists its hits for review (``CHECK``).
    """
    if limit < 0:
        verdict, bound = ("CHECK" if items else "PASS"), "list only"
    else:
        verdict, bound = ("PASS" if len(items) <= limit else "FAIL"), f"limit {limit}"
    lines = [f"{name}: {len(items)} ({bound}) {verdict}" + (f"; {note}" if note else "")]
    lines += [f"    {item[:140]}" for item in items[:_MAX_ITEMS]]
    if len(items) > _MAX_ITEMS:
        lines.append(f"    ... {len(items) - _MAX_ITEMS} more")
    return lines


def _failed_gates(gates: list[str]) -> int:
    """Return how many gate verdict lines of *gates* say ``FAIL``.

    Only the unindented verdict lines are read: the indented items under them quote the
    checked text, which may itself say ``FAIL``.  A line that names a file (the report's
    heading, the bib files) is not a gate and must not be passed.
    """
    return sum(
        not line.startswith(" ") and (line.endswith(" FAIL") or " FAIL; " in line) for line in gates
    )


def _duplicated_sentences(prose: str) -> list[str]:
    """Return ``L<a>, L<b>: <sentence>`` for every sentence that occurs more than once.

    Sentences shorter than ``_MIN_DUPLICATE_WORDS`` words are ignored; a
    paragraph is one source line, so the line numbers name the paragraphs.
    """
    seen: dict[str, list[int]] = {}
    for number, line in enumerate(prose.splitlines(), 1):
        for raw in re.split(_SENTENCE_END, line):
            sentence = re.sub(r"\s+", " ", raw).strip().lower()
            if len(sentence.split()) >= _MIN_DUPLICATE_WORDS:
                seen.setdefault(sentence, []).append(number)
    return [
        f"{', '.join(f'L{n}' for n in numbers)}: {sentence}"
        for sentence, numbers in seen.items()
        if len(numbers) > 1
    ]


def _abstract(prose: str) -> re.Match[str] | None:
    """Return the match of the abstract environment in *prose*, or ``None``.

    It runs from the first opening to the first closing after it: when that opening is
    never closed, no later one is either.
    """
    begin = prose.find(r"\begin{abstract}")
    return _ABSTRACT.match(prose, begin) if begin >= 0 else None


def _abstract_words(abstract: str) -> int:
    """Count the rendered words of *abstract*.

    Citations, references and labels are dropped with their keys; other
    commands (``\\emph{word}``, ``\\Speedup{}``) lose their name and braces
    but keep their text, as the reader sees it.  What is left without a
    letter or digit (the period after a dropped ``\\cite{key}``) is not a word.
    """
    pieces, done = [], 0
    for start, end, _ in _citations(abstract):
        if start < done:
            continue  # a citation in the note of one already dropped
        pieces += [abstract[done:start], " "]
        done = end
    text = "".join(pieces) + abstract[done:]
    text = re.sub(r"\\(?:[a-zA-Z]*ref|label)\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", text)
    text = re.sub(r"\\[A-Za-z]+\*?", " ", text)
    words = re.sub(r"[{}\[\]~]", " ", text).split()
    return sum(any(c.isalnum() for c in word) for word in words)


def _only(prose: str, start: int, end: int) -> str:
    """Return *prose* with everything outside ``[start, end)`` blanked; line numbers are kept."""
    return "\n" * prose[:start].count("\n") + prose[start:end] + "\n" * prose[end:].count("\n")


def _without(prose: str, start: int, end: int) -> str:
    """Return *prose* with ``[start, end)`` blanked; line numbers are kept."""
    return prose[:start] + "\n" * prose[start:end].count("\n") + prose[end:]


def _front_matter(prose: str) -> str:
    """Return the abstract and the first section of *prose*, the rest blanked.

    A paper with fewer than two ``\\section`` commands is all front matter.
    """
    sections = list(re.finditer(r"\\section\*?(?:\[[^\]]*\])?\{", prose))
    return _only(prose, 0, sections[1].start()) if len(sections) > 1 else prose


def _is_hedged(title: str) -> bool:
    """Return whether a heading *title* reads as hedged, ironic, an aside or a question."""
    words = re.sub(r"\$[^$]*\$|\\[A-Za-z]+\*?", " ", title)
    if re.search(_HEADING_TELLS, words, flags=re.IGNORECASE):
        return True
    return "," in words and not re.search(r"\b(?:and|or)\b", words, flags=re.IGNORECASE)


def _hedged_headings(prose: str) -> list[str]:
    """Return ``L<line>: <title>`` for every heading that :func:`_is_hedged` flags."""
    found = []
    line, counted = 1, 0
    for m in _HEADING.finditer(prose):
        if _is_hedged(m.group(1)):
            line, counted = line + prose.count("\n", counted, m.start()), m.start()
            found.append(f"L{line}: {m.group(1).strip()}")
    return found


def _concessions(text: str) -> list[str]:
    """Return ``L<line>: <sentence>`` once per sentence of *text* that matches ``_CONCESSIONS``.

    Two concessions in one sentence ("one scope sentence") count once; the line
    is the sentence's first line.  A paragraph break or a command (a heading,
    a label) followed by a capital or another command ends a sentence as end
    punctuation does.
    """
    boundary = _SENTENCE_END + r"|\}\s+(?=[A-Z\\])|\n[ \t]*\n"
    ends = [m.end() for m in re.finditer(boundary, text)]
    found: dict[int, str] = {}
    line, counted = 1, 0
    for m in re.finditer(_CONCESSIONS, text, flags=re.IGNORECASE):
        i = bisect_right(ends, m.start())
        start = ends[i - 1] if i else 0
        if start in found:
            continue
        i = bisect_right(ends, m.end())
        end = ends[i] if i < len(ends) else len(text)
        # The matches come in text order, so the lines are counted on from the last sentence.
        line, counted = line + text.count("\n", counted, start), start
        sentence = re.sub(r"\s+", " ", text[start:end]).strip()
        found[start] = f"L{line}: {sentence[:120]}"
    return list(found.values())


def _abstract_orphans(live: str, prose: str, abstract: re.Match[str]) -> list[str]:
    """Return the numbers and number macros of the abstract that the body never uses again.

    A macro counts when the *live* source (no comments, nothing after the end of the
    document) defines it with ``\\newcommand`` (the template's rule: every reported
    number is a macro defined once).  A number is reused only as a whole token
    (``10`` is not reused by ``100``, ``10.5``, ``10,000`` or ``10,000ms``, but it is by
    the ``10.`` that ends a sentence).
    """
    body = prose[: abstract.start()] + prose[abstract.end() :]
    defined = set(re.findall(r"\\(?:re)?newcommand\*?\s*\{?(\\[A-Za-z]+)", live))
    numbers = set(_WHOLE_NUMBER.findall(abstract.group(1))) - set(_WHOLE_NUMBER.findall(body))
    macros = set(re.findall(r"\\[A-Za-z]+", abstract.group(1))) & defined
    return sorted(numbers | (macros - set(re.findall(r"\\[A-Za-z]+", body))))


def _keys(source: str, pattern: str) -> set[str]:
    """Return the comma-separated keys of every ``\\cmd{a,b}`` matched by *pattern*."""
    keys: set[str] = set()
    for m in re.finditer(pattern, source):
        keys |= {k.strip() for k in m.group(1).split(",") if k.strip()}
    return keys


def _bib_entries(
    tex_path: Path, source: str, bib_path: str
) -> tuple[set[str], list[str], list[str]]:
    """Return the paper's .bib entry keys, the paths read, and the suspect bib lines.

    A suspect line matches ``_BIB_SUSPECTS`` (placeholder authors, ``XXXX``
    arXiv ids, ...) and is listed as ``<file> L<line>: ...<context>...``.
    A name gets ``.bib`` appended unless it ends in it (``refs.v1`` is
    ``refs.v1.bib``, as BibTeX reads it), and a file named twice (by
    *bib_path* and by the paper) is read once.
    """
    names = [bib_path] if bib_path else []
    names += sorted(_keys(source, r"\\(?:bibliography|addbibresource)\{([^}]*)\}"))
    keys: set[str] = set()
    read: list[str] = []
    suspects: list[str] = []
    seen: set[tuple[int, int] | str] = set()
    for name in names:
        path = Path(name).expanduser()
        if not path.is_absolute():
            path = tex_path.parent / path
        if path.suffix != ".bib":
            path = path.with_name(path.name + ".bib")
        # The identities kept are those of the files read, each taken from the descriptor
        # its bytes came from: a name moved to another file between a look and the read
        # marks only the file read.  A look first (a stat opens nothing) skips a repeat
        # without opening it; a file read before and gone since makes no other a repeat.
        try:
            if _known_as(path.stat(), path) in seen:
                continue
            data = read_waiting_for_writer(path, partial(_read_new_file, seen=seen))
        except OSError:
            continue
        if data is None:
            continue
        text = _decoded(data)
        keys |= set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", text))
        read.append(str(path))
        suspects += [f"{path.name} {hit}" for hit in _hits(text, _BIB_SUSPECTS)]
    return keys, read, suspects


def check_paper(tex_path: str, bib_path: str = "") -> str:
    """Run the AI-slop and consistency gates on a LaTeX paper and return the report.

    The word gates run on the prose only: the preamble, ``%`` comments and the
    bodies of verbatim, listing, prompt, table and TikZ environments are
    excluded.  Every hit is listed with its source line number.

    Args:
        tex_path: Path of the ``.tex`` file.
        bib_path: Path of the ``.bib`` file when the .tex does not name it with
            ``\\bibliography{}`` or ``\\addbibresource{}``.

    Returns:
        One block per gate marked ``PASS``, ``FAIL`` or ``CHECK`` (list only):
        the word gates, the abstract word count, abstract numbers unused
        elsewhere, concessions in the abstract (one scope sentence at most),
        engineering trivia in the abstract and introduction, hedged or
        question headings, concessions in the body (listed), duplicated
        sentences, single-word ``\\emph``, non-ASCII lines, dangling
        ``\\ref``, the ``\\cite`` keys against the bib entries, and bib lines
        with fabricated-reference signatures; then the number of failed gates.
    """
    path = Path(tex_path).expanduser()
    source = _read_text(path)
    if source is None:
        return f"no such file: {path}"
    live, prose = _live_and_prose(source)
    lines = [f"gates for {path} (prose only)"]
    for name, pattern, limit, note in _GATES:
        lines += _section(name, _hits(prose, pattern), limit, note)
    abstract = _abstract(prose)
    body = prose
    if abstract is None:
        lines.append("abstract: not found FAIL")
    else:
        words = _abstract_words(abstract.group(1))
        verdict = "PASS" if 150 <= words <= 250 else "FAIL"
        lines.append(f"abstract words: {words} (150 to 250) {verdict}")
        lines += _section(
            "abstract numbers or macros unused elsewhere in the body",
            _abstract_orphans(live, prose, abstract),
            0,
        )
        lines += _section(
            "concessions in the abstract",
            _concessions(_only(prose, abstract.start(1), abstract.end(1))),
            1,
            "one scope sentence at most; a comparison within noise is not a result",
        )
        body = _without(prose, abstract.start(1), abstract.end(1))
    lines += _section(
        "engineering trivia in the abstract and introduction",
        _hits(_front_matter(prose), _ENGINEERING_TRIVIA),
        0,
        "line counts, module counts, prompt word counts, file paths and dollar costs belong "
        "in an appendix or the artifact README",
    )
    lines += _section(
        "hedged or question headings",
        _hedged_headings(prose),
        0,
        'conventional headings: no comma, question mark or "not" in a title',
    )
    lines += _section(
        "concessions in the body",
        _concessions(body),
        -1,
        "each must narrow a claim, never concede the central one: run the experiment or cut "
        "the claim",
    )
    lines += _section("duplicated sentences", _duplicated_sentences(prose), 0)
    lines += _section(
        "single-word \\emph", _hits(prose, r"\\emph\{[A-Za-z]+\}"), -1, "term introductions only"
    )
    non_ascii = [
        f"L{i}: {line.strip()}"
        for i, line in enumerate(prose.splitlines(), 1)
        if any(ord(c) > 127 for c in line)
    ]
    lines += _section("non-ASCII lines", non_ascii, -1, "none unless intended")
    # Keys are read from the live source (tables and listings included);
    # ``label={...}`` covers the listings package's caption labels.
    refs = _keys(live, r"\\(?:auto|eq|page|c|C)?ref\{([^}]*)\}")
    labels = _keys(live, r"\\label\{([^}]*)\}") | _keys(live, r"\blabel=\{?([^\s,\]}]+)")
    lines += _section("\\ref without \\label", sorted(refs - labels), 0)
    cites = {key for _, _, keys in _citations(live) for key in keys}
    entries, read, suspects = _bib_entries(path, live, bib_path)
    failed = _failed_gates(lines[1:])
    if read:
        bib = _section("\\cite without bib entry", sorted(cites - entries), 0)
        bib += _section("bib entries never cited", sorted(entries - cites), 0)
        bib += _section(
            "fabricated-reference signatures", suspects, 0, "open the source and fix the entry"
        )
        failed += _failed_gates(bib)
        lines += [f"bib files: {', '.join(read)}"] + bib
    else:
        lines.append("bib files: none found (pass bib_path to check the citations) CHECK")
    lines.append(f"summary: {failed} gate(s) failed")
    return "\n".join(lines)


def _find_tex_binary(name: str, tex_bin: str) -> str:
    """Return the path of TeX program *name*: from *tex_bin*, then PATH, then TeX Live.

    The path is absolute: the build runs the program in the paper's directory, where
    a relative *tex_bin* or ``PATH`` entry would name another file.  In *tex_bin* as on
    ``PATH`` it has the extension Windows gives a program (``pdflatex.exe``): the bare
    name is no file there, and the build reported the TeX of a *tex_bin* as not found.
    """
    if tex_bin:
        program = os.path.abspath(Path(tex_bin).expanduser() / name)
        return shutil.which(program) or program
    found = shutil.which(name)
    if found:
        return os.path.abspath(found)
    candidates = sorted(glob.glob(f"/usr/local/texlive/*/bin/*/{name}"))
    return candidates[-1] if candidates else ""


_PASS_SECONDS = 600
"""Seconds one TeX program may run before it is killed."""

_PASS_OUTPUT_BYTES = 16 * 1024 * 1024
"""Output kept of one program of a build; a TeX program that prints more is killed."""

_KILLED = 124
"""Exit code :func:`_run` reports for a program it killed (the one ``timeout(1)`` uses)."""


def _run(cmd: list[str], cwd: Path) -> tuple[int, str]:
    """Run *cmd* in *cwd* and return ``(exit code, combined output)``.

    Stdout and stderr are one stream, in the order the program wrote them.  The wait
    ends on the task's Stop, which kills the program
    (:func:`kiss.core.processes.run_capped`).  A program that cannot be started, or is
    killed because it ran longer than ``_PASS_SECONDS`` or printed more than
    ``_PASS_OUTPUT_BYTES`` on the two together, is a failed pass: the exit code is not
    zero and the last output line says why as a TeX error line (``! ...``).
    """
    if not cmd[0] or not Path(cmd[0]).is_file():
        return 127, f"{cmd[0] or 'program'}: not found"
    try:
        out = run_capped(
            cmd, limit=_PASS_OUTPUT_BYTES, timeout=_PASS_SECONDS, cwd=cwd, merge_stderr=True
        )
    except OSError as e:
        return 126, f"! {e}"
    text = out.stdout.decode(errors="replace")
    if out.timed_out or out.truncated:
        why = (
            f"no exit after {_PASS_SECONDS} s"
            if out.timed_out
            else f"more than {_PASS_OUTPUT_BYTES} bytes of output"
        )
        # ``stem``: the program as the report names it, without the ``.exe`` of Windows
        return _KILLED, f"{text}\n! {Path(cmd[0]).stem} killed: {why}"
    return out.returncode, text


def _status(program: str, code: int) -> str:
    """Render one build pass as ``<program>: exit <code>``, marked ``FAIL`` when non-zero."""
    return f"{program}: exit {code}" + (" FAIL" if code else "")


def _bibliography_pass(cwd: Path, stem: str, source: str, tex_bin: str) -> list[str]:
    """Run bibtex (or biber for a biblatex paper) when the first pass asked for a bibliography."""
    if r"\bibdata" in (_read_text(cwd / f"{stem}.aux") or ""):
        program, marks = "bibtex", ("Warning--", "error")
    elif (cwd / f"{stem}.bcf").is_file() and "biblatex" in _uncommented(source):
        program, marks = "biber", ("WARN", "ERROR")
    else:
        return ["no bibliography requested; bibtex skipped"]
    code, out = _run([_find_tex_binary(program, tex_bin), stem], cwd)
    flagged = [line.strip() for line in out.splitlines() if any(m in line for m in marks)]
    return [_status(program, code)] + [f"    {line[:140]}" for line in flagged[:_MAX_ITEMS]]


def _summarize_log(
    log: str, pdf: Path | None = None
) -> tuple[list[str], list[str], list[str], str]:
    """Return errors, undefined references and citations, overfull boxes over 10 pt, pages.

    The pages are those of the PDF the run said it wrote: ``"?"`` when it wrote none (no
    pages, a fatal error), wrote another kind of file (a DVI under ``\\pdfoutput=0``) or
    the record is malformed (an empty name).  With *pdf* given they are ``"?"`` as well
    unless the record names that path (relative to its folder, where TeX ran) and the
    file has the size the run said it wrote: an earlier build's PDF is not the one of a
    record that names another file or that the document itself printed.
    """
    log = log.replace("\r\n", "\n").replace("\r", "\n")
    errors = [
        line.strip()
        for line in log.splitlines()
        if line.startswith("!") or re.match(r".+:\d+: ", line)
    ]
    # TeX breaks a long output line at 79 characters, even inside a word; biblatex quotes
    # the key as 'key', and a page is not always a number (``on page iv``).  A key has at
    # most 300 characters: a quote that never closes is not looked for to the end of the
    # log from every warning.
    flat = log.replace("\n", "")
    undefined = sorted(
        set(re.findall(r"(?:Reference|Citation) [`']([^']{0,300})' on page \S+ undefined", flat))
    )
    if not undefined and re.search(r"There were undefined (?:references|citations)", flat):
        undefined = ["not named in the build output: see the log"]
    overfull = []
    for m in re.finditer(
        r"Overfull \\[hv]box \((\d+(?:\.\d*)?)pt too (?:wide|high)\)([^\n]*)", log
    ):
        where = re.search(r"at lines? ([\d-]+)", m.group(2))
        if float(m.group(1)) > 10.0:
            overfull.append(f"{m.group(1)}pt at lines {where.group(1) if where else '?'}")
    # TeX names the file it wrote last of all, so the record is the last of its kind; it
    # is read from there alone, with the line breaks of a long file name removed.  A name
    # with a space is quoted and may itself hold ``.pdf (2 pages)``: it ends at its quote.
    start = log.rfind("Output written on ")
    record = log[start : start + 512].replace("\n", "") if start >= 0 else ""
    written = re.match(
        r'Output written on (?:"([^"]+)"|([^\s"]\S*)) \((\d+) pages?, (\d+) bytes\)\.', record
    )
    name = (written[1] or written[2]) if written else ""
    ours = name.endswith(".pdf")
    if written and ours and pdf is not None:
        try:
            ours = os.path.normpath(pdf.parent / name) == os.path.normpath(pdf) and (
                pdf.stat().st_size == int(written[4])
            )
        except OSError:
            ours = False
    return errors, undefined, overfull, written[3] if written and ours else "?"


_FLOAT_LABEL = re.compile(
    r"\\newlabel\{((?:fig|tab|figure|table|alg|lst)[^}]*)\}\{\{([^{}]*)\}\{([^{}]+)\}"
)
"""A ``\\newlabel{fig:x}{{1}{3}...}`` line of the ``.aux``: label, number, page."""


def float_pages(aux_path: Path) -> list[str]:
    """Return ``label: number N on page P`` for every figure, table, algorithm or listing label.

    Args:
        aux_path: The ``.aux`` file of the built paper.
    """
    return [
        f"{label}: number {number} on page {page}"
        for label, number, page in _FLOAT_LABEL.findall(_read_text(aux_path) or "")
    ]


def last_page_fill(pdf_path: Path) -> str:
    """Return how full the last page is, as ``N%`` of the fullest page's text lines.

    ``"?"`` when pdftotext is not installed, cannot be run, fails or does not finish, and
    when no page has text; a last page without text after one with text is ``0%``.

    Args:
        pdf_path: The built PDF.
    """
    pdftotext = shutil.which("pdftotext")
    if not pdftotext or not pdf_path.is_file():
        return "?"
    try:
        out = run_capped(
            [pdftotext, "-layout", str(pdf_path), "-"], limit=_PASS_OUTPUT_BYTES, timeout=120
        )
    except OSError:
        return "?"
    if out.returncode or out.timed_out or out.truncated:
        return "?"
    # pdftotext ends every page with a form feed: only the field after the last is no page.
    pages = out.stdout.decode(errors="replace").removesuffix("\f").split("\f")
    counts = [sum(1 for line in page.splitlines() if line.strip()) for page in pages]
    return f"{100 * counts[-1] // max(counts)}%" if max(counts) else "?"


_BUILD_LOCK_SECONDS = 600
"""Seconds a build waits for another build in the same directory before it gives up."""


_FOLDER_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
"""How :func:`_build_lock` opens the output folder it locks."""

_FOLDER_LOCK_FILE = ".kiss-build.lock"
"""The file in the output folder that :func:`_build_lock` locks where the folder cannot be."""


@contextmanager
def _build_lock(directory: Path) -> Iterator[bool]:
    """Hold the lock that one build at a time holds on output *directory*.

    A build writes its files in place and its passes read each other's ``.aux``, ``.log``
    and ``.pdf``: two tasks, two kiss processes or two installations with different
    KISS homes building the same document at once would mix them.  The lock is on the
    folder itself, so every process on the machine sees the same one and the folder
    gets no extra file.  Where folders cannot be locked, which holds for every process
    on the machine alike (Windows opens no folder, NFS locks none opened read-only),
    the lock is the file :data:`_FOLDER_LOCK_FILE` in the folder, whatever the KISS
    home.  A folder this process cannot open (no read permission) is no such case:
    another process may lock it, so the build fails instead of running unlocked.  The
    descriptor of the folder is a :class:`_Descriptor`: a Stop that cuts its release
    short leaves it to the object's collection, which closes it and so frees the folder.

    Yields:
        ``True`` while the lock is held.

    Raises:
        TimeoutError: On entry, when another build still held the lock after
            ``_BUILD_LOCK_SECONDS`` (:func:`_busy` is the report of that).
        OSError: On entry, when the folder cannot be opened, or its lock file
            created where folders cannot be locked.
    """
    folder: _Descriptor | None = None
    try:
        if os.name != "nt":
            folder = _Descriptor(directory, _FOLDER_FLAGS)
            try:
                locked = lock_exclusive(folder.fds[0], timeout=_BUILD_LOCK_SECONDS)
            except TimeoutError:
                raise
            except OSError:  # the file system locks no folder
                locked = False
            if locked:
                yield True
                return
        lock_file = directory / _FOLDER_LOCK_FILE
        with exclusive_file_lock(lock_file, timeout=_BUILD_LOCK_SECONDS, parents=False) as held:
            yield held
    finally:
        if folder is not None:
            folder.close()


_BUILD_PRODUCTS = (".aux", ".bcf", ".log", ".pdf", ".bbl", ".blg", ".dvi")
"""Suffixes of the files a build removes or its programs write beside the source."""


def _identity(path: Path) -> tuple[int, int, int, int] | None:
    """Return the inode, size, modification and change times of *path*; ``None`` without one."""
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _busy(directory: Path) -> str:
    """Return the report of a build that never got the build lock of *directory*."""
    return (
        f"not built: another build in {directory} was still running after "
        f"{_BUILD_LOCK_SECONDS} s; build again when it is done"
    )


def build_paper(tex_path: str, tex_bin: str = "") -> str:
    """Build a LaTeX paper (pdflatex, bibtex, pdflatex, pdflatex) and summarize the log.

    Args:
        tex_path: Path of the main ``.tex`` file; the build runs in its directory.
        tex_bin: Directory holding ``pdflatex`` and ``bibtex`` (default: ``PATH``,
            then the newest ``/usr/local/texlive/*/bin/*``).

    Returns:
        The exit status of each pass, then the errors, the undefined references
        and citations, and the overfull boxes over 10 pt with their line
        ranges, each marked ``PASS`` or ``FAIL``; then the page count, how
        full the last page is, the page of every figure, table, algorithm
        and listing label, and the PDF and log paths.  These numbers are
        the layout gate: rendering pages to images is only for the few
        pages this report makes you doubt.
    """
    path = Path(tex_path).expanduser().resolve()
    if not path.is_file():
        return f"no such file: {path}"
    cwd, stem = path.parent, path.stem
    if path.suffix.lower() in _BUILD_PRODUCTS:
        return (
            f"not built: {path} has the name of a file the build removes or writes "
            f"({stem}{path.suffix}); rename the source to {stem}.tex"
        )
    pdflatex = _find_tex_binary("pdflatex", tex_bin)
    if not pdflatex or not Path(pdflatex).is_file():
        return "pdflatex not found: install TeX Live or pass tex_bin"
    latex = [pdflatex, "-interaction=nonstopmode", "-file-line-error", path.name]
    pdf = cwd / f"{stem}.pdf"
    try:
        with _build_lock(cwd):
            # The source is looked at again once the lock is held: while the build waited
            # it may have gone, or its name come to lead to another file (one the
            # cleanup below would remove).  The .aux and .bcf an earlier build left go,
            # so its labels and its bibliography are never reported as this one's; one
            # that cannot go fails the build.  The PDF stays: a build that writes none
            # reports it as not written.
            if Path(tex_path).expanduser().resolve() != path:
                return f"not built: {tex_path} no longer leads to {path}; build again"
            source = _read_text(path)
            if source is None:
                return f"no such file: {path}"
            for suffix in (".aux", ".bcf"):
                try:
                    (cwd / f"{stem}{suffix}").unlink(missing_ok=True)
                except OSError as e:
                    return f"not built: the {stem}{suffix} of an earlier build stays: {e}"
            before = _identity(pdf)
            code, log = _run(latex, cwd)
            report = [_status("pdflatex 1", code)]
            report += _bibliography_pass(cwd, stem, source, tex_bin)
            for i in (2, 3):
                if code == _KILLED:
                    break  # a pass that hung or flooded the terminal would do so again
                before = _identity(pdf)
                code, log = _run(latex, cwd)
                report.append(_status(f"pdflatex {i}", code))
            # The PDF is this build's only when the last pass said it wrote one of that
            # name and size and the file changed during that pass: after a pass without
            # pages, with a fatal error or to another file an earlier build's PDF is
            # still there, and the record may be a line the document printed.
            errors, undefined, overfull, pages = _summarize_log(log, pdf)
            if _identity(pdf) == before:
                pages = "?"
            report += _section("errors", errors, 0)
            report += _section("undefined references or citations", undefined, 0)
            report += _section("overfull boxes over 10pt", overfull, 0)
            written = pages != "?"
            report.append(f"pages: {pages}")
            report.append(f"last page fill: {last_page_fill(pdf) if written else '?'}")
            report += _section(
                "floats (label: number on page)", float_pages(cwd / f"{stem}.aux"), -1
            )
            report.append(f"pdf: {pdf}" if written else "pdf: not written FAIL")
            report.append(f"log: {cwd / f'{stem}.log'}")
            return "\n".join(report)
    except TimeoutError:
        return _busy(cwd)
    except OSError as e:  # the lock file of a folder gone or not writable, a failed pass
        return f"not built: {e}"


DISPATCH_TIMEOUT_SECONDS = 21600
"""Seconds a ``run_agent`` call waits for a ``/write_paper`` run: six hours."""

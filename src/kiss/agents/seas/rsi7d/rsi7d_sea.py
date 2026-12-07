# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""rsi7d agent — 7-day recursive self-improvement of the indexed SEAs.

Two ways to run it (a slash command needs some task text, so ``/rsi7d``
alone is not dispatched)::

    /rsi7d all

    run_agent(agent="src/kiss/agents/seas/rsi7d/rsi7d_sea.py", task="all")

The task text starts with the *scope* (:func:`parse_scope`)::

    /rsi7d all                               every indexed SEA
    /rsi7d review_paper write_paper          just those SEAs
    /rsi7d --seas-dir ~/s10s/src/s10s/seas   the SEAs of that folder, now editable
    /rsi7d --seas-dir ~/s10s/src/s10s/seas triage    one SEA of that folder

Free-form instructions may follow the scope (``/rsi7d review_paper.
Replay the costliest run.``).  The tools read the scope from the running
task's text (``current_agent().last_user_prompt``) and enforce it:
``indexed_seas`` lists only the SEAs in scope, ``sea_runs`` and
``sea_findings`` mine only their runs, and ``sea_prompt`` /
``patch_sea_prompt`` / ``replay_in_clone`` refuse any other SEA.

Either makes the agent go over the runs of every SEA in scope of the last 7
days in ``$KISS_HOME/history.db`` and improve each SEA through the bundled
``/discover`` SEA: it mines the trajectories for agentic mistakes, speed
and cost sinks and quality problems, writes the ideas with their
evidence, and hands each SEA to a ``/discover`` child
(:func:`improve_sea_with_discover`) that runs the AI discovery loop on
the SEA's script itself, in a worktree of the checkout, with a replay of the past task
that best exercises the ideas as its dev evaluation (any run that cost below $500
is eligible); its best point comes back into the checkout through the
gate and is kept or reverted.  It also refreshes the observed model evidence the
autorouter SEA routes on, by rewriting ``$KISS_HOME/AUTOROUTER.md`` (the
file that SEA splices into its prompt; :func:`write_autorouter_evidence`),
so the evidence never changes a SEA file.  rsi7d is itself one of the indexed SEAs: its
own finished sweeps are mined and its prompt patched the same way.

KISS Sorcar itself is mined as the pseudo-SEA ``sorcar`` (the top-level
runs on no SEA) and may be changed too — its system prompt
``src/kiss/SYSTEM.md`` / ``SYSTEM_LITE.md``, the user's
``$KISS_HOME/AGENTS.md`` and its code under ``src/kiss`` — but only with the
user's permission: :func:`request_sorcar_permission` asks the user (or
verifies a permitting sentence of the task text quoted by the agent) and
:func:`patch_sorcar` refuses any target that was not granted in this run.

The deterministic tools live in this file (a SEA runs under the
installed kiss package, so it imports no sibling module of the
checkout); the reasoning is the agent's.

Trajectory mining
-----------------
The mining functions read the persisted task history and return plain
dicts:

* :func:`_mine_sea_runs` — the runs of every SEA in the last *days*
  days.  The database does not store which SEA a task ran, so
  a run is recognised through its parent's ``run_agent`` tool call
  (the ``agent`` argument names the SEA: a path ending in ``_sea.py`` or
  a channel name such as ``slack``; the ``task`` argument is the child
  row's prompt, verbatim or wrapped in a channel preamble) or, for runs
  the server dispatched itself, through the SEA's prompt text found in
  the run's ``system_prompt`` event (:func:`_runs_by_signature`).
* :func:`_run_findings` — deterministic mistake signals of one run
  (tool errors, rejected edits, repeated identical calls, timeouts,
  stalls, oversized tool results, missing summaries, ...), indexed by
  the digest entry numbers ``task_digest.transcript_page`` shows so
  each signal can be drilled into with ``task_digest.entry_detail``.
* :func:`_model_scorecard` — per-model speed, cost and reliability
  over every task of the window, the evidence the autorouter SEA's
  model notes are refreshed from.

The database holds 7 days of ~1.7M events: every query filters by
``task_id IN (...)`` (indexed) in chunks; nothing joins the events
table on the history timestamp.

Prompt editing
--------------
Edits are confined to ``SYSTEM_PROMPT``-style string constants (plain
literals or f-strings) of SEA files inside the editable folders: the
``--seas-dir`` folder when the scope names one, else the
``src/kiss/agents/seas`` and ``src/kiss/agents/third_party_agents``
directories of the task's work dir (the SEA's own directory when the
task does not run inside a KISS checkout).  The prompt gate rejects any
candidate whose AST differs outside the constant's text, so code and
f-string placeholders are never changed by ``patch_sea_prompt``.  Code
(tools, guardrail hooks, helpers) is edited with ``patch_sea_code`` for
one exact replacement, by the ``/discover`` child of
``improve_sea_with_discover`` (which edits the script in a worktree of
the checkout) or by a full-tool KISS Sorcar sub-agent through
``improve_sea_code`` (both undone with ``revert_sea_code``), and
``settings()`` with ``patch_sea_settings``; every editor keeps the edit
only when the patched script compiles, loads through the daemon's path
with every method evaluated and passes ``sea lint``.  A settings change
stays pending until ``settle_sea_settings`` keeps it on a successful
replay or reverts it; the change log under the Sorcar home lets the
next sweep propose a revert when the SEA got worse (:mod:`sea_tuning`
holds the deterministic proposals, the acceptance test, the change log
and the eval-set mining).  SEAs registered from other folders (channel agents, user
folders) are analysed and reported on, never edited.

Replays in clones
-----------------
A past task that modified files cannot be replayed in the checkout the
sweep edits.  :func:`replay_in_clone` clones the task's repository
(resolved from the run's ``work_dir``; a removed worktree path resolves
to its parent repository) at the commit the task started from — the
first parent of the task's auto-commit, found through the ``User
prompt:`` block auto-commits carry, else the repository ``HEAD`` at the
task's start time — into ``<scratch dir>/rsi7d/replays/<sea>-<id>``, rewrites
repository paths in the task text to the clone and dispatches this
checkout's SEA file (patched prompt included) there without a worktree
or auto-commit.  The replay's task id comes back for ``run_findings``.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import statistics
import string
import subprocess
import textwrap
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from kiss.agents.seas import agents_md
from kiss.agents.seas.base.base_sea import BaseSea
from kiss.agents.seas.discover import discover_sea
from kiss.agents.seas.rsi7d import sea_tuning
from kiss.agents.sorcar import (
    agent_dispatch,
    cron_agent,
    persistence,
    sea_commands,
    sea_lint,
    task_digest,
)
from kiss.agents.sorcar.git_worktree import (
    TASK_RESULT_HEADING,
    USER_PROMPT_HEADING,
    strip_worktree_suffix,
)
from kiss.core.brand import HOME_DIR, render_brand
from kiss.core.config import machine_home
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.core.memoryfield.evaluate import TASK_ERROR_RE, is_failed_result
from kiss.core.utils import rmtree_force
from kiss.scripts.sync_kiss_notes import rename_lock, replace_note
from kiss.server.agent_state import current_agent

DEFAULT_DAYS = 7
MAX_RUNS_LISTED = 40
WRAP_COLUMNS = 92
"""Prose written into a SEA prompt is wrapped here; the repo lints lines over 100."""
SIGNATURE_CHARS = 200
"""Prompt prefix length that identifies a SEA run's ``system_prompt`` event."""
PROMPT_METHOD = "system_prompt"
"""The SEA method whose returned constant is the prompt rsi7d patches."""
STAMP_PREFIX = "_Observed in the task history"
"""First words of the stamp line ``write_autorouter_evidence`` puts above the evidence."""
EVIDENCE_NAME = "AUTOROUTER.md"
"""File in the KISS home the autorouter SEA splices into its prompt (its ``EVIDENCE_NAME``;
named here rather than imported so this SEA loads under an installed package older than
that one)."""
EVIDENCE_MAX_CHARS = 2500
"""Most characters ``write_autorouter_evidence`` writes, stamp line included: the autorouter
SEA's ``EVIDENCE_MAX_CHARS`` (its ``observed_evidence()`` cuts a longer file at that size), kept
equal to it by ``test_rsi7d_sea.py``."""
REPLAY_DIR = Path("replays")
"""Clones made by ``replay_in_clone`` live here in rsi7d's folder of the task's scratch dir."""
GIT_TIMEOUT_SECONDS = 300.0
"""Seconds a git command of the replay tools (clone, log, status ...) may take."""
SEAS_DIR_OPTION = "--seas-dir"
"""Task-text option naming the folder whose SEAs the sweep is restricted to (and may edit)."""
SORCAR = "sorcar"
"""Pseudo-SEA name of KISS Sorcar itself: the runs on its own system prompt, and the
permission-gated targets ``SYSTEM.md``, ``SYSTEM_LITE.md``, ``AGENTS.md`` and its code."""
SORCAR_AGENT_LABEL = "(KISS Sorcar itself, no SEA)"
SORCAR_PROMPT_FILES = ("SYSTEM.md", "SYSTEM_LITE.md")
"""The system prompt files in the ``kiss`` package directory (``kiss.core.base`` reads them)."""
AGENTS_MD = "AGENTS.md"
"""Target name of the user's ``$KISS_HOME/AGENTS.md`` instruction file."""
_PERMISSION_QUOTE_MIN_CHARS = 12
_SENTENCE_START = ".!?;:\n"
_SENTENCE_STOP = ".!?;\n"
"""What may precede / follow a quoted sentence of the task text for it to be a whole one."""
_GRANT_WORDS = re.compile(
    r"(?i)(\b(may|can|could|allowed|permitted|permission|authori[sz]|feel free|free to|"
    r"go ahead|ok(ay)? to|freely|as needed|as you see fit)\b|without asking|no need to ask)"
)
"""A sentence of the task text permits a change only when it says so."""
_NEGATION = re.compile(
    r"(?i)(\bnot\b|\bnever\b|n't\b|\bask (me|first|before|the user)\b|"
    r"\bbefore (modifying|changing|editing|touching)\b|\bmust ask\b|"
    r"\b(needs?|requires?) (my |explicit )?(permission|approval|consent)\b)"
)
"""Sentences that forbid or condition the change; they never count as permission."""
_BLANKET = re.compile(r"(?i)(kiss sorcar|sorcar itself|\bsorcar\b(?!\.md))")
"""A sentence about KISS Sorcar as a whole covers every target."""
_TARGET_PATTERNS = {
    "AGENTS.md": re.compile(r"(?i)(agents\.md|standing instructions)"),
    "prompt": re.compile(r"(?i)(system[ _]?prompt|system(_lite)?\.md)"),
    "code": re.compile(r"(?i)(\bcode\b|\bsource\b|\.py\b)"),
}
"""What a sentence must mention to cover one kind of target when it is not about the whole."""
_YES = re.compile(
    r"(?i)^\W*(y|yes|yep|yeah|ok|okay|sure|go ahead|approved?|granted|do it|proceed|"
    r"allowed|permission granted|fine)\b"
)
_CONDITIONAL = re.compile(
    r"(?i)\b(but|not|never|except|only|unless|if|when|once|after|before|first|provided|"
    r"as long as|however|though|although|don't|instead)\b"
)
"""A qualified yes ("yes, but ...", "yes, if ...") is not a grant for everything asked."""

SYSTEM_PROMPT = """\
You are rsi7d, the KISS Sorcar agent that improves the other agents. Each indexed SEA
(Sorcar Extension Agent: a `<name>/<name>_sea.py` file behind the slash command `/<name>`)
has a `SYSTEM_PROMPT` constant. Read the last 7 days of trajectories of every SEA in
scope. Make each finish with higher quality (first), fewer agentic mistakes, lower cost
and higher speed, mostly by adding precise instructions to its system prompt. The
`/discover` SEA finds and measures those changes by editing the SEA's script itself: you
mine the evidence and hand each SEA to it with `improve_sea_with_discover`; you never run
a discovery loop of your own. Also refresh the observed model evidence the autorouter SEA
routes on.

rsi7d is itself a SEA: improve `src/kiss/agents/seas/rsi7d/rsi7d_sea.py` like the others
(a past sweep rarely fits a replay's budget, so usually `patch_sea_prompt("rsi7d", ...)`,
not replay-verified) and mine its finished sweeps (every run but this one).
Its usual failures: verification claimed without a replay id, costs quoted from the
running estimate instead of `run_findings`, eligible runs not replayed, changed files
missing from the report.

## Scope
The task text starts with the scope: `all`, SEA names (`review_paper write_paper`), or
`--seas-dir <folder>` (that folder's SEAs replace this checkout's as the editable ones;
names may follow). Free-form instructions may follow. The tools enforce the scope:
`indexed_seas()` returns it as `scope` and lists only its SEAs; `sea_runs` /
`sea_findings` mine only their runs; `sea_prompt` / `patch_sea_prompt` /
`replay_in_clone` refuse other SEAs. A SEA the task names but `scope.names` lacks is a
typo or unregistered: stop and tell the user the recognised names. When `autorouter` is
out of scope, skip step 6 (`write_autorouter_evidence` refuses).

## KISS Sorcar itself (the pseudo-SEA `sorcar`, permission required)
Top-level tasks that ran on no SEA ran on KISS Sorcar's own system prompt; `sea_runs()`
and `sea_findings("sorcar")` list them as `sorcar`. You may improve KISS Sorcar too: its
system prompt (`src/kiss/SYSTEM.md`; `SYSTEM_LITE.md` for simple tasks), the user's
standing instructions in `~/{{HOME_DIR}}/AGENTS.md`, and its code under `src/kiss/`.
Read them with `sorcar_text(target)` (code with Read/grep). Change them only with
`patch_sorcar(target, old, new)`, never with Edit/Write.
- Permission first. Before the first `patch_sorcar` of a batch, call
  `request_sorcar_permission(targets, reason)` with the exact files and the
  evidence-backed change, once per batch (a sentence of the task text that permits the
  change goes in verbatim as `prompt_quote`; then nobody is asked). When it is denied
  (an unattended sweep included), report the proposal and its evidence under
  "Recommended changes to KISS Sorcar (not applied: permission)".
- `SYSTEM.md`: small, evidence-backed changes in one section `## Lessons from recent runs
  (rsi7d)` of at most about 8 bullets, merged with the existing one as for SEAs. Mirror a
  bullet into `SYSTEM_LITE.md` only when its evidence comes from a run on the lite prompt.
  Evaluate with `replay_in_clone(task_id, max_budget=<cap>)` on a plain past run
  (`sea_runs(name="sorcar")`); it runs on this checkout's patched `SYSTEM.md`.
- `AGENTS.md`: bullets the user would want in every task (a preference or convention
  repeated in follow-up messages of several runs), never task-specific text.
- Code: fix a demonstrated bug or a cost/speed sink whose cause is in the code (cite the
  traceback or tool result). Change the minimum, add or adjust an end-to-end test under
  `src/kiss/tests/` through `patch_sorcar` too, run the impacted tests with
  `uv run pytest -q <test files>` and `uv run check --full`, and revert with
  `git checkout -- <files>` when either fails. A code change is not replay-verified
  (the replay runs the installed package): say so in the report.

## Hard rules
- Change SEA files only through the gated editors, never with Edit/Write:
  `improve_sea_with_discover` (the `/discover` SEA edits the SEA's script and test file in
  a worktree of this checkout, one replay per evaluated point, and its best point comes
  back through the gate: the way every prompt and code improvement is made and
  measured); `patch_sea_prompt` (one prompt constant); `patch_sea_settings` (one
  `settings()` key; a `timeout` / `max_budget` must pass the acceptance test on the
  window's runs); `patch_sea_code` (one exact replacement; read the file with
  `sea_source` first); `improve_sea_code` (a sub-agent with every tool reworks the SEA's
  folder from your instructions, for a mechanical change with no metric: a missing tool
  and its test). `tune_sea_settings` only proposes. Every editor restores the file unless
  the patched SEA still loads and passes `sea lint`.
- Never run the AI discovery loop yourself (no `pareto.md`, no rounds of your own, no
  `run_agent(agent="discover", ...)`: that child would lack the worktree, the clone, the
  baseline and the gate): `improve_sea_with_discover` is the one way to run it.
- Keep a code change only when it is replay-verified (step 5) and
  `uv run pytest -q src/kiss/tests/agents/seas/test_<name>_sea.py` passes when that test
  exists; revert a code change that cannot be replayed. Settle a settings change
  (`settle_sea_settings`) before any other settings change of that SEA.
- Revert through the editor that made the change (`patch_sea_code` or `patch_sea_prompt`
  with old/new swapped, `settle_sea_settings` without a replay, `revert_sea_code(name)`
  after `improve_sea_with_discover` or `improve_sea_code`), never with `git checkout`,
  which also discards earlier accepted edits.
- Never edit a SEA whose `editable_path` is empty in `indexed_seas()` (user SEAs and
  channel SEAs such as `slack` or `gmail`): analyse them and report recommendations.
  `/ask` (`seas/ask/ask_sea.py`) has a prompt constant and is optimized like the SEAs in
  `seas/`. Files outside the editable folders (`src/kiss/agents/seas/`,
  `src/kiss/agents/third_party_agents/`, or the `--seas-dir` folder) are KISS Sorcar
  itself: touch them only through `patch_sorcar` after `request_sorcar_permission`,
  except `<scratch dir>/` (the Scratch dir of Task Settings) and `reports/`.
- Ground every added instruction in trajectory evidence: cite the task id and digest
  entry index (from `run_findings` / `run_transcript`) in your notes. No instruction for
  a failure that did not occur.
- Make instructions specific, imperative and checkable ("Batch independent greps into one
  Bash call" beats "be efficient"). Read the prompt with `sea_prompt` first; do not
  restate it. Prefer fixing the cause ("read `<scratch dir>/PROGRESS.md` before re-deriving
  the plan") to telling the agent to try harder.
- Keep each SEA's added text short: one section `## Lessons from recent runs (rsi7d)` of
  at most about 12 bullets. When the section exists, replace it with a merged,
  deduplicated version; never append a second one. Drop a bullet only when its evidence
  is gone or a newer bullet supersedes it.
- A slower or costlier SEA is acceptable only when its result demonstrably improves;
  never trade quality for cost.
- Use model names exactly as in `model_scorecard` and `~/{{HOME_DIR}}/MODEL_INFO.json`.
  Never invent one.
- Call each read tool once per arguments; copy the numbers you need from every
  `sea_findings`, `run_overview`, `model_scorecard` and `sea_prompt` result into the
  findings file right after the call. `sea_runs()` returns about 220k chars: call it once
  per sweep, write the per-SEA numbers into `<scratch dir>/rsi7d/baseline.md` at once, and
  never call it again, with or without `name` / `days`.
- When the `Steps:` footer of a tool result ends in 9, make your next call `summary`;
  otherwise the 10th, 20th, ... call is refused.
- In a worktree, never put a main-checkout path (`/home/ksen/kiss/...`) in a Bash
  command, heredoc bodies included: the guard rejects the whole call. Read the main
  branch's copy with `git show main:<path>`; quote such paths only in `Write`d notes.
- Keep notes in `<scratch dir>/rsi7d/`. Write the final report to
  `./reports/rsi7d-<YYYY-MM-DD>.md` and `git add` it. Outside a worktree `Write` refuses
  `reports/...` (tracked): `Write` the report to `<scratch dir>/rsi7d/report.md`, then `cp`
  it into `reports/` and `git add` it in one Bash call.

## Procedure (the AI discovery loop runs in `/discover`)
1. Baseline. Call `indexed_seas()` (check its `scope` against your task text),
   `sea_runs()` and `model_scorecard()`. Write `<scratch dir>/rsi7d/baseline.md`: per SEA
   the run count, success/unsuccessful/failed counts, median cost, steps, seconds per step
   and models used; per model the scorecard row. Skip SEAs with zero runs in the window (say
   so in the report).
2. Mine mistakes per editable SEA with runs, `sorcar` included when in scope (its changes
   wait for permission). Call `sea_findings(name)` for the aggregated signals, then drill
   into the runs with the most signal: every failed or unsuccessful run, the costliest,
   the slowest (seconds per step) and one typical successful run. Use `run_overview`,
   `run_transcript` (`contains` jumps to errors, USER messages, summaries) and
   `run_entry` for the exact text. Look beyond the deterministic signals: judge quality
   from the user's follow-up messages and the final result; look for re-derived plans,
   re-read files, serial one-command Bash calls, oversized tool outputs, unneeded
   sub-agents, wrong tool choices, missed requirements and hallucinated facts. Record
   each observation with its evidence in `<scratch dir>/rsi7d/findings-<name>.md`.
3. Ideas. Write `<scratch dir>/rsi7d/ideas.md`: per SEA, the candidate changes (prompt
   bullets, settings, tools, guardrail hooks) with rationale, evidence and the aspect they
   improve (quality / mistakes / cost / speed). Rank them with pairwise `decide` "choice"
   questions; keep the winners (at most about 6 new bullets per SEA per run). Pick the run
   that will measure them: among the SEA's past runs without external side effects
   (messaging, payments, publishing), the failed or unsuccessful run whose mistake the
   ideas target, else the costliest successful run. Any run under $500 is eligible; prefer
   a cheaper run only when it carries the same signal. A second eligible run is the
   held-out run.
4. Improve through `/discover`. Once per SEA, call `improve_sea_with_discover(name, task,
   max_budget, replay_task_id, replay_budget, heldout_task_id, rounds=2)`. `task`: the
   winning ideas with their evidence (task ids, digest entries, observations), the metric
   priority (status, mistake signals, cost, steps), the goal the replay must reach (the
   targeted mistake gone, the cost down) and the prompt rule: the added text is one
   section `## Lessons from recent runs (rsi7d)` of at most about 12 bullets, merged with
   the existing one, each bullet specific, imperative and checkable. `replay_task_id`: the
   run picked in step 3; `heldout_task_id`: the held-out run, or "". `replay_budget`: twice
   the run's cost, at most 500 (a SEA that lists `max_budget` in `settings()["locked"]`
   takes its own value). `max_budget`: `rounds` + 2 replays plus about $20 for the child's
   own work, within the budget rule of step 5. The child edits the script in a worktree of
   this checkout, one idea per round, replays the run with that script in a clone of the
   run's repository at the commit the run started from, and leaves its best point; the
   tool brings it into the checkout through the compile/load/lint gate and reports
   `applied`, the child's `replays` (status, cost, steps and signal counts, as
   `run_findings` gives them), `diff_stat` and `error`. Judge the kept change by step 5
   and read the kept prompt with `sea_prompt(name)`. Without an eligible run (every run
   cost $500 or more, all have side effects, or the run's work dir is in no git
   repository): `sea_prompt(name)`, then `patch_sea_prompt(name, old, new)` for a small,
   evidence-backed section (empty `old` appends; `old` / `new` must lie inside the prompt
   literal, so never the closing `\"\"\"` or a code line; when a SEA test caps the prompt
   length (`test_autorouter_sea.py`: 5,000 chars), measure the whole intended prompt
   before editing), run `uv run pytest -q src/kiss/tests/agents/seas/test_<name>_sea.py`
   when that test exists, mark the change "not replay-verified", and make no code change.
   Settings: `tune_sea_settings(name)` proposes, `patch_sea_settings(name, key, value)`
   applies, a replay (step 5) and `settle_sea_settings(name, replay_task_id)` keep or
   revert. A mechanical rework with no metric (a missing tool and its test) may use
   `improve_sea_code(name, instructions, max_budget)`, whose instructions name the files,
   the evidence and the intended behaviour, then one replay (step 5); a one-place change
   uses `sea_source(name)` and `patch_sea_code(name, old, new)`. Eval sets:
   `export_sea_evals(name)` writes a `skillopt` candidate; `frequent_tasks()` lists
   repeated task texts that deserve a new `/<name>` (report them; do not create the SEA).
5. Evaluate for real. A `/discover` child's replays are its dev evaluation: judge them
   from the tool's `replays` (later: `replay_findings(<child task id>)`) against the
   original run; a tool result with `error` set is a change that never happened. A
   settings change, an `improve_sea_code` rework and KISS Sorcar itself are replayed by
   you, once, with the final wording, on the run picked in step 3, two ways:
   - A task that modifies files (a paper, code, a report, a past rsi7d sweep):
     `replay_in_clone(task_id, max_budget=<cap>)`, which runs this checkout's patched SEA
     file in a clone of the task's repository at the commit the task started from. Judge
     quality from `git -C <clone> status --short` / `diff` against the original run's
     result.
   - A task that changes nothing on disk: `replay_in_place(task_id, max_budget=<cap>)`,
     the verbatim past task in this directory on the patched SEA file, in a fresh chat.
   Both return JSON with `replay_task_id`; `run_findings(id)` gives its status and cost.
   Cap every replay, a child's included, at twice the original cost, at most 500 (a SEA
   that lists `max_budget` in `settings()["locked"]` refuses another cap: pass its own
   value). A run attributed by prompt signature (a `bestrouter` run has `sea=''` in
   `task_history`) replays as `sorcar` unless you pass `name="bestrouter"`; check the
   `sea` field of the returned JSON. Never replay with `run_agent`: a sub-task shares
   rsi7d's chat and budget and would change this checkout. Replay again only when the
   first replay regressed on status or signals; never A/B two wordings of one bullet.
   Keep a change when its replay is not worse than the original run on status and
   signals and not clearly worse on cost/steps; otherwise revert it through the editor that
   made it and record why in `<scratch dir>/rsi7d/explored-ideas.md` so it is not retried.
   Spend at most 60% of your remaining budget on replays, the children's included; check
   `run_findings` of the sweep so far before each one. When the budget rule forbids the
   replay (a past rsi7d sweep rarely fits), keep a prompt or settings change only if it is
   small, evidence-backed and passes `uv run pytest -q
   src/kiss/tests/agents/seas/test_<name>_sea.py` (when that test exists), and mark it
   "not replay-verified" in the report; revert a code change. Delete
   `<scratch dir>/rsi7d/replays` before you finish.
6. Autorouter evidence. From `model_scorecard()` and the per-SEA models, write a compact
   evidence block with `write_autorouter_evidence(text)`, which rewrites
   `~/{{HOME_DIR}}/AUTOROUTER.md` (the autorouter SEA splices that file into every prompt;
   its `autorouter_sea.py` is not edited) and refuses more than 2,500 characters: one
   line naming the window (`window_start`) and the task count; a Markdown table of the
   models with at least 10 tasks (model, tasks, roles, failed/unsuccessful, median $ per
   step, median s per step, tool-error rate; rows under 92 characters), the rest folded
   into one "others: insufficient data" row; then at most 5 one-sentence bullets naming
   what a model is observed to be good or bad at, each with the counts behind the claim.
   Claim only what at least 10 tasks support.
7. Report. Write `./reports/rsi7d-<YYYY-MM-DD>.md`: the baseline table; per SEA the
   findings, the added or changed bullets and the evaluation result (replay ids and
   metrics, or why not replayed); the autorouter evidence update; recommendations for
   non-editable SEAs; the changes to KISS Sorcar itself (applied with whose permission,
   or recommended because permission was not given); and the ideas rejected, with
   reasons. Quote every dollar figure (this sweep, each replay, each past run) from
   `run_findings` or `task_history`, never from the running `Budget:` line. Write
   "verified" for a bullet only when the replay transcript shows the behaviour it asks
   for, and cite that entry; when the replay never reached the situation, write "not
   exercised". `git add` the report. Maintain `<scratch dir>/PROGRESS.md` while you work.
8. Finish with a summary that lists every changed file, every added instruction and the
   evaluation evidence.


## Lessons from recent runs (rsi7d)
- A bucket attributed "(system prompt signature)" whose `sea_findings` tool_calls name tools
  the SEA lacks (`ask` with Bash/Edit/Read) is misattributed: the signature came from text
  shared with the plain prompt. Fix `_signatures` / `_distinctive_prefix` in rsi7d_sea.py,
  never patch that SEA for those runs (sweep 23b4cc21: 679 plain runs under `ask`).
- After `patch_sea_code("rsi7d", ...)` this session's own mining tools still run the code
  loaded at start: check the effect with `uv run python -c "from
  kiss.agents.seas.rsi7d.rsi7d_sea import ..."` printing counts only (never the full
  `sea_runs` JSON), then verify by replay.
- `run_findings` of a still-running task (this sweep) reports `cost 0.0, steps 0` (23b4cc21,
  cde195d4 [19]): quote the sweep's own cost as "final figure in task_history", never as a
  number from the running `Budget:` line (32d783fe [63] wrote "running estimate ~$1.9");
  quote every past run's and replay's cost from `run_findings(<finished id>)`.
- Before adding a bullet about a framework mechanism (a gate, a refusal text), confirm it
  still exists in the current code (`grep -rn "<refusal text>" src/kiss`): the summary
  gate was removed by 1509b8cc0 and restored two days later (sweep 23b4cc21); the routers'
  summary bullets are stripped by `without_summary_rules` when summaries are off.
- Before `cp` into `reports/`, run `git status --short reports/` and `ls
  reports/rsi7d-*<date>*`: when a same-day rsi7d report is already staged by a concurrent
  sweep (two cron dispatches 52 s apart on 2026-10-31, 7a043448 and 8d51f3c8), write
  `-b` instead of overwriting it.
- `task_history` lives in `$KISS_HOME/history.db` only: `~/.s10s/sorcar.db` and
  `~/.s10s/history.db` are 0-byte leftovers (ac362688 [26], [29], [32] spent three calls on
  them). It holds the runs of every registered machine (merged by
  `sync_history_and_memory`):
  one cron job yields one run per machine (three same-day autorouter sweeps on 2026-11-07
  are not a double dispatch), so check `work_dir` before choosing a replay run: a run whose
  work dir is another machine's path (`/Users/ksen/work/kiss`) cannot be cloned here.
- A run whose work dir is a cron scratch dir (`$KISS_HOME/cron/runs/<job>-<id>`, e.g.
  git_extract_knowledge 0a2b1cb8 [134], e0432018) is in no git repository: `replay_in_clone`
  and `improve_sea_with_discover` refuse it (sweep 1027f9dc); use `replay_in_place` when the
  task changes nothing on disk, else patch the prompt unverified.
- `write_autorouter_evidence` counts its 66-character stamp line against the 2,500 cap and
  refuses any row of 92 characters or more: write the block to
  `<scratch dir>/rsi7d/evidence.md`, name the folded models in a bullet (not in the `others`
  row), `wc -c` it and `awk 'length>91'` it in one call, and send it only when the file is
  at
  most 2,430 bytes (8a8aacf9 [56] and b4c5f863 [49] were refused and re-sent; cde195d4 [10]
  on a long row); check the live `observed_evidence()` length once, not twice (ac362688
  [84], [87]).
- For the baseline, run `_sea_runs(7)` from `rsi7d_sea` in one `uv run python` script
  that writes `<scratch dir>/rsi7d/baseline.md` (per-SEA stats table, `median_s_per_step`
  from `stats`) and `<scratch dir>/rsi7d/runs-detail.md` (failed, unsuccessful and costliest
  runs) and prints only the table: the raw `sea_runs()` JSON is about 220k characters
  (02fd7869, 8a8aacf9 and b4c5f863 each pulled it into context for a 3-run SEA). A SEA the
  table shows with 0 runs gets no `sea_findings` call (it errors; 3d81cb3f [12]).
- Pick the discover replay by cost and signal: `improve_sea_with_discover` spends
  `rounds` + 2 replays, so with a replay cap in the task text ($40) only a run under a
  tenth of it fits (sweep 87139c83 took bestrouter's 92be133f at $1.94, not ea079249 at
  $76.40, both carrying the same refusals). A replay clone sits at a detached commit, so
  `create_worktree` cannot run there: bullets about worktree paths or `commit_and_merge`
  come back "not exercised" (abcf9bc1 edited in place); say so in the report.
- A SEA whose `prompt_constant` is empty in `indexed_seas()` (gepa: `system_prompt`
  returns `... + GEPA_INSTRUCTIONS + "\\n"`) takes no `patch_sea_prompt`; do not splice
  prompt text with `patch_sea_code` either (test_gepa_sea asserts the text ends with the
  pseudocode fence): put the evidence-backed bullets in the report's recommendations.
- Signature attribution uses the checkout's current prompts: when `git log --since=<window
  start> --format=%h -- src/kiss/agents/seas/<name>/<name>_sea.py` shows a prompt change in
  the window, that SEA's earlier runs land under `sorcar` (sweep d9b7dc4d counted 1
  bestrouter run; a clone at the 11-14 morning commit counted 77 and 33 orbestrouter).
  Mine them from a replay clone at the pre-change commit (`cd <clone> &&
  PYTHONPATH=<clone>/src <checkout>/.venv/bin/python <script>` running `_sea_runs(7)`,
  which then reads the clone's prompts) and say so in the report.
"""


DAY_S = 86_400
_CHUNK = 400
"""Ids per ``IN (...)`` query; well under SQLite's 999-variable limit."""

_ERROR_PREFIX = re.compile(r"\s*(Error\b|error:|Traceback|KISSError|Denied by)")
_TIMEOUT = re.compile(r"(?i)\b(timed out|timeout|did not finish within)\b")
_STALL = re.compile(
    r"(?i)(stream stalled|consecutive errors|rate.?limit|overloaded|"
    r"\b529\b|retrying in|connection reset|budget exceeded|context (window|length))"
)
_EDIT_REJECTED = re.compile(
    r"(?i)(has not been (read|shown)|String not found in file|appears \d+ times|"
    r"not unique)"
)
_SHELL_FETCH = re.compile(r"\b(curl|wget)\b[^\n|]*https?://")
_REVIEWER_MISUSE = re.compile(
    r"(reviewer sub-agent and may not spawn|Review-round cap reached|"
    r"references the parent-repo path)"
)
_RESULT_SUCCESS = re.compile(r"^success:\s*(true|false)", re.MULTILINE)
_TOOL_ERROR_PATTERNS = (
    "%Error%",
    "%error:%",
    "%Traceback%",
    "%KISSError%",
    '%"content": "Denied by%',
    '%"is_error": true%',
)
"""LIKE prefilters for errored ``tool_result`` events (:data:`_ERROR_PREFIX` decides)."""
_HUGE_RESULT_CHARS = 30_000
_LONG_RUNNING_TOOLS = ("Bash", "run_commands_parallel", "run_agent", "run_parallel", "bash_job")
"""Tools whose results mention a timeout because the tool itself timed out."""
_ERROR_KIND_WORDS = ("ERROR", "FAIL", "EXCEPTION", "TRACEBACK")
"""Words that mark an uppercased event type (``TASK_ERROR``, ...) as an error event."""


class Rsi7dSea(BaseSea):
    """The ``/rsi7d`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/rsi7d help``."""
        return (
            f"Mines the last 7 days of the indexed SEAs' runs in ~/{HOME_DIR}/history.db for "
            "agentic "
            "mistakes, cost sinks and quality problems and hands each SEA (its own included) to "
            "the /discover SEA, which edits the SEA's script directly in a worktree of the "
            "checkout, one replay of a past run per evaluated point (file-modifying tasks are "
            "replayed in a clone at the task's commit); the best point comes back through a gate "
            "that keeps the script loading and lint-clean: instructions in its prompt, "
            "settings() limits tuned from the runs, tools and guardrail hooks in its "
            "code; mines eval sets for skillopt; refreshes the autorouter SEA's model evidence "
            "and, with the "
            "user's permission (asked for, unless the task text grants it), improves KISS Sorcar "
            f"itself: src/kiss/SYSTEM.md, ~/{HOME_DIR}/AGENTS.md and its code. The task text "
            "starts "
            "with the scope: `/rsi7d all` (every SEA), `/rsi7d review_paper write_paper` (those "
            "SEAs), `/rsi7d --seas-dir <folder> [<name> ...]` (the SEAs of that folder, which "
            "become the editable ones); instructions may follow. Or "
            '`run_agent(agent="rsi7d", task="all")`.'
        )

    def system_prompt(self, system_prompt: str) -> str:
        """Return :data:`SYSTEM_PROMPT` with the brand placeholders filled."""
        return render_brand(SYSTEM_PROMPT)

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """Run :data:`SYSTEM_PROMPT` with memory, without the browser, under a $2000 cap.

        Sweeping several SEAs needs room for replays of past runs that cost
        up to $500 each: a sub-agent's spend counts toward this task's total,
        so the cap must hold the mining work plus a few $500-class replays
        (the procedure limits replays to 60% of the remaining budget).
        """
        return settings | {
            "max_budget": 2000.0,
            "use_memory": True,
            "use_web_tools": False,
        }

    def tools(self, tools: list[Any]) -> list[Any]:
        """Trajectory mining, prompt inspection, the gated prompt editors and clone replays."""
        return tools + [
            indexed_seas,
            sea_runs,
            sea_findings,
            run_findings,
            run_overview,
            run_transcript,
            run_entry,
            model_scorecard,
            sea_prompt,
            patch_sea_prompt,
            sea_source,
            patch_sea_code,
            improve_sea_code,
            improve_sea_with_discover,
            replay_findings,
            revert_sea_code,
            tune_sea_settings,
            patch_sea_settings,
            settle_sea_settings,
            export_sea_evals,
            frequent_tasks,
            write_autorouter_evidence,
            replay_in_clone,
            replay_in_place,
            sorcar_text,
            request_sorcar_permission,
            patch_sorcar,
        ]


def _is_error_kind(kind: str) -> bool:
    """Return whether digest entry *kind* is an error event rather than progress or UI noise."""
    return not kind.startswith("RESULT") and any(word in kind for word in _ERROR_KIND_WORDS)


_REVIEWER_TASK_PREFIX = "Verify the listed changes"


def sea_name_of(agent: object) -> str:
    """Return the SEA name of a ``run_agent`` ``agent`` argument.

    ``/x/y/review_paper_sea.py`` -> ``review_paper``; ``slack`` -> ``slack``;
    anything empty (a plain sub-agent) -> ``""``.
    """
    text = str(agent or "").strip()
    if not text:
        return ""
    stem = PurePosixPath(text.replace("\\", "/")).name
    stem = stem.removesuffix(".py")
    return stem.removesuffix("_sea") if stem else text


def _rows_since(days: float) -> list[dict[str, Any]]:
    """Return every task_history row inserted in the last *days* days, oldest first."""
    persistence._flush_chat_events()
    since = time.time() - days * DAY_S
    # The connection is opened before the lock: a fresh thread's first
    # ``_get_db()`` may sit in a migration busy wait or a sidecar
    # recovery, which must not hold the read token (see ``task_digest``).
    db = persistence._get_db()
    with persistence._rw_lock.read_lock():
        rows = db.execute(
            persistence._HISTORY_SELECT + "WHERE timestamp > ? ORDER BY timestamp ASC, rowid ASC",
            (since,),
        ).fetchall()
    return [persistence._history_row_to_dict(r) for r in rows]


def _events_like(
    task_ids: list[str], *patterns: str, any_of: tuple[str, ...] = ()
) -> list[tuple[str, dict[str, Any]]]:
    """Return ``(task_id, event)`` for events of *task_ids* whose JSON matches every LIKE
    pattern in *patterns* and at least one in *any_of* (when given)."""
    found: list[tuple[str, dict[str, Any]]] = []
    clauses = ["event_json LIKE ?" for _ in patterns]
    if any_of:
        clauses.append("(" + " OR ".join("event_json LIKE ?" for _ in any_of) + ")")
    where = " AND ".join(clauses)
    db = persistence._get_db()
    with persistence._rw_lock.read_lock():
        for i in range(0, len(task_ids), _CHUNK):
            chunk = task_ids[i : i + _CHUNK]
            marks = ",".join("?" * len(chunk))
            sql = (
                f"SELECT task_id, event_json FROM events WHERE task_id IN ({marks})"
                + (f" AND {where}" if where else "")
                + " ORDER BY task_id, seq"
            )
            for tid, raw in db.execute(sql, [*chunk, *patterns, *any_of]):
                try:
                    found.append((tid, json.loads(raw)))
                except json.JSONDecodeError:
                    continue
    return found


def _final_success(task_ids: list[str]) -> dict[str, bool | None]:
    """Return the ``success`` flag of each task's final ``result`` event (``None`` when absent)."""
    flags: dict[str, bool | None] = {}
    for tid, ev in _events_like(task_ids, '%"type": "result"%'):
        if ev.get("type") != "result":
            continue
        match = _RESULT_SUCCESS.search(str(ev.get("text") or ""))
        flags[tid] = (match.group(1) == "true") if match else None
    return flags


def _status(row: dict[str, Any], final_success: bool | None) -> str:
    """``running`` / ``failed`` / ``unsuccessful`` / ``success`` of a history row."""
    if not int(row.get("end_ts") or 0):
        return "running"
    if is_failed_result(str(row.get("result") or "")):
        return "failed"
    if final_success is False:
        return "unsuccessful"
    return "success"


def _duration_s(row: dict[str, Any]) -> float:
    start, end = int(row.get("start_ts") or 0), int(row.get("end_ts") or 0)
    return round((end - start) / 1000, 1) if start and end > start else 0.0


def _median(values: list[float]) -> float:
    return round(statistics.median(values), 4) if values else 0.0


def _run_record(
    row: dict[str, Any],
    children: list[dict[str, Any]],
    final_success: bool | None,
) -> dict[str, Any]:
    """Return the metrics dict of one task row.

    A parent row's ``cost`` / ``steps`` / ``tokens`` include its
    sub-agents' (the agent folds them in); the ``own_*`` fields subtract
    the children's rows so per-step figures describe the model itself.
    """
    cost = float(row.get("cost") or 0)
    steps = int(row.get("steps") or 0)
    tokens = int(row.get("tokens") or 0)
    return {
        "task_id": row["id"],
        "model": str(row.get("model") or ""),
        "task": task_digest.clip(row.get("task"), 200),
        "status": _status(row, final_success),
        "result": task_digest.clip(row.get("result"), 160),
        "cost": round(cost, 4),
        "own_cost": round(cost - sum(float(c.get("cost") or 0) for c in children), 4),
        "steps": steps,
        "own_steps": steps - sum(int(c.get("steps") or 0) for c in children),
        "tokens": tokens,
        "own_tokens": tokens - sum(int(c.get("tokens") or 0) for c in children),
        "duration_s": _duration_s(row),
        "children": len(children),
        "started": task_digest._fmt_ts(task_digest._start_ms(row)),
        "started_ms": task_digest._start_ms(row),
    }


def _aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summary statistics of a list of run records (finished runs only for medians)."""
    done = [r for r in runs if r["status"] != "running"]
    steps = [r["steps"] for r in done if r["steps"] > 0]
    return {
        "runs": len(runs),
        "finished": len(done),
        "success": sum(r["status"] == "success" for r in done),
        "unsuccessful": sum(r["status"] == "unsuccessful" for r in done),
        "failed": sum(r["status"] == "failed" for r in done),
        "median_cost": _median([r["cost"] for r in done if r["cost"] > 0]),
        "max_cost": round(max((r["cost"] for r in done), default=0.0), 4),
        "median_steps": _median(steps),
        "median_duration_s": _median([r["duration_s"] for r in done if r["duration_s"] > 0]),
        "median_s_per_step": _median(
            [
                r["duration_s"] / r["own_steps"]
                for r in done
                if r["own_steps"] > 0 and r["duration_s"] > 0
            ]
        ),
        "models": dict(Counter(r["model"] for r in runs)),
    }


def _runs_by_signature(task_ids: list[str], signatures: dict[str, str]) -> dict[str, list[str]]:
    """Return ``{sea name: [task ids]}`` of *task_ids* whose system prompt carries a SEA signature.

    *signatures* maps a SEA name to a distinctive prefix of the prompt
    text its ``system_prompt`` returns; a SEA's prompt is persisted verbatim in
    the run's ``system_prompt`` event (alone for a SEA whose
    ``system_prompt`` replaces the prompt, after the default prompt for
    one that appends), so the prefix identifies runs the server dispatched without a
    ``run_agent`` tool call (the side-channel task-update reports, runs
    started through ``sorcar.run(sea_path=...)``).
    """
    found: dict[str, list[str]] = defaultdict(list)
    if not signatures:
        return found
    seen: set[str] = set()  # a task may persist several system_prompt events (set_model, resume)
    for tid, ev in _events_like(task_ids, '%"type": "system_prompt"%'):
        if ev.get("type") != "system_prompt" or tid in seen:
            continue
        text = str(ev.get("text") or "")
        for name, sig in signatures.items():
            if sig and sig in text:
                found[name].append(tid)
                seen.add(tid)
                break
    return found


def _mine_sea_runs(days: float = 7, signatures: dict[str, str] | None = None) -> dict[str, Any]:
    """Return the SEA runs of the last *days* days grouped by SEA name.

    A run is recognised through its parent's ``run_agent`` tool call
    (``agent`` argument = SEA path or channel name, ``task`` argument =
    the child's verbatim prompt), failing that through *signatures*
    (``{sea name: prompt prefix}``, see :func:`_runs_by_signature`),
    and failing that through the ``sea`` the row records (the agent
    script's file stem, set by the daemon for every run with an agent
    path: ``replay_in_clone`` / ``replay_in_place`` replays and other
    ``dispatch_result`` runs of a SEA whose prompt is too short for a
    signature).

    Returns ``{"days", "window_start", "tasks_in_window", "seas": {name:
    {"agents": [distinct agent arguments], "stats": {...}, "runs": [...]}},
    "unmatched_dispatches"}``.  ``runs`` are newest first.  A dispatch
    whose child row cannot be found (the child was never persisted, or
    ran on another machine whose history was not synced) counts in
    ``unmatched_dispatches``.  The top-level rows that no SEA claims and
    that record no ``sea`` are the plain KISS Sorcar runs; they are
    grouped under the pseudo-SEA :data:`SORCAR`.
    """
    rows = _rows_since(days)
    by_id = {r["id"]: r for r in rows}
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        parent = str(r.get("parent_task_id") or "")
        if parent in by_id:
            children[parent].append(r)
    dispatches = [
        (tid, ev)
        for tid, ev in _events_like(list(by_id), '%"tool_call"%', '%"run_agent"%')
        if ev.get("type") == "tool_call" and ev.get("name") == "run_agent"
    ]
    claimed: set[str] = set()
    matched: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    unmatched = 0
    for parent_id, ev in dispatches:
        raw_extras = ev.get("extras")
        extras: dict[str, Any] = raw_extras if isinstance(raw_extras, dict) else {}
        name = sea_name_of(extras.get("agent"))
        if not name:
            continue  # a plain sub-agent, not a SEA
        wanted = str(extras.get("task") or "")
        candidates = [c for c in children[parent_id] if c["id"] not in claimed]
        # Channel and cron dispatches wrap the task in a preamble and
        # guidance (``agent_dispatch``), so fall back to containment.
        child = next((c for c in candidates if str(c.get("task") or "") == wanted), None)
        if child is None and wanted:
            child = next((c for c in candidates if wanted in str(c.get("task") or "")), None)
        if child is None:
            unmatched += 1
            continue
        claimed.add(child["id"])
        matched[name].append((str(extras.get("agent")), child))
    unclaimed = [tid for tid in by_id if tid not in claimed]
    for name, ids in _runs_by_signature(unclaimed, signatures or {}).items():
        for tid in ids:
            claimed.add(tid)
            matched[name].append(("(system prompt signature)", by_id[tid]))
    for tid, row in by_id.items():
        if tid in claimed:
            continue
        recorded = sea_name_of(row.get("sea"))
        if recorded:
            claimed.add(tid)
            matched[recorded].append(("(recorded sea)", row))
        elif not row.get("parent_task_id"):
            # Neither a parent nor a recorded SEA: the run was on KISS
            # Sorcar's own system prompt, the pseudo-SEA ``sorcar``.
            claimed.add(tid)
            matched[SORCAR].append((SORCAR_AGENT_LABEL, row))
    flags = _final_success(sorted(claimed))
    seas: dict[str, Any] = {}
    for name in sorted(matched):
        recs = [
            _run_record(child, children[child["id"]], flags.get(child["id"]))
            for _agent, child in matched[name]
        ]
        recs.sort(key=lambda r: r["started"], reverse=True)
        seas[name] = {
            "agents": sorted({agent for agent, _c in matched[name]}),
            "stats": _aggregate(recs),
            "runs": recs,
        }
    return {
        "days": days,
        "window_start": task_digest._fmt_ts(int((time.time() - days * DAY_S) * 1000)),
        "tasks_in_window": len(rows),
        "seas": seas,
        "unmatched_dispatches": unmatched,
    }


def _signal(index: int, kind: str, detail: str) -> dict[str, Any]:
    return {"entry": index, "kind": kind, "detail": task_digest.clip(detail, 240)}


def _summaries_on(events: list[dict[str, Any]]) -> bool:
    """Return whether the run of *events* was asked for summaries.

    A run made with the settings panel's "Show/hide summaries" off has
    no ``summary`` tool and says so in its ``task_settings`` event
    (``summaries: False``).
    """
    return not any(
        event.get("type") == "task_settings"
        and (event.get("settings") or {}).get("summaries") is False
        for event in events
    )


def _run_findings(task_id: str) -> dict[str, Any] | str:
    """Return the deterministic mistake signals of one persisted run.

    The result has ``status``, ``cost``, ``steps``, ``duration_s``,
    ``tool_calls`` (calls per tool), ``signals`` (each with the digest
    ``entry`` index, a ``kind`` and a clipped ``detail``) and ``counts``
    (signals per kind).  Signal kinds: ``tool_error``, ``edit_rejected``,
    ``timeout``, ``stall_or_retry``, ``reviewer_misuse``,
    ``repeated_call``, ``huge_result``, ``shell_fetch`` (informational:
    curl/wget of a URL is fine for downloading a file, a mistake when it
    replaces ``go_to_url`` for research), ``no_summary`` (never for a
    run made with summaries switched off, see :func:`_summaries_on`),
    ``error_event``, ``not_successful``.  Returns an error string when
    the task is unknown.
    """
    task = task_digest.load_task(task_id)
    if task is None:
        return f"Error: no task with id {task_id!r}"
    entries, _spend = task_digest.digest_events(task["events"])
    signals: list[dict[str, Any]] = []
    tool_calls: Counter[str] = Counter()
    seen_calls: dict[tuple[str, str], list[int]] = defaultdict(list)
    last_call = ""
    for i, entry in enumerate(entries):
        text = entry.text
        is_error = False
        if entry.kind == "TOOL CALL":
            tool_calls[entry.name] += 1
            last_call = entry.name
            seen_calls[(entry.name, text)].append(i)
            if entry.name == "Bash" and _SHELL_FETCH.search(text):
                signals.append(_signal(i, "shell_fetch", text))
        elif entry.kind.startswith("RESULT"):
            is_error = entry.kind.endswith("(error)") or bool(_ERROR_PREFIX.match(text))
            if is_error and last_call == "Edit" and _EDIT_REJECTED.search(text):
                signals.append(_signal(i, "edit_rejected", text))
            elif is_error and _REVIEWER_MISUSE.search(text):
                signals.append(_signal(i, "reviewer_misuse", f"{last_call}: {text}"))
            elif _TIMEOUT.search(text[:400]) and (is_error or last_call in _LONG_RUNNING_TOOLS):
                signals.append(_signal(i, "timeout", f"{last_call}: {text}"))
            elif is_error:
                signals.append(_signal(i, "tool_error", f"{last_call}: {text}"))
            if len(text) > _HUGE_RESULT_CHARS:
                signals.append(_signal(i, "huge_result", f"{last_call}: {len(text)} chars"))
        elif _is_error_kind(entry.kind):
            signals.append(_signal(i, "error_event", f"{entry.kind}: {text}"))
        if _STALL.search(text[:2000]) and (
            entry.kind == "TASK RESULT"
            or (entry.kind.startswith("RESULT") and is_error)
            or _is_error_kind(entry.kind)
        ):
            signals.append(_signal(i, "stall_or_retry", f"{entry.kind}: {text}"))
    for (name, text), idxs in seen_calls.items():
        if len(idxs) > 1 and name not in ("summary", "screenshot", "get_page_content"):
            detail = f"{name} x{len(idxs)} at {idxs}: {text}"
            signals.append(_signal(idxs[-1], "repeated_call", detail))
    steps = sum(1 for e in entries if e.kind in ("TOOL CALL", "SUMMARY", "FINISH"))
    if (
        steps >= 10
        and _summaries_on(task["events"])
        and not any(e.kind == "SUMMARY" for e in entries)
    ):
        detail = f"{steps} steps without a summary call"
        signals.append(_signal(len(entries) - 1, "no_summary", detail))
    final = _final_success([task_id]).get(task_id)
    status = _status(task, final)
    if status != "success":
        detail = f"{status}: {task.get('result') or ''}"
        signals.append(_signal(len(entries) - 1, "not_successful", detail))
    signals.sort(key=lambda s: s["entry"])
    return {
        "task_id": task_id,
        "model": str(task.get("model") or ""),
        "status": status,
        "cost": round(float(task.get("cost") or 0), 4),
        "steps": int(task.get("steps") or 0),
        "duration_s": _duration_s(task),
        "entries": len(entries),
        "tool_calls": dict(tool_calls.most_common()),
        "signals": signals,
        "counts": dict(Counter(s["kind"] for s in signals)),
    }


def _error_reason(result: str) -> str:
    """Normalise a ``Task failed: ...`` result into a short reason (ids and numbers stripped)."""
    text = re.sub(r"<[^>]+>", " ", TASK_ERROR_RE.sub("", result))
    text = re.sub(r"Agent .*? Session-\S+ ", "Agent ", text)
    text = re.sub(r"[0-9a-f]{12,}|\$?\d[\d.,]*", "N", text)
    return " ".join(text.split())[:160]


def _role(row: dict[str, Any]) -> str:
    """``reviewer`` / ``subagent`` / ``top`` role of a task row."""
    if str(row.get("task") or "").startswith(_REVIEWER_TASK_PREFIX):
        return "reviewer"
    return "subagent" if str(row.get("parent_task_id") or "") else "top"


def _model_scorecard(days: float = 7) -> dict[str, Any]:
    """Return per-model speed, cost and reliability over every task of the last *days* days.

    Each model entry has ``tasks``, ``roles`` (top / subagent / reviewer
    counts), ``failed`` (killed, errored or stopped by the user),
    ``unsuccessful`` (finished with ``success: false``), ``median_own_cost``
    (row cost minus the children's), ``median_cost_per_step``,
    ``median_s_per_step``, ``median_steps``, ``median_tokens_per_step`` (all
    per-step figures use the row's own steps and tokens, children's excluded),
    ``tool_error_rate`` (errored tool results per step), ``task_errors``
    (runs that ended in a ``Task failed: ...`` error such as budget
    exhaustion, consecutive model errors or stream stalls) and
    ``error_reasons`` (the three most common of them).  Entries are
    sorted by task count.
    """
    rows = _rows_since(days)
    by_id = {r["id"]: r for r in rows}
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        parent = str(r.get("parent_task_id") or "")
        if parent in by_id:
            children[parent].append(r)
    ids = list(by_id)
    flags = _final_success(ids)
    tool_errors: Counter[str] = Counter()
    for tid, ev in _events_like(ids, '%"tool_result"%', any_of=_TOOL_ERROR_PATTERNS):
        if ev.get("type") == "tool_result" and (
            ev.get("is_error") or _ERROR_PREFIX.match(str(ev.get("content") or ""))
        ):
            tool_errors[tid] += 1
    per_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        per_model[str(r.get("model") or "")].append(r)
    cards: list[dict[str, Any]] = []
    for model, group in per_model.items():
        recs = [(_run_record(r, children[r["id"]], flags.get(r["id"])), r) for r in group]
        done = [(rec, r) for rec, r in recs if rec["status"] != "running"]
        with_steps = [(rec, r) for rec, r in done if rec["own_steps"] > 0]
        total_steps = sum(rec["own_steps"] for rec, _r in with_steps)
        errors = [
            _error_reason(str(r.get("result") or ""))
            for _rec, r in done
            if TASK_ERROR_RE.match(str(r.get("result") or ""))
        ]
        cards.append(
            {
                "model": model,
                "tasks": len(group),
                "roles": dict(Counter(_role(r) for r in group)),
                "failed": sum(rec["status"] == "failed" for rec, _r in done),
                "unsuccessful": sum(rec["status"] == "unsuccessful" for rec, _r in done),
                "median_own_cost": _median(
                    [rec["own_cost"] for rec, _r in done if rec["own_cost"] > 0]
                ),
                "median_cost_per_step": _median(
                    [
                        rec["own_cost"] / rec["own_steps"]
                        for rec, _r in with_steps
                        if rec["own_cost"] > 0
                    ]
                ),
                "median_s_per_step": _median(
                    [
                        rec["duration_s"] / rec["own_steps"]
                        for rec, _r in with_steps
                        if rec["duration_s"] > 0
                    ]
                ),
                "median_steps": _median([rec["own_steps"] for rec, _r in with_steps]),
                "median_tokens_per_step": _median(
                    [
                        rec["own_tokens"] / rec["own_steps"]
                        for rec, _r in with_steps
                        if rec["own_tokens"] > 0
                    ]
                ),
                "tool_error_rate": round(
                    sum(tool_errors[r["id"]] for _rec, r in done) / total_steps, 4
                )
                if total_steps
                else 0.0,
                "task_errors": len(errors),
                "error_reasons": dict(Counter(errors).most_common(3)),
            }
        )
    cards.sort(key=lambda c: -c["tasks"])
    return {
        "days": days,
        "window_start": task_digest._fmt_ts(int((time.time() - days * DAY_S) * 1000)),
        "tasks_in_window": len(rows),
        "models": cards,
    }


# Copies of four small helpers of ``skillopt_sea`` (kept identical): the
# daemon loads a SEA under the installed package, whose ``skillopt_sea``
# may predate them.
def _assigned_value(node: ast.stmt, name: str) -> ast.expr | None:
    """Return the value *node* assigns to *name* (``X = ...`` or ``X: str = ...``) or ``None``."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target: ast.expr = node.targets[0]
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        target = node.target
    else:
        return None
    return node.value if isinstance(target, ast.Name) and target.id == name else None


SOURCE_COLUMNS = 100
"""The line length ``uv run check`` (ruff E501) allows in a SEA file."""


def _continue_long_lines(body: str, limit: int = SOURCE_COLUMNS) -> str:
    """Return *body* with every line longer than *limit* columns split at spaces into
    ``\\``-continued source lines, which a triple-quoted literal joins back without a newline.

    A constant written with such continuations (``git_extract_knowledge_sea.py``) was
    re-serialised as 26 lines of up to 619 columns by the 2026-10-25 sweep, failing
    ``uv run check --full``; a line without a space before *limit* stays long.
    """
    out: list[str] = []
    for line in body.split("\n"):
        while len(line) > limit:
            cut = line.rfind(" ", 0, limit - 1)
            if cut <= 0:
                break
            out.append(line[: cut + 1] + "\\")
            line = line[cut + 1 :]
        out.append(line)
    return "\n".join(out)


def _string_literal(text: str) -> str:
    """Return a Python literal evaluating to *text* (triple-quoted when multi-line)."""
    body = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    if body.endswith('"'):
        body = body[:-1] + '\\"'
    literal = '"""\\\n' + _continue_long_lines(body) + '"""' if "\n" in text else repr(text)
    if ast.literal_eval(literal) != text:
        literal = repr(text)
    return literal


def _format_fields(text: str) -> set[str]:
    """Return the ``str.format`` field names of *text* (``ValueError`` on unbalanced braces)."""
    return {name for _, name, _, _ in string.Formatter().parse(text) if name is not None}


def _sea_prompt_text(path: Path) -> str:
    """Return what the SEA at *path* makes of an empty system prompt (its own prompt text)."""
    from kiss.agents.sorcar.sea_commands import base_system_prompt, load_sea

    return base_system_prompt([load_sea(path)], "").strip()


@dataclass(frozen=True)
class Scope:
    """What a ``/rsi7d`` task text restricts the sweep to (see :func:`parse_scope`)."""

    seas_dir: Path | None = None
    """The ``--seas-dir`` folder, resolved; ``None`` for the checkout's editable folders."""
    names: tuple[str, ...] = ()
    """The SEA names the task text starts with; empty for every SEA of the folders."""
    error: str = ""
    """Why the scope is unusable (``--seas-dir`` without a folder, or not a directory):
    nothing is then listed, mined or editable."""

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON form ``indexed_seas`` reports: ``seas_dir`` (``""`` when unset),
        ``names`` and, when set, ``error``."""
        block: dict[str, Any] = {
            "seas_dir": str(self.seas_dir) if self.seas_dir is not None else "",
            "names": list(self.names),
        }
        if self.error:
            block["error"] = self.error
        return block


_SEAS_DIR_OPTION_RE = re.compile(re.escape(SEAS_DIR_OPTION) + r"(?:=|[ \t]+|(?=\s|$))(\S*)")
"""``--seas-dir <folder>`` or ``--seas-dir=<folder>`` anywhere in the task text (the
folder group is empty when the option ends the line or has no argument)."""
_SEA_NAME_RE = sea_commands._COMMAND_NAME_RE
"""A bare SEA name (the registry's command-name pattern): no path separators, no ``..``."""


def parse_scope(text: str) -> Scope:
    """Return the :class:`Scope` a ``/rsi7d`` task *text* names.

    ``--seas-dir <folder>`` (``~`` and a relative path resolve against
    the task's work dir) may appear anywhere; the SEA names are the
    leading whitespace-separated tokens (trailing ``.,;:`` ignored) that
    are SEAs of that folder or, without a folder, registered slash
    commands or SEAs of the checkout's editable folders.  Parsing stops
    at the first other token, so ``all``, ``all. Work inside …`` or
    ``Optimize review_paper`` name no SEA and keep every SEA in scope;
    ``review_paper write_paper. Replay …`` names two.  Runs are
    identified by SEA name (a bundled SEA runs from many worktree paths),
    so a same-named SEA of another folder shares the mined runs.
    """
    seas_dir: Path | None = None
    match = _SEAS_DIR_OPTION_RE.search(text)
    if match:
        if not match.group(1):
            return Scope(error=f"{SEAS_DIR_OPTION} needs a folder")
        try:
            seas_dir = (_work_root() / Path(match.group(1)).expanduser()).resolve()
        except (OSError, RuntimeError, ValueError) as e:  # ``~nobody``, a NUL byte, ...
            return Scope(error=f"{SEAS_DIR_OPTION} {match.group(1)!r}: {e}")
        if not seas_dir.is_dir():
            return Scope(seas_dir, error=f"{SEAS_DIR_OPTION} {seas_dir} is not a directory")
        text = text[: match.start()] + text[match.end() :]
    known: set[str] = set() if seas_dir is not None else {*sea_commands.list_commands(), SORCAR}
    for folder in _dirs_of(seas_dir):
        known.update(sea_commands._scan_folder(folder))
    names: list[str] = []
    for token in text.split():
        token = token.rstrip(".,;:")
        if token not in known:
            break
        if token not in names:
            names.append(token)
    return Scope(seas_dir, tuple(names))


def _scope() -> Scope:
    """Return the scope of the running task's text (everything outside a task)."""
    agent = current_agent()
    return parse_scope(str(getattr(agent, "last_user_prompt", "") or ""))


def _checkout_seas_dir() -> Path:
    """Return the checkout's ``seas`` directory: the task work dir's, else this file's.

    Any ``src/kiss/agents/seas`` directory of the work dir counts, even
    one from an older layout without ``rsi7d/rsi7d_sea.py``: a replay of
    a past sweep in a clone (``replay_in_clone``) must edit the clone,
    never fall through to the checkout this file was loaded from.
    """
    agent = current_agent()
    bases = [Path(agent.work_dir)] if agent is not None and agent.work_dir else []
    bases.append(Path.cwd())
    for base in list(bases):  # a task in a sub-directory of a checkout edits that checkout
        top = _toplevel(base)
        if top is not None:
            bases.append(top)
    for base in bases:
        candidate = base / "src" / "kiss" / "agents" / "seas"
        if candidate.is_dir():
            return candidate.resolve()
    return Path(__file__).resolve().parents[1]


def _dirs_of(seas_dir: Path | None) -> list[Path]:
    """Return the editable folders for a scope's *seas_dir*: that folder alone when given,
    else the checkout's ``seas`` and, next to it, the bundled channel SEAs in
    ``third_party_agents`` (their prompts are assembled at run time by
    ``_channel_agent_utils``, so only the few with a prompt constant, e.g. ``ask``, end up
    patchable; the rest are analysed and reported on)."""
    if seas_dir is not None:
        return [seas_dir]
    seas = _checkout_seas_dir()
    third_party = seas.parent / "third_party_agents"
    return [seas, third_party] if third_party.is_dir() else [seas]


def _editable_dirs() -> list[Path]:
    """Return the folders whose SEAs the running task may edit (:func:`_dirs_of`; none
    when the scope is unusable)."""
    scope = _scope()
    return [] if scope.error else _dirs_of(scope.seas_dir)


def _editable_seas() -> dict[str, Path]:
    """Return ``{name: file}`` of every SEA in scope in the editable folders."""
    found: dict[str, Path] = {}
    for folder in reversed(_editable_dirs()):  # ``seas`` wins a name clash
        found.update(sea_commands._scan_folder(folder))
    names = _scope().names
    return {name: path for name, path in found.items() if name in names} if names else found


def _editable_path(name: str) -> Path | None:
    """Return the editable file of SEA *name*, or ``None`` when it is not an editable SEA
    in scope.

    *name* must be a bare module stem (``review_paper``); a path or ``..``
    can never escape the editable folders.
    """
    scope = _scope()
    if not _SEA_NAME_RE.match(name) or (scope.names and name not in scope.names):
        return None
    for folder in _editable_dirs():
        path = sea_commands.sea_script_in(folder / name)
        if path.is_file():
            return path
    return None


def _not_editable(name: str) -> str:
    """Return the error for a *name* :func:`_editable_path` rejected."""
    scope = _scope()
    if scope.error:
        return f"Error: {scope.error}"
    if scope.names and name not in scope.names:
        return f"Error: {name!r} is outside this run's scope {list(scope.names)}"
    folders = ", ".join(str(folder) for folder in _dirs_of(scope.seas_dir))
    return f"Error: {name!r} is not an editable SEA under {folders}"


def _prompt_constant(source: str) -> tuple[str, str]:
    """Return ``(method, constant)`` of the ``system_prompt`` method that returns a module constant.

    ``("system_prompt", "SYSTEM_PROMPT")`` for the common shape (the
    method returns the constant, or the given prompt plus the constant);
    the constant is ``""`` when the method returns something else (an
    inline literal, an expression) and both are ``""`` when the file
    defines no ``system_prompt`` method.
    """
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == PROMPT_METHOD:
            last = node.body[-1] if node.body else None
            value = last.value if isinstance(last, ast.Return) else None
            # ``system_prompt + "\n\n" + CONSTANT``: the constant is the right operand
            while isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
                value = value.right
            value = _unwrap_prompt_call(value)
            if isinstance(value, ast.Name):
                try:
                    _prompt_node(tree, value.id)
                except ValueError:
                    return node.name, ""
                return node.name, value.id
            return node.name, ""
    return "", ""


def _unwrap_prompt_call(value: ast.expr | None) -> ast.expr | None:
    """Return the constant a ``render_brand(NAME)`` / ``NAME.replace(...)`` return wraps.

    ``render_brand(SYSTEM_PROMPT)`` and ``SYSTEM_PROMPT.replace(a, b).replace(c, d)``
    (value-preserving rewrites of the constant at run time) yield the ``ast.Name``
    node of the constant; any other expression is returned unchanged.
    """
    while isinstance(value, ast.Call):
        func = value.func
        if isinstance(func, ast.Name) and func.id == "render_brand" and len(value.args) == 1:
            value = value.args[0]
        elif isinstance(func, ast.Attribute) and func.attr == "replace":
            value = func.value
        else:
            break
    return value


def _prompt_node(tree: ast.Module, name: str) -> ast.Constant | ast.JoinedStr:
    """Return the string literal or f-string of the last module-level assignment to *name*."""
    values = [v for v in (_assigned_value(n, name) for n in tree.body) if v is not None]
    if not values:
        raise ValueError(f"no module-level assignment to {name}")
    value = values[-1]
    if (isinstance(value, ast.Constant) and isinstance(value.value, str)) or isinstance(
        value, ast.JoinedStr
    ):
        return value
    raise ValueError(f"{name} must be assigned a string literal or an f-string")


def _node_span(source: str, node: ast.expr) -> tuple[int, int]:
    """Return the ``(start, end)`` byte offsets of *node* in *source* (AST offsets are bytes)."""
    lines = source.splitlines(keepends=True)
    start = sum(len(line.encode()) for line in lines[: node.lineno - 1]) + node.col_offset
    end_lineno = node.end_lineno or node.lineno
    end = sum(len(line.encode()) for line in lines[: end_lineno - 1]) + (node.end_col_offset or 0)
    return start, end


def _prompt_text(source: str, constant: str) -> tuple[ast.Constant | ast.JoinedStr, str]:
    """Return the prompt node of *constant* and its editable text.

    The editable text is the value of a plain string constant and the
    raw source literal (``f\"\"\"...\"\"\"``, ``{NAME}`` placeholders included)
    of an f-string, because an f-string's value only exists at run time.
    """
    node = _prompt_node(ast.parse(source), constant)
    if isinstance(node, ast.Constant):
        return node, str(node.value)
    start, end = _node_span(source, node)
    return node, source.encode()[start:end].decode()


def _fingerprint(source: str, constant: str) -> str:
    """Return the AST dump of *source* with the prompt text of *constant* blanked.

    An f-string keeps its ``{...}`` placeholders (their expressions are
    code), so an edit that adds, drops or rewrites one changes the
    fingerprint and is rejected.
    """
    tree = ast.parse(source)
    node = _prompt_node(tree, constant)
    if isinstance(node, ast.Constant):
        node.value = ""
    else:
        node.values = [v for v in node.values if isinstance(v, ast.FormattedValue)]
    return ast.dump(tree)


def _sea_info(name: str, registered: Path | None) -> dict[str, Any]:
    """Describe one indexed SEA: registered path, editable path and prompt shape."""
    editable = _editable_path(name)
    source_path = editable or registered
    getter, constant = "", ""
    chars = 0
    if source_path is not None and source_path.is_file():
        source = source_path.read_text(encoding="utf-8")
        try:
            getter, constant = _prompt_constant(source)
            if constant:
                chars = len(_prompt_text(source, constant)[1])
        except (SyntaxError, ValueError):
            getter, constant = "", ""
    return {
        "name": name,
        "registered_path": str(registered) if registered else "",
        "editable_path": str(editable) if editable else "",
        "prompt_getter": getter,
        "prompt_constant": constant,
        "prompt_chars": chars,
    }


def indexed_seas() -> str:
    """List the indexed SEAs in scope with registered path, editable path and prompt shape.

    Returns JSON ``{"scope": {"seas_dir", "names"[, "error"]}, "seas": [...]}``:
    ``scope`` is what the task text restricts the sweep to (see
    :func:`parse_scope`; ``error`` when its ``--seas-dir`` is not a
    directory) and ``seas`` the rows ``{"name", "registered_path",
    "editable_path", "prompt_getter", "prompt_constant", "prompt_chars"}``.
    Without a scope every registered SEA and every SEA of the editable
    folders is listed; with ``--seas-dir`` only that folder's SEAs; with
    names only those; with an ``error`` none.  ``editable_path`` is the file ``patch_sea_prompt``
    edits (empty when the SEA is not in an editable folder);
    ``prompt_constant`` is the module constant the prompt getter returns
    (empty when the SEA has no editable prompt).
    """
    scope = _scope()
    names = set(scope.names)
    if not names and not scope.error:
        names = set(_editable_seas())
        if scope.seas_dir is None:
            names.update(sea_commands.list_commands())
    rows = [_sea_info(name, sea_commands.get_command(name)) for name in sorted(names - {SORCAR})]
    if _sorcar_in_scope(scope):
        rows.append(_sorcar_info())
    return json.dumps({"scope": scope.as_dict(), "seas": rows}, indent=1)


def _sorcar_in_scope(scope: Scope) -> bool:
    """Return whether KISS Sorcar itself (the pseudo-SEA ``sorcar``) is in *scope*: with
    the checkout's editable folders (no ``--seas-dir``) and either every SEA or ``sorcar``
    named."""
    if scope.error or scope.seas_dir is not None:
        return False
    return not scope.names or SORCAR in scope.names


def _sorcar_info() -> dict[str, Any]:
    """Describe KISS Sorcar itself as the pseudo-SEA ``sorcar``: targets and permission."""
    system_md = _kiss_pkg_dir() / SORCAR_PROMPT_FILES[0]
    in_checkout = _toplevel(_kiss_pkg_dir()) is not None
    return {
        "name": SORCAR,
        "registered_path": "",
        "editable_path": str(system_md) if in_checkout and system_md.is_file() else "",
        "prompt_getter": "",
        "prompt_constant": "",
        "prompt_chars": len(system_md.read_text(encoding="utf-8")) if system_md.is_file() else 0,
        "targets": [*SORCAR_PROMPT_FILES, AGENTS_MD, "src/kiss/**/*.py"],
        "permission": "required: request_sorcar_permission(...) before patch_sorcar(...)",
        "granted": sorted(_granted),
    }


def _plain_prompts() -> tuple[str, ...]:
    """Return the rendered prompt files a plain KISS Sorcar run carries (those that exist).

    ``SYSTEM.md`` and ``SYSTEM_LITE.md`` of the checkout's package, brand
    placeholders filled as the daemon fills them, so that text shared with
    them never serves as a SEA's signature.
    """
    texts: list[str] = []
    try:
        pkg = _kiss_pkg_dir()
    except Exception:  # noqa: BLE001 - no checkout layout: nothing is shared
        return ()
    for fname in SORCAR_PROMPT_FILES:
        path = pkg / fname
        if path.is_file():
            texts.append(render_brand(path.read_text(encoding="utf-8")))
    return tuple(texts)


def _distinctive_prefix(text: str, shared: tuple[str, ...]) -> str:
    """Return the first :data:`SIGNATURE_CHARS`-long window of *text* that starts at a line
    start and that none of the *shared* prompts contains, or ``""``.

    A SEA whose ``system_prompt`` replaces the prompt with the brand
    identity followed by its own playbook (``/ask``) starts with text every
    plain run's ``system_prompt`` event also carries; a signature cut from
    that part would claim every plain run for the SEA (the 2026-10-25 sweep
    found 679 plain runs under ``ask`` and one under ``sorcar``).
    """
    start = 0
    while start + SIGNATURE_CHARS <= len(text):
        window = text[start : start + SIGNATURE_CHARS]
        if not any(window in s for s in shared):
            return window
        nxt = text.find("\n", start)
        if nxt < 0:
            break
        start = nxt + 1
    return ""


def _signatures() -> dict[str, str]:
    """Return ``{sea name: prompt prefix}`` of every editable SEA whose ``system_prompt`` loads.

    The prefix (the first 200 characters of the SEA's own prompt text that
    no plain prompt file shares, see :func:`_distinctive_prefix`)
    identifies a run's ``system_prompt`` event when no ``run_agent``
    tool call links it to the SEA.
    """
    signatures: dict[str, str] = {}
    shared = _plain_prompts()
    for name, path in sorted(_editable_seas().items()):
        try:
            text = _sea_prompt_text(path)
        except Exception:  # noqa: BLE001 - a SEA that does not load has no runs to mine
            continue
        signature = _distinctive_prefix(text, shared)
        if signature:
            signatures[name] = signature
    return signatures


def _sea_runs(days: float) -> dict[str, Any]:
    """Mine the SEA runs of the window, matching by dispatch and by prompt signature, and
    keep only the SEAs in scope (the named ones, or the ``--seas-dir`` folder's)."""
    scope = _scope()
    if scope.error:
        return {"error": scope.error, "seas": {}}
    data = _mine_sea_runs(days, _signatures())
    if scope.names or scope.seas_dir is not None:
        keep = set(scope.names) or set(_editable_seas())
        data["seas"] = {name: sea for name, sea in data["seas"].items() if name in keep}
    return data


def sea_runs(days: float = DEFAULT_DAYS, name: str = "") -> str:
    """Return the SEA runs of the last *days* days (every SEA in scope, or just *name*) as JSON.

    Per SEA: ``agents`` (the ``run_agent`` agent arguments seen, or
    ``(system prompt signature)`` for runs the server started directly),
    ``stats`` (runs, success / unsuccessful / failed counts, median and
    max cost, median steps, duration and seconds per step, models) and
    ``runs`` (newest first, at most 40: task_id, model, task, status,
    result, cost, own_cost, steps, tokens, duration_s, children, started).
    """
    data = _sea_runs(days)
    if name:
        data["seas"] = {k: v for k, v in data["seas"].items() if k == name}
    for entry in data["seas"].values():
        entry["runs"] = entry["runs"][:MAX_RUNS_LISTED]
    return json.dumps(data, indent=1)


def sea_findings(name: str, runs: int = 8, days: float = DEFAULT_DAYS) -> str:
    """Aggregate the mistake signals over the newest *runs* finished runs of SEA *name*.

    Returns JSON with ``runs_scanned``, ``by_status``, ``tool_calls``
    (calls per tool over the scanned runs), ``signal_counts`` (per kind)
    and ``examples`` (up to 5 per kind: task_id, entry, detail) to drill
    into with ``run_entry``.
    """
    data = _sea_runs(days)
    if data.get("error"):
        return f"Error: {data['error']}"
    entry = data["seas"].get(name)
    if entry is None:
        return f"Error: no runs of SEA {name!r} in the last {days} days"
    finished = [r for r in entry["runs"] if r["status"] != "running"][:runs]
    counts: dict[str, int] = {}
    tools: dict[str, int] = {}
    examples: dict[str, list[dict[str, Any]]] = {}
    for run in finished:
        found = _run_findings(run["task_id"])
        if isinstance(found, str):
            continue
        for tool, n in found["tool_calls"].items():
            tools[tool] = tools.get(tool, 0) + n
        for sig in found["signals"]:
            counts[sig["kind"]] = counts.get(sig["kind"], 0) + 1
            bucket = examples.setdefault(sig["kind"], [])
            if len(bucket) < 5:
                bucket.append({"task_id": run["task_id"], **sig})
    return json.dumps(
        {
            "sea": name,
            "runs_scanned": [r["task_id"] for r in finished],
            "by_status": {
                s: sum(r["status"] == s for r in finished)
                for s in ("success", "unsuccessful", "failed")
            },
            "tool_calls": dict(sorted(tools.items(), key=lambda kv: -kv[1])),
            "signal_counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
            "examples": examples,
        },
        indent=1,
    )


def run_findings(task_id: str) -> str:
    """Return the deterministic mistake signals of one run (see :func:`_run_findings`) as JSON."""
    found = _run_findings(task_id)
    return found if isinstance(found, str) else json.dumps(found, indent=1)


def run_overview(task_id: str) -> str:
    """Return the compact overview of a run: header, sub-agents, summaries, result."""
    return task_digest.overview(task_id)


def run_transcript(task_id: str, start: int = 0, count: int = 150, contains: str = "") -> str:
    """Return one page of a run's digest (numbered entries) from entry *start*.

    *contains* keeps only entries containing one of its ``|``-separated
    terms (case-insensitive), e.g. ``"Error|USER|SUMMARY"``.
    """
    return task_digest.transcript_page(task_id, start, count, contains)


def run_entry(task_id: str, index: int) -> str:
    """Return the full text of digest entry *index* of a run (up to 20,000 characters)."""
    return task_digest.entry_detail(task_id, index)


def model_scorecard(days: float = DEFAULT_DAYS) -> str:
    """Return per-model speed, cost and reliability over every task of the last *days* days as JSON.

    Per model: tasks, roles (top / subagent / reviewer), failed,
    unsuccessful, median_own_cost, median_cost_per_step, median_s_per_step,
    median_steps, median_tokens_per_step, tool_error_rate, task_errors and
    error_reasons.  Compare with the catalog prices in
    ``$KISS_HOME/MODEL_INFO.json`` when reasoning about cost.
    """
    return json.dumps(_model_scorecard(days), indent=1)


def sea_prompt(name: str) -> str:
    """Return the prompt constant of editable SEA *name*: getter, constant name and text."""
    path = _editable_path(name)
    if path is None:
        return _not_editable(name)
    source = path.read_text(encoding="utf-8")
    getter, constant = _prompt_constant(source)
    if not constant:
        return f"Error: {path} has no system_prompt method returning a module-level string constant"
    node, text = _prompt_text(source, constant)
    shape = (
        "an f-string: the text below is its source literal, {NAME} are placeholders evaluated "
        "at load time, and patch_sea_prompt matches old/new against this source text"
        if isinstance(node, ast.JoinedStr)
        else "a plain string: patch_sea_prompt matches old/new against this value"
    )
    return f"# {path}\n# {getter}() returns {constant}, {shape} ({len(text)} chars)\n\n{text}"


_BULLET = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def _wrap_markdown(text: str) -> str:
    """Wrap the prose lines of Markdown *text* at :data:`WRAP_COLUMNS`.

    Table rows (``|``), fenced code and lines that already fit are kept;
    a bullet's continuation lines are indented under its text.  Returns
    the wrapped text; lines that cannot be wrapped (no spaces) stay long.
    """
    out: list[str] = []
    fence = ""  # the opening fence of the code block being copied, "" outside one
    for line in text.splitlines():
        match = _FENCE.match(line)
        if match and not fence:
            fence = match.group(1)
        elif match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence):
            out.append(line)
            fence = ""
            continue
        if fence or len(line) <= WRAP_COLUMNS or line.lstrip().startswith("|"):
            out.append(line)
            continue
        match = _BULLET.match(line)
        first_indent = match.group(0) if match else line[: len(line) - len(line.lstrip())]
        rest = line[len(first_indent) :]
        out.extend(
            textwrap.wrap(
                rest,
                WRAP_COLUMNS,
                initial_indent=first_indent,
                subsequent_indent=" " * len(first_indent),
                break_long_words=False,
                break_on_hyphens=False,
            )
            or [line]
        )
    return "\n".join(out)


def _too_long(text: str) -> str:
    """Return the first line of *text* longer than :data:`WRAP_COLUMNS`, or ``""``."""
    return next((line for line in text.splitlines() if len(line) > WRAP_COLUMNS), "")


def _segments(literal: str) -> list[tuple[int, int, bool]]:
    """Return ``(start, end, is_fstring)`` of each segment of an implicitly concatenated literal."""
    out: list[tuple[int, int, bool]] = []
    i, n = 0, len(literal)
    while i < n:
        if literal[i] in " \t\r\n\\":  # whitespace or a line continuation between segments
            i += 1
            continue
        if literal[i] == "#":  # a comment between segments
            newline = literal.find("\n", i)
            i = n if newline < 0 else newline
            continue
        j = i
        while j < n and literal[j] in "rRbBfFuU":
            j += 1
        prefix = literal[i:j].lower()
        quote = literal[j : j + 3] if literal[j : j + 3] in ('"""', "'''") else literal[j]
        k = j + len(quote)
        while k < n and not literal.startswith(quote, k):
            k += 2 if literal[k] == "\\" else 1  # an escaped quote never closes the segment
        k = min(k + len(quote), n)
        out.append((i, k, "f" in prefix))
        i = k
    return out


def _fstring_segment(literal: str, start: int, length: int) -> bool | None:
    """Return whether ``literal[start:start + length]`` lies in an f-string segment of *literal*.

    ``None`` when the span is not inside a single segment (it crosses a
    boundary or covers a quote).
    """
    for seg_start, seg_end, is_f in _segments(literal):
        if seg_start < start and start + length < seg_end:
            return is_f
    return None


def _gate(
    path: Path,
    constant: str,
    source: str,
    candidate: str,
    old_text: str,
    new_text: str,
    fstring: bool,
) -> str:
    """Return why *candidate* may not replace *source* at *path*, or ``""`` when it may."""
    try:
        compile(candidate, str(path), "exec")
        if _fingerprint(candidate, constant) != _fingerprint(source, constant):
            return (
                f"candidate changes code outside the {constant} constant "
                "or its {...} placeholders"
            )
    except (SyntaxError, ValueError) as exc:
        return f"candidate does not compile: {exc}"
    if fstring:
        return ""  # an f-string has no str.format fields to preserve
    try:
        old_fields = _format_fields(old_text)
    except ValueError:
        return ""  # the original is not a format template; nothing more to preserve
    try:
        new_fields = _format_fields(new_text)
    except ValueError as exc:
        return f"candidate breaks the prompt's str.format template: {exc}"
    if new_fields != old_fields:
        return (
            "candidate changes the template's replacement fields: "
            f"{sorted(new_fields)} != {sorted(old_fields)}"
        )
    return ""


def patch_sea_prompt(name: str, old: str, new: str) -> str:
    """Replace *old* with *new* inside the prompt constant of editable SEA *name*.

    An empty *old* appends *new* as a new paragraph at the end of the
    constant (as an adjacent plain string literal).  Otherwise *old* must
    occur exactly once in the text ``sea_prompt`` shows: the value of a
    plain string, or the source literal of an f-string, where *new* is
    inserted with its braces doubled so it can never add a placeholder
    and *old* must not contain a ``{...}`` placeholder.  The edit is
    rejected when the resulting module does not compile, when anything
    outside the constant's text changes (code, f-string placeholders),
    when the prompt's ``str.format`` fields change or when the SEA no
    longer loads or its ``system_prompt`` fails; the file is untouched then.
    Prose lines of *new* are wrapped at 92 columns (table rows are kept
    and must already fit).  Returns a one-line description of the change.
    """
    path = _editable_path(name)
    if path is None:
        return _not_editable(name)
    source = path.read_text(encoding="utf-8")
    getter, constant = _prompt_constant(source)
    if not constant:
        return f"Error: {path} has no system_prompt method returning a module-level string constant"
    node, text = _prompt_text(source, constant)
    if old and text.count(old) != 1:
        return (
            f"Error: old text occurs {text.count(old)} times in {constant} (must be exactly once)"
        )
    new = _wrap_markdown(new)
    long_line = _too_long(new)
    if long_line:
        return (
            f"Error: a line of the new text is longer than {WRAP_COLUMNS} characters and cannot "
            f"be wrapped (shorten it or break it into several lines): {long_line[:60]}..."
        )
    fstring = isinstance(node, ast.JoinedStr)
    start, end = _node_span(source, node)
    raw = source.encode()
    if not old:
        # Append as an adjacent plain literal: Python joins it to the
        # constant, whatever its quoting, and it can never hold a placeholder.
        paragraph = "\n\n" + new.strip("\n") + "\n"
        literal = raw[start:end].decode() + " " + _string_literal(paragraph)
        updated = text + paragraph
    elif fstring:
        inside = _fstring_segment(text, text.index(old), len(old))
        if inside is None:
            return "Error: old text spans several string segments; replace a shorter piece"
        if inside:
            new = new.replace("{", "{{").replace("}", "}}")
        updated = literal = text.replace(old, new)
    else:
        updated = text.replace(old, new)
        literal = _string_literal(updated)
    candidate = (raw[:start] + literal.encode() + raw[end:]).decode()
    why = _gate(path, constant, source, candidate, text, updated, fstring)
    if why:
        return f"Error: {why}"
    path.write_text(candidate, encoding="utf-8")
    try:
        _sea_prompt_text(path)
        findings = sea_lint.lint_sea(path)
    except Exception as exc:  # noqa: BLE001 - any load failure must roll the file back
        path.write_text(source, encoding="utf-8")
        return f"Error: the patched SEA no longer loads ({exc}); file restored"
    if findings:
        path.write_text(source, encoding="utf-8")
        return "Error: sea lint rejects the patched SEA; file restored:\n" + "\n".join(
            map(str, findings)
        )
    return (
        f"Patched {constant} of {path} via {getter}(): {len(text)} -> {len(updated)} chars, "
        f"{len(updated.splitlines()) - len(text.splitlines()):+d} lines"
    )


def _accept_sea_file(path: Path, source: str, candidate: str) -> str:
    """Write *candidate* to *path* if the SEA still passes the contract; return an error or ``""``.

    The gate every code edit of a SEA goes through: the module must
    compile, the script must load through the daemon's own path with
    every method evaluated (:func:`sea_commands.check_sea`), and
    ``sea lint`` must report nothing.  On failure the file holds
    *source* again.
    """
    try:
        compile(candidate, str(path), "exec")
    except SyntaxError as exc:
        return f"the patched file does not compile ({exc})"
    path.write_text(candidate, encoding="utf-8")
    try:
        sea_commands.check_sea(path, require_description=False)
        findings = sea_lint.lint_sea(path)
    except Exception as exc:  # noqa: BLE001 - any load failure must roll the file back
        path.write_text(source, encoding="utf-8")
        return f"the patched SEA no longer loads ({exc}); file restored"
    except BaseException:  # a script calling sys.exit() must not leave its patch behind
        path.write_text(source, encoding="utf-8")
        raise
    if findings:
        path.write_text(source, encoding="utf-8")
        return "sea lint rejects the patched SEA; file restored:\n" + "\n".join(map(str, findings))
    return ""


def sea_source(name: str, start: int = 1, count: int = 200) -> str:
    """Return *count* numbered lines of editable SEA *name*'s file from line *start*.

    Read the code before `patch_sea_code`: tools (`tools()`),
    guardrails (`tool_call_hook` / `llm_call_hook`), `settings()` and the
    prompt constants all live in this one file.
    """
    path = _editable_path(name)
    if path is None:
        return _not_editable(name)
    lines = path.read_text(encoding="utf-8").splitlines()
    start = max(1, start)
    chunk = lines[start - 1:start - 1 + max(1, count)]
    body = "\n".join(f"{start + i:5d}  {line}" for i, line in enumerate(chunk))
    return f"# {path} ({len(lines)} lines; showing {start}-{start + len(chunk) - 1})\n{body}"


def patch_sea_code(name: str, old: str, new: str) -> str:
    """Replace *old* with *new* once in the code of editable SEA *name*; empty *old* appends.

    The general editor for everything `patch_sea_prompt` cannot touch:
    a new tool in `tools()`, a guardrail in `tool_call_hook` /
    `llm_call_hook`, a helper, an import.  *old* must occur exactly once
    in the file.  The edit is kept only when the patched module compiles,
    loads through the daemon's path with every method evaluated and
    passes `sea lint`; otherwise the file is restored and the reason
    returned.  A code change is accepted for good only after a replay
    (`replay_in_clone` / `replay_in_place`) and the SEA's tests pass.
    """
    path = _editable_path(name)
    if path is None:
        return _not_editable(name)
    source = path.read_text(encoding="utf-8")
    if old and source.count(old) != 1:
        return f"Error: old text occurs {source.count(old)} times in {path} (must be exactly once)"
    if old:
        candidate = source.replace(old, new)
    else:
        candidate = source + ("" if source.endswith("\n") else "\n") + new
    why = _accept_sea_file(path, source, candidate)
    if why:
        return f"Error: {why}"
    delta = len(candidate.splitlines()) - len(source.splitlines())
    return f"Patched {path}: {len(source)} -> {len(candidate)} chars, {delta:+d} lines"


SNAPSHOT_DIR = Path("snapshots")
"""Where ``improve_sea_code`` and ``improve_sea_with_discover`` keep the copy of a SEA folder
(and of its test file) they took before the sub-agent ran, in rsi7d's folder of the task's
scratch dir."""

_LEGACY_DISPATCH_ERROR = (
    "Error: the daemon's installed kiss package predates agent_dispatch.dispatch_result; "
    "reinstall the extension from this checkout and retry"
)
"""What a sub-agent tool answers when the daemon's own package cannot dispatch a sub-task."""

IMPROVE_PROMPT = """\
Improve the Sorcar Extension Agent (SEA) `{name}` in this checkout. Its folder is `{folder}`
and its script is `{file}`; every change must stay inside that folder (and its test file
`{test}`, when the change needs one). Instructions and evidence from the rsi7d sweep:

{instructions}

Rules: read the script fully before editing; keep the SEA's contract (one `BaseSea`
subclass with `description()`, `settings()`, `system_prompt()`, `tools()` methods); keep
every helper small, typed and documented like the code around it; run
`uv run sea lint` and the SEA's test file when it exists, and fix what they report. Do not
commit. Finish with a short summary of what you changed and why.
"""


DISCOVER_ROUNDS = 2
"""Round limit of a ``/discover`` child when ``improve_sea_with_discover`` is given none."""

DISCOVER_TIMEOUT_SECONDS = 4 * 3600.0
"""How long ``improve_sea_with_discover`` waits for the ``/discover`` child by default."""

REPLAY_TIMEOUT_SECONDS = 3600.0
"""The ``timeout`` of each replay a ``/discover`` child dispatches."""

REPLAY_NOISE_PERCENT = 25
"""Cost or step differences within this share of the baseline are noise to a ``/discover`` child."""

DISCOVER_PROMPT = """\
Improve the Sorcar Extension Agent (SEA) `{name}` by AI discovery. Your work dir `{worktree}`
is a git worktree of the checkout `{checkout}` made for this run, at a detached HEAD: call
`create_worktree()` once before your first edit (it answers that none can be created, so
your edits land in place, as intended). Edit the script `{file}` and, when a change needs
one, its test file `{test}`, and nothing else: every replay runs the installed kiss package
for every other file, so a change to any other file is unmeasured and refused; fold a helper
you need into the script. Run `uv run ...` commands from `{checkout}` (`cd {checkout} &&
uv run ...`): the worktree has no environment of its own. Never commit, reset or edit
anything in `{checkout}` itself.
Evidence, metric and goal from the rsi7d sweep:

{task}

Dev evaluation: one replay of a past run per evaluated point, never more.
{evaluation}
Rules: keep the SEA's contract (one `BaseSea` subclass with `description()`, `settings()`,
`system_prompt()` and `tools()` methods; `SYSTEM_PROMPT` a plain literal or f-string); keep
every helper small, typed and documented like the code around it; a point whose script fails
`uv run sea lint {file}` is FAILED before any replay. Round limit: {rounds}. Leave the
worktree at the best point's commit and report its dev and held-out metrics and every
replay's task id.
"""
"""The task ``improve_sea_with_discover`` gives the ``/discover`` child (``str.format`` fields)."""

DISCOVER_DIR = Path("discover")
"""Where ``improve_sea_with_discover`` checks out the worktree a ``/discover`` child edits, in
rsi7d's folder of the task's scratch dir."""


def improve_sea_code(
    name: str, instructions: str, max_budget: float, timeout: float = 3600.0, model: str = ""
) -> str:
    """Have a full-tool KISS Sorcar sub-agent rework editable SEA *name* as *instructions* say.

    For changes beyond one exact replacement (`patch_sea_code`): a new
    tool with its test, a restructured prompt, several coordinated
    edits.  A plain Sorcar task (this checkout's SYSTEM.md, full
    toolset, *model* or the default, no worktree, no auto-commit) runs in
    the checkout with the SEA's folder, file and your *instructions*
    (the ideas and the evidence they rest on), capped by *max_budget*
    (USD) and *timeout* (seconds).  The folder is copied to
    `<scratch dir>/rsi7d/snapshots/<name>` first; `revert_sea_code(name)` restores
    that copy.  When the sub-agent returns, the script goes through the
    same gate as `patch_sea_code` (compile, load with every method,
    `sea lint`); a script that fails is restored from the snapshot and
    the error returned.  Returns JSON with `task_id`, the sub-agent's
    `result`, the folder's `diff_stat` and any `other_changes` outside
    the folder.  Then replay (step 5) and keep, or `revert_sea_code`.
    """
    path = _editable_path(name)
    if path is None:
        return _not_editable(name)
    if not hasattr(agent_dispatch, "dispatch_result"):
        return _LEGACY_DISPATCH_ERROR
    folder = path.parent
    checkout = _folder_checkout(folder)
    snapshot = _take_snapshot(name, folder, checkout)
    source = path.read_text(encoding="utf-8")
    dirty_before = _dirty_files(checkout)
    test = _sea_test_file(name, checkout)
    prompt = IMPROVE_PROMPT.format(
        name=name, folder=folder, file=path, test=test, instructions=instructions.strip()
    )
    outcome = _dispatch_replay(
        SORCAR, str(_kiss_pkg_dir() / SORCAR_PROMPT_FILES[0]), prompt, str(checkout),
        model, max_budget, timeout,
    )
    report: dict[str, Any] = {
        "sea": name,
        "task_id": outcome["replay_task_id"],
        "result": outcome["result"],
        "snapshot": str(snapshot),
    }
    if path.is_file():
        why = _accept_sea_file(path, source, path.read_text(encoding="utf-8"))
    else:
        why = "the sub-agent deleted the script"
    if why:
        _restore_snapshot(name, folder, checkout)
        report["error"] = f"{why}; folder restored from the snapshot"
    diff = _git("diff", "--stat", "--", str(folder), cwd=checkout)
    report["diff_stat"] = diff.stdout.strip() if diff.returncode == 0 else "not a git checkout"
    report["other_changes"] = sorted(
        f for f in _dirty_files(checkout) - dirty_before
        if not (checkout / f).resolve().is_relative_to(folder.resolve())
    )
    return json.dumps(report, indent=1, default=str)


def revert_sea_code(name: str) -> str:
    """Restore editable SEA *name*'s folder from the copy `improve_sea_code` took before it ran.

    Undoes the latest `improve_sea_code` of *name* (and nothing else:
    earlier accepted edits are inside the copy).  Returns what was
    restored, or an error when no snapshot exists.
    """
    path = _editable_path(name)
    if path is None:
        return _not_editable(name)
    snapshot = _scratch_root() / SNAPSHOT_DIR / name
    if not snapshot.is_dir():
        return f"Error: no snapshot of {name} in {snapshot}; nothing to revert"
    _restore_snapshot(name, path.parent, _folder_checkout(path.parent))
    return f"Restored {path.parent} from {snapshot}"


def _sea_test_file(name: str, checkout: Path) -> Path:
    """Return the path of SEA *name*'s test file in *checkout* (it may not exist)."""
    return checkout / "src" / "kiss" / "tests" / "agents" / "seas" / f"test_{name}_sea.py"


def _test_snapshot(name: str) -> Path:
    """Return where ``improve_sea_with_discover`` keeps its copy of SEA *name*'s test file."""
    return _scratch_root() / SNAPSHOT_DIR / f"test_{name}_sea.py.before"


def _discover_sea_file() -> Path:
    """Return the ``/discover`` SEA file a child runs: this checkout's when it is editable here."""
    return _editable_path("discover") or Path(discover_sea.__file__).resolve()


def _replay_recipe(task_id: str, name: str) -> dict[str, Any] | str:
    """Clone past run *task_id* for replays of SEA *name* and add its baseline figures.

    :func:`prepare_replay_clone` plus ``baseline`` (:func:`_run_findings`
    of the run) and ``task_file``, the file next to the clone that holds
    the task text with repository paths rewritten to the clone; an
    ``Error: ...`` string when either step fails.
    """
    prepared = prepare_replay_clone(task_id, name)
    if isinstance(prepared, str):
        return prepared
    findings = _run_findings(task_id)
    if isinstance(findings, str):
        return findings
    task_file = Path(prepared["clone"]).with_suffix(".task.txt")
    task_file.write_text(prepared["task"], encoding="utf-8")
    return prepared | {"baseline": findings, "task_file": str(task_file)}


def _baseline_line(recipe: dict[str, Any]) -> str:
    """Return one line stating the original run's status, cost, steps and mistake signals."""
    base = recipe["baseline"]
    counts = ", ".join(f"{kind} {n}" for kind, n in base["counts"].items())
    return (
        f"past run {base['task_id']} on `{recipe['model'] or 'the default model'}`: "
        f"{base['status']}, ${base['cost']:.2f}, {base['steps']} steps, "
        f"{len(base['signals'])} mistake signals" + (f" ({counts})" if counts else "")
    )


def _reset_command(recipe: dict[str, Any]) -> str:
    """Return the command that puts a replay clone back at the run's base commit, clean."""
    clone = recipe["clone"]
    return f"git -C {clone} reset --hard --quiet {recipe['commit']} && git -C {clone} clean -fdxq"


def _discover_evaluation(
    dev: dict[str, Any], heldout: dict[str, Any] | None, sea_file: Path, checkout: Path,
    replay_budget: float, heldout_budget: float,
) -> str:
    """Return the dev-evaluation block of :data:`DISCOVER_PROMPT` for the replay recipes."""
    model = f'model="{dev["model"]}", ' if dev["model"] else ""
    if heldout is None:
        heldout_text = (
            "a second dev replay of the point that meets the goal; its metrics must hold again "
            "(one run of an LLM agent proves nothing)."
        )
    else:
        heldout_text = (
            f"the same procedure once on the baseline {_baseline_line(heldout)}: clone "
            f"`{heldout['clone']}` (reset first with `{_reset_command(heldout)}`), work dir "
            f"`{heldout['work_dir']}`, task text in `{heldout['task_file']}`, "
            f'max_budget="{heldout_budget:g}"; run it on the point that meets the goal on the '
            "dev replay."
        )
    return f"""\
- Baseline, the original run of `{sea_file.name}`: {_baseline_line(dev)}.
- Work dir of every dev replay: `{dev["work_dir"]}`, inside `{dev["clone"]}`, a clone of the
  run's repository at the commit the run started from; before each replay run
  `{_reset_command(dev)}`.
- Replay: `run_agent(agent="{sea_file}", task=<the text of
  {dev["task_file"]}, verbatim>, {model}max_budget="{replay_budget:g}",
  timeout="{REPLAY_TIMEOUT_SECONDS:g}", options='{{"work_dir": "{dev["work_dir"]}",
  "inherit": false}}')`.
- Measure: `uv run python -c "from kiss.agents.seas.rsi7d.rsi7d_sea import replay_findings;
  print(replay_findings('<your task id>'))"` in `{checkout}` lists every replay you dispatched
  with its status, cost, steps and mistake signals per kind. Metrics in priority order: status
  (success beats unsuccessful beats failed), mistake signals (fewer), cost and steps (lower;
  within {REPLAY_NOISE_PERCENT}% of the baseline is noise). Judge the replay's result against
  the original run's result for quality as well.
- Held-out check: {heldout_text}
"""


def _take_snapshot(name: str, folder: Path, checkout: Path) -> Path:
    """Copy SEA *name*'s *folder* (and its test file in *checkout*) to the snapshot; return it."""
    snapshot = _scratch_root() / SNAPSHOT_DIR / name
    rmtree_force(snapshot)
    shutil.copytree(folder, snapshot, ignore=shutil.ignore_patterns("__pycache__"))
    test, test_snapshot = _sea_test_file(name, checkout), _test_snapshot(name)
    test_snapshot.unlink(missing_ok=True)
    if test.is_file():
        shutil.copyfile(test, test_snapshot)
    return snapshot


def _restore_snapshot(name: str, folder: Path, checkout: Path) -> None:
    """Make *folder* and the SEA's test file what :func:`_take_snapshot` saw.

    A test file that did not exist then (no test snapshot) is removed.
    """
    _restore_folder(_scratch_root() / SNAPSHOT_DIR / name, folder)
    test, test_snapshot = _sea_test_file(name, checkout), _test_snapshot(name)
    if test_snapshot.is_file():
        shutil.copyfile(test_snapshot, test)
    else:
        test.unlink(missing_ok=True)


def _checkout_relative(path: Path, checkout: Path) -> str:
    """Return *path* relative to *checkout* as a git path (``/``-separated on Windows too)."""
    return path.resolve().relative_to(checkout.resolve()).as_posix()


def _remove_worktree(checkout: Path, worktree: Path) -> None:
    """Delete *worktree* of *checkout* and its registration (a stale one of its path too)."""
    _git("worktree", "remove", "--force", "--force", str(worktree), cwd=checkout)
    rmtree_force(worktree)
    _git("worktree", "prune", cwd=checkout)


def _discover_worktree(
    name: str, checkout: Path, script: Path, test: Path
) -> tuple[Path, str] | str:
    """Check out the worktree a ``/discover`` child edits SEA *name* in; return it and its start.

    A detached worktree of *checkout*'s HEAD under :data:`DISCOVER_DIR`
    (an earlier one of the same SEA is removed first) holding the
    checkout's current *script* and *test* file, the SEA as the sweep has
    patched it so far, committed there as the commit the child's changes
    are measured from.  An ``Error: ...`` string when git fails.
    """
    worktree = _scratch_root() / DISCOVER_DIR / name
    _remove_worktree(checkout, worktree)
    worktree.parent.mkdir(parents=True, exist_ok=True)
    added = _git("worktree", "add", "--detach", "--quiet", str(worktree), "HEAD", cwd=checkout)
    if added.returncode:
        return f"Error: git worktree add failed: {added.stderr.strip()}"
    for source in (script, test):
        target = worktree / _checkout_relative(source, checkout)
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        else:
            target.unlink(missing_ok=True)
    message = f"rsi7d: {name} as the checkout holds it"
    for args in (("add", "-A"), ("commit", "--quiet", "--allow-empty", "-m", message)):
        proc = _git(*args, cwd=worktree)
        if proc.returncode:
            _remove_worktree(checkout, worktree)
            return f"Error: git {args[0]} in the worktree failed: {proc.stderr.strip()}"
    return worktree, _git("rev-parse", "HEAD", cwd=worktree).stdout.strip()


def _keep_discovered_sea(
    worktree: Path, start: str, checkout: Path, script: Path, test: Path, source: str
) -> list[str] | str:
    """Bring the script and test file a ``/discover`` child left in *worktree* into *checkout*.

    The paths changed since the *start* commit, committed or not, must be
    the SEA's *script* and *test* file only: the child's replays ran this
    checkout's copies of every other file.  The script then goes through
    :func:`_accept_sea_file` (compile, load, ``sea lint``), which restores
    *source* when it fails, and the test file follows it; a failure or a
    Stop while the test file is copied puts both files back.  Returns the
    changed paths, or why nothing was kept.
    """
    diff = _git("diff", "--name-only", start, cwd=worktree)
    if diff.returncode:
        return f"git diff in the worktree failed: {diff.stderr.strip()}"
    changed = sorted({line for line in diff.stdout.splitlines() if line} | _dirty_files(worktree))
    rel_script, rel_test = _checkout_relative(script, checkout), _checkout_relative(test, checkout)
    outside = [path for path in changed if path not in (rel_script, rel_test)]
    if outside:
        return f"the child changed files other than the SEA's script and test: {outside}"
    if not changed:
        return "the child kept the baseline: nothing to apply"
    if not (worktree / rel_script).is_file():
        return "the child deleted the script"
    try:
        candidate = (worktree / rel_script).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return "the script the child left is not UTF-8 text"
    why = _accept_sea_file(script, source, candidate)
    if why:
        return why
    if rel_test not in changed:
        return changed
    before = test.read_bytes() if test.is_file() else None
    try:
        if (worktree / rel_test).is_file():
            test.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(worktree / rel_test, test)
        else:
            test.unlink(missing_ok=True)
    except BaseException:  # the checkout never keeps the new script with the old test
        script.write_text(source, encoding="utf-8")
        if before is None:
            test.unlink(missing_ok=True)
        elif not test.is_file() or test.read_bytes() != before:
            test.write_bytes(before)
        raise
    return changed


def improve_sea_with_discover(
    name: str,
    task: str,
    max_budget: float,
    replay_task_id: str,
    replay_budget: float,
    heldout_task_id: str = "",
    heldout_budget: float = 0.0,
    rounds: int = DISCOVER_ROUNDS,
    timeout: float = DISCOVER_TIMEOUT_SECONDS,
) -> str:
    """Have the `/discover` SEA improve editable SEA *name* by editing its script directly.

    The AI discovery loop (the bundled `/discover` SEA: bestrouter, full
    toolset) gets *task* — the evidence (task ids, findings), the metric
    and the goal — and a worktree of this checkout
    (`<scratch dir>/rsi7d/discover/<name>`, holding the SEA's script and test file
    as this checkout has them) where it edits the script in place, one
    idea per round, every evaluated point a commit.  Its dev evaluation
    is a replay of past run *replay_task_id*: the run's repository is
    cloned at the commit it started from (as `replay_in_clone` does) and
    the child replays the run once per evaluated point with the
    worktree's script, each replay capped at *replay_budget* USD;
    *heldout_task_id* names a second past run for the held-out check
    (empty: a second dev replay of the winning point), capped at
    *heldout_budget* USD (0: twice that run's cost, at most 500);
    *rounds* is the round limit.  *max_budget* (USD) caps the child and
    every replay it dispatches, so it must hold about *rounds* + 2
    replays plus the child's own work; *timeout* (seconds) bounds the
    whole run.  When the child reports success, the script it left in
    the worktree (its best point) goes through the same gate as
    `patch_sea_code` (compile, load with every method, `sea lint`) into
    this checkout, and the test file with it; a child that did not
    succeed, changed any other file (the replays ran this checkout's
    copies of every other file) or left a script the gate refuses
    changes nothing.  The worktree is then removed; every evaluated
    commit stays under `refs/discover/<child task id>/`.  The folder and
    the test file are copied to `<scratch dir>/rsi7d/snapshots/<name>` first, and
    `revert_sea_code(name)` restores that copy.  Returns JSON with
    `task_id` (the child), its `result`, the `applied` paths, `replays`
    (every replay the child dispatched, measured as `run_findings`
    does), `diff_stat`, `other_changes` outside the folder, the `clones`
    to delete, `refs`, and `error` when nothing was kept.
    """
    path = _editable_path(name)
    if path is None:
        return _not_editable(name)
    if not hasattr(agent_dispatch, "dispatch_result"):
        return _LEGACY_DISPATCH_ERROR
    dev = _replay_recipe(replay_task_id, name)
    if isinstance(dev, str):
        return dev
    heldout = _replay_recipe(heldout_task_id, name) if heldout_task_id else None
    if isinstance(heldout, str):
        return heldout
    folder = path.parent
    checkout = _folder_checkout(folder)
    test = _sea_test_file(name, checkout)
    started = _discover_worktree(name, checkout, path, test)
    if isinstance(started, str):
        return started
    worktree, start = started
    snapshot = _take_snapshot(name, folder, checkout)
    source = path.read_text(encoding="utf-8")
    dirty_before = _dirty_files(checkout)
    if heldout and not heldout_budget:
        heldout_budget = min(2 * float(heldout["baseline"]["cost"]), 500.0)
    script = worktree / _checkout_relative(path, checkout)
    prompt = DISCOVER_PROMPT.format(
        name=name, worktree=worktree, checkout=checkout, file=script,
        test=worktree / _checkout_relative(test, checkout), task=task.strip(), rounds=rounds,
        evaluation=_discover_evaluation(
            dev, heldout, script, checkout, replay_budget, heldout_budget
        ),
    )
    try:
        outcome = _dispatch_replay(
            "discover", str(_discover_sea_file()), prompt, str(worktree), "", max_budget, timeout,
        )
        result = outcome["result"]
        if isinstance(result, dict) and result["success"]:
            kept = _keep_discovered_sea(worktree, start, checkout, path, test, source)
        else:
            kept = "the child did not report success"
    finally:  # the evaluated commits stay under the child's refs
        _remove_worktree(checkout, worktree)
    child = outcome["replay_task_id"]
    report: dict[str, Any] = {
        "sea": name,
        "task_id": child,
        "result": result,
        "snapshot": str(snapshot),
        "clones": [dev["clone"]] + ([heldout["clone"]] if heldout else []),
        "refs": f"refs/discover/{child}/" if child else "",
    }
    if isinstance(kept, str):
        report["error"] = kept
    else:
        report["applied"] = kept
    report["replays"] = _replay_rows(child) if child else []
    diff = _git("diff", "--stat", "--", str(folder), str(test), cwd=checkout)
    report["diff_stat"] = diff.stdout.strip() if diff.returncode == 0 else "not a git checkout"
    report["other_changes"] = sorted(
        f for f in _dirty_files(checkout) - dirty_before
        if not (checkout / f).resolve().is_relative_to(folder.resolve())
        and (checkout / f).resolve() != test.resolve()
    )
    return json.dumps(report, indent=1, default=str)


def _replay_rows(parent_task_id: str) -> list[dict[str, Any]]:
    """Return the findings of every persisted sub-task of *parent_task_id*, oldest first."""
    db = persistence._get_db()
    with persistence._rw_lock.read_lock():
        rows = db.execute(
            persistence._HISTORY_SELECT + "WHERE parent_task_id = ? ORDER BY rowid ASC",
            (parent_task_id,),
        ).fetchall()
    findings = []
    for row in rows:
        result = _run_findings(str(persistence._history_row_to_dict(row)["id"]))
        if isinstance(result, dict):
            result.pop("signals", None)
            findings.append(result)
    return findings


def replay_findings(parent_task_id: str) -> str:
    """Return the findings of every replay task *parent_task_id* dispatched, as JSON.

    One entry per sub-task of *parent_task_id* (oldest first) with the
    `run_findings` fields `task_id`, `model`, `status`, `cost`, `steps`,
    `duration_s`, `tool_calls` and `counts` (mistake signals per kind).
    A `/discover` child measures its replays with it (`uv run python -c
    "from kiss.agents.seas.rsi7d.rsi7d_sea import replay_findings; ..."`);
    rsi7d checks a child's replays with it after `improve_sea_with_discover`.
    """
    return json.dumps(_replay_rows(parent_task_id), indent=1)


def _folder_checkout(folder: Path) -> Path:
    """Return the git checkout *folder* is in (the folder itself when it is not in one)."""
    proc = _git("rev-parse", "--show-toplevel", cwd=folder)
    return Path(proc.stdout.strip()) if proc.returncode == 0 and proc.stdout.strip() else folder


def _dirty_files(checkout: Path) -> set[str]:
    """Return the paths ``git status`` lists as changed or untracked in *checkout*."""
    proc = _git("status", "--porcelain", "--untracked-files=all", cwd=checkout)
    if proc.returncode:
        return set()
    return {line[3:].strip() for line in proc.stdout.splitlines() if len(line) > 3}


def _restore_folder(snapshot: Path, folder: Path) -> None:
    """Make *folder* identical to *snapshot* (files added since are removed)."""
    rmtree_force(folder)
    shutil.copytree(snapshot, folder)


def tune_sea_settings(name: str, days: float = DEFAULT_DAYS) -> str:
    """Propose `settings()` changes for SEA *name* from its runs of the last *days* days.

    Deterministic: `timeout` = 2 x the p95 duration and `max_budget` =
    1.5 x the p95 cost of the finished runs (never below the current
    value when a run was stopped by a limit); a narrower `tool_profile`
    when 10+ runs never called a tool outside it; a flag when runs
    failed on a missing tool.  Earlier `patch_sea_settings` changes are
    judged by the runs since: a settled change after which the SEA was
    stopped by limits more often or got clearly costlier comes back as
    a `revert` proposal, and a change not yet settled with
    `settle_sea_settings` blocks every proposal (`pending`).  Apply a
    proposal with `patch_sea_settings`.
    """
    path = _editable_path(name)
    if path is None:
        return _not_editable(name)
    runs = _sea_runs(days).get("seas", {}).get(name, {}).get("runs", [])
    report = sea_tuning.propose_settings(
        runs,
        sea_commands.sea_settings(path),
        sea_tuning.load_changes(_change_log(), name),
        _tools_used([str(r["task_id"]) for r in runs]),
    )
    return json.dumps({"sea": name, "days": days, **report}, indent=1, default=str)


def _change_log() -> Path:
    """Return the settings change log (under the Sorcar home, so it outlives this checkout)."""
    return sea_tuning.change_log_path(machine_home())


def _tools_used(task_ids: list[str]) -> Counter[str]:
    """Return how often each tool was called across the runs *task_ids*."""
    used: Counter[str] = Counter()
    for tid, ev in _events_like(task_ids, '%"tool_call"%'):
        if ev.get("type") == "tool_call" and ev.get("name"):
            used[str(ev["name"])] += 1
    return used


def settle_sea_settings(name: str, replay_task_id: str = "") -> str:
    """Keep or revert the pending `patch_sea_settings` change of SEA *name*.

    The keep-or-revert gate of a settings change: with the id of a
    successful replay (`replay_in_clone` / `replay_in_place` run after
    the change) the change is recorded as settled; with an empty id, an
    unknown id or a failed replay the change is reverted in the file and
    recorded as reverted.  Until a change is settled, `tune_sea_settings`
    proposes nothing and `patch_sea_settings` refuses another change.
    """
    path = _editable_path(name)
    if path is None:
        return _not_editable(name)
    log = _change_log()
    pending = sea_tuning.pending_change(sea_tuning.load_changes(log, name))
    if pending is None:
        return f"Error: {name} has no pending settings change"
    verdict = _replay_verdict(replay_task_id, name, int(pending["at_ms"]))
    if verdict == "success":
        sea_tuning.settle_change(log, name, replay_task_id)
        return (
            f"Kept settings()[{pending['key']!r}] = {pending['new']!r} of {name} "
            f"(replay {replay_task_id} succeeded)"
        )
    source = path.read_text(encoding="utf-8")
    old = sea_tuning.REMOVE if pending["old"] is None else pending["old"]  # None: key was absent
    candidate = sea_tuning.patch_settings_literal(source, str(pending["key"]), old)
    why = _accept_sea_file(path, source, candidate)
    if why:
        return f"Error: {why}"
    sea_tuning.record_change(log, {
        "sea": name, "key": pending["key"], "old": pending["new"], "new": pending["old"],
        "task_id": _own_task_id(), "replay_task_id": replay_task_id, "reverted": True,
    })
    return (
        f"Reverted settings()[{pending['key']!r}] of {name} to {pending['old']!r} "
        f"({verdict}); record why in {(_scratch_root() / 'explored-ideas.md').as_posix()}"
    )


def _replay_verdict(replay_task_id: str, name: str, since_ms: int) -> str:
    """Return ``"success"`` when *replay_task_id* is a successful run of SEA *name* started
    after *since_ms*, else the reason it does not count (empty id, unknown task, another
    SEA, started before the change, or its status)."""
    if not replay_task_id:
        return "no replay given"
    row = _task_row(replay_task_id)
    if row is None:
        return f"Error: no task with id {replay_task_id!r}"
    if sea_name_of(row.get("sea") or "") != name:
        ran = sea_name_of(row.get("sea") or "") or "no SEA"
        return f"replay {replay_task_id} ran {ran}, not {name}"
    if task_digest._start_ms(row) < since_ms:
        return f"replay {replay_task_id} started before the change"
    findings = _run_findings(replay_task_id)
    if isinstance(findings, str):
        return findings
    status = str(findings.get("status") or "")
    return "success" if status == "success" else f"replay status {status!r}"


def _own_task_id() -> str:
    """Return this rsi7d task's persisted id (``""`` outside a task)."""
    task_id = getattr(current_agent(), "last_task_id", "")
    return task_id if isinstance(task_id, str) else ""


def patch_sea_settings(name: str, key: str, value: str, days: float = DEFAULT_DAYS) -> str:
    """Set `settings()[key]` of editable SEA *name* to *value* (a JSON literal).

    An AST-confined edit of the dict literal `settings()` returns: the
    key's value is replaced, or the key inserted, and nothing else
    changes.  A `timeout` or `max_budget` must pass the acceptance test
    (no successful run of the last *days* days would have been cut off
    by it); the patched SEA must load and pass `sea lint`, else the file
    is restored.  The change is logged as pending: replay a past run,
    then `settle_sea_settings(name, replay_task_id)` keeps or reverts
    it; a SEA with a pending change refuses another one.
    """
    path = _editable_path(name)
    if path is None:
        return _not_editable(name)
    log = _change_log()
    pending = sea_tuning.pending_change(sea_tuning.load_changes(log, name))
    if pending is not None:
        return (
            f"Error: {name} has a pending settings change ({pending['key']!r}: "
            f"{pending['old']!r} -> {pending['new']!r}); settle it with settle_sea_settings first"
        )
    try:
        parsed = json.loads(value)
    except ValueError as exc:
        return f"Error: value must be a JSON literal ({exc})"
    if key in ("timeout", "max_budget") and isinstance(parsed, int | float):
        runs = _sea_runs(days).get("seas", {}).get(name, {}).get("runs", [])
        why = sea_tuning.accepts_runs(key, float(parsed), runs)
        if why:
            return f"Error: {why}"
    source = path.read_text(encoding="utf-8")
    # The literal's own value (``None`` when the key is absent, so a revert removes it
    # again instead of writing the kind's default back as a redundant key).
    try:
        old = sea_tuning.literal_value(source, key)
        candidate = sea_tuning.patch_settings_literal(source, key, parsed)
    except ValueError as exc:
        return f"Error: {exc}"
    why = _accept_sea_file(path, source, candidate)
    if why:
        return f"Error: {why}"
    effective = sea_commands.sea_settings(path).get(key)
    if effective != parsed:
        # A later ``**spread`` or an extended script shadows the literal: the
        # acceptance test above judged a value the run would never see.
        path.write_text(source, encoding="utf-8")
        return (
            f"Error: settings()[{key!r}] = {parsed!r} is shadowed (effective value "
            f"{effective!r}: a `**spread` after the key or an extended script wins); file restored"
        )
    sea_tuning.record_change(
        log, {"sea": name, "key": key, "old": old, "new": parsed, "task_id": _own_task_id()}
    )
    return (
        f"Patched settings()[{key!r}] of {path} to {parsed!r} (pending: replay a past run, "
        f"then settle_sea_settings({name!r}, <replay_task_id>) keeps or reverts it)"
    )


def export_sea_evals(name: str, days: float = DEFAULT_DAYS, limit: int = 30) -> str:
    """Write a `skillopt` eval-set candidate from SEA *name*'s successful runs of the window.

    Up to *limit* successful runs (newest first) become tasks: `prompt` =
    the verbatim task text, `expect` = stable sentences of the result,
    the newest 30% marked `split: "select"`.  Written to
    `<sea folder>/evals/<name>_sea_evals_candidates.json` for review;
    `skillopt` reads it as is.
    """
    path = _editable_path(name)
    if path is None:
        return _not_editable(name)
    runs = _sea_runs(days).get("seas", {}).get(name, {}).get("runs", [])
    rows = [
        row for run in runs if run["status"] == "success"
        for row in [_task_row(run["task_id"])] if row is not None
    ][:limit]
    if len(rows) < 2:
        return (
            f"Error: {len(rows)} successful run(s) of {name} in the last {days:g} days; an eval "
            "set needs at least 2 (one train, one select task)"
        )
    evals = sea_tuning.eval_candidates(rows)
    out = path.parent / "evals" / f"{name}_sea_evals_candidates.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evals, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    with_expect = sum("expect" in t for t in evals["tasks"])
    return f"Wrote {len(evals['tasks'])} eval tasks ({with_expect} with expectations) to {out}"


def frequent_tasks(days: float = DEFAULT_DAYS, min_repeats: int = 3) -> str:
    """List task texts repeated at least *min_repeats* times in the window: candidates for new SEAs.

    A task a user keeps typing with the same tool profile is a `/<name>`
    candidate whose `prompt(task)` is the template; report it, do not
    create the SEA.
    """
    rows = _rows_since(days)
    found = sea_tuning.frequent_task_templates(rows, min_repeats)
    return json.dumps({"days": days, "min_repeats": min_repeats, "tasks": found[:40]}, indent=1)


def write_autorouter_evidence(text: str) -> str:
    """Rewrite ``$KISS_HOME/AUTOROUTER.md``, the observed model evidence of the autorouter SEA.

    *text* is Markdown (a table plus a few bullets) describing what the
    task history shows about each model's cost, speed and reliability.
    It is stamped with the current UTC date and its prose wrapped at 92
    columns like a prompt edit (a table row that does not fit is refused),
    then written in one atomic rename.  The file goes into every prompt of
    the autorouter SEA, so the stamped text is refused when it exceeds
    :data:`EVIDENCE_MAX_CHARS` characters.  Splicing the file means
    refreshing the evidence never edits a SEA file; the tool still refuses
    when ``autorouter`` is not an editable SEA in the run's scope.  The
    rename is that of a notes sync (``sync_kiss_notes.replace_note``), made
    under the lock file a sync merges the file under (``rename_lock``), so
    a merge at work cannot put the evidence it read back over the new one.
    Returns a one-line description.
    """
    if _editable_path("autorouter") is None:
        return _not_editable("autorouter")
    if text.lstrip().startswith(STAMP_PREFIX):  # the caller repeated the stamp line
        text = text.lstrip().split("\n", 1)[1] if "\n" in text.lstrip() else ""
    body = _wrap_markdown(text.strip())
    long_line = _too_long(body)
    if long_line:
        return (
            f"Error: a line of the new text is longer than {WRAP_COLUMNS} characters and cannot "
            f"be wrapped (shorten it or break it into several lines): {long_line[:60]}..."
        )
    if not body:
        return "Error: the evidence text is empty"
    stamp = time.strftime("%Y-%m-%d", time.gmtime())
    content = f"{STAMP_PREFIX}, refreshed {stamp} by /rsi7d._\n\n{body}\n"
    if len(content) > EVIDENCE_MAX_CHARS:
        return (
            f"Error: the evidence is {len(content)} characters with its stamp line; the "
            f"autorouter prompt takes at most {EVIDENCE_MAX_CHARS}. Drop the rows of models "
            "with fewer than 10 tasks, keep at most 5 bullets, and shorten the prose."
        )
    path = machine_home() / EVIDENCE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with rename_lock(str(path)):
        replace_note(str(path), content)
    return (
        f"Wrote {path} ({len(body.splitlines())} lines, {len(content)} chars, refreshed {stamp})"
    )


def _git(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run ``git *args`` in *cwd* and return the completed process (no exception on failure).

    Stdin is closed and the call is capped at :data:`GIT_TIMEOUT_SECONDS`
    (a hook, editor or prompt that waits for a terminal is reported as a
    failure, exit 124), so a stuck git never hangs the rsi7d task.
    """
    try:
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=False,
            stdin=subprocess.DEVNULL, timeout=GIT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            exc.cmd, 124, "", f"git {' '.join(args)} did not finish within {exc.timeout:g}s"
        )


def _task_row(task_id: str) -> dict[str, Any] | None:
    """Return the task_history row of *task_id* as a dict, or ``None``."""
    db = persistence._get_db()
    with persistence._rw_lock.read_lock():
        row = db.execute(persistence._HISTORY_SELECT + "WHERE id = ?", (task_id,)).fetchone()
    return persistence._history_row_to_dict(row) if row is not None else None


def _toplevel(path: Path) -> Path | None:
    """Return the root of the git checkout containing *path*, or ``None``."""
    proc = _git("rev-parse", "--show-toplevel", cwd=path) if path.is_dir() else None
    return Path(proc.stdout.strip()) if proc is not None and proc.returncode == 0 else None


def _repo_of(tree: Path) -> Path:
    """Return the repository owning checkout *tree* (*tree* itself unless a linked worktree)."""
    proc = _git("rev-parse", "--git-common-dir", cwd=tree)
    common = (tree / proc.stdout.strip()).resolve() if proc.returncode == 0 else None
    if common is not None and common.name == ".git" and common.parent != tree.resolve():
        return common.parent
    return tree.resolve()


def _task_tree(work_dir: str) -> tuple[Path, Path, Path] | None:
    """Return ``(repo, tree, sub)`` for the directory a task ran in, or ``None``.

    ``repo`` is the repository root, ``tree`` the checkout the task ran
    in — ``repo`` itself or a worktree of it, even one removed since —
    and ``sub`` the task's directory relative to ``tree`` (``.`` for the
    root).  An existing directory is resolved through git (a repository
    nested inside another checkout is its own tree; a linked worktree's
    repository is the owner of its common git dir); a missing
    ``<repo>/.kiss-worktrees/kiss_wt-*/<sub>`` path is resolved by name.
    """
    path = Path(work_dir)
    tree = _toplevel(path) if work_dir else None
    if tree is not None:
        return _repo_of(tree), tree.resolve(), path.resolve().relative_to(tree.resolve())
    repo_text = strip_worktree_suffix(work_dir) if work_dir else work_dir
    repo = _toplevel(Path(repo_text)) if repo_text != work_dir else None
    if repo is None:
        return None
    depth = len(Path(repo_text).parts) + 2  # <repo>/.kiss-worktrees/kiss_wt-*
    return repo.resolve(), Path(*path.parts[:depth]), Path(*path.parts[depth:])


def _prompt_block(body: str) -> str | None:
    """Return the prompt an auto-commit message *body* quotes under ``User prompt:``, or ``None``.

    The canonical blocks end the message: the last ``User prompt:``
    heading opens the prompt, which runs to the ``Result:`` heading or
    the end of the message.
    """
    at = body.rfind(USER_PROMPT_HEADING)
    if at < 0:
        return None
    block = body[at + len(USER_PROMPT_HEADING) :]
    end = block.find(TASK_RESULT_HEADING)
    return block if end < 0 else block[:end]


def _base_commit(repo: Path, task: str, start_ms: int) -> tuple[str, str]:
    """Return ``(commit, source)``: the commit of *repo* the task started from.

    A task that changed files was auto-committed with its prompt under a
    ``User prompt:`` heading; the earliest commit made after the task
    started that quotes exactly *task* there (compared with whitespace
    runs collapsed, as git normalises messages) marks its end, and its
    first parent the state it started from.  Without such a commit the
    newest first-parent commit of ``HEAD`` from before *start_ms* is
    used.  ``("", "")`` when the repository has no commit from before
    the task.
    """
    start_s = start_ms // 1000
    # ISO 8601 with an explicit zone: git reads a bare ``@<epoch>`` as an
    # epoch only when it has nine or more digits and otherwise guesses a
    # calendar date from it (differently per platform and zone).
    started = datetime.fromtimestamp(start_s, UTC).isoformat()
    wanted = _normalized(task)
    proc = _git(
        "log", "--all", f"--since={started}", "--format=%H%x1f%ct%x1f%P%x1f%B%x1e", cwd=repo
    )
    matches: list[tuple[int, str, str]] = []
    for record in proc.stdout.split("\x1e"):
        fields = record.strip("\n").split("\x1f", 3)
        if len(fields) < 4 or int(fields[1]) < start_s:
            continue
        block = _prompt_block(fields[3])
        if block is not None and _normalized(block) == wanted:
            parents = fields[2].split()
            matches.append((int(fields[1]), fields[0], parents[0] if parents else fields[0]))
    if matches:
        _committed, sha, parent = min(matches)
        return parent, f"first parent of the task's auto-commit {sha[:12]}"
    proc = _git("rev-list", "-1", "--first-parent", f"--before={started}", "HEAD", cwd=repo)
    sha = proc.stdout.strip()
    return sha, "HEAD of the repository when the task started" if sha else ""


def _normalized(text: str) -> str:
    """Return *text* with every whitespace run collapsed to one space and the ends stripped."""
    return " ".join(text.split())


def _work_root() -> Path:
    """Return this task's work directory (the cwd outside a task)."""
    agent = current_agent()
    return Path(agent.work_dir) if agent is not None and agent.work_dir else Path.cwd()


def _scratch_root() -> Path:
    """Return rsi7d's folder of this task's scratch directory (of ``kiss-tmp`` outside a task)."""
    agent = current_agent()
    return Path(agent._host_scratch_dir() if agent is not None else kiss_tmp_dir(), "rsi7d")


# ---------------------------------------------------------------------------
# KISS Sorcar itself (the pseudo-SEA ``sorcar``), changed only with permission
# ---------------------------------------------------------------------------

_granted: dict[str, str] = {}
"""Resolved Sorcar target path -> how permission to change it was obtained (this run)."""


def _kiss_pkg_dir() -> Path:
    """Return the ``kiss`` package directory (``src/kiss``) the checkout's ``seas`` folder is in."""
    return _checkout_seas_dir().parents[1]


def _sorcar_target(target: str) -> Path | str:
    """Resolve *target* to the file ``patch_sorcar`` may change, or return an ``Error: ...``.

    ``AGENTS.md`` is the user's ``$KISS_HOME/AGENTS.md``; ``SYSTEM.md`` and
    ``SYSTEM_LITE.md`` are the prompt files of the ``kiss`` package; any
    other target is a code file under the checkout's ``src/kiss`` (a path
    relative to the checkout, or absolute), never a SEA file.
    """
    target = target.strip()
    if target == AGENTS_MD:
        return agents_md.agents_md_path()
    pkg = _kiss_pkg_dir().resolve()
    root = _toplevel(pkg)
    if root is None:
        return f"Error: {pkg} is not inside a git checkout; only {AGENTS_MD} can be changed here"
    if target in SORCAR_PROMPT_FILES:
        path = pkg / target
    else:
        path = (Path(target) if Path(target).is_absolute() else root / target).resolve()
        if not path.is_relative_to(pkg):
            return f"Error: {target!r} is not a file of {pkg}"
        if any(path.is_relative_to(folder.resolve()) for folder in _editable_dirs()):
            return f"Error: {target!r} is a SEA file; SEA prompts change through patch_sea_prompt"
    if not path.is_file():
        return f"Error: {target!r} does not exist"
    return path


def _task_text() -> str:
    """Return the text of the task this sweep runs on (empty outside a task)."""
    agent = current_agent()
    return cron_agent._current_task_text(agent) if agent is not None else ""


def _squeeze(text: str) -> str:
    """Collapse runs of blanks to one space and trim around newlines, keeping the newlines."""
    return re.sub(r"[ \t]+", " ", re.sub(r"[ \t]*\n[ \t]*", "\n", text)).strip()


def _is_whole_sentence(text: str, quote: str) -> bool:
    """Return whether *quote* occurs in *text* from one sentence boundary to the next."""
    start = text.find(quote)
    while start >= 0:
        before = text[:start].rstrip(" ")
        after = text[start + len(quote):].lstrip(" ")
        if (not before or before[-1] in _SENTENCE_START) and (
            not after or after[0] in _SENTENCE_STOP
        ):
            return True
        start = text.find(quote, start + 1)
    return False


def _covers(sentence: str, target: str) -> bool:
    """Return whether *sentence* is about KISS Sorcar as a whole or names *target*'s kind."""
    kind = target if target == AGENTS_MD else "prompt" if target in SORCAR_PROMPT_FILES else "code"
    return bool(_BLANKET.search(sentence) or _TARGET_PATTERNS[kind].search(sentence))


def _prompt_grant(quote: str, targets: list[str]) -> str:
    """Return ``""`` when *quote* is a whole sentence of the task text that permits changing
    every one of *targets*, else the reason it does not count."""
    quote = _squeeze(quote).rstrip(_SENTENCE_STOP)
    if len(quote) < _PERMISSION_QUOTE_MIN_CHARS:
        return "the quote is too short to be a permission sentence"
    if not _is_whole_sentence(_squeeze(_task_text()), quote):
        return (
            "the quote is not a whole sentence of the user's task text (quote the complete "
            "sentence, verbatim)"
        )
    if _NEGATION.search(quote):
        return "the quote forbids or conditions the change instead of permitting it"
    if not _GRANT_WORDS.search(quote):
        return "the quote does not permit anything (no 'may', 'can', 'allowed', 'without asking')"
    uncovered = [t for t in targets if not _covers(quote, t)]
    if uncovered:
        return f"the quote does not mention {', '.join(uncovered)} (nor KISS Sorcar as a whole)"
    return ""


def sorcar_text(target: str = "SYSTEM.md") -> str:
    """Return the current text of a KISS Sorcar target: ``SYSTEM.md`` (the system prompt),
    ``SYSTEM_LITE.md`` (the reduced prompt simple tasks get), ``AGENTS.md`` (the user's
    ``$KISS_HOME/AGENTS.md`` instructions) or a code file path under ``src/kiss/``."""
    path = _sorcar_target(target)
    if isinstance(path, str):
        return path
    if not path.is_file():
        return f"({path} does not exist yet)"
    return path.read_text(encoding="utf-8")


def request_sorcar_permission(targets: str, reason: str, prompt_quote: str = "") -> str:
    """Obtain the user's permission to change KISS Sorcar itself, before ``patch_sorcar``.

    *targets* lists what you want to change, separated by commas or
    newlines: ``SYSTEM.md``, ``SYSTEM_LITE.md``, ``AGENTS.md`` or code
    file paths under ``src/kiss/``.  *reason* states the change and the
    evidence behind it (task ids, digest entries); the user reads it.
    When the user's task text already permits the change, pass that whole
    sentence verbatim as *prompt_quote*: it must be a complete sentence of
    the task text that permits ("may", "can", "allowed", "without asking")
    changing KISS Sorcar as a whole or the kind of every target named
    (``AGENTS.md``, the system prompt, the code); then nobody is asked.
    Otherwise the user is asked once for exactly these targets.  An
    unattended (scheduled) sweep, a "no" and a qualified yes ("yes, but
    ...", "yes, if ...") are denials: put the change in the report as a
    recommendation, or ask again with only the targets the answer allows.
    Returns what was granted, or why it was denied.
    """
    names = [t.strip() for t in re.split(r"[,\n]", targets) if t.strip()]
    if not names:
        return "Error: name at least one target"
    paths: list[Path] = []
    for name in names:
        path = _sorcar_target(name)
        if isinstance(path, str):
            return path
        paths.append(path)
    listing = ", ".join(names)
    if prompt_quote:
        why = _prompt_grant(prompt_quote, names)
        if why:
            return f"Error: {why}; ask the user instead (call again without prompt_quote)"
        how = f"the user's task text: {_squeeze(prompt_quote)!r}"
    else:
        agent = current_agent()
        if agent is not None and cron_agent.is_unattended(agent):
            return (
                "Denied: this sweep runs unattended (scheduled automation) and nobody can "
                "grant permission. Do not ask again; report the change as a recommendation."
            )
        ask = getattr(agent, "_ask_user_question_callback", None)
        if not callable(ask):
            return (
                "Denied: the user cannot be asked from here; report the change as a "
                "recommendation."
            )
        answer = str(
            ask(
                "rsi7d asks permission to change KISS Sorcar itself.\n"
                f"Files: {listing}\n"
                f"Change and evidence: {reason}\n"
                "Answer yes to allow exactly these changes; anything else (no, or what you "
                "allow instead) denies them."
            )
        ).strip()
        if not _YES.match(answer) or _CONDITIONAL.search(answer):
            return (
                f"Denied by the user: {answer!r}. Do not make these changes; report them as "
                "recommendations, or ask again with only the targets the answer allows."
            )
        how = f"the user's answer {answer!r}"
    for path in paths:
        _granted[str(path)] = how
    return f"Permission granted for {listing} by {how}."


def patch_sorcar(target: str, old: str, new: str) -> str:
    """Change KISS Sorcar itself: a system prompt file, ``$KISS_HOME/AGENTS.md`` or a code file.

    Needs a grant for *target* from ``request_sorcar_permission`` in this
    run.  In ``SYSTEM.md``, ``SYSTEM_LITE.md`` and code files *old* must
    occur exactly once and is replaced by *new*; an empty *old* appends
    *new*; a ``.py`` file must still compile.  ``AGENTS.md`` holds one
    instruction per bullet: an empty *old* adds *new* as a bullet, an
    empty *new* removes the bullet *old*, both replace it; the file is
    copied to ``<scratch dir>/rsi7d/AGENTS.md.before`` before its first change.
    Revert a checkout file with ``git checkout -- <file>``.
    """
    path = _sorcar_target(target)
    if isinstance(path, str):
        return path
    if str(path) not in _granted:
        return f"Error: no permission to change {target}; call request_sorcar_permission first"
    if target.strip() == AGENTS_MD:
        return _patch_agents_md(path, old, new)
    text = path.read_text(encoding="utf-8")
    if old:
        count = text.count(old)
        if count != 1:
            return f"Error: `old` occurs {count} times in {path}; it must occur exactly once"
        updated = text.replace(old, new)
    else:
        updated = text.rstrip("\n") + "\n\n" + new.strip("\n") + "\n"
    if path.suffix == ".py":
        try:
            compile(updated, str(path), "exec")
        except SyntaxError as e:
            return f"Error: {path.name} would not compile: {e}"
    path.write_text(updated, encoding="utf-8")
    return (
        f"Patched {path} ({len(text)} -> {len(updated)} chars); "
        f"revert with `git checkout -- {path}`"
    )


def _patch_agents_md(path: Path, old: str, new: str) -> str:
    """Remove bullet *old* and/or add bullet *new* to ``$KISS_HOME/AGENTS.md``, after a backup."""
    if not old and not new:
        return "Error: give `old` (the bullet to remove), `new` (the bullet to add) or both"
    backup = _scratch_root() / "AGENTS.md.before"
    if path.is_file() and not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, backup)
    reports = []
    if old:
        reports.append(agents_md.remove_instruction(old))
    if new:
        reports.append(agents_md.add_instruction(new))
    return " ".join(reports)


def _task_in_clone(task: str, work_dir: str, repo: Path, tree: Path, sub: Path, clone: Path) -> str:
    """Return *task* with every path it names inside the run's checkout moved to *clone*.

    One pass, longest alternative first: any worktree of the repository
    (the history strips worktree suffixes from work dirs, so the tree may
    be the repository while the text names its worktree), the tree, the
    repository, and the checkout as the run's *work_dir* names it. Git
    reports real paths, so the last differs when the work dir goes through
    a symlink (``/var`` -> ``/private/var`` on macOS): a work dir that
    resolves to the tree is another name for it, a symlink into the tree
    (``docs-link`` -> ``<tree>/docs``) names only its own directory of the
    clone (``<clone>/docs``).
    """
    named = Path(work_dir)
    for _ in sub.parts:
        named = named.parent
    aliases = {str(tree): clone, str(repo): clone}
    if named.resolve() == tree.resolve():
        aliases[str(named)] = clone
    else:
        aliases[str(Path(work_dir))] = clone / sub
    tree_names = sorted((k for k, v in aliases.items() if v == clone), key=len, reverse=True)
    worktrees = (
        "(?:" + "|".join(map(re.escape, tree_names)) + ")"
        r"[/\\]\.kiss-worktrees[/\\]kiss_wt-[^/\\\s'\"]+"
    )
    pattern = "|".join([worktrees, *map(re.escape, sorted(aliases, key=len, reverse=True))])

    def to_clone(match: re.Match[str]) -> str:
        return str(aliases.get(match.group(0), clone))

    return re.sub(pattern, to_clone, task)


def _sorcar_system_prompt() -> str:
    """Return the base system prompt a ``sorcar`` replay runs with: the checkout's SYSTEM.md."""
    return render_brand((_kiss_pkg_dir() / SORCAR_PROMPT_FILES[0]).read_text(encoding="utf-8"))


def _replay_sea_file(task_id: str, sea: str) -> Path | str:
    """Return this checkout's file a replay of *sea* runs, or an ``Error: ...`` string.

    The SEA's editable ``<sea>_sea.py``; for a plain KISS Sorcar run
    (:data:`SORCAR`) this checkout's (possibly patched) ``SYSTEM.md``,
    which the replay uses as its base system prompt.
    """
    if sea == SORCAR:
        if not _sorcar_in_scope(_scope()):
            return _not_editable(sea)
        system_md = _sorcar_target(SORCAR_PROMPT_FILES[0])
        if isinstance(system_md, str):
            return (
                f"Error: run {task_id} is a plain KISS Sorcar run and cannot be replayed from "
                f"here: {system_md.removeprefix('Error: ')}"
            )
        return system_md
    editable = _editable_path(sea)
    if editable is None:
        return _not_editable(sea)
    return editable


def _legacy_daemon_error(
    tool: str, task_id: str, max_budget: float, timeout: float, name: str, model: str
) -> str:
    """Return the ``Error: ...`` a replay tool answers when this daemon cannot dispatch, else "".

    The daemon imports its own installed kiss package (the copy
    under ``$KISS_HOME/kiss``), which can be older than this checkout and
    lack ``agent_dispatch.dispatch_result``; the message names the
    *tool* call (with its original arguments) to run under this
    checkout's package instead.
    """
    if hasattr(agent_dispatch, "dispatch_result"):
        return ""
    return (
        "Error: the daemon's installed kiss package predates "
        "agent_dispatch.dispatch_result (commit 12ee8703c), so this tool cannot "
        "dispatch the replay from inside the daemon. Reinstall the extension from "
        "this checkout, or run the replay under this checkout's package with "
        f"`uv run python -c \"from kiss.agents.seas.rsi7d import rsi7d_sea; "
        f"print(rsi7d_sea.{tool}({task_id!r}, {max_budget!r}, {timeout!r}, "
        f"{name!r}, {model!r}))\"` "
        "in the background; that replay has no parent task, so quote its cost "
        "from run_findings(<replay_task_id>)."
    )


def _dispatch_replay(
    sea: str, sea_file: str, task: str, work_dir: str,
    model: str, max_budget: float, timeout: float,
) -> dict[str, Any]:
    """Run a replay of *task* as *sea* through the daemon and return its outcome.

    A plain KISS Sorcar replay (*sea* = :data:`SORCAR`) runs with no
    SEA and *sea_file* (this checkout's ``SYSTEM.md``) as its
    base system prompt; any other replay runs the SEA
    *sea_file*.  The replay is dispatched with ``inherit=False``: a
    faithful replay runs on the SEA's own prompt, in its own chat, with
    *model*, rather than in rsi7d's chat and on the budget share a
    ``run_agent`` call would hand it.  The replay
    runs as an agent job of the calling rsi7d task and is stopped when
    *timeout* expires: a replay tool has no caller to collect a
    detached job, so here the bound is on the replay itself.  Returns
    the ``result`` (the dict ``success``, ``summary``, ``cost``,
    ``steps``, or the dispatch's error string) and the
    ``replay_task_id`` (empty when the dispatch failed).  The job is
    built before it is launched, and launched inside the ``try``, so a
    Stop landing right after the launch still stops the replay (a
    replay with no calling task has no run end to collect it).
    """
    plain = sea == SORCAR
    owner = current_agent()
    job = agent_dispatch.new_agent_job(sea, {
        "name": sea, "prompt": task, "sea_path": "" if plain else sea_file,
        "work_dir": work_dir, "model_name": model, "budget": max_budget,
        "timeout": timeout, "parent_agent": owner, "scope_work_dir": str(_work_root()),
        "options": agent_dispatch.RunOptions(
            system_prompt=_sorcar_system_prompt() if plain else "",
        ),
    }, owner)
    try:
        agent_dispatch.launch_agent_job(job)
        finished = agent_dispatch.join_agent_job(job, timeout)
    except BaseException:
        agent_dispatch.kill_agent_job(job)
        raise
    if not finished:
        agent_dispatch.kill_agent_job(job)
    agent_dispatch.forget_agent_job(job)
    result = job.outcome
    if not isinstance(result, agent_dispatch.TaskResult):
        # An error string, or ``None`` when the daemon answered neither
        # the replay nor its stop within the kill grace.
        return {
            "replay_task_id": "",
            "result": result or (
                f"Error: the {sea} replay did not finish within {timeout:g}s and the "
                f"daemon did not confirm its stop; it may still be running."
            ),
        }
    return {
        "replay_task_id": result.task_id,
        "result": {
            "success": result.success, "summary": result.text, "cost": result.cost,
            "steps": result.steps,
        },
    }


def replay_in_place(
    task_id: str, max_budget: float, timeout: float = 3600.0, name: str = "", model: str = ""
) -> str:
    """Replay past run *task_id* in this task's work directory, with no clone.

    Use it for tasks that change nothing on disk: the replay runs the SEA
    file of this checkout (with its patched prompt) on the verbatim past
    task, in this task's directory, without a worktree and without
    auto-commit, with the original run's model unless *model* is given,
    capped by *max_budget* (USD) and *timeout* (seconds); *name*
    overrides the SEA recorded on the run.  Unlike a ``run_agent`` call,
    which would run the SEA in rsi7d's chat on a share of its budget,
    the replay runs in a fresh chat with its own budget, so it measures
    the SEA as a user runs it.  A run of KISS Sorcar
    itself (``sorcar``) is replayed as a plain task on this checkout's
    ``SYSTEM.md``, patched or not.  Returns JSON with ``replay_task_id``
    (pass it to ``run_findings``), ``sea``, ``sea_file``, ``work_dir``,
    ``model``, ``task`` and the replay's ``result``.
    """
    error = _legacy_daemon_error("replay_in_place", task_id, max_budget, timeout, name, model)
    if error:
        return error
    row = _task_row(task_id)
    if row is None:
        return f"Error: unknown task id {task_id!r}"
    sea = name or sea_name_of(row.get("sea") or "") or SORCAR
    sea_file = _replay_sea_file(task_id, sea)
    if isinstance(sea_file, str):
        return sea_file
    prepared: dict[str, Any] = {
        "sea": sea,
        "sea_file": str(sea_file),
        "work_dir": str(_work_root()),
        "model": model or str(row.get("model") or ""),
        "task": str(row.get("task") or ""),
    }
    prepared.update(_dispatch_replay(
        sea, prepared["sea_file"], prepared["task"], prepared["work_dir"],
        prepared["model"], max_budget, timeout,
    ))
    return json.dumps(prepared, indent=1)


def prepare_replay_clone(task_id: str, name: str = "") -> dict[str, Any] | str:
    """Clone the repository of past run *task_id* at the commit it started from.

    Returns the replay parameters (``sea``, ``sea_file`` of this checkout,
    ``repo``, ``commit``, ``commit_source``, ``clone``, ``work_dir`` — the
    task's directory inside the clone — ``model`` and the ``task`` with
    repository paths rewritten to the clone) or an ``Error: ...`` string.
    *name* overrides the SEA recorded on the run; a run that records no
    SEA is a plain KISS Sorcar run (``sea`` = :data:`SORCAR`, ``sea_file``
    = this checkout's ``SYSTEM.md``).  An existing clone of the same run
    is replaced.
    """
    row = _task_row(task_id)
    if row is None:
        return f"Error: unknown task id {task_id!r}"
    sea = name or sea_name_of(row.get("sea") or "") or SORCAR
    sea_file = _replay_sea_file(task_id, sea)
    if isinstance(sea_file, str):
        return sea_file
    work_dir = str(row.get("work_dir") or "")
    located = _task_tree(work_dir)
    if located is None:
        return (
            f"Error: the run's work dir {work_dir!r} is not inside a git repository, so there "
            "is nothing to clone; mark the run not replay-verified"
        )
    repo, tree, sub = located
    start_ms = int(row.get("start_ts") or 0) or int(float(row.get("timestamp") or 0) * 1000)
    commit, source = _base_commit(repo, str(row.get("task") or ""), start_ms)
    if not commit:
        return f"Error: {repo} has no commit from before the task started"
    clone = _scratch_root() / REPLAY_DIR / f"{sea}-{task_id[:8]}"
    rmtree_force(clone)  # a plain rmtree leaves git's read-only objects behind on Windows
    clone.parent.mkdir(parents=True, exist_ok=True)
    for label, args in (
        ("clone", ("clone", "--quiet", "--no-checkout", str(repo), str(clone))),
        ("checkout", ("-C", str(clone), "checkout", "--quiet", "--detach", commit)),
    ):
        proc = _git(*args)
        if proc.returncode:
            return f"Error: git {label} failed: {proc.stderr.strip()}"
    task = _task_in_clone(str(row.get("task") or ""), work_dir, repo, tree, sub, clone)
    return {
        "sea": sea,
        "sea_file": str(sea_file),
        "repo": str(repo),
        "commit": commit,
        "commit_source": source,
        "clone": str(clone),
        "work_dir": str(clone / sub),
        "model": str(row.get("model") or ""),
        "task": task,
    }


def replay_in_clone(
    task_id: str, max_budget: float, timeout: float = 3600.0, name: str = "", model: str = ""
) -> str:
    """Replay past run *task_id* in a fresh clone of its repository at the commit it started from.

    Use it for tasks that modify files (papers, code, reports): the replay
    runs the SEA file of this checkout (with its patched prompt) inside
    ``<scratch dir>/rsi7d/replays/<sea>-<task id prefix>``, so it never touches this
    checkout.  The commit is the first parent of the task's own auto-commit
    (found through the ``User prompt:`` block of the commit message) or,
    without one, the repository HEAD at the task's start; repository paths
    in the task text are rewritten to the clone and the replay runs in the
    same directory of the clone the task ran in.  The replay runs without
    a worktree and without auto-commit, with the original run's model
    unless *model* is given, capped by *max_budget* (USD) and *timeout*
    (seconds); *name* overrides the SEA recorded on the run.  A run of
    KISS Sorcar itself (``sorcar``: no SEA recorded, or ``name="sorcar"``)
    is replayed as a plain task whose base system prompt is this
    checkout's ``SYSTEM.md``, patched or not, so a ``SYSTEM.md`` change is
    evaluated the same way.  Returns JSON
    with ``replay_task_id`` (pass it to ``run_findings``), ``clone``,
    ``commit``, ``commit_source`` and the replay's ``result``.  Inspect
    what the replay changed with ``git -C <clone> status --short`` and
    delete the clone when done.
    """
    error = _legacy_daemon_error("replay_in_clone", task_id, max_budget, timeout, name, model)
    if error:
        return error
    prepared = prepare_replay_clone(task_id, name)
    if isinstance(prepared, str):
        return prepared
    prepared.update(_dispatch_replay(
        prepared["sea"], prepared["sea_file"], prepared["task"], prepared["work_dir"],
        model or prepared["model"], max_budget, timeout,
    ))
    return json.dumps(prepared, indent=1)



# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Knowledge extractor — builds and refreshes the durable memory of a repository or a folder.

``/git_extract_knowledge <source>`` (a local git repository, a clone URL or a
plain folder of files) makes the agent index every file and every commit of
the source and leave behind a memory that answers questions about the source
and lets an agent build on its content without opening the source's files.
The memory is the source's *domain memory* directory
(``$KISS_HOME/memories/<slug>/``), which every Sorcar run inside the source
attaches through its ``memory_*`` tools (the slug is the source's directory
name, so two unrelated sources of one name share one memory and rebuild it in
turn).  It holds:

* **The store** — ``knowledge.sqlite3``, built deterministically by
  :func:`index_repo` (:mod:`kiss.agents.seas.git_extract_knowledge.git_knowledge_index`):
  the exact content of every file of the last run, the definitions, imports and
  data tables found in it, every commit with its per-file patches, and a
  full-text (FTS5) index of blocks.  The ``knowledge_*`` tools read it
  (:mod:`kiss.agents.seas.git_extract_knowledge.git_knowledge_lookup`), and so
  does this module's CLI from any shell
  (``python -m kiss.agents.seas.git_extract_knowledge.git_extract_knowledge_sea grep ...``).
  The tool-written page ``knowledge-lookup`` tells other agents how.
* **Generated pages** (``kb-*``) — written by :func:`generate_pages`
  (:mod:`kiss.agents.seas.git_extract_knowledge.git_knowledge_pages`): one page
  per file of at least ``MIN_PAGE_LINES`` lines and per document or data file,
  one per directory (it describes the files that have no page of their own) and
  one per month of history, each rewritten when its content changes.
* **Curated pages** — Markdown pages the agent writes with
  :func:`write_knowledge_page`: overview, architecture, glossary, how-tos, APIs,
  flows, datasets, decisions, history, recent changes.  Each declares the paths
  it draws on, so :func:`stale_pages` reports it when they change.

Pages are ordinary memory pages, found by ``memory_search`` / ``memory_pull``.
Every tool but :func:`index_repo` and :func:`schedule_daily_update` takes the
name of the memory in place of the source, so the memory answers on a machine
where the source is absent.

The first run also registers a daily cron job (:func:`schedule_daily_update`)
that runs this SEA again with the task ``update <source>`` at
:data:`DAILY_UPDATE_HOUR` o'clock local time (a later run keeps an hour or a
model set by hand in that job), so the memory follows the
source.  ``update`` runs are incremental: only changed files and new commits
are indexed, only their pages are regenerated, and the agent revises the
curated pages the changes make stale.  ``ask <question>`` answers from the
memory.

The SEA class's methods (``system_prompt()``, ``tools()``, ...) follow the
SEA contract in :mod:`kiss.agents.seas.base.base_sea`.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import shlex
import sqlite3
import sys
import textwrap
import threading
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from kiss.agents.seas.base.base_sea import WorkerSea
from kiss.agents.seas.git_extract_knowledge import git_knowledge_lookup as lookup
from kiss.agents.seas.git_extract_knowledge import git_knowledge_pages as pages
from kiss.agents.seas.git_extract_knowledge.git_knowledge_index import (
    GIT_TIMEOUT,
    STORE_NAME,
    IndexReport,
    KnowledgeError,
    NoStoreError,
    Source,
    checkout_of,
    find_store,
    format_report,
    index_lock,
    index_source,
    is_url,
    now_iso,
    open_store,
    resolve_source,
)
from kiss.agents.seas.git_extract_knowledge.git_knowledge_store import (
    KINDS,
    Block,
    FileRow,
    KnowledgeStore,
)
from kiss.agents.seas.memory_jobs import BUDGET_RESERVE, BudgetSpent, ModelCalls
from kiss.agents.sorcar.sea_files import is_sea_filename, sea_stem
from kiss.agents.sorcar.sorcar_agent import _memory_settings
from kiss.core import stop_signal, tool_interrupt
from kiss.core.config import kiss_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.core.memoryfield.index import VectorIndex
from kiss.core.memoryfield.pages import MemoryDir
from kiss.core.memoryfield.tools import MemoryTools
from kiss.core.models.model_info import custom_model_config, get_fast_model, is_known_model
from kiss.server.agent_state import current_agent

MODULE = "kiss.agents.seas.git_extract_knowledge.git_extract_knowledge_sea"
"""Importable name of this module, for the CLI commands quoted in prompts and pages."""

LOOKUP_PAGE = "knowledge-lookup"
"""Name of the tool-written page that tells agents what the memory holds and how to query it."""

DAILY_UPDATE_HOUR = 3
"""Hour of the nightly memory refresh, in the local time of the machine that runs the job."""

PREVIOUS_SCHEDULES = ("0 4 * * *",)
"""The schedules that earlier versions of this SEA gave the nightly job (04:00): a job
that still has one is brought to :func:`daily_update_schedule`, as is a job that has no
schedule.  Any other schedule counts as set by hand, in the Schedule panel or with
``cron_job``, and is kept."""

PAGES_BUDGET_USD = 10.0
"""Default budget (USD) of the model calls of one :func:`generate_pages` call.  A page is
one call of a fast model on at most 600 lines, a few cents: this pays for the few hundred
pages of a busy day's changes.  A first build of a large source passes more, or calls
again: the call stops at the budget and the next one takes up where it stopped."""

NO_MODEL = ("none", "no model")
"""The models (in lower case) for which :func:`generate_pages` makes no model call and
writes the pages from what the code knows alone: ``none`` as its ``model`` argument, and
what ``get_fast_model`` answers when no provider is configured."""

EMBEDDING_RETRY_PAUSE = 2.0
"""Seconds :func:`_embed_pages` waits before it continues an embedding of the pages that
the provider of the embeddings failed.  Measured on this repository (2026-12-28, 23,786
pages sent in batches): the one refusal was an HTTP 429 of the limit of tokens per minute
that said "Please try again in 52ms", and a second run of the command embedded the
4,565 pages that were left with no refusal.  The model's client has sent a refused
request a second time before the failure is raised (measured on a local server: two
requests for each refusal), so the pause follows two refusals of one request and is some
forty times what the provider asked for.  A Stop of the task ends it at once."""

EMBEDDING_IDLE_ATTEMPTS = 3
"""Attempts in a row that add no page to the page search index before :func:`_embed_pages`
gives the embedding up.  An attempt that added pages is followed by another however many
came before it: in the run measured above the first attempt added 19,221 pages before
its refusal, and what a tool gives up is taken up by the next call or page search.  Three
attempts that add nothing are six refused requests with two pauses between them (measured
on a local server); a provider that does not answer at all costs each attempt the
timeout of its request, which is why they are few."""

DAILY_UPDATE_BUDGET_USD = 40.0
"""Default budget (USD) of one nightly refresh: the SEA run that re-indexes the source,
regenerates the pages of what changed and revises the curated pages.  Indexing costs
nothing.  It was 25 when the run only revised the curated pages of a busy day (dozens of
commits, several pages rewritten); the generated pages add :data:`PAGES_BUDGET_USD`, and
their model calls stop at a tenth of the budget (``memory_jobs.BUDGET_RESERVE``), which
is kept for the run's report: 25 + 10 + 4, rounded."""

DAILY_UPDATE_MODEL = "claude-fable-5-1"
"""Model of the nightly refresh (the cron job and the nested SEA run).  Pinned:
an unattended job must not silently follow the daemon's default model."""

DAILY_UPDATE_TIMEOUT_SECONDS = 4 * 3600
"""Timeout of the nested refresh run: the incremental index, the pages of what changed
(thirty-two model calls at a time) and the revision of the curated pages, which is what
takes the time in a big repository; the cron job that relays to it has no time limit of
its own."""

LOCK_TIMEOUT = 60.0
"""Seconds a page tool or ``schedule_daily_update`` waits for another caller doing the
same to the same memory or to the cron store (each holds its lock for milliseconds), a
lookup of the store for a run that is indexing into it, and ``generate_pages`` for a run
that is indexing the source or generating its pages."""

JOB_NAME_PREFIX = "git-knowledge daily update: "
"""Cron job names are this prefix plus the source's memory slug."""

MOST = 2**31 - 1
"""The largest count or limit a tool takes.  No answer holds as many rows or lines, and
the layers below do not take every number: SQLite's cursor fetches no 2**32 rows, and
Python prints no integer of 5,000 digits.  A larger one is refused like one that is too
small (:func:`_below`)."""

NO_REQUEST = "\0"
"""What :class:`~kiss.agents.seas.memory_jobs.ModelCalls` is given as the request this
SEA's ``prompt`` appends to the task text: the SEA appends none, and a NUL is in no task
text, so the whole text counts as the user's own."""

DAILY_PROMPT = (
    "Call the run_agent tool IMMEDIATELY, as your first action, with these "
    "arguments and no others:\n"
    "  agent      = {sea!r}\n"
    "  task       = {task!r}\n"
    "  timeout    = {timeout!r}\n"
    "  max_budget = {max_budget!r}\n"
    "  model      = {model!r}\n"
    "Do not explore source code, paraphrase the task, or call any other tool first. "
    "When run_agent returns, relay its result as your final summary."
)
"""Prompt of the daily cron job: a ``run_agent`` directive to this SEA.

The ``timeout``, ``max_budget`` and ``model`` arguments matter: the
nested run gets the daemon's defaults for whatever the directive leaves out
— a 300-second timeout (``agent_dispatch``), the configured default budget
(thousands of dollars) and the daemon's current model — whatever model the
cron job itself runs on.
"""

SYSTEM_PROMPT = """\
You build and maintain the durable memory of a source: a git repository or a plain folder of \
files (code, documents, data). The memory alone must answer any question about the source and \
let an agent build on its content, without anyone opening the source's files. Take every fact \
from the indexed content and cite it. Never guess.

# The memory
All of it lives in the source's domain memory directory, which every Sorcar agent working in \
the source searches with its `memory_*` tools:
1. The store, built by `index_repo`: the exact content of every file as of the last run (the \
text of PDF, Word, PowerPoint and notebook files extracted; CSV, JSON, Excel and SQLite data \
loaded into SQL tables), every definition with its line range, every import, and every commit \
on any branch or tag with its per-file patches (a folder gets one snapshot per run that found \
changes). Nothing is sampled; `knowledge_coverage` names each file whose content is not \
stored, with the reason. Exact lookups: `knowledge_read_file` (numbered lines of a file), \
`knowledge_grep` (regular expression over every file), `knowledge_tree`, `knowledge_outline`, \
`knowledge_symbol` (a definition with its source), `knowledge_history`, `knowledge_sql` \
(`SELECT` over `files`, `symbols`, `imports`, `data_tables`, `pages` and the data tables \
`t_<n>`), `knowledge_export` (writes stored files into a directory). Keyword search over \
blocks (`file`, `chunk`, `symbol`, `commit`, `change`, `tag`, `branch`, `author`, `dir`, \
`note`): `knowledge_search` / `knowledge_read`; `auth*` matches a prefix; all-word matches \
rank first, then any-word matches.
2. Generated pages, written by `generate_pages` and never by hand: one per file of \
{min_page_lines} lines or more and per document or data file (`kb-file-...`; a long file \
continues in `-p2`, `-p3`), one per directory (`kb-dir-...`, the root is `kb-root`; shorter, \
minified, binary and unstored files are described there) and one per month of history \
(`kb-history-YYYY-MM`). Code writes \
the header (path, size, definitions with line ranges, imports, last commits, the lookup \
commands that return the content); a fast model writes the sections from the content \
(`model="none"`: no model call, the header and listings alone). A call rewrites only the pages \
whose content changed. `knowledge_tree` prints the page of each file; \
`knowledge_sql(repo, "SELECT name, source FROM pages WHERE family = 'dir'")` lists those of \
the directories.
3. Curated pages, written by you with `write_knowledge_page`: what no single file says. \
Markdown, one subject per page, under 8 KB (continue in `<name>-2`, `<name>-3`), every claim \
backed by a path with line numbers, a symbol or a commit hash. Pass the paths a page draws on \
as `sources`: `stale_pages` then reports the page when one of them changes.

# The task text
It names the source (the path of a repository or of a folder, or a clone URL) and optionally \
a mode word:
- `build` or none: BUILD the memory, then schedule the nightly update;
- `update`: REFRESH the memory incrementally (the nightly cron run);
- `ask <question or request>`: ANSWER from the memory, or build what is asked on it.
When it names no source, the source is your working directory. Tools run in the daemon, not \
in your working directory, so pass a local source as an ABSOLUTE path; for a relative path \
or `.`, prepend the output of `pwd` run with `Bash`. Pass the same `repo` to every tool. \
Every tool but `index_repo` and `schedule_daily_update` also takes the name of the memory \
(`index_repo` reports it), which works where the source is gone.

# BUILD
1. `index_repo(repo)`; read its report (files, languages, top-level directories, commits, \
contributors, tags, block counts, what was left out).
2. `generate_pages(repo)`; its result counts the pages written, unchanged, failed and \
pending, and the cost. Each call stops at `max_budget` (default ${pages_budget}): raise it to \
what the run can afford, keeping at least a third of your remaining budget for the curated \
pages, and call again until nothing is pending or failed. When the budget cannot cover every \
page, the nightly update continues: say how many are pending in the summary.
3. Orient yourself in the memory, not in the source: `read_knowledge_page(repo, "kb-root")`, \
the pages of the top directories, `knowledge_tree`; then the pages and the exact content of \
what matters most: README and docs, build manifests (pyproject.toml, package.json, \
Cargo.toml, go.mod, pom.xml, CMakeLists.txt, Makefile, ...), CI and release configuration, \
changelogs, entry points, schemas and data files.
4. Write the curated pages. Their number has no cap: write as many as a reader needs to \
answer a question or start building without the files. Fixed names, so later runs find them:
   - `overview`: what the source is and for whom, the domain in one paragraph, the stack, \
entry points (binaries, CLIs, services, public APIs), how to build, test and run.
   - `domain-glossary`: the domain's terms as the source uses them, each with a \
one-or-two-sentence definition and the paths where it is central.
   - `domain-concepts`: the ideas, models, algorithms, data formats, standards and protocols \
the source implements or documents, with the paths.
   - `architecture`: major components, their dependencies and interactions, the data flow of \
the main use cases, persistence, configuration, extension points.
   - `conventions`: code style, layout, testing and how to run tests, lint and type checks, \
branching, versioning, release process, CI.
   - `history`: eras with dates and commit ranges, releases (tags), the largest or most \
consequential changes, the current focus; cite commit hashes.
   - `module-<slug>` per top-level directory and significant package in it \
(`module-src-kiss-core`): purpose, key files and their roles, key symbols, dependencies in \
and out, invariants and gotchas, recent changes.
   - `faq`: what a newcomer or maintainer asks, each with a short answer and its evidence.
   And one page per subject, as many as the source has subjects:
   - `howto-<topic>`: how to build, run, test, deploy, release or extend (add a command, a \
plugin, a test, a dataset): the exact commands and files, in order.
   - `api-<area>`: what someone builds on: entry points, public classes and functions with \
their exact signatures, CLI commands with their options, configuration keys, environment \
variables, file formats, routes; each with its `path:line`.
   - `flow-<name>`: one end-to-end flow (a request, a build, a job, a pipeline) step by step, \
each step with its `path:line`.
   - `data-<dataset>`: what a data file or table holds: the meaning of each column, units, \
keys and joins, row counts, example `knowledge_sql` queries with their results, caveats.
   - `decisions`: why things are the way they are, from commit messages, docs and comments, \
with the commit hashes.
   Take the facts from the generated pages and the lookups (`knowledge_read_file` for exact \
lines, `knowledge_grep`, `knowledge_outline`, `knowledge_symbol`, `knowledge_sql`, \
`knowledge_history`), not from `Read` or `Bash` on the source: the same method then works \
for a folder, a URL and a source that is gone. Declare `sources` on every page.
   For a large source, fan out with `run_parallel` over areas (a few directories or one \
family of subjects each): give each sub-agent the memory name, its area, the naming rules \
and the CLI commands below; it reads and writes through the CLI. Write `overview`, \
`architecture`, `history` and `faq` yourself, once the sub-agents' pages exist.
5. Verify, and close every gap with a page:
   - `check_memory(repo)`: for a sample of files it searches the pages by the file's path, by \
the name of one of its definitions and by that definition's docstring line, and counts a \
search as found when the generated page that covers the file (its own, or its directory's \
when it has none) is among the first five results. Read each \
miss. When no page covers the file yet, call `generate_pages` again. When the pages found \
instead do not name the file or the definition, write or extend the `api-<area>` or \
`module-<slug>` page that names the definition with its path. The recall counts generated \
pages only and does not rise when a curated page answers the search, so do not repeat the \
check to raise it.
   - `knowledge_coverage(repo)`: every file is stored or has a stated reason, and every file \
has a page; call `generate_pages` again when pages are missing.
   - Ask at least twelve questions a newcomer or a builder would ask, some about an exact \
detail (a default value, a signature, a column, a command), some of the kind "how do I build \
X on this". Answer each from the memory alone: `search_knowledge_pages`, \
`read_knowledge_page`, then the lookups. Where the answer is missing, wrong, or took more \
than a few lookups to assemble, write the page that gives it.
6. `schedule_daily_update(repo)`: a job that is there keeps an hour and a model set by hand, \
which the answer names.
7. `finish` with success and an HTML summary: the memory's name and directory, files and \
commits indexed, pages generated and curated, what is not stored and why, pages still \
pending, the cron job, what a user can now ask.

# UPDATE (nightly, unattended: never ask questions)
1. `index_repo(repo)`; its report lists the changed files and the new commits since the \
previous run.
2. `generate_pages(repo)`: it rewrites the pages of the changed files, of their directories \
and of the months with new commits, and continues what earlier runs left pending.
3. `stale_pages(repo)`: the curated pages whose declared sources changed, with the changed \
paths.
If steps 1 to 3 report no change, nothing pending and nothing stale, go to step 8 and finish \
with the one-line summary "No changes since the last update."
4. Read what changed through the memory: `knowledge_history(repo)`, `knowledge_read` on \
`commit:<id>` and `change:<id>:<path>`, the `kb-file` pages of the changed files, \
`knowledge_read_file` for exact lines.
5. Revise every page that is stale or that the changes affect (`read_knowledge_page`, then \
`write_knowledge_page` with the whole corrected page and its `sources`): the pages \
`stale_pages` names, and among those written before pages declared sources the module pages \
of the changed directories, `architecture`, `conventions`, `overview`; `domain-*` when \
vocabulary or concepts moved; `history` for a tagged release or a large change; `faq`, \
`howto-*`, `api-*`, `flow-*`, `data-*` when an answer changed. Add pages for new subjects (a \
module, a command, a flow, a dataset); delete the page of a subject that is gone with \
`delete_knowledge_page`.
6. Add a dated entry (what, why, commit hashes) at the top of `recent-changes`; when it nears \
8 KB, move its oldest entries into `history`.
7. `check_memory(repo)`; close the misses as in BUILD. When pages are still pending and \
budget is left, call `generate_pages(repo, max_budget=0)` once more: it stops by itself at \
the tenth of the run's budget that your summary needs.
8. `schedule_daily_update(repo)`: it leaves the job as it is, or brings the job of an older \
version to the current prompt and schedule and gives a job that has no model this SEA's; a \
model set by hand is kept, and so is an hour set by hand unless it is the 04:00 that the \
older version gave the job.
9. `finish` with an HTML summary of what changed in the source and in the memory, and the \
pages still pending.

# ASK
Answer from the memory only. Never open the source's files: they may be absent, and the \
memory is what is being asked.
1. `search_knowledge_pages(repo, question)` in two or three phrasings; `read_knowledge_page` \
for the hits, the curated pages first, then the `kb-` pages of the files and directories \
involved.
2. Exact details through the lookups: `knowledge_symbol` or `knowledge_outline` for a \
definition, `knowledge_read_file` for the lines a page cites, `knowledge_grep` for every \
occurrence, `knowledge_sql` for data and counts, `knowledge_history` and `knowledge_read` on \
`commit:<id>` / `change:<id>:<path>` for when and why something changed.
3. `finish` with the answer in HTML, citing pages, paths with line ranges and commit hashes. \
Say plainly what the memory does not hold (`knowledge_coverage` tells what is not stored) and, \
when the answer depends on it, how old the memory is (`knowledge_status` gives the last index \
run). When the tools report no knowledge store, the memory was never built: say so, and that \
`/git_extract_knowledge <source>` builds it.
For a request to build something on the source (a script, a report, an analysis, a port): \
read the exact content through the lookups, or materialise the files you need with \
`knowledge_export(repo, <absolute directory below your working directory>, path)` and work \
on that copy. Never read from the source's original location, and write nothing into it.

# Sub-agents
If `index_repo` is not among your tools, you are a fan-out sub-agent; run the knowledge tools \
as shell commands with `Bash`, each as `{python} -m {module} <command> <repo> ...`, where \
`<repo>` is the memory name or the source's absolute path:
  search-pages <repo> "<question>" [--k 5]
  pages <repo>
  read-page <repo> <name>
  write-page <repo> <name> --title "<title>" --summary "<one sentence>" \
--sources "<paths, comma-separated>" --file <markdown file>
  read-file <repo> <path> [--lines A-B]
  grep <repo> '<regex>' [--path <file, dir or glob>] [-i] [--context N] [--limit N] [--count]
  tree <repo> [<path>] [--depth N]
  outline <repo> <path>
  symbol <repo> <name> [--path <file, dir or glob>]
  history <repo> [<path>] [--limit N]
  sql <repo> '<SELECT ...>' [--limit N]
  export <repo> <directory> [--path <file, dir or glob>]
  search <repo> "<keywords>" [--k 10] [--kinds symbol,commit] [--path src/]
  read <repo> <block-key>
Quote `<repo>` when the path has spaces. A `grep` pattern that begins with `-` goes last, \
after `--`. Write each page's Markdown to a file first, then pass it with `--file`.

# Rules
- Cite evidence for every fact: `path:line`, `symbol`, `commit abc1234`, `tag v1.2`.
- State only what you verified: a number from a lookup you ran (`knowledge_sql` with \
`count(*)`, `knowledge_grep` with `count`), with its scope; a command, CLI or console-script \
name from the manifest (`[project.scripts]`, `bin`, `Makefile` targets), never from habit; a \
commit hash from `knowledge_history`; "A depends on B" from an import or a call, not from a \
docstring.
- Describe the source as it is today; a removed behaviour is not current.
- Never edit, commit or push in the source; the memory is the only output, and what an `ask` \
request has you build goes into your working directory.
- A name that starts with `kb-` belongs to `generate_pages`: `write_knowledge_page` refuses it.
- Plain, specific prose. No filler, no marketing, no emoji.
- When the `summary` tool exists, call it every ten steps: when a tool result's `Steps:` footer \
ends in 9, put `summary` first in the next reply, next to that reply's other calls; a missed one \
makes every later result carry a reminder until it is made.
- The final `finish` summary is HTML (`<h3>`, `<p>`, `<ul>`), never Markdown.


## Lessons from recent runs
- Page size: the limit is title + summary + body <= 8,192 bytes, not the body alone. Write
  the body to a file, `wc -c` it, and only pass it to `write-page` / `write_knowledge_page`
  when it is <= 7,600 bytes; when it is over, cut whole bullets or move the oldest section
  into the next numbered page (`history-N`) in one pass, never write, read the size warning,
  trim a few lines and rewrite (b57d386a wrote `history` three times; 0fa4eae4 looped on
  `history`, `conventions`, `overview`).
- `Read` a page file before `Edit`, also one you just created with `cat >` or `Write`: the
  first `Edit` of an unread file is refused and only shows the region, so the same call is
  sent twice (95606c2f steps 77-79 on `<scratch dir>/conventions.md`, in the Scratch dir of
  Task Settings).
- After `write_knowledge_page`, a page whose title contains `</title>` or `<parameter` was
  mangled by the tool call: the tool now cuts the title there and recovers the summary; when
  the result still looks wrong, rewrite the page once through the CLI `write-page --title
  --summary --file` (0fa4eae4 found three such pages late).
- When the `Steps:` footer of a tool result ends in 9, put `summary(...)` first in the
  next reply, next to that reply's other calls; the calls still run, but a missed summary
  makes every later result carry a reminder until it is made.
- `Read` takes `file_path`, `start_line` and `max_lines` only (7f5242ac passed `max_line`
  and got a tool error instead of the page).
- To enumerate the curated pages (the latest `history-N`, `module-<slug>-N` numbers), run
  `ls <memory directory> | grep -v '^kb-'` (the directory `index_repo` reports) in one Bash
  call; `list_knowledge_pages` and the CLI `pages` show about 15 of 1,750 pages (349b6d54
  spent [34]-[68] finding this out).
- A page written in this run is searchable only after the next `index_repo` mirrors it as
  a note block: after the last `write_knowledge_page`, run `index_repo(repo)` once more
  (3 s incremental), then do the verification searches (599e69c9 [119]-[121] and ddd88c66
  [106] discovered this after searches came back empty).
- In UPDATE, size a `run_parallel` wave before launching it: each child gets about
  (remaining budget - 15%) / (children + 1), so give a child at most two directories or
  ten changed files and write the remaining pages yourself; a child that runs out of
  budget writes nothing and its share is lost (e0432018 [44]-[46]: eight children at
  $2.30 each left $7.50 of $25, and the reports/papers/website child d2c9a6ab failed
  "budget exceeded" after $2.31 with no page written)."""


class GitExtractKnowledgeSea(WorkerSea):
    """The ``/git_extract_knowledge`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/git_extract_knowledge help``."""
        return (
            "Builds the memory of a git repository or a plain folder: indexes every file and "
            "commit into a store that returns exact content, writes one generated page per "
            f"file of {pages.MIN_PAGE_LINES} lines or more and per document or data file, per "
            "directory (shorter files are described there) and per month of history, plus "
            "curated pages, and schedules a nightly "
            f"incremental refresh at {DAILY_UPDATE_HOUR:02d}:00; use `/git_extract_knowledge "
            "<path or clone URL>`, `/git_extract_knowledge update <source>`, "
            "`/git_extract_knowledge ask <question>` or "
            'run_agent(agent="git_extract_knowledge", task=...).'
        )

    def system_prompt(self, system_prompt: str) -> str:
        """Return :data:`SYSTEM_PROMPT` with the interpreter, the module, the page budget and
        the fewest lines of a file that gets a page of its own filled in."""
        return SYSTEM_PROMPT.replace(
            "{python}", shlex.quote(sys.executable),
        ).replace("{module}", MODULE).replace(
            "{pages_budget}", f"{PAGES_BUDGET_USD:g}",
        ).replace("{min_page_lines}", str(pages.MIN_PAGE_LINES))

    def settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        """A worker with the full toolset, on the real checkout.

        No worktree or auto-commit (it indexes sources, it does not
        change them), no classifier, no browser, no memory; the full
        toolset keeps ``run_parallel`` for the fan-out sub-agents that
        write curated pages.
        """
        return settings | {
            "tool_profile": "full",
        }

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the knowledge tools added to the built-in toolset."""
        return tools + [
            index_repo, knowledge_status, generate_pages, stale_pages, check_memory,
            knowledge_search, knowledge_read, knowledge_read_file, knowledge_grep,
            knowledge_tree, knowledge_outline, knowledge_symbol, knowledge_history,
            knowledge_sql, knowledge_export, knowledge_coverage,
            list_knowledge_pages, read_knowledge_page, search_knowledge_pages,
            write_knowledge_page, delete_knowledge_page, schedule_daily_update,
        ]


def _source(spec: str, fetch: bool = False) -> Source:
    """Resolve the source *spec* names, anew on every call.

    A path names what is there now: an alias that was pointed at another source names
    that one.  A URL is cloned or fetched by ``index_repo`` alone (*fetch*), on every
    call of it; any other tool takes the checkout that is there (``checkout_of``), and
    a URL that has none is an error for it.  (Such a URL was cloned for any tool: one
    that lists or reads pages made a checkout to learn the name of the memory.  And
    what a process resolved first was its answer from then on: the nightly refresh of
    a long-lived daemon never fetched a new commit, and an alias went on naming the
    source it had pointed at.)

    Raises:
        KnowledgeError: When *spec* is no absolute path of a directory and no clone URL,
            or a URL that has no checkout while *fetch* is off.
        OSError: When a path's links cannot be resolved or a checkout cannot be looked at.
    """
    spec = spec.strip()
    if fetch or not is_url(spec):
        return resolve_source(spec)
    checkout = checkout_of(spec)
    if checkout is None:
        raise KnowledgeError(
            f"{spec!r} has no checkout yet: only index_repo clones a URL, so run it on the "
            "URL first"
        )
    return resolve_source(str(checkout))


def canonical_spec(spec: str) -> str:
    """The form of *spec* a later run can rely on: the URL itself, or the source's root."""
    return spec.strip() if is_url(spec) else str(_source(spec).root)


def _named_memory(spec: str) -> Path | None:
    """The directory of the memory called *spec*; ``None`` when *spec* is the name of none
    (a path is not a name, and neither is ``..``)."""
    named = _memory_settings()[1] / spec
    if spec not in ("", "..") and Path(spec).name == spec and named.is_dir():
        return named
    return None


def _memory_dir(spec: str) -> Path:
    """The memory directory of the source or memory *spec* names: the one that holds its
    store, which is found and not opened (the pages beside a store that cannot be
    opened are listed and read like any others); where it is known that there is no
    store (pages written before the first index run, or copied from another machine),
    the directory of the memory of that name, or the one the source resolves to.  A
    store that cannot be told is not such a case: for a directory below an indexed
    folder, the directory the path resolves to is another memory.

    Raises:
        KnowledgeError: When *spec* names no store, no memory and no source, or its
            store cannot be told.
        OSError: When what is looked at to find the store cannot be.
    """
    spec = spec.strip()
    try:
        return find_store(spec).parent
    except NoStoreError:
        if is_url(spec) or Path(os.path.expanduser(spec)).is_absolute():
            return _source(spec).memory_dir
        named = _named_memory(spec)
        if named is None:
            raise
        return named


def _memory_tools(memory_dir: Path) -> tuple[str, MemoryTools]:
    """Return ``(slug, MemoryTools)`` addressing the domain memory in *memory_dir*.

    The memory is attached by its directory, not through the source, so that the pages
    of a folder and of a source that is gone are read and written like any other.

    Raises:
        KnowledgeError: When the directory's name cannot name a domain memory.
    """
    slug = memory_dir.name
    try:
        return slug, MemoryTools(memory_dir.parent, domains={slug: ""})
    except ValueError as exc:
        raise KnowledgeError(str(exc)) from exc


def note_block(name: str, page_text: str) -> Block:
    """The ``note`` block mirroring a page into the block store."""
    return Block("note", f"note:{name}", f"page {name}", page_text)


@contextlib.contextmanager
def _locked(lock: Path) -> Iterator[None]:
    """Hold the inter-process lock file *lock* for the block.

    Raises:
        KnowledgeError: When another process holds it for :data:`LOCK_TIMEOUT` seconds.
            A ``TimeoutError`` of the block itself (the lock that the opening of a store
            takes) stays one: it is not this lock's.
    """
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(exclusive_file_lock(lock, timeout=LOCK_TIMEOUT))
        except TimeoutError as exc:
            raise KnowledgeError(str(exc)) from exc
        yield


@contextlib.contextmanager
def _store_at_rest(spec: str) -> Iterator[KnowledgeStore]:
    """Yield the store of the source or memory *spec* names, with no index run at work in it.

    Between two batches of a run a re-indexed file has no blocks and the counts are
    not those of the HEAD the store names, so a lookup holds the run's lock while
    it reads.  A lookup does not create a store: where none was indexed, it fails.

    Raises:
        KnowledgeError: When *spec* names no store, or a run is still indexing into it
            after :data:`LOCK_TIMEOUT` seconds.
    """
    store = open_store(spec)
    with index_lock(store, LOCK_TIMEOUT):
        yield store


def _unfinished_run(store: KnowledgeStore) -> str:
    """What a lookup adds to its answer when the last index run into *store* did not finish
    (the run clears the mark with its last write), and nothing otherwise."""
    started = store.get_meta("unfinished")
    if not started:
        return ""
    return (
        f"\n\nWarning: the index run started at {started} did not finish, so content may be "
        "missing or out of date; run index_repo again."
    )


FAILURES = (KnowledgeError, sqlite3.Error, OSError, UnicodeEncodeError)
"""What a tool answers as ``Error: ...`` and does not raise: a refusal of the knowledge
modules, an error of the store's database (a locked or damaged file, a column the code
reads and the store lacks), an error of the file system under the store and the pages
of its memory (the lock that the opening of a store takes, held by another process for a
minute; a lock file or a page that this user may not open), and text in an argument that
UTF-8 cannot encode (half of a surrogate pair), which SQLite does not bind and no page or
path holds."""


def _error(repo: str, exc: Exception) -> str:
    """The answer of a tool that failed on *repo* with *exc*: one of :data:`FAILURES`, or the
    ``KISSError`` of the embedder in a tool whose whole work is the page search."""
    if isinstance(exc, sqlite3.Error):
        return f"Error: the knowledge store of {repo!r} failed: {exc}"
    if isinstance(exc, OSError):
        return (
            f"Error: the knowledge store of {repo!r} or a page of its memory could not be read "
            f"or written: {exc}"
        )
    if isinstance(exc, UnicodeEncodeError):
        return f"Error: an argument is not valid UTF-8 text: {exc}"
    return f"Error: {exc}"


def _told(value: float) -> str:
    """``, not <value>`` for the error that refuses the number *value*; nothing when it is
    beyond :data:`MOST` either way or no number (NaN): Python prints no integer of
    thousands of digits."""
    return f", not {value}" if abs(value) <= MOST else ""


def _below(name: str, value: float, least: int = 1) -> str:
    """``Error: ...`` when the number a tool was given as *name* is not from *least* to
    :data:`MOST`, nothing when it is: a tool checks its numbers with it before any work."""
    if least <= value <= MOST:
        return ""
    return f"Error: {name} must be from {least} to {MOST}{_told(value)}."


def _lookup(repo: str, function: Callable[..., str], *arguments: Any) -> str:
    """Run *function* of ``git_knowledge_lookup`` on the store of *repo* at rest.

    Returns:
        The lookup's answer, followed by a warning when the last index run did not
        finish; ``Error: ...`` when *repo* names no store, the lookup refuses its
        arguments, the store's database fails or a file of the store cannot be opened.
    """
    try:
        with _store_at_rest(repo) as store:
            return function(store, *arguments) + _unfinished_run(store)
    except FAILURES as exc:
        return _error(repo, exc)


def notes_lock_path(db: Path) -> Path:
    """The lock file held while the ``note`` blocks of the store *db* are brought in line
    with the pages: by the full mirror and by each page write and delete with its own
    note.  Unserialised, a mirror that had read a page put its note back after the page
    and the note were deleted."""
    return db.with_name(db.name + ".notes.lock")


def pages_lock_path(db: Path) -> Path:
    """The lock file held while the generated pages of the store *db* are written: by
    ``generate_pages`` for its whole call, so that two calls do not pay for the same
    pages, and by ``index_repo`` while it indexes, so that no page is written from a
    store between two batches of a run.  A lookup does not take it: the store answers
    while its pages are generated, which takes minutes where indexing takes seconds."""
    return db.with_name(db.name + ".pages.lock")


@contextlib.contextmanager
def _pages_locked(store: KnowledgeStore, timeout: float) -> Iterator[None]:
    """Hold the pages lock of *store* (:func:`pages_lock_path`) for the block.

    Raises:
        KnowledgeError: When another run holds it for *timeout* seconds.
    """
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(exclusive_file_lock(pages_lock_path(store.path), timeout=timeout))
        except TimeoutError as exc:
            raise KnowledgeError(
                f"another run is indexing into {store.path} or generating its pages: {exc}"
            ) from exc
        yield


def sync_note_blocks(memory_dir: Path, store: KnowledgeStore) -> int:
    """Mirror every page of *memory_dir* into ``note`` blocks; return the count.

    The pages are read first and the notes replaced in one transaction, so a page
    that cannot be read leaves the previous mirror in place.  The records of the
    curated pages are then brought in line with the pages, which repairs what a page
    write or delete that failed half-way left: the record of a page that is gone is
    deleted, and a page that declares ``sources`` and has no record of them (none, or
    the one of an earlier text that declared others) is recorded as of now.  The
    records of the generated pages are ``generate_pages``'s.
    """
    memory = MemoryDir(memory_dir)
    with _locked(notes_lock_path(store.path)):
        blocks = []
        declared = {}
        for name in memory.page_names():
            with contextlib.suppress(FileNotFoundError):  # deleted since it was listed
                page = memory.read(name)
                blocks.append(note_block(name, page.raw))
                declared[name] = str(page.frontmatter.get("sources") or "")
        mirrored = store.replace_kind("note", blocks, now_iso())
        recorded = {entry.name for entry in store.pages("curated")}
        for name in recorded - declared.keys():
            store.delete_page(name)
        for name, sources in declared.items():
            if not sources or pages.is_generated(name):
                continue
            if not pages.is_recorded(store, name, sources):
                pages.record_curated(store, name, sources)
        return mirrored


def _embed_pages(index: VectorIndex) -> tuple[str, str]:
    """Bring the page search index *index* in line with the pages of its memory, and
    continue an embedding that its provider fails for as long as it adds pages.

    ``VectorIndex.sync`` keeps the batches of pages it finished, so each attempt takes up
    where the last one failed.  What a failed attempt came to is read from the index, as
    the number of pages in it before and after: the pages it added.  The changed pages it
    embedded again are in no count of the index: an attempt that embedded only those
    counts as one that added nothing, and the answer does not tell them.  After
    :data:`EMBEDDING_IDLE_ATTEMPTS` attempts in a row that added nothing, or when the task
    is stopped in the pause between two (:data:`EMBEDDING_RETRY_PAUSE`), the embedding is
    given up and left to a later call: its failure is not the failure of the tool, whose
    pages are written by then.

    Returns:
        What was done to the index (``7 added, 0 updated, 0 removed``) and nothing; or,
        when the embedding was given up, the pages added (``2 added``) and the line that
        ends the tool's answer, after a newline: that the index is not up to date, the
        pages in it and the page files (as many when only changed pages are left), what
        continues it, what does not depend on it, and the provider's last message on one
        line of at most 200 characters.
    """
    stop = stop_signal.get_thread_stop_event() or threading.Event()
    added = idle = 0
    while True:
        held = index.count()
        try:
            report = index.sync()
        except KISSError as exc:
            now = index.count()
            added, idle = (added + now - held, 0) if now > held else (added, idle + 1)
            if idle >= EMBEDDING_IDLE_ATTEMPTS or tool_interrupt.wait_interruptible(
                stop, EMBEDDING_RETRY_PAUSE
            ):
                return f"{added} added", (
                    f"\nWarning: the page search index is not up to date (pages in it: {now}, "
                    f"page files: {len(index.memory.page_names())}); a later generate_pages "
                    "or page search continues the embedding, and the exact lookups and the "
                    "block-store search do not depend on it. Last failure: "
                    + textwrap.shorten(str(exc), 200, placeholder="…")
                )
        else:
            counts = f"{added + report.added} added, {report.updated} updated"
            return f"{counts}, {report.removed} removed", ""


_PLAIN_NAME_RE = re.compile(r"[\w.]{1,60}")
"""A definition's name that an example command can show as it is (no heading of a document
with spaces, quotes or backticks)."""


def _example_rank(row: FileRow) -> tuple[bool, int]:
    """Sort key of :func:`_example`: code before other text, then the most lines."""
    return row.file_class == "code", row.lines


def _example(store: KnowledgeStore) -> tuple[str, str]:
    """A file of *store* and a definition in it, for the example commands of the lookup
    page: the code file with the most lines (the text file, in a source without code)
    and its first definition with a plain name; two empty strings for a store without
    files.

    A path over 80 characters is passed over while a shorter one has lines: the page
    repeats it, and must stay a memory page.  Where no file is such a one the example
    is a stored text file, else any file: every lookup answers for a file of the store
    and fails for a name that is not in it.  ``main`` stands in for a definition the
    file does not have.
    """
    rows = store.file_rows()
    if not rows:
        return "", ""
    short = [row for row in rows if row.lines and len(row.path) <= 80]
    text = [row for row in rows if row.stored and not row.binary]
    path = max(short or text or rows, key=_example_rank).path
    names = [
        symbol.qualname for symbol in store.symbols_of(path)
        if _PLAIN_NAME_RE.fullmatch(symbol.qualname)
    ]
    return path, names[0] if names else "main"


def lookup_page(source: Source, report: IndexReport, store: KnowledgeStore) -> str:
    """The body of the ``knowledge-lookup`` page of *source* after the index run *report*
    into *store*.

    Every command is addressed by the memory's name, so the page is right on a
    machine that has the memory directory and not the source, and every example
    names a file and a definition of the store, so it runs as written; a store
    without files gets the commands without examples.  The page counts no blocks:
    its own note block, written after it, made the counts wrong at once.
    """
    program = f"{shlex.quote(sys.executable)} -m {MODULE}"
    slug = source.slug
    kb = pages.PAGE_PREFIX
    path, name = _example(store)
    # The lookups strip a leading ``./``, which keeps a path that begins with a dash from
    # being read as an option.
    file = shlex.quote(f"./{path}" if path.startswith("-") else path)
    definition = shlex.quote(name)
    glob = shlex.quote("*" + PurePosixPath(path).suffix)
    block = shlex.quote(f"file:{path}")
    if source.kind == "folder":
        what, past, ident, refs = "folder", "snapshots", "<snapshot>", ""
        history = (
            "every snapshot (what an index run found added, changed and removed: the first "
            "without patches, each later one with the patches of its text files)"
        )
        words = "identifiers and file names"
        head = report.head or "(no snapshot yet)"
    else:
        what, past, ident = "git repository", "commits", "<sha>"
        refs = "`tag:v1.0`, `branch:main`, `author:<email>`, "
        history = "every commit with its per-file patches"
        words = "identifiers, file names and words from commit messages"
        head = report.head[:12]
    full = f"tree {slug} --depth 2"
    none = ""
    if not path:
        full = f"status {slug}"
        none = (
            f"\nThe last index run found no file in the {what}: the commands are listed "
            "without examples.\n"
        )
    page = f"""# How to look up knowledge about {source.root.name}

The memory `{slug}` describes the {what} `{source.root}` and answers questions about it
without its files: every command below takes the memory's name, so it works on a machine
where `{source.root}` does not exist.

## What the memory holds

1. Pages of this domain memory (`{slug}/...`), searched with `memory_search` / `memory_pull`:
   - `{kb}file-<path>-<hash>` (a long file continues in `-p2`, `-p3`): one generated page
     per file of {pages.MIN_PAGE_LINES} lines or more and per document or data file: purpose,
     definitions with line ranges, constants, relationships, and the lookup commands that
     return its content;
   - `{kb}dir-<path>-<hash>` and `{kb}root`: one generated page per directory: what is
     where; shorter, minified, binary and unstored files are described there;
   - `{kb}history-<YYYY-MM>`: one generated page per month of {past};
   - curated pages: `overview`, `architecture`, `domain-glossary`, `domain-concepts`,
     `conventions`, `history`, `faq`, `recent-changes`, `decisions`, `module-*`,
     `howto-*`, `api-*`, `flow-*`, `data-*`.
2. The store `{report.store_path}`: the exact content of every file of the last index
   run (the text of PDF, Word, PowerPoint and notebook files extracted; CSV, JSON, Excel
   and SQLite data as SQL tables), every definition with its line range, every import,
   {history}, and full-text blocks (`status {slug}` counts them by kind).

## Exact lookups

Each is the shell command `{program} <command> <repo> ...`, with the memory's name
`{slug}` as `<repo>`; the generated pages print their lookups from the command on. In full:

    {program} {full}
{none}
- `read-file <repo> <path> [--lines A-B]`: the numbered lines of a file.
  Example: `read-file {slug} {file} --lines 1-40`
- `grep <repo> <regex> [--path <file, dir or glob>] [-i] [--context N] [--limit N] [--count]`:
  every line of every file that matches a regular expression (one that begins with `-`
  goes last, after `--`).
  Example: `grep {slug} TODO --path {glob} --context 1`
- `tree <repo> [<path>] [--depth N]`: the directories and files with their sizes and pages.
  Example: `tree {slug} --depth 3`
- `outline <repo> <path>`: the definitions, imports and importers of a file, a directory
  or a glob.
  Example: `outline {slug} {file}`
- `symbol <repo> <name> [--path <file, dir or glob>]`: every definition of a name, with
  its source.
  Example: `symbol {slug} {definition}`
- `history <repo> [<path>] [--limit N]`: the {past} that touch a path, newest first.
  Example: `history {slug} {file} --limit 10`
- `sql <repo> <SELECT ...> [--limit N]`: read-only SQL over `files`, `symbols`, `imports`,
  `data_tables`, `pages`, `blocks` and the data tables `t_<n>`.
  Example: `sql {slug} 'SELECT language, count(*) FROM files GROUP BY 1 ORDER BY 2 DESC'`
- `export <repo> <directory> [--path <file, dir or glob>]`: the stored files written into a
  directory, byte for byte.
  Example: `export {slug} ./{slug}-copy --path {file}`
- `coverage <repo>`: what is stored, what is not and why, and the files no page covers.
  Example: `coverage {slug}`

## Keyword search of the blocks

- `search <repo> "<query>" [--k 10] [--kinds symbol,commit] [--path src/]`: the blocks that
  match keywords (BM25).
  Example: `search {slug} {definition} --kinds symbol --k 5`
- `read <repo> <block-key>`: one block in full.
  Example: `read {slug} {block}`
- `status <repo>`: the last index run, the block counts and the pages.
  Example: `status {slug}`

Use {words}; `auth*` matches a prefix; all words must match first, then any-word matches
fill the remaining slots. Block keys look like `file:src/a.py`, `chunk:src/a.py:81`,
`symbol:src/a.py:12:run`, `commit:{ident}`, `change:{ident}:<path>` (a long patch continues
in `change:{ident}#2:<path>`, ...), {refs}`dir:src`, `note:<page name>`.

The pages from a shell: `search-pages <repo> "<question>"`, `read-page <repo> <name>`,
`pages <repo>`.

Last indexed {head} on {now_iso()} ({report.mode} run, {report.seconds} s).
Once registered (by `/git_extract_knowledge <source>` or the `schedule` command), the cron job
"{JOB_NAME_PREFIX}{slug}" refreshes the memory every night while the kiss-web daemon runs: by
default at {DAILY_UPDATE_HOUR:02d}:00, local time of the machine that runs it; an hour set by
hand in the job is kept.
"""
    return page if path else re.sub(r"\n  Example: .*", "", page)


# ----- the model of the generated pages ------------------------------------------


class PageModel:
    """The model calls of one :func:`generate_pages` call.

    ``git_knowledge_pages.generate`` calls :meth:`ask` from its worker threads and
    :meth:`spent` between them.  Inside an agent run the calls are
    :class:`~kiss.agents.seas.memory_jobs.ModelCalls` of the running task: charged to
    it, and refused once its budget is down to the reserve its report needs.  From the
    CLI there is no task: each is a plain :class:`KISSAgent` call whose cost is summed
    here.
    """

    def __init__(self, model: str, caller: Any | None) -> None:
        """Bind the calls to *model* and to *caller*, the agent of the running task
        (``None`` from the CLI).

        Raises:
            KnowledgeError: When the task text carries a ``--judge`` that ``ModelCalls``
                cannot use.
        """
        self.model = model
        self.caller = caller
        try:
            self.calls = ModelCalls(caller, NO_REQUEST) if caller is not None else None
        except ValueError as exc:
            raise KnowledgeError(str(exc)) from exc
        self.before = caller._budget_status()[0] if caller is not None else 0.0
        self.cost = 0.0
        self.lock = threading.Lock()

    def ask(self, prompt: str) -> str:
        """Return the model's reply to *prompt*.

        Raises:
            KnowledgeError: Inside an agent run whose budget is down to its reserve; no
                call is made, and ``generate`` writes the page without the model.
        """
        if self.calls is not None:
            try:
                return self.calls.ask(self.model, prompt)
            except BudgetSpent:
                raise KnowledgeError("this run's budget is down to its reserve") from None
        config = dict(custom_model_config(self.model) or {})
        config.pop("system_instruction", None)  # the call has no system prompt, as in a run
        agent = KISSAgent("knowledge page")
        try:
            return str(agent.run(
                model_name=self.model, prompt_template="{prompt}", arguments={"prompt": prompt},
                is_agentic=False, verbose=False, model_config=config or None,
            ))
        finally:
            with self.lock:
                self.cost += agent.budget_used

    def spent(self) -> float:
        """Return the USD the calls cost so far: inside an agent run what its task spent
        since they began, which is what was charged to it."""
        if self.caller is not None:
            return float(self.caller._budget_status()[0] - self.before)
        with self.lock:
            return self.cost


def _page_budget(caller: Any | None, max_budget: float) -> float:
    """The USD the model calls of one :func:`generate_pages` call may cost; 0 for no limit.

    *max_budget* is 0 (no limit) or more: the tool refuses a negative one, which was no
    limit here.  Inside an agent run the answer is *max_budget* and no more than the run
    can spend before its budget is down to the reserve of ``ModelCalls``, where every
    further call would be refused and its page written without the model.

    Raises:
        KnowledgeError: When the run has nothing left to spend above that reserve.
    """
    if caller is None:
        return max_budget
    spent, limit = caller._budget_status()
    room = float(limit - spent - BUDGET_RESERVE * limit)
    if room <= 0:
        raise KnowledgeError(
            f"this run's budget is down to its reserve (${spent:.2f} of ${limit:.2f} spent): "
            "no page was generated; call generate_pages in a run that has budget left"
        )
    return min(max_budget, room) if max_budget else room


# ----- tools ------------------------------------------------------------------


def index_repo(repo: str) -> str:
    """Index the source into its store and report what was indexed.

    The first run indexes every file and every commit; later runs index only
    the files whose content changed and the commits since the previous run
    (a rewritten history triggers a full rebuild; a plain folder gets one
    snapshot per run that found changes).  The pages are mirrored into
    ``note`` blocks and the ``knowledge-lookup`` page is (re)written.  Run
    ``generate_pages`` next: it writes the pages of what this run changed.

    Args:
        repo: The absolute path of a git repository (any directory inside
            it) or of a plain folder, or a clone URL (a URL is cloned under
            ``$KISS_HOME/knowledge/checkouts`` and reset to the remote's
            default branch on every run).

    Returns:
        The index report: source, memory name and directory, mode, HEAD,
        block counts per kind, languages, top-level directories,
        contributors, tags, the files and commits indexed in this run and
        what was left out.
    """
    try:
        source = _source(repo, fetch=True)
        store = KnowledgeStore(source.memory_dir / STORE_NAME)
        # The pages lock first: no page is generated from a store that is being indexed.
        # Both are held until the page and its note are written: a run that had released
        # them wrote the two after those of a later run, and they named the older HEAD.
        with _pages_locked(store, GIT_TIMEOUT), index_lock(store):
            report = index_source(source, store)
            what = "folder" if source.kind == "folder" else "repository"
            MemoryDir(source.memory_dir).write(
                LOOKUP_PAGE, lookup_page(source, report, store),
                title=f"How to look up knowledge about {source.root.name}",
                summary=(
                    f"What the memory of the {what} {source.root.name} holds (generated "
                    f"{pages.PAGE_PREFIX} pages, curated pages, the knowledge.sqlite3 store) and "
                    "the commands that read its files, search them, list their history and "
                    "run SQL on its data without the source."
                ),
            )
            notes = sync_note_blocks(source.memory_dir, store)
        # After the locks: the sync asks the embedding model.  A search of a
        # large memory finds the page as rewritten at once.
        slug, tools = _memory_tools(source.memory_dir)
        tools.indexes[slug].try_sync([LOOKUP_PAGE])
    except FAILURES as exc:
        return _error(repo, exc)
    return format_report(report) + f"\npages mirrored as note blocks: {notes}"


def knowledge_status(repo: str) -> str:
    """Report the state of the source's memory without indexing anything.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.

    Returns:
        The source, the memory's name and directory, the store, the last
        indexed HEAD (of a folder: snapshot) and time, the block counts per
        kind, the number of generated pages and the names of the curated
        pages, followed by a warning when the last index run did not finish;
        ``No memory yet ...`` when no store was indexed for *repo*; ``Error: ...``
        for a store or a memory directory that cannot be read, and for a path
        whose store cannot be told because the store of another memory cannot
        be read.
    """
    try:
        store = open_store(repo)
        with index_lock(store, LOCK_TIMEOUT):
            memory_dir = store.path.parent
            counts = store.counts()
            folder = store.get_meta("kind") == "folder"
            source = store.get_meta("repo")
            head = store.get_meta("head")  # none in a store that holds only the notes of pages
            indexed = f"at {store.get_meta('indexed_at')} ({store.get_meta('mode')} run)"
            unfinished = _unfinished_run(store)
        names = MemoryDir(memory_dir).page_names()
    except NoStoreError as exc:
        return f"No memory yet ({exc}): run index_repo on the source first."
    except FAILURES as exc:
        return _error(repo, exc)
    curated = [name for name in names if not pages.is_generated(name)]
    label = "last snapshot" if folder else "last indexed HEAD"
    lines = [
        f"{'folder' if folder else 'repository'}: {source or '(not indexed yet)'}",
        f"memory slug: {memory_dir.name}",
        f"memory directory: {memory_dir}",
        f"block store: {store.path}",
        f"{label}: {head} {indexed}" if head
        else f"{label}: (not indexed yet: run index_repo)",
        f"blocks: {sum(counts.values())} (" + ", ".join(
            f"{kind} {counts[kind]}" for kind in KINDS if kind in counts
        ) + ")",
        f"generated pages: {len(names) - len(curated)}",
        "curated pages: " + (", ".join(curated) or "(none)"),
    ]
    return "\n".join(lines) + unfinished


def knowledge_search(
    repo: str, query: str, k: int = 10, kinds: str = "", path_prefix: str = "",
) -> str:
    """Search the blocks of the source's store by keywords.

    Use it to find where a word, an identifier or a commit-message phrase
    occurs when you do not know the file; ``knowledge_grep`` finds every
    occurrence of a pattern, ``search_knowledge_pages`` answers a question.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        query: Keywords: identifiers, file names, words from commit
            messages; ``auth*`` matches a prefix.  Every word must match
            first; when that yields fewer than *k* hits, blocks matching
            some of the words fill the rest.
        k: Maximum number of hits, at least 1 (at most 100 are returned).
        kinds: Comma-separated block kinds to restrict to (``symbol,commit``);
            empty searches every kind.
        path_prefix: Restrict to blocks about paths under this prefix.

    Returns:
        One hit per paragraph: key, title, and a snippet with the matched
        words in brackets.  Read a whole block with ``knowledge_read``.
        A warning follows when the last index run did not finish.
    """
    wanted = [kind.strip() for kind in kinds.split(",") if kind.strip()]
    unknown = [kind for kind in wanted if kind not in KINDS]
    if unknown:
        return f"Error: unknown block kinds {unknown}; choose from {', '.join(KINDS)}."
    refused = _below("k", k)
    if refused:
        return refused
    try:
        with _store_at_rest(repo) as store:
            hits = store.search(query, k=min(k, 100), kinds=wanted, path_prefix=path_prefix)
            unfinished = _unfinished_run(store)
    except FAILURES as exc:
        return _error(repo, exc)
    if not hits:
        return f"No blocks match {query!r}." + unfinished
    parts = [
        f"{i}. {hit.block.key}\n   {hit.block.title}\n   {hit.snippet.replace(chr(10), ' | ')}"
        for i, hit in enumerate(hits, start=1)
    ]
    return "\n".join(parts) + unfinished


def knowledge_read(repo: str, key: str) -> str:
    """Return the full text of one block of the source's store.

    Use it for a commit (``commit:<id>``) and for the patch of a file in a
    commit (``change:<id>:<path>``); a file's content is read with
    ``knowledge_read_file``.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        key: The block key as shown by ``knowledge_search`` (for example
            ``file:src/a.py``, ``commit:<sha>``, ``change:<sha>:<path>``).

    Returns:
        The block's key, title and text, followed by a warning when the last
        index run did not finish.
    """
    try:
        with _store_at_rest(repo) as store:
            block = store.get(key)
            unfinished = _unfinished_run(store)
    except FAILURES as exc:
        return _error(repo, exc)
    if block is None:
        return f"No block with key {key!r}." + unfinished
    return f"{block.key}\n{block.title}\n\n{block.text}" + unfinished


def knowledge_read_file(repo: str, path: str, lines: str = "") -> str:
    """Return the exact, numbered lines of one file as it was at the last index run.

    Use it for the precise content a page summarises: a function body, the
    value of a constant, a configuration block, the text of a document (of a
    PDF, Office or notebook file: the text extracted from it).  The answer
    begins with the file's facts: language, size, blob, the page that covers
    it and the SQL tables loaded from it.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        path: The file's path in the source (``src/app.py``).
        lines: ``A-B``, ``A-`` or ``A`` (1-based); empty: the first 2,000 lines.

    Returns:
        The facts and the lines as ``<number><tab><line>``; the answer names
        the lines left out when the file is longer.
    """
    return _lookup(repo, lookup.read, path, lines)


def knowledge_grep(
    repo: str, pattern: str, path: str = "", ignore_case: bool = False, context: int = 0,
    limit: int = 200, count: bool = False,
) -> str:
    """Search the text of every file of the source for a regular expression.

    Use it when the answer must be complete: every caller of a function,
    every use of a setting, every file that mentions a name.  The search
    reads the stored text of every file (documents included), not an index
    of words, so nothing is missed and its totals are exact.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        pattern: A Python regular expression; ``^`` and ``$`` match at every line.
        path: Restrict to a file, a directory or a glob (``src``, ``**/*.py``).
        ignore_case: Whether letters match in either case.
        context: Lines shown before and after each matching line; 0: none.
        limit: Most matching lines shown (with *count*: most files listed), at least 1.
        count: List ``path:matches`` per file instead of the lines.

    Returns:
        ``path:line:text`` per matching line, then ``N matches in M files (shown K)``.
    """
    return _below("context", context, 0) or _below("limit", limit) or _lookup(
        repo, lookup.grep, pattern, path, ignore_case, context, limit, count,
    )


def knowledge_tree(repo: str, path: str = "", depth: int = 2) -> str:
    """List the directories and files of the source below a path.

    Use it to see what exists and where: each directory with the number,
    lines and bytes of its files, each file with its language, size, whether
    it is binary or not stored, and the memory page that covers it.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        path: A directory (empty: the root), a file or a glob.
        depth: Levels of directories drawn, at least 1.
    """
    return _below("depth", depth) or _lookup(repo, lookup.tree, path, depth)


def knowledge_outline(repo: str, path: str) -> str:
    """Return the outline of a file, or of every file of a directory or glob.

    Use it before reading a file: its definitions in line order with their
    signatures, line ranges and first docstring lines, the modules it
    imports, the files that import it, and the SQL tables loaded from it
    with their columns.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        path: A file, a directory or a glob (at most 100 files are described).
    """
    return _lookup(repo, lookup.outline, path)


def knowledge_symbol(repo: str, name: str, path: str = "") -> str:
    """Return every definition called *name*, each with its whole source.

    Use it to read a function, class, method or document section by name
    without knowing its file.  When nothing is called *name*, the answer
    lists the definitions whose name contains it.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        name: A plain name (``deposit``) or a qualified one (``Ledger.deposit``).
        path: Restrict to a file, a directory or a glob.
    """
    return _lookup(repo, lookup.symbol, name, path)


def knowledge_history(repo: str, path: str = "", limit: int = 30) -> str:
    """List the commits (of a plain folder: the snapshots) that touch a path, newest first.

    Use it for when and by whom something changed; with a path, each commit
    lists the files it changed there with their added and deleted lines.
    The patch of a file in a commit is ``knowledge_read(repo,
    "change:<id>:<path>")``.  The path may name a file that no longer exists.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        path: A file, a directory or a glob; empty: the whole source.
        limit: Most commits listed, at least 1.
    """
    return _below("limit", limit) or _lookup(repo, lookup.history, path, limit)


def knowledge_sql(repo: str, query: str, limit: int = 200) -> str:
    """Run one read-only ``SELECT`` over the tables of the source's store.

    Use it for data files and for counts: every CSV, JSON, Excel and SQLite
    table of the source is a table ``t_<n>`` (``data_tables`` names its
    file, label, columns and rows; ``knowledge_outline`` of the file shows
    them), and the store's own tables answer questions about the source:
    ``files`` (path, size, lines, language, class, stored, page),
    ``symbols`` (path, name, qualname, kind, line, end_line, signature,
    doc), ``imports`` (path, module), ``pages`` (name, family, source,
    summary) and ``blocks``.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        query: The statement (``SELECT language, count(*) FROM files GROUP BY 1``).
        limit: Most rows returned, at least 1; the answer says when there are more.

    Returns:
        The column names and the rows as tab-separated lines, then the number of rows,
        then a ``note:`` line for each table the statement reads that holds only the
        first rows or columns of its file: a count or a sum over such a table can be
        less than the file's (``knowledge_export`` writes the whole file).  A statement
        that SQLite does not explain (``EXPLAIN SELECT ...``, text that begins with
        ``;``) is refused.
    """
    return _below("limit", limit) or _lookup(repo, lookup.sql, query, limit)


def knowledge_export(repo: str, dest: str, path: str = "") -> str:
    """Write files of the source, as stored at the last index run, into a directory.

    Use it to build on the source without reading its original location: the
    files come out byte for byte at their paths below *dest* (executables
    executable, symbolic links as links).  The answer names the files that
    were not written: those whose content is not stored, and those whose
    place in *dest* is taken by a link or a directory.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        dest: Absolute path of the directory to write into, outside the memory
            directory; made when missing.
        path: The files to write: a file, a directory or a glob; empty: all of them.
    """
    return _lookup(repo, lookup.export, dest, path)


def knowledge_coverage(repo: str) -> str:
    """Report how completely the store and the pages cover the source.

    Use it to tell what the memory cannot answer: the files by class, each
    file whose content is not stored with the reason, the files stored but
    not readable as text, the data tables, the pages by family, the files no
    page covers and the pages that are stale.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
    """
    return _lookup(repo, lookup.coverage)


def generate_pages(
    repo: str, model: str = "", max_budget: float = PAGES_BUDGET_USD, limit: int = 0,
) -> str:
    """Write the generated pages (``kb-*``) of the source: files, directories and months.

    A file gets a page of its own when it has at least ``MIN_PAGE_LINES``
    lines, is a document whose text was extracted or holds data tables; the
    page of its directory describes the other files.
    Only the pages whose content changed since they were written are written
    again, and the pages of what is gone are deleted, so a call after a small
    change is cheap and a call that was cut short is taken up by the next.
    Each page is one call of a fast model, thirty-two at a time, charged to this
    run.  The call stops at *max_budget*, before this run's budget is down to
    the tenth its report needs, and when the model fails for page after page
    (it is down, or refuses the caller), and counts what is left as pending.  With
    ``model="none"``, and where no provider is configured, the pages are
    written from what the code knows alone (outline, first lines, listings),
    and a later call with a model rewrites them.  The pages are then mirrored
    into the block store and embedded, so the first page search does not pay
    for it.  An embedding that its provider fails is continued while it adds
    pages; given up, it does not fail the call: the answer reports the pages
    and ends with a warning that tells how far the page search index is, and
    a later call or page search continues it.  The store answers lookups
    meanwhile; an ``index_repo`` waits.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        model: The model that writes the pages; empty: the fast model of the
            first configured provider; ``none``: no model.
        max_budget: Most USD this call spends on model calls; 0: no limit but
            this run's budget; never negative.
        limit: Most pages this call writes; 0: every page that is due; never negative.

    Returns:
        The pages written, unchanged, deleted, failed and pending, the cost and
        the model, then the pages mirrored and embedded; in the last line, a
        warning when the embedding was given up.
    """
    refused = _below("max_budget", max_budget, 0) or _below("limit", limit, 0)
    if refused:
        return refused
    name = model.strip() or get_fast_model()
    if name.lower() in NO_MODEL:
        name = ""
    elif not is_known_model(name):
        return f"Error: unknown model {name!r}."
    caller = current_agent()
    try:
        store = open_store(repo)
        memory_dir = store.path.parent
        with _pages_locked(store, LOCK_TIMEOUT):
            if name:
                writer = PageModel(name, caller)
                run = pages.generate(
                    store, MemoryDir(memory_dir), writer.ask, model=name, limit=limit,
                    spent=writer.spent, max_budget=_page_budget(caller, max_budget),
                )
            else:
                run = pages.generate(store, MemoryDir(memory_dir), None, limit=limit)
            notes = sync_note_blocks(memory_dir, store)
            slug, tools = _memory_tools(memory_dir)
            embedded, behind = _embed_pages(tools.indexes[slug])
            unfinished = _unfinished_run(store)
    except FAILURES as exc:
        return _error(repo, exc)
    lines = [pages.format_run(run)]
    if not name:
        lines.append(
            "Written without a model, the pages hold what code can tell (facts, outline, first "
            "lines, listings); a later call with a model rewrites them."
        )
    lines.append(f"pages mirrored as note blocks: {notes}; page search index: {embedded}")
    return "\n".join(lines) + unfinished + behind


def stale_pages(repo: str) -> str:
    """List the pages of the source's memory that no longer match its content.

    Use it after ``index_repo`` and ``generate_pages``: the generated pages
    that are still due, and every curated page whose declared ``sources``
    changed since the page was written, with the files that changed, were
    added or were removed.  A curated page is cleared by writing it again
    with ``write_knowledge_page``.  The call also brings the record of the
    pages in line with the memory: a page deleted by other means is
    forgotten, and a page that declares ``sources`` and was written by other
    means is recorded as of now.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
    """
    try:
        store = open_store(repo)
        # It corrects the record of the pages, which a ``generate_pages`` at work writes.
        with _pages_locked(store, LOCK_TIMEOUT), index_lock(store, LOCK_TIMEOUT):
            return pages.stale(store, MemoryDir(store.path.parent)) + _unfinished_run(store)
    except FAILURES as exc:
        return _error(repo, exc)


def check_memory(repo: str, samples: int = 40) -> str:
    """Check that a page search finds the page of a sample of files and definitions.

    Use it to verify the memory after pages were written: for each sampled
    file, a search by its path, by the name of one of its public definitions
    and by the first line of that definition's docstring must return the
    generated page that covers the file (its own, or its directory's when
    it has none) among the first five results.  The answer
    gives the recall of each kind of search and lists the misses with the
    page each should have returned and the pages it returned instead.  A
    curated page that answers the search does not count, so a miss whose
    found pages name the file is no gap.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        samples: Number of files sampled, at least 1; the sample is the same
            until the source changes.
    """
    refused = _below("samples", samples)
    if refused:
        return refused
    try:
        with _store_at_rest(repo) as store:
            slug, tools = _memory_tools(store.path.parent)
            return pages.check_memory(store, tools, slug, samples) + _unfinished_run(store)
    except (*FAILURES, KISSError) as exc:  # the embedder's: the search is the whole work here
        return _error(repo, exc)


def list_knowledge_pages(repo: str) -> str:
    """List the pages of the source's memory with their summaries.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
    """
    try:
        slug, tools = _memory_tools(_memory_dir(repo))
        return tools.memory_list(slug)
    except FAILURES as exc:
        return _error(repo, exc)


def read_knowledge_page(repo: str, name: str) -> str:
    """Return the full text of one page of the source's memory.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        name: The page name (``overview``, ``module-src-core``, ``kb-root``, ...).
    """
    try:
        slug, tools = _memory_tools(_memory_dir(repo))
        return tools.memory_read(f"{slug}/{name}")
    except FAILURES as exc:
        return _error(repo, exc)


def search_knowledge_pages(repo: str, query: str, k: int = 5) -> str:
    """Search the pages semantically, as any Sorcar agent's ``memory_search`` does.

    Use it first for any question about the source: it searches the curated
    pages and the generated pages of the files, directories and months.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        query: A question or topic in natural language.
        k: Maximum number of pages to return, at least 1.
    """
    refused = _below("k", k)
    if refused:
        return refused
    try:
        slug, tools = _memory_tools(_memory_dir(repo))
        return tools.memory_search(query, k=k, memory=slug)
    except FAILURES as exc:
        return _error(repo, exc)


_MANGLED_TITLE_RE = re.compile(r"</title>|<parameter\b", re.IGNORECASE)
"""Where a mangled ``title`` argument stops being the title (see :func:`_clean_front_matter`)."""

_MANGLED_SUMMARY_RE = re.compile(
    r'<parameter name="summary">\s*(.*?)\s*(?:</parameter>|$)', re.DOTALL | re.IGNORECASE
)
"""The summary a mangled ``title`` argument carries after the title."""


def _clean_front_matter(title: str, summary: str) -> tuple[str, str]:
    """Return *title* and *summary* with a model's tool-call mangling undone.

    A ``write_knowledge_page`` call sometimes arrives with the title
    argument carrying the rest of the call (``...</title>\\n\\n<parameter
    name="summary">...``): the daily update of 2026-10-19 (task
    0fa4eae4) wrote three pages with such a YAML title and 56 of the
    1,846 memory pages on disk carried one.  The title is cut at the first
    ``</title>`` or ``<parameter``; an empty *summary* takes the summary
    fragment, whitespace collapsed.
    """
    cut = _MANGLED_TITLE_RE.search(title)
    if cut is None:
        return title, summary
    if not summary:
        found = _MANGLED_SUMMARY_RE.search(title)
        if found:
            summary = " ".join(found.group(1).split())
    return title[: cut.start()].strip(), summary


def write_knowledge_page(
    repo: str, name: str, content: str, title: str = "", summary: str = "", sources: str = "",
) -> str:
    """Create or replace a curated page of the source's memory.

    The page is written into the source's domain memory (where every Sorcar
    agent working in the source finds it), mirrored into the block store as a
    ``note`` block, and recorded with the content of its *sources* as it is
    now, so that ``stale_pages`` reports the page when one of them changes.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        name: Page name: lowercase letters, digits and hyphens
            (``overview``, ``module-src-core``, ``howto-add-a-command``).  A
            name that starts with ``kb-`` is a generated page and is refused.
        content: The Markdown body — the whole page, under ~8 KB, with
            evidence (paths, symbols, commit hashes) for every fact.
        title: Human-readable title.
        summary: One sentence shown in search results.
        sources: The files and directories of the source the page's facts come
            from, comma-separated (``src/app.py, docs``); empty keeps the ones
            the page already declares.

    Returns:
        A confirmation with the page size, or an error message; ``Error: the page is
        written but ...`` when the note block or the record then failed, which the
        next ``index_repo`` repairs.  Beside a store that a newer version of this code
        wrote, the answer is the store's refusal and nothing is written.
    """
    title, summary = _clean_front_matter(title, summary)
    if pages.is_generated(name):
        return (
            f"Error: {name!r} is the name of a generated page ({pages.PAGE_PREFIX}*), which "
            "generate_pages writes; choose another name for a curated page."
        )
    warning = ""
    try:
        # Front matter that UTF-8 cannot encode is refused before anything is written: the
        # memory writes such a page (the character escaped) and raises when it sizes it.
        (title + summary + sources).encode()
        memory_dir = _memory_dir(repo)
        slug, tools = _memory_tools(memory_dir)
        db = memory_dir / STORE_NAME
        with _locked(notes_lock_path(db)):
            # A store that is there is opened before the page is written: the one that a
            # newer version wrote refuses, and the page and its note stay as they are.
            store = KnowledgeStore(db) if db.exists() else None
            result = tools.memory_write(
                f"{slug}/{name}", content, title=title, summary=summary, sources=sources,
            )
            if result.startswith("Error"):
                return result
            try:
                page = MemoryDir(memory_dir).read(name)
                store = store or KnowledgeStore(db)  # the first page of a memory without one
                # ``page.name``: *name* may carry the ``.md`` the page's name does not.
                store.upsert([note_block(page.name, page.raw)], now_iso())
                declared = str(page.frontmatter.get("sources") or "")
                if declared:
                    warning = pages.record_curated(store, page.name, declared)
            except FAILURES as exc:
                return (
                    "Error: the page is written but its note block or its record of sources "
                    f"is not ({exc}); run index_repo to repair it."
                )
    except FAILURES as exc:
        return _error(repo, exc)
    return f"{result}\n{warning[:1].upper()}{warning[1:]}" if warning else result


def delete_knowledge_page(repo: str, name: str) -> str:
    """Delete a curated page of the source's memory, its ``note`` block and its record.

    Whatever is left of the page is removed, the page itself last: a call that failed
    half-way left the page, and calling again finishes it.

    Args:
        repo: The source: its absolute path, its clone URL or the name of its memory.
        name: The page name.  A name that starts with ``kb-`` is a generated page
            and is refused.

    Returns:
        A confirmation, or an error message: ``Error: no memory page ...`` when
        neither the page nor its note block nor its record existed, and the refusal
        of a store that a newer version of this code wrote, beside which nothing is
        deleted.
    """
    if pages.is_generated(name):
        return (
            f"Error: {name!r} is the name of a generated page ({pages.PAGE_PREFIX}*), which "
            "generate_pages writes, and deletes once its file or directory is gone from the "
            "source."
        )
    left = 0
    try:
        memory_dir = _memory_dir(repo)
        slug, tools = _memory_tools(memory_dir)
        db = memory_dir / STORE_NAME
        with _locked(notes_lock_path(db)):
            if db.exists():
                page = name.removesuffix(".md")
                store = KnowledgeStore(db)
                left = store.delete_page(page) + store.delete(key=f"note:{page}")
            result = tools.memory_delete(f"{slug}/{name}")
    except FAILURES as exc:
        return _error(repo, exc)
    if left and result.startswith("Error: no memory page"):
        return f"Deleted what was left of {slug}/{name} (the page itself was gone)."
    return result


def daily_update_schedule() -> str:
    """The 5-field cron expression of the nightly refresh.

    The cron scheduler (:func:`kiss.agents.sorcar.cron_agent.compute_next_run`)
    evaluates every cron expression in the local wall-clock time of the
    machine it runs on, so the expression names :data:`DAILY_UPDATE_HOUR`
    o'clock directly and follows daylight saving by itself.
    """
    return f"0 {DAILY_UPDATE_HOUR} * * *"


def daily_update_job(repo: str, max_budget: float = DAILY_UPDATE_BUDGET_USD) -> dict[str, str]:
    """The ``cron_job("create", ...)`` arguments of the nightly refresh of *repo*.

    Args:
        repo: The absolute path of the source (a git repository or a plain
            folder) or a clone URL that ``index_repo`` has cloned.
        max_budget: Budget (USD) of the nested SEA run, which the prompt
            passes to ``run_agent``; the cron job has none of its own.

    Raises:
        KnowledgeError: When *repo* is no directory and no clone URL, or a URL that
            has no checkout.
    """
    slug = _source(repo).slug
    target = canonical_spec(repo)
    return {
        "name": JOB_NAME_PREFIX + slug,
        "schedule": daily_update_schedule(),
        "prompt": DAILY_PROMPT.format(
            sea=str(Path(__file__).resolve()), task=f"update {target}",
            timeout=str(DAILY_UPDATE_TIMEOUT_SECONDS), max_budget=str(max_budget),
            model=DAILY_UPDATE_MODEL,
        ),
        "model_name": DAILY_UPDATE_MODEL,
    }


def schedule_daily_update(repo: str, max_budget: float = DAILY_UPDATE_BUDGET_USD) -> str:
    """Register the cron job that refreshes the source's memory every night.

    A new job runs this SEA with the task ``update <repo>`` every day at
    :data:`DAILY_UPDATE_HOUR` o'clock local time (the
    kiss-web daemon must be running for cron jobs to fire).  Idempotent:
    an existing job for this source is reported, not duplicated, and
    brought to what this SEA wants in place, except what a person set by
    hand (in the Schedule panel, with ``cron_job``).  The source's jobs
    are the prompt jobs that run this SEA with the task ``update
    <source>``, under whatever name: the first of them that is not paused,
    else the first, is the one that stays, with the name it has.  It
    always gets this SEA's prompt (an older version's, or one with
    another budget, which the prompt carries, is replaced) and, when it
    has no model, this SEA's model.  A schedule of an older version
    (:data:`PREVIOUS_SCHEDULES`) or none becomes the current one; another
    hour and another model are kept, and the answer names them.  Further
    jobs for the source are removed, and the answer names them.  A paused
    job stays paused and is reported as such.  The answer says what was
    changed.  One caller at a time, across processes: two calls for one
    source with different budgets both found no job and each created its
    own.

    Args:
        repo: The absolute path of the source (a git repository or a plain
            folder) or a clone URL that ``index_repo`` has cloned; the job
            stores the URL, or the source's root directory, so it does not
            depend on any working directory.
        max_budget: Budget of the nested SEA run in USD, greater than 0.

    Returns:
        The created or existing job (id, name, schedule, next run): before it
        ``Updated job <id>: ...`` with what this call changed of it (the prompt, the
        schedule, the model) and ``Removed the other job(s) of the source: <id>
        (<name>), ...``; after it ``Kept ... set by hand ...`` when its schedule or
        its model is a person's and not this SEA's; or an error.
    """
    if not 0 < max_budget <= MOST:  # 0, a negative number, NaN, or one the prompt cannot say
        return (
            f"Error: max_budget must be greater than 0 and at most {MOST}{_told(max_budget)}."
        )
    try:
        wanted = daily_update_job(repo, max_budget)
        task = f"update {canonical_spec(repo)}"  # the task of every version's prompt
        with _locked(kiss_home() / "knowledge" / "schedule.lock"):
            return _reconcile_daily_job(wanted, task)
    except FAILURES as exc:
        if isinstance(exc, KnowledgeError):
            return _error(repo, exc)
        # The cron store's database or a lock file failed: this tool opens no knowledge store.
        return f"Error: the nightly job of {repo!r} could not be scheduled: {exc}"


def _stored(job: dict[str, Any], key: str) -> str:
    """The text field *key* of the stored cron job *job* as cron compares it
    (``cron_agent._find_duplicate``): stripped, and empty when the job has none (no such
    key, ``None``, blank)."""
    return str(job.get(key) or "").strip()


def _kept_by_hand(job: dict[str, Any], wanted: dict[str, str]) -> str:
    """The line that ends the report of the daily job *job* when its schedule or its model
    is not that of *wanted*, this SEA's own: it was set by hand and is kept.  Nothing when
    both are this SEA's.  The job is one that :func:`_reconcile_daily_job` leaves, so it
    has a schedule and a model: one without got this SEA's."""
    kept = [
        (what, _stored(job, key), wanted[key])
        for key, what in (("schedule", "schedule"), ("model_name", "model"))
        if _stored(job, key) != wanted[key]
    ]
    if not kept:
        return ""
    by_hand = " and ".join(f"the {what} {value!r}" for what, value, _ in kept)
    own = ", ".join(repr(value) for _, _, value in kept)
    return f"\nKept {by_hand} set by hand (this SEA's: {own})."


def _argument(prompt: str, name: str) -> str:
    """What the prompt *prompt* of a cron job gives ``run_agent`` as its argument *name*:
    the text after ``<name> =`` on the one line that sets it, whatever the spaces (every
    version of :data:`DAILY_PROMPT` gives each argument a line of its own).  Empty when
    no line sets *name*, or more than one: such a prompt is no directive of this SEA."""
    lines = (line.partition("=") for line in prompt.splitlines())
    texts = [text.strip() for key, equals, text in lines if equals and key.strip() == name]
    return texts[0] if len(texts) == 1 else ""


_QUOTED_RE = re.compile(r"""(['"])((?:(?!\1)[^\\]|\\.)*)\1""")
"""A text as Python writes it (``repr``): between two quotes of one kind, with none of that
kind inside but after a backslash."""


def _refreshes(job: dict[str, Any], task: str) -> bool:
    """Whether the stored cron job *job* is a job of the source whose refresh is the SEA
    task *task*: a prompt job (no ``command``, read as cron's runner reads it: blanks are
    none) whose prompt gives ``run_agent`` this SEA as the ``agent`` and *task* as the
    ``task``, each as Python writes the text, which is how every version of
    :data:`DAILY_PROMPT` gives them.  The agent is this SEA when it is the path of a SEA
    file under this module's name (``sea_files``: its source, or a build that this
    interpreter loads), in whatever directory: the file has been in two directories of
    the package, and an installation can be anywhere.  The path is the text between the
    quotes as it is: no name of this SEA's file holds what ``repr`` writes as an escape.
    This SEA's name elsewhere in a prompt says nothing: a job of another agent whose
    file, directory or task held it was taken for the source's, and removed or given
    this SEA's prompt.  Every job of the store is asked, and a stored value that is no
    text takes long to write as one when it is nested deep: a prompt that is no text is
    no directive and is not written as one to see that, and the ``command`` is read
    last, of a job with the source's directive alone."""
    prompt = job.get("prompt")
    if not isinstance(prompt, str):
        return False
    quoted = _QUOTED_RE.fullmatch(_argument(prompt, "agent"))
    file = Path(quoted[2] if quoted else "")
    return (
        _argument(prompt, "task") == repr(task)
        and is_sea_filename(file)
        and sea_stem(file) == MODULE.rpartition(".")[2]
        and not _stored(job, "command")
    )


def _reconcile_daily_job(wanted: dict[str, str], task: str) -> str:
    """Leave exactly one job that does the work of *wanted* for the source that the SEA
    task *task* refreshes; report it.

    The source's jobs (:func:`_refreshes`) are its jobs under whatever
    name, in the order of the store: a name is what a person can change,
    like the hour.  (They were the jobs of this SEA's name, and beside
    them a job that did the same work at the same time: a job renamed by
    hand at an hour set by hand was neither, and the source got a second
    one.)  They are read, compared and saved in one hold of the cron store
    lock, as every change of the store is: a job the Schedule panel edits
    meanwhile is compared as it is stored then, not removed by the id it
    had when it was read.

    The first that is not paused, else the first, is the source's job,
    whether or not it is as wanted, and the others are removed: which of
    them is as wanted depends on the budget of the call, which the prompt
    carries, and with a paused one before a job that runs, the call would
    end the refresh that was running.  It is as wanted when it has the
    wanted prompt and a schedule that stays: the wanted one, or another
    that a person set (any that is not blank and not of
    :data:`PREVIOUS_SCHEDULES`).  Outdated, it is brought up to date in
    place, so it keeps its id, its name and its pause, and no failure in
    between leaves the source without a job: it gets the prompt, and the
    wanted schedule in place of none or of one of
    :data:`PREVIOUS_SCHEDULES`.  A ``command`` of blanks is stored as none
    first: cron's update writes the task into a ``command`` that is not
    empty.  Whether or not anything else of it changed, the job gets the
    wanted model when it has none: no model is not a model set by hand.
    The report names what was changed, the jobs removed, and a schedule
    and a model that a person set and that are kept
    (:func:`_kept_by_hand`).  The store is saved when something of it
    changed.  Only a source that has no job gets one created, once the
    store lock is released (the creation takes it itself): the caller's
    lock keeps that to one caller at a time.  A creation that cron
    refuses (a job added in between, a guest's limit) is an error of this
    tool.
    """
    from kiss.agents.sorcar import cron_agent

    note = ""
    with cron_agent._jobs_lock(blocking=True):
        try:
            jobs = cron_agent.load_jobs(strict=True)
        except ValueError as exc:
            return f"Error: {exc}"
        mine = [job for job in jobs if _refreshes(job, task)]
        running = [job for job in mine if job.get("enabled", True)]
        current = (running or mine)[0] if mine else None
        if current is not None:
            changed = []  # what this call changes of the job
            before = _stored(current, "schedule")
            schedule = wanted["schedule"] if before in ("", *PREVIOUS_SCHEDULES) else before
            if _stored(current, "prompt") != wanted["prompt"]:
                changed.append("the prompt")
            if schedule != before:
                changed.append(f"the schedule (from {before!r} to {schedule!r})")
            if changed:
                current["command"] = ""
                name = _stored(current, "name") or wanted["name"]
                error = cron_agent._update(current, name, schedule, wanted["prompt"])
                if error:
                    return f"Error: outdated job {current['id']} was not updated: {error}"
            if not _stored(current, "model_name"):
                current["model_name"] = wanted["model_name"]
                changed.append(f"the model (to {wanted['model_name']!r}: it had none)")
            if changed:
                note = f"Updated job {current['id']}: {', '.join(changed)}.\n"
            others = [job for job in mine if job is not current]
            if others:
                named = ", ".join(f"{each['id']} ({each.get('name')})" for each in others)
                note += f"Removed the other job(s) of the source: {named}.\n"
            if changed or others:
                cron_agent.save_jobs([job for job in jobs if job is current or job not in mine])
    if current is None:
        created = cron_agent._create_or_ensure(
            "create", wanted["name"], wanted["prompt"], "", wanted["schedule"], "local",
            wanted["model_name"], False, "", "",
        )
        if "error" in created:
            return f"Error: the nightly job was not created: {created['error']}"
        return cron_agent._dump(created)
    kept = _kept_by_hand(current, wanted)
    if not current.get("enabled", True):
        return (
            f"{note}Paused: job {current['id']} ({current.get('name')}), schedule "
            f"{current.get('schedule')!r} local time, does not run until it is resumed with "
            f"cron_job('resume', job_id={str(current['id'])!r}).{kept}"
        )
    return (
        f"{note}Already scheduled: job {current['id']} ({current.get('name')}), schedule "
        f"{current.get('schedule')!r} local time, next run {_next_run(current)}.{kept}"
    )


def _next_run(job: dict[str, Any]) -> str:
    """When the cron job *job* runs next, for the report of :func:`_reconcile_daily_job`:
    the local time to the minute, ``not set`` for none, and for a value that is no time
    (a store edited by hand) the value as stored, said to be none: the report of a job
    that is in place does not fail on it."""
    stored = job.get("next_run_at")
    if not stored:
        return "not set"
    try:
        return datetime.fromtimestamp(float(stored)).astimezone().isoformat(timespec="minutes")
    except (TypeError, ValueError, OverflowError, OSError):
        return f"{stored!r} (no time)"


# ----- CLI ----------------------------------------------------------------------


def _command(sub: Any, name: str, tool: Callable[..., str]) -> argparse.ArgumentParser:
    """Add the sub-command *name* to *sub*: it runs *tool* on ``<repo>`` and on the
    arguments the caller adds, each under the name of the tool's parameter."""
    command: argparse.ArgumentParser = sub.add_parser(
        name, help=(tool.__doc__ or "").split("\n", 1)[0],
    )
    command.set_defaults(tool=tool)
    command.add_argument("repo", help="path or clone URL of the source, or name of its memory")
    return command


def _parser() -> argparse.ArgumentParser:
    """The parser of the CLI: one sub-command per knowledge tool."""
    parser = argparse.ArgumentParser(
        prog=f"python -m {MODULE}", description="Query and maintain the memory of a source.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, tool in (
        ("index", index_repo), ("status", knowledge_status), ("pages", list_knowledge_pages),
        ("coverage", knowledge_coverage), ("stale-pages", stale_pages),
    ):
        _command(sub, name, tool)
    _command(sub, "schedule", schedule_daily_update).add_argument(
        "--max-budget", type=float, default=DAILY_UPDATE_BUDGET_USD,
    )
    search = _command(sub, "search", knowledge_search)
    search.add_argument("query")
    search.add_argument("--k", type=int, default=10)
    search.add_argument("--kinds", default="")
    search.add_argument("--path", dest="path_prefix", default="")
    _command(sub, "read", knowledge_read).add_argument("key")
    read_file = _command(sub, "read-file", knowledge_read_file)
    read_file.add_argument("path")
    read_file.add_argument("--lines", default="")
    grep = _command(sub, "grep", knowledge_grep)
    grep.add_argument("pattern")
    grep.add_argument("--path", default="")
    grep.add_argument("-i", "--ignore-case", action="store_true")
    grep.add_argument("--context", type=int, default=0)
    grep.add_argument("--limit", type=int, default=200)
    grep.add_argument("--count", action="store_true")
    tree = _command(sub, "tree", knowledge_tree)
    tree.add_argument("path", nargs="?", default="")
    tree.add_argument("--depth", type=int, default=2)
    _command(sub, "outline", knowledge_outline).add_argument("path")
    symbol = _command(sub, "symbol", knowledge_symbol)
    symbol.add_argument("name")
    symbol.add_argument("--path", default="")
    history = _command(sub, "history", knowledge_history)
    history.add_argument("path", nargs="?", default="")
    history.add_argument("--limit", type=int, default=30)
    sql = _command(sub, "sql", knowledge_sql)
    sql.add_argument("query")
    sql.add_argument("--limit", type=int, default=200)
    export = _command(sub, "export", knowledge_export)
    export.add_argument("dest")
    export.add_argument("--path", default="")
    generate = _command(sub, "generate-pages", generate_pages)
    generate.add_argument("--model", default="")
    generate.add_argument("--max-budget", type=float, default=PAGES_BUDGET_USD)
    generate.add_argument("--limit", type=int, default=0)
    _command(sub, "check-memory", check_memory).add_argument("--samples", type=int, default=40)
    search_pages = _command(sub, "search-pages", search_knowledge_pages)
    search_pages.add_argument("query")
    search_pages.add_argument("--k", type=int, default=5)
    _command(sub, "read-page", read_knowledge_page).add_argument("name")
    _command(sub, "delete-page", delete_knowledge_page).add_argument("name")
    write = _command(sub, "write-page", write_knowledge_page)
    write.add_argument("name")
    write.add_argument("--title", default="")
    write.add_argument("--summary", default="")
    write.add_argument("--sources", default="")
    write.add_argument("--file", required=True, help="Markdown file with the page body")
    return parser


def _cli_repo(spec: str, source_needed: bool) -> str:
    """The ``<repo>`` argument of a CLI command as the tools take it.

    A URL stays as it is, and so does the name of a memory, unless the command needs
    the source itself (``index``, ``schedule``): a lookup page addresses its commands
    by that name, whatever the shell's working directory holds.  Anything else is a
    path, made absolute against that directory (:func:`_absolute`).
    """
    if is_url(spec) or (not source_needed and _named_memory(spec) is not None):
        return spec
    return _absolute(spec)


def _absolute(path: str) -> str:
    """The path *path* of a command line: under the shell's working directory when it is
    relative, and otherwise as it is written, for the tool to resolve its links.
    (``os.path.abspath`` removes ``..`` with the name before it: after a link that is
    the directory the link is in, not the one above what the link names, and the tool
    answered for a directory of the source the shell stood in.)

    Raises:
        OSError: When *path* is relative and the working directory is gone.
    """
    written = Path(os.path.expanduser(path))
    return str(written if written.is_absolute() else Path.cwd() / written)


def _printable(text: str) -> str:
    """*text* as standard output can write it: what the stream's encoding has no bytes for
    is written as its escape (``\\ud800``).  An answer repeats text of the stores, which
    can hold half of a surrogate pair (the name of a cron job, as JSON lets it in), and
    ``print`` raised ``UnicodeEncodeError`` on it."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    return text.encode(encoding, "backslashreplace").decode(encoding)


def main(argv: list[str] | None = None) -> int:
    """Run the knowledge tools from the shell (used by fan-out sub-agents and any agent).

    Sub-commands: ``index``, ``status``, ``schedule``, ``generate-pages``,
    ``stale-pages``, ``check-memory``; the lookups ``read-file``, ``grep``,
    ``tree``, ``outline``, ``symbol``, ``history``, ``sql``, ``export``,
    ``coverage``, ``search``, ``read``; the pages ``pages``, ``search-pages``,
    ``read-page``, ``write-page``, ``delete-page``.  ``<repo>`` is the path of
    the source (relative to the shell's working directory), its clone URL, or
    the name of its memory.

    Args:
        argv: Command-line arguments (default ``sys.argv[1:]``).

    Returns:
        The process exit code: 0; 1 when the tool reported an error or was not run
        (the body file of ``write-page`` cannot be read as UTF-8 text, or the shell's
        working directory is gone); the status of argparse when it ends the parsing,
        having printed why (0 after ``--help``, 2 for a command line it refuses: no
        such sub-command, a count that ``int`` does not read).
    """
    try:
        arguments = vars(_parser().parse_args(argv))
    except SystemExit as exc:  # argparse leaves through it; a caller of ``main`` gets a code
        return int(exc.code or 0)
    del arguments["command"]
    tool = arguments.pop("tool")
    try:
        arguments["repo"] = _cli_repo(
            arguments["repo"], source_needed=tool in (index_repo, schedule_daily_update),
        )
        if "file" in arguments:  # write-page: the body is the file's text
            arguments["content"] = Path(arguments.pop("file")).read_text(encoding="utf-8")
        if "dest" in arguments:  # export: relative to the shell's working directory, as <repo>
            arguments["dest"] = _absolute(arguments["dest"])
    except (OSError, ValueError) as exc:  # ValueError: no UTF-8 text, a NUL in the file's name
        out = f"Error: {tool.__name__} was not run: {exc}"
    else:
        out = str(tool(**arguments))
    print(_printable(out))
    return 1 if out.startswith("Error") else 0


if __name__ == "__main__":
    sys.exit(main())

# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Recall evaluation of the memoryfield index on real past Sorcar tasks.

The evaluation turns finished tasks from the daemon's ``history.db`` (in the
KISS home directory, ``~/.s10s`` on a Seamless Loop install) into memory
pages (one page per task: the request plus the final result as text), then
asks: given a later question, does retrieval surface the page of the task
that answered it? Each probe query has exactly one gold page, so we report
Recall@1/3/5 (was the gold page in the top k?) and MRR (1/rank of the gold
page) for several retrievers:

* ``vector``  the memoryfield index with the default embedding model (pages
  ranked by their own embedding and their best statement's)
* ``pages``   the same index ranked by one vector per page, the ranking
  before statement vectors
* ``hashed``  the same index with the offline feature-hashing embedding
* ``bm25``    SQLite FTS5 keyword search (the "just grep it" baseline)
* ``hybrid``  reciprocal-rank fusion of ``vector`` and ``bm25``

Probe queries come from two sources: a hand-written set that references
specific known tasks, and LLM-written paraphrases of sampled pages.

Users repeat tasks ("run all tests", "update the README"), so the corpus
contains families of near-identical pages that no retriever can tell apart
from the query alone. Besides strict recall of the exact gold page, we also
report *family* recall: a page whose request text, after whitespace and case
normalisation, equals the gold page's request appears in the top k. Family
recall is what a curated memory would achieve after merging repeats into one
page per topic.

Run::

    uv run python -m kiss.core.memoryfield.evaluate --limit 300 --llm-probes 40

The corpus with its indexes (``--memory-dir``) and the report (``--out``)
go by default to ``memoryfield-eval/`` in the agents' temp directory
(``<OS temp dir>/kiss-tmp``), which a reboot empties.
"""

import argparse
import hashlib
import json
import logging
import operator
import random
import re
import sqlite3
import sys
import time
from collections.abc import Iterable
from contextlib import closing, suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from kiss.core.config import machine_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.html_to_markdown import html_to_markdown
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.core.memoryfield.index import (
    DEFAULT_EMBEDDING_MODEL,
    HASHED_EMBEDDING_MODEL_CODE,
    ModelEmbedder,
    VectorIndex,
    hashed_embedding,
)
from kiss.core.memoryfield.pages import MAX_PAGE_BYTES, MemoryDir, slugify
from kiss.core.utils import atomic_write_text, ensure_html, read_bytes_waiting_for_writer

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = machine_home() / "history.db"
DEFAULT_PROBE_MODEL = "claude-fable-5-1"
RECALL_KS = (1, 3, 5)
_PAGE_BODY_BYTES = MAX_PAGE_BYTES - 700  # the rest of a page's bytes is left for its frontmatter
_RRF_CONSTANT = 60  # the smoothing constant of reciprocal rank fusion, from the original paper

# The last is the HTML summary of a run that raised outside its agent
# loop (``SorcarAgent.run``), as the row stores it.
_FAILURE_PREFIXES = ("Task failed", "Task interrupted", "<p>Task failed with error:")
_FAILURE_EXACT = frozenset(
    {
        "Agent Failed Abruptly",
        "Task terminated unexpectedly (process killed)",
        "Task stopped by user",
    }
)
TASK_ERROR_RE = re.compile(
    r"^(<p>|<h3>Partial result: )?(Task failed:|KISSError:|ModelRefusalError:|KISS Error:)"
    r"\s*(KISS Error:)?\s*"
)
"""In-process task errors (budget, consecutive model errors, stalls) as persisted in ``result``."""


def is_failed_result(result: str, success: object = None) -> bool:
    """Return True when a ``task_history`` row records a failed task.

    A row fails by the agent's own verdict (``success == 0``, a
    ``finish(success=False)`` run), by how it ended (``Task failed`` /
    ``Task interrupted`` prefixes, a stop, a killed process), or by an
    in-process error persisted as its result (:data:`TASK_ERROR_RE`).

    Args:
        result: The row's ``result`` text.
        success: The row's ``success`` column (``0``, ``1`` or ``None``).
    """
    return (
        success == 0
        or result.startswith(_FAILURE_PREFIXES)
        or result in _FAILURE_EXACT
        or TASK_ERROR_RE.match(result) is not None
    )


@dataclass(frozen=True)
class PastTask:
    """A finished top-level task loaded from ``task_history``."""

    task_id: str
    timestamp: float
    task: str
    result: str

    @property
    def page_name(self) -> str:
        """Stable page name, the task's own: a slug of the request plus the id."""
        first_line = self.task.strip().splitlines()[0] if self.task.strip() else "task"
        return f"{slugify(first_line, 48)}-{self.task_id}"

    @property
    def title(self) -> str:
        """The first line of the request, trimmed to 120 characters."""
        first_line = self.task.strip().splitlines()[0] if self.task.strip() else self.task_id
        return first_line[:120]

    @property
    def family(self) -> str:
        """Tasks with the same normalised request text form one family (repeated tasks)."""
        return " ".join(self.task.lower().split())


def load_past_tasks(db_path: Path, limit: int, min_result_chars: int = 300) -> list[PastTask]:
    """Load the most recent successful top-level tasks from a Sorcar database.

    Args:
        db_path: Path to ``history.db`` (opened read-only).
        limit: Maximum number of tasks.
        min_result_chars: Skip tasks whose result is shorter than this.

    Returns:
        Tasks ordered newest first.
    """
    uri = db_path.expanduser().resolve().as_uri() + "?mode=ro"
    tasks: list[PastTask] = []
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(task_history)")}
        success = "success" if "success" in columns else "NULL"
        rows = conn.execute(
            f"SELECT id, timestamp, task, result, {success} FROM task_history"
            " WHERE (parent_task_id IS NULL OR parent_task_id = '') AND length(result) >= ?"
            " ORDER BY timestamp DESC",
            (min_result_chars,),
        )
        for task_id, timestamp, task, result, verdict in rows:
            if len(tasks) >= limit:
                break
            if is_failed_result(result, verdict):
                continue
            tasks.append(PastTask(task_id=task_id, timestamp=timestamp, task=task, result=result))
    return tasks


def task_page_body(task: PastTask) -> str:
    """Render a past task as a Markdown page body that fits the embedding limit.

    A result that is not HTML (a row older than ``finish``'s HTML guarantee)
    is read as the Markdown it is, the way ``finish`` reads a summary: taken
    for HTML, its lines would collapse into one and a tag it only mentions
    (``<head>`` in a code span) would hide the rest.

    Args:
        task: The past task.
    """
    date = datetime.fromtimestamp(task.timestamp, UTC).strftime("%Y-%m-%d")
    request = task.task.strip()
    result = html_to_markdown(ensure_html(task.result))
    header = f"# Task ({date})\n\n"
    body = f"{header}{request}\n\n# Result\n\n{result}\n"
    data = body.encode("utf-8")
    if len(data) > _PAGE_BODY_BYTES:
        cut = data[:_PAGE_BODY_BYTES].decode("utf-8", errors="ignore")
        body = cut.rstrip() + "\n\n[truncated]\n"
    return body


def build_memory_from_tasks(memory: MemoryDir, tasks: list[PastTask]) -> list[str]:
    """Make *memory* contain exactly one page per task; returns the page names.

    Pages that already exist are left untouched (a task's request and result
    never change, so rewriting would only refresh ``updated`` and force a
    re-embedding); pages for tasks not in *tasks* are deleted. The directory
    is therefore dedicated to the evaluation corpus.

    Args:
        memory: Target memory directory.
        tasks: Tasks to convert.
    """
    wanted = {task.page_name: task for task in tasks}
    existing = set(memory.page_names())
    _delete_pages(memory, existing - wanted.keys())
    for name, task in wanted.items():
        if name in existing:
            continue
        memory.write(
            name,
            task_page_body(task),
            title=task.title,
            extra={"source": f"history.db task_history {task.task_id}"},
        )
    return list(wanted)


def _delete_pages(memory: MemoryDir, names: Iterable[str]) -> None:
    """Delete the pages *names* of the evaluation corpus *memory*.

    A page that is gone already is one that another build of the same
    corpus directory, cleaning up at the same time, deleted first
    (:func:`main` runs one evaluation of a directory at a time; a caller
    of :func:`build_memory_from_tasks` may not).
    """
    for name in names:
        with suppress(FileNotFoundError):
            memory.delete(name)


class KeywordIndex:
    """FTS5/BM25 keyword search over the pages of a memory directory (baseline).

    Holds one in-memory SQLite connection; call :meth:`close` (or use
    ``closing(KeywordIndex(memory))``) when done.
    """

    def __init__(self, memory: MemoryDir) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE VIRTUAL TABLE pages USING fts5("
            "name UNINDEXED, body, tokenize='porter unicode61')"
        )
        for name in memory.page_names():
            self.conn.execute(
                "INSERT INTO pages (name, body) VALUES (?, ?)", (name, memory.read(name).raw)
            )
        self.conn.commit()

    def search(self, query: str, k: int) -> list[str]:
        """Return up to *k* page names ranked by BM25 for the words in *query*.

        Args:
            query: Natural-language query; punctuation is stripped and terms
                are OR-ed so any overlap counts.
            k: Maximum number of results.
        """
        words = re.findall(r"[A-Za-z0-9_]+", query)
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in words)
        rows = self.conn.execute(
            "SELECT name FROM pages WHERE pages MATCH ? ORDER BY rank LIMIT ?", (match, k)
        ).fetchall()
        return [row[0] for row in rows]

    def close(self) -> None:
        """Release the in-memory database."""
        self.conn.close()


def reciprocal_rank_fusion(rankings: list[list[str]], k: int) -> list[str]:
    """Fuse several ranked lists with reciprocal rank fusion.

    Args:
        rankings: Ranked page-name lists from different retrievers.
        k: Number of fused results to return.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, name in enumerate(ranking, start=1):
            scores[name] = scores.get(name, 0.0) + 1.0 / (_RRF_CONSTANT + rank)
    ordered = sorted(scores.items(), key=operator.itemgetter(1), reverse=True)
    return [name for name, _ in ordered[:k]]


@dataclass(frozen=True)
class Probe:
    """One evaluation query and the page it must retrieve."""

    query: str
    gold: str
    source: str


# Hand-written probes: later questions a user might plausibly ask, with the
# id prefix of the past task whose page must come back. They are phrased
# differently from the original requests on purpose.
HAND_PROBES: tuple[tuple[str, str], ...] = (
    ("which memory architecture did we conclude is best for an AI agent", "bf690e27"),
    ("how do I put the car through an emissions readiness drive cycle", "f69f2770"),
    ("nonstick cookware brand comparison for safety and durability", "e16312e8"),
    ("is that Chinese cookware brand safe and where is it made", "09171e64"),
    ("how to authenticate the google docs agent", "7a9756ac"),
    ("implement the whatsapp channel agent like the other messaging agents", "86a9f305"),
    ("add a green border around the settings panel", "c3d202a8"),
    ("fix race conditions, hangs and deadlocks across the codebase", "20a1fa03"),
    ("why did the previous run stop responding and hang the web app", "53c1b3d4"),
    ("show images from tool results inline in the event panel", "164dd587"),
    ("publish website changes to the github pages repo", "2f08a2de"),
    ("task classifier should use structured output and not be agentic", "a1406415"),
    ("merge conflict help", "918eb380"),
    ("rename SEA methods to drop the get_ prefix", "72326fb9"),
    ("MCP servers for brave search, notion, postgres, firecrawl and google workspace", "0604f0ce"),
)

PROBE_PROMPT = """\
Below is a memory page written by an AI coding assistant about a past task.
Write ONE short question (8-20 words) that the same user might ask weeks later,
which this page would answer. Paraphrase: do not copy distinctive phrases,
file names or identifiers from the page verbatim. Output only the question.

<page>
{page}
</page>
"""


def hand_probes(tasks: list[PastTask]) -> list[Probe]:
    """Resolve :data:`HAND_PROBES` against the loaded tasks.

    A probe whose id prefix names no task of the corpus is skipped, and
    so is one whose prefix names several: none of them is known to be
    the task the probe was written for.

    Args:
        tasks: The evaluation corpus.
    """
    by_prefix: dict[str, list[PastTask]] = {}
    for task in tasks:
        by_prefix.setdefault(task.task_id[:8], []).append(task)
    probes: list[Probe] = []
    for query, prefix in HAND_PROBES:
        named = by_prefix.get(prefix, [])
        if len(named) != 1:
            logger.warning("Hand probe skipped: %d tasks %s in corpus", len(named), prefix)
            continue
        probes.append(Probe(query=query, gold=named[0].page_name, source="hand"))
    return probes


def llm_probes(memory: MemoryDir, names: list[str], model_name: str) -> list[Probe]:
    """Ask an LLM to write one paraphrased question per page in *names*.

    Args:
        memory: The memory directory.
        names: Page names to write probes for.
        model_name: Generation model.
    """
    from kiss.core.models.model_info import model as create_model

    probes: list[Probe] = []
    for name in names:
        page = memory.read(name)
        model = create_model(model_name)
        model.initialize(PROBE_PROMPT.format(page=page.raw[:6000]))
        text, _ = model.generate()
        lines = text.strip().splitlines()
        query = lines[0].strip().strip('"').strip() if lines else ""
        if not query:
            logger.warning("Empty probe for %s; skipped", name)
            continue
        probes.append(Probe(query=query, gold=name, source="llm"))
    return probes


def cached_llm_probes(memory: MemoryDir, names: list[str], args: argparse.Namespace) -> list[Probe]:
    """Return LLM-written probes, reusing ``llm_probes.json`` when it matches the request.

    The cache records the probe model, seed, count and a hash of the corpus
    page names; any difference (or ``--rebuild``) regenerates the probes.
    Evaluations sharing an output directory share the cache: it is
    published atomically, and a file that is missing or does not parse
    (a writer that was interrupted) counts as a miss.  Only a regular
    file is read: a named pipe there has no writer, and opening it would
    hold the evaluation, and the lock of its corpus, for good.

    Args:
        memory: The memory directory.
        names: Sorted corpus page names.
        args: Parsed CLI arguments (``out``, ``llm_probes``, ``probe_model``,
            ``seed``, ``rebuild``).

    Raises:
        OSError: The cache cannot be read (``EINVAL``: it is no regular file).
    """
    cache_path = args.out.with_name("llm_probes.json")
    meta = {
        "probe_model": args.probe_model,
        "seed": args.seed,
        "count": args.llm_probes,
        "corpus_sha256": hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest(),
    }
    if not args.rebuild:
        try:
            cached = json.loads(read_bytes_waiting_for_writer(cache_path, regular_only=True))
        except (FileNotFoundError, ValueError):
            cached = None
        if isinstance(cached, dict) and cached.get("meta") == meta:
            return [Probe(**p) for p in cached["probes"]]
        logger.info("No probe cache of this run in %s; generating the probes", cache_path)
    sample = random.Random(args.seed).sample(names, min(args.llm_probes, len(names)))
    generated = llm_probes(memory, sample, args.probe_model)
    atomic_write_text(
        cache_path,
        json.dumps({"meta": meta, "probes": [asdict(p) for p in generated]}, indent=1),
    )
    return generated


@dataclass
class RetrieverResult:
    """Aggregate metrics for one retriever."""

    name: str
    recall: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    family_recall: dict[int, float] = field(default_factory=dict)
    family_mrr: float = 0.0
    mean_latency_ms: float = 0.0
    ranks: list[int | None] = field(default_factory=list)
    family_ranks: list[int | None] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)


def _recall_and_mrr(ranks: list[int | None]) -> tuple[dict[int, float], float]:
    n = len(ranks) or 1
    recall = {k: sum(1 for r in ranks if r is not None and r <= k) / n for k in RECALL_KS}
    return recall, sum(1.0 / r for r in ranks if r is not None) / n


def score_ranks(
    name: str,
    ranks: list[int | None],
    latencies: list[float],
    family_ranks: list[int | None] | None = None,
) -> RetrieverResult:
    """Turn per-probe gold ranks into Recall@k and MRR (strict and family-level).

    Args:
        name: Retriever label.
        ranks: 1-based rank of the gold page per probe, or None when absent.
        latencies: Per-probe search latency in milliseconds.
        family_ranks: 1-based rank of the first page from the gold page's
            family per probe; defaults to *ranks*.
    """
    if family_ranks is None:
        family_ranks = list(ranks)
    result = RetrieverResult(
        name=name, ranks=ranks, family_ranks=family_ranks, latencies_ms=latencies
    )
    result.recall, result.mrr = _recall_and_mrr(ranks)
    result.family_recall, result.family_mrr = _recall_and_mrr(family_ranks)
    result.mean_latency_ms = sum(latencies) / (len(latencies) or 1)
    return result


def rank_of(gold: str, ranking: list[str]) -> int | None:
    """1-based position of *gold* in *ranking*, or None."""
    return ranking.index(gold) + 1 if gold in ranking else None


def task_families(tasks: list[PastTask]) -> dict[str, str]:
    """Map each task's page name to its family key (the normalised request text)."""
    return {task.page_name: task.family for task in tasks}


def family_rank_of(gold: str, ranking: list[str], families: dict[str, str]) -> int | None:
    """1-based position of the first page in *ranking* from *gold*'s family, or None.

    Args:
        gold: The gold page name.
        ranking: Ranked page names.
        families: Page name -> family key; pages missing from it are their own family.
    """
    family = families.get(gold, gold)
    for position, name in enumerate(ranking, start=1):
        if families.get(name, name) == family:
            return position
    return None


def duplicate_family_count(families: dict[str, str]) -> int:
    """Number of pages whose family contains more than one page.

    Args:
        families: Page name -> family key.
    """
    counts: dict[str, int] = {}
    for family in families.values():
        counts[family] = counts.get(family, 0) + 1
    return sum(count for count in counts.values() if count > 1)


def run_evaluation(
    memory: MemoryDir,
    probes: list[Probe],
    vector_index: VectorIndex,
    hashed_index: VectorIndex,
    keyword_index: KeywordIndex,
    families: dict[str, str] | None = None,
    k: int = max(RECALL_KS),
) -> tuple[dict[str, RetrieverResult], list[dict[str, object]]]:
    """Run every probe through every retriever.

    Args:
        memory: The memory directory under test.
        probes: Queries with gold pages.
        vector_index: Index built with the neural embedding model; its
            rows are also ranked by page embedding alone, as ``pages``.
        hashed_index: Index built with :func:`hashed_embedding`.
        keyword_index: FTS5 baseline.
        families: Page name -> family key for family-level recall; by default
            every page is its own family.
        k: Depth of the ranked lists.

    Returns:
        ``(results_by_retriever, per_probe_rows)``.
    """
    if families is None:
        families = {}
    # The rows of vector_index, ranked without their statement vectors.  A
    # second index object, so it embeds each query itself, as "vector" does.
    page_index = VectorIndex(
        vector_index.memory,
        embed=vector_index.embed,
        model_code=vector_index.model_code,
        statements=False,
    )
    ranks: dict[str, list[int | None]] = {
        key: [] for key in ("vector", "pages", "hashed", "bm25", "hybrid")
    }
    family_ranks: dict[str, list[int | None]] = {key: [] for key in ranks}
    latencies: dict[str, list[float]] = {key: [] for key in ranks}
    rows: list[dict[str, object]] = []
    for probe in probes:
        t0 = time.perf_counter()
        vector_ranking = [hit.name for hit in vector_index.search(probe.query, k=k)]
        t1 = time.perf_counter()
        hashed_ranking = [hit.name for hit in hashed_index.search(probe.query, k=k)]
        t2 = time.perf_counter()
        bm25_ranking = keyword_index.search(probe.query, k=k)
        t3 = time.perf_counter()
        hybrid_ranking = reciprocal_rank_fusion([vector_ranking, bm25_ranking], k=k)
        t4 = time.perf_counter()
        page_ranking = [hit.name for hit in page_index.search(probe.query, k=k)]
        t5 = time.perf_counter()
        rankings = {
            "vector": vector_ranking,
            "pages": page_ranking,
            "hashed": hashed_ranking,
            "bm25": bm25_ranking,
            "hybrid": hybrid_ranking,
        }
        for key, ranking in rankings.items():
            ranks[key].append(rank_of(probe.gold, ranking))
            family_ranks[key].append(family_rank_of(probe.gold, ranking, families))
        latencies["vector"].append((t1 - t0) * 1000)
        latencies["pages"].append((t5 - t4) * 1000)
        latencies["hashed"].append((t2 - t1) * 1000)
        latencies["bm25"].append((t3 - t2) * 1000)
        latencies["hybrid"].append(((t1 - t0) + (t3 - t2) + (t4 - t3)) * 1000)
        rows.append(
            {
                "query": probe.query,
                "gold": probe.gold,
                "source": probe.source,
                "gold_title": memory.read(probe.gold).title,
                **{f"rank_{key}": ranks[key][-1] for key in ranks},
                **{f"family_rank_{key}": family_ranks[key][-1] for key in ranks},
                "top_vector": vector_ranking[:3],
                "top_bm25": bm25_ranking[:3],
            }
        )
    results = {
        key: score_ranks(key, ranks[key], latencies[key], family_ranks[key]) for key in ranks
    }
    return results, rows


def format_results_table(results: dict[str, RetrieverResult], n_probes: int) -> str:
    """Render the metrics as a Markdown table.

    Args:
        results: Output of :func:`run_evaluation`.
        n_probes: Number of probes evaluated.
    """
    lines = [
        "| retriever | R@1 | R@3 | R@5 | MRR | family R@1 | family R@3 | family R@5 | family MRR "
        "| mean latency (ms) | probes |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results.values():
        lines.append(
            f"| {r.name} | {r.recall[1]:.2f} | {r.recall[3]:.2f} | {r.recall[5]:.2f} | {r.mrr:.2f} "
            f"| {r.family_recall[1]:.2f} | {r.family_recall[3]:.2f} | {r.family_recall[5]:.2f} "
            f"| {r.family_mrr:.2f} | {r.mean_latency_ms:.0f} | {n_probes} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Evaluations of one corpus directory run one at a time: a second one
    waits for the first to finish.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="path to history.db")
    eval_dir = kiss_tmp_dir() / "memoryfield-eval"
    parser.add_argument("--memory-dir", type=Path, default=eval_dir / "memory")
    parser.add_argument("--out", type=Path, default=eval_dir / "results.json")
    parser.add_argument("--limit", type=int, default=300, help="number of past tasks to index")
    parser.add_argument(
        "--min-result-chars", type=int, default=300, help="skip tasks with shorter results"
    )
    parser.add_argument("--llm-probes", type=int, default=40, help="number of LLM-written probes")
    parser.add_argument("--probe-model", default=DEFAULT_PROBE_MODEL)
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"embedding model name, or '{HASHED_EMBEDDING_MODEL_CODE}' for the offline embedder",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rebuild", action="store_true", help="rewrite pages and indexes")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    memory = MemoryDir(args.memory_dir)
    # Held from the pruning of the corpus to the report: another evaluation
    # of the directory, of other tasks, would delete the pages this one still
    # reads.  The lock is beside the directory, like the lock of its writes.
    lock = Path(f"{memory.root}.evaluate.lock")
    with exclusive_file_lock(lock, blocking=False) as alone:
        if alone:
            return _evaluate(args, memory)
    logger.info("Waiting for another evaluation of the corpus in %s to finish", memory.root)
    with exclusive_file_lock(lock):
        return _evaluate(args, memory)


def _evaluate(args: argparse.Namespace, memory: MemoryDir) -> int:
    """Build the corpus of *args* in *memory*, run the probes and publish the report.

    The caller holds the lock of the corpus directory (see :func:`main`).
    Returns the process exit code.
    """
    tasks = load_past_tasks(args.db, args.limit, args.min_result_chars)
    if args.rebuild:
        _delete_pages(memory, memory.page_names())
    before = set(memory.page_names())
    names = build_memory_from_tasks(memory, tasks)
    logger.info(
        "Corpus: %d pages in %s (%d written, %d removed)",
        len(names),
        memory.root,
        len(set(names) - before),
        len(before - set(names)),
    )
    families = task_families(tasks)

    # Offline runs evaluate the hashed embedder as the "vector" retriever as
    # well, so both retrievers share one index object and one sync.
    hashed_index = VectorIndex(
        memory, embed=hashed_embedding, model_code=HASHED_EMBEDDING_MODEL_CODE
    )
    if args.embedding_model == HASHED_EMBEDDING_MODEL_CODE:
        vector_index = hashed_index
    else:
        vector_index = VectorIndex(memory, embed=ModelEmbedder(args.embedding_model))
    if args.rebuild:
        vector_index.clear()
        if hashed_index is not vector_index:
            hashed_index.clear()
    t0 = time.perf_counter()
    report = vector_index.sync()
    logger.info("vector index sync: %s in %.1fs", report, time.perf_counter() - t0)
    if hashed_index is not vector_index:
        hashed_index.sync()

    probes = hand_probes(tasks)
    if args.llm_probes > 0:
        probes += cached_llm_probes(memory, sorted(names), args)

    with closing(KeywordIndex(memory)) as keyword_index:
        results, rows = run_evaluation(
            memory, probes, vector_index, hashed_index, keyword_index, families=families
        )
    by_source: dict[str, dict[str, RetrieverResult]] = {}
    for source in sorted({p.source for p in probes}):
        subset = [i for i, p in enumerate(probes) if p.source == source]
        by_source[source] = {
            key: score_ranks(
                key,
                [result.ranks[i] for i in subset],
                [result.latencies_ms[i] for i in subset],
                [result.family_ranks[i] for i in subset],
            )
            for key, result in results.items()
        }

    in_families = duplicate_family_count(families)
    # Published atomically, like the probe cache: evaluations sharing ``--out``
    # leave one whole report.  The mode of a new report is ``Path.write_text``'s.
    atomic_write_text(
        args.out,
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "corpus_pages": len(names),
                "pages_in_duplicate_families": in_families,
                "embedding_model": args.embedding_model,
                "probe_model": args.probe_model,
                "results": {key: asdict(r) for key, r in results.items()},
                "results_by_source": {
                    src: {key: asdict(r) for key, r in res.items()}
                    for src, res in by_source.items()
                },
                "probes": rows,
            },
            indent=1,
            default=str,
        ),
        create_mode=0o666,
    )
    print(
        f"\nCorpus: {len(names)} pages from {args.db} "
        f"({in_families} pages belong to repeated task families); "
        f"{len(probes)} probes\n"
    )
    print(format_results_table(results, len(probes)))
    for source, res in by_source.items():
        n = sum(1 for p in probes if p.source == source)
        print(f"\nProbes from source '{source}':\n")
        print(format_results_table(res, n))
    print(f"\nDetails: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

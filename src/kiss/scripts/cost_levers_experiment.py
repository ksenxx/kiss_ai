# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A/B cost experiments for the token-cost levers, with real model calls.

Each experiment runs the same task twice against a real model: once with
a lever switched off (the behaviour before
``projects/cost-levers-implementation-plan.md`` landed) and once with it
on, and reports tokens, cost and steps from the agents' own usage
counters.  Runs use an isolated ``KISS_HOME``, deleted when the session
ends, so nothing lands in the production ``history.db``; the tasks only
read the repository.  A run that does not finish its task ends the
session with its error: its usage is no measurement.

Usage::

    uv run python -m kiss.scripts.cost_levers_experiment \\
        [--model claude-haiku-4-5] [--repeats 2] [--only E1,E3] [--out PATH]

The results are written to ``PATH``, by default ``experiments/results.json``
in the agents' temp directory (``<OS temp dir>/kiss-tmp``), which two sessions
share: the file is replaced whole, by one session's results or the other's.

Experiments:

* **E1 read-hygiene** — a Read-heavy exploration task with the Read
  outline/dedupe and tool-output compaction off vs on.
* **E2 review-profile** — one reviewer agent on the review task with the
  ``full`` toolset vs the ``review`` profile.
* **E3 system-prompt** — a trivial task with the previous ``SYSTEM.md``
  (mandatory first ``Read("./AGENTS.md")``) vs the current one.
* **E4 chat-digest** — a trivial follow-up in a chat whose earlier tasks have
  long HTML results, with the chat-history digest off vs on.

Caveats: the lever arms in E2 and E3 change what the model *does* (its
step count varies between runs), so total cost there is noisy; the
first-step context column is the controlled measure of the fixed
per-step overhead.  E1 and E4 change only what the tools return.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import _add_task, _save_task_result
from kiss.core.base import SYSTEM_PROMPT
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.core.printer import Printer, parse_result_yaml
from kiss.core.utils import atomic_write_text


@contextlib.contextmanager
def isolate_kiss_home() -> Iterator[Path]:
    """Point this process at a fresh ``KISS_HOME`` for the block, then delete it.

    Runs inside never touch the user's home.  On the way out the calling
    thread's history connection is closed, the environment and the
    persistence paths are what they were, and the temporary home is removed.
    Entered by :func:`main` only; importing the module has no side effects.

    Yields:
        The temporary home directory.
    """
    saved_env = {name: os.environ.get(name) for name in ("KISS_HOME", "KISS_MUSE_AUTH")}
    saved_paths = (th._KISS_DIR, th._DB_PATH)
    with tempfile.TemporaryDirectory(
        prefix="kiss_cost_experiment_", ignore_cleanup_errors=True,
    ) as tmp:
        home = Path(tmp)
        os.environ["KISS_HOME"] = str(home)
        os.environ["KISS_MUSE_AUTH"] = "0"
        th._KISS_DIR, th._DB_PATH = home, home / "history.db"
        try:
            yield home
        finally:
            th._close_thread_db()
            th._KISS_DIR, th._DB_PATH = saved_paths
            for name, value in saved_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


REPO = Path(__file__).resolve().parents[3]
PREVIOUS_SYSTEM_MD_COMMIT = "1e2e7676e"

READ_TASK = (
    "Using only the Read tool (no Bash), describe the module structure of these "
    "three files in at most 12 bullet points total, then call finish: "
    "src/kiss/agents/sorcar/sorcar_agent.py, src/kiss/agents/sorcar/persistence.py, "
    "src/kiss/webapp/media/main.js. Read each file at most twice."
)
REVIEW_TASK = (
    "Review src/kiss/core/context_compaction.py for bugs. Read the file with the "
    "Read tool, then report only demonstrated issues with line numbers, or say it "
    "is correct. Finish within 4 steps."
)
TRIVIAL_TASK = "What is 17 * 23? Reply with just the number via finish."

LEVERS_OFF = {
    "read_dedupe": False, "read_outline_lines": 0, "tool_output_compaction": False,
}
LEVERS_ON = {
    "read_dedupe": True, "read_outline_lines": 2000, "tool_output_compaction": True,
}


@dataclass
class Run:
    """Usage of one agent run."""

    experiment: str
    variant: str
    repeat: int
    tokens: int
    cost: float
    steps: int
    seconds: float
    first_context: int = 0
    """Context tokens of the first model step (system prompt + tools + task)."""
    note: str = ""


class _UsagePrinter(Printer):
    """Printer that keeps the per-step context sizes and tool names."""

    def __init__(self) -> None:
        super().__init__()
        self.contexts: list[int] = []
        self.calls: list[str] = []

    def print(self, content: Any, type: str = "text", **kwargs: Any) -> None:  # noqa: A002
        if type == "usage_info":
            match = re.search(r"Context: ([\d,]+)", str(content))
            if match:
                self.contexts.append(int(match.group(1).replace(",", "")))
        elif type == "tool_call":
            self.calls.append(str(content))

    def token_callback(self, token: str) -> None:
        return None


@contextlib.contextmanager
def _levers(values: dict[str, Any]) -> Iterator[None]:
    """Give the ``DEFAULT_CONFIG`` fields in *values* those values for the block.

    The fields are what they were afterwards, also when a run fails, so the
    experiments that follow in the session measure the same configuration
    whichever ran before them.
    """
    saved = {key: getattr(DEFAULT_CONFIG, key) for key in values}
    try:
        for key, value in values.items():
            setattr(DEFAULT_CONFIG, key, value)
        yield
    finally:
        for key, value in saved.items():
            setattr(DEFAULT_CONFIG, key, value)


def _require_success(result: str) -> None:
    """Raise unless *result* is that of a run that finished its task.

    A run that failed early has spent next to nothing: counted as a
    measurement, the failure would read as the lever's savings.
    """
    parsed = parse_result_yaml(result) or {}
    if parsed.get("success") is not True:
        raise RuntimeError(f"the run failed: {parsed.get('summary') or result}")


def _run_agent(
    prompt: str, model: str, **kwargs: Any,
) -> tuple[ChatSorcarAgent, float, _UsagePrinter]:
    agent = ChatSorcarAgent("cost-experiment")
    printer = _UsagePrinter()
    start = time.time()
    _require_success(agent.run(
        prompt_template=prompt,
        model_name=model,
        work_dir=str(REPO),
        max_steps=25,
        max_budget=3.0,
        web_tools=False,
        use_memory=False,
        verbose=False,
        printer=printer,
        **kwargs,
    ))
    return agent, time.time() - start, printer


def _first(contexts: list[int]) -> int:
    return contexts[0] if contexts else 0


def _usage(agent: ChatSorcarAgent) -> tuple[int, float, int]:
    return agent.total_tokens_used, agent.budget_used, agent.total_steps


def e1_read_hygiene(model: str, repeat: int) -> list[Run]:
    """Read-heavy task: outline + dedupe + compaction off vs on."""
    runs = []
    for variant, values in (("off", LEVERS_OFF), ("on", LEVERS_ON)):
        with _levers(values):
            agent, seconds, printer = _run_agent(READ_TASK, model)
        tokens, cost, steps = _usage(agent)
        runs.append(Run(
            "E1 read-hygiene", variant, repeat, tokens, cost, steps, seconds,
            _first(printer.contexts), note=f"max ctx {max(printer.contexts, default=0):,}",
        ))
    return runs


def e2_review_profile(model: str, repeat: int) -> list[Run]:
    """One reviewer agent on the review task: full vs review toolset."""
    runs = []
    for variant in ("full", "review"):
        agent, seconds, printer = _run_agent(REVIEW_TASK, model, tool_profile=variant)
        tokens, cost, steps = _usage(agent)
        runs.append(Run(
            "E2 review-profile", variant, repeat, tokens, cost, steps, seconds,
            _first(printer.contexts), note=" ".join(printer.calls),
        ))
    return runs


def _previous_system_prompt() -> str:
    text = subprocess.run(
        ["git", "show", f"{PREVIOUS_SYSTEM_MD_COMMIT}:src/kiss/SYSTEM.md"],
        cwd=REPO, capture_output=True, text=True, check=True, timeout=30,
    ).stdout
    if "Mandatory First Actions" not in text:  # pragma: no cover — repo history
        raise RuntimeError("previous SYSTEM.md does not contain the mandate block")
    return text


def e3_system_prompt(model: str, repeat: int) -> list[Run]:
    """Trivial task: previous SYSTEM.md (with the AGENTS.md mandate) vs current."""
    runs = []
    for variant, prompt in (("previous", _previous_system_prompt()), ("current", SYSTEM_PROMPT)):
        agent, seconds, printer = _run_agent(TRIVIAL_TASK, model, base_system_prompt=prompt)
        tokens, cost, steps = _usage(agent)
        runs.append(Run(
            "E3 system-prompt", variant, repeat, tokens, cost, steps, seconds,
            _first(printer.contexts), note=" ".join(printer.calls),
        ))
    return runs


def _seed_chat_with_long_results(n_tasks: int, result_chars: int) -> str:
    chat_id = ""
    for i in range(1, n_tasks + 1):
        task_id, chat_id = _add_task(f"Earlier task {i}: analyse module {i}", chat_id=chat_id)
        body = " ".join(f"finding {j} of task {i} with details" for j in range(result_chars // 40))
        _save_task_result(
            result=f"<h3>Result {i}</h3><p>{body}</p><pre><code>x = {i}</code></pre>",
            task_id=task_id,
        )
    return chat_id


def e4_chat_digest(model: str, repeat: int) -> list[Run]:
    """Follow-up task in a chat with 8 long prior results: digest off vs on.

    Each arm gets its own, identically seeded chat (a run appends its own
    task to the chat it resumes), and the arm order alternates per repeat.
    """
    runs = []
    arms = [("off", False), ("on", True)]
    if repeat % 2:
        arms.reverse()
    for variant, enabled in arms:
        chat_id = _seed_chat_with_long_results(8, 6000)
        printer = _UsagePrinter()
        with _levers({"chat_history_digest": enabled}):
            agent = ChatSorcarAgent("cost-experiment")
            agent.resume_chat_by_id(chat_id)
            prefix_chars = len(agent.build_chat_prompt(TRIVIAL_TASK))
            start = time.time()
            _require_success(agent.run(
                prompt_template=TRIVIAL_TASK, model_name=model, work_dir=str(REPO),
                max_steps=5, max_budget=1.0, web_tools=False, use_memory=False, verbose=False,
                printer=printer,
            ))
            seconds = time.time() - start
        tokens, cost, steps = _usage(agent)
        runs.append(Run(
            "E4 chat-digest", variant, repeat, tokens, cost, steps, seconds,
            _first(printer.contexts), note=f"prompt {prefix_chars:,} chars",
        ))
    return runs


_BASELINE_FIRST = ["off", "full", "previous", "on", "review", "current"]
"""Variant names in baseline-then-lever order for :func:`summarize`."""

EXPERIMENTS = {
    "E1": e1_read_hygiene, "E2": e2_review_profile,
    "E3": e3_system_prompt, "E4": e4_chat_digest,
}


def summarize(runs: list[Run]) -> list[dict[str, Any]]:
    """Average each (experiment, variant) over repeats and compute savings.

    Args:
        runs: Every run of the session.

    Returns:
        One row per experiment with the off/on averages and the relative
        cost and token change (negative = cheaper with the lever on).
    """
    rows = []
    for name in sorted({r.experiment for r in runs}):
        # Baseline arm first, as declared by the experiment (arm order in
        # *runs* may alternate between repeats).
        variants = list(dict.fromkeys(r.variant for r in runs if r.experiment == name))
        first, second = sorted(variants, key=_BASELINE_FIRST.index)
        avg: dict[str, dict[str, float]] = {}
        for variant in (first, second):
            group = [r for r in runs if r.experiment == name and r.variant == variant]
            avg[variant] = {
                "tokens": sum(r.tokens for r in group) / len(group),
                "cost": sum(r.cost for r in group) / len(group),
                "steps": sum(r.steps for r in group) / len(group),
                "seconds": sum(r.seconds for r in group) / len(group),
                "first_context": sum(r.first_context for r in group) / len(group),
            }
        base, lever = avg[first], avg[second]
        rows.append({
            "experiment": name, "baseline": first, "lever": second,
            "baseline_avg": base, "lever_avg": lever,
            "cost_change": (lever["cost"] - base["cost"]) / base["cost"] if base["cost"] else 0.0,
            "token_change": (
                (lever["tokens"] - base["tokens"]) / base["tokens"] if base["tokens"] else 0.0
            ),
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    """Run the selected experiments and print/write the results."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--model", default="claude-haiku-4-5")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--only", default="", help="comma-separated experiment ids")
    parser.add_argument("--out", default=str(kiss_tmp_dir() / "experiments" / "results.json"))
    args = parser.parse_args(argv)
    selected = [e.strip() for e in args.only.split(",") if e.strip()] or list(EXPERIMENTS)
    unknown = sorted(set(selected) - set(EXPERIMENTS))
    if unknown:
        parser.error(f"unknown experiment: {', '.join(unknown)} (known: {', '.join(EXPERIMENTS)})")
    runs: list[Run] = []
    with isolate_kiss_home():
        for repeat in range(args.repeats):
            for key in selected:
                batch = EXPERIMENTS[key](args.model, repeat)
                runs.extend(batch)
                for run in batch:
                    print(
                        f"{run.experiment:<18} {run.variant:<9} r{run.repeat} "
                        f"tokens={run.tokens:>9,} cost=${run.cost:.4f} steps={run.steps:>3} "
                        f"step1-ctx={run.first_context:>6,} {run.seconds:6.1f}s {run.note}",
                        flush=True,
                    )
    rows = summarize(runs)
    print()
    for row in rows:
        print(
            f"{row['experiment']:<18} {row['baseline']}→{row['lever']}: "
            f"cost {row['cost_change']:+.1%}, tokens {row['token_change']:+.1%}, "
            f"steps {row['baseline_avg']['steps']:.1f}→{row['lever_avg']['steps']:.1f}, "
            f"step-1 context {row['baseline_avg']['first_context']:,.0f}→"
            f"{row['lever_avg']['first_context']:,.0f}"
        )
    out = Path(args.out)
    results = {"model": args.model, "runs": [asdict(r) for r in runs], "summary": rows}
    atomic_write_text(out, json.dumps(results, indent=2), create_mode=0o666)
    print(f"\nwritten {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

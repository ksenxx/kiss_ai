# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""One Terminal-Bench trial of the coding SEA on the benchmark daemon.

Kept apart from :mod:`.harbor_agent` so that it imports without Harbor
installed (the tests and the daemon side use it).  Also holds what both
Harbor agents share: the trial threads, the daemon call and its accounting,
the wait for a stopped trial and the record of its metrics.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kiss.core.utils import atomic_write_text


def in_trial_thread(call: Callable[..., Any], *args: Any) -> asyncio.Future[Any]:
    """Start ``call(*args)`` on a ``kiss-trial`` thread of its own; return its loop future.

    Not on a pool: a trial blocks its thread for the whole run, so every
    trial Harbor admits (its ``-n``, unbounded) needs a thread at once, and
    the event loop's default pool stays free for Harbor's own ``to_thread``
    calls (environment commands, the verifier).
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[Any] = loop.create_future()
    threading.Thread(target=_settle_from_thread, args=(loop, future, call, args),
                     name="kiss-trial", daemon=True).start()
    return future


def _settle_from_thread(loop: asyncio.AbstractEventLoop, future: asyncio.Future[Any],
                        call: Callable[..., Any], args: tuple[Any, ...]) -> None:
    """Trial thread body: run ``call(*args)`` and settle *future* on *loop* with its outcome."""
    try:
        outcome: tuple[Any, BaseException | None] = (call(*args), None)
    except BaseException as error:  # handed to the awaiting coroutine
        outcome = (None, error)
    with contextlib.suppress(RuntimeError):  # the loop closed: nobody awaits the trial
        loop.call_soon_threadsafe(_settle, future, *outcome)


def _settle(future: asyncio.Future[Any], result: Any, error: BaseException | None) -> None:
    """Give *future* the trial's *result* or *error*, unless it was cancelled meanwhile."""
    if future.done():
        return
    if error is None:
        future.set_result(result)
    else:
        future.set_exception(error)


async def stopped_metrics(job: asyncio.Future[dict[str, Any]],
                          cancel: threading.Event) -> dict[str, Any]:
    """Stop the trial *job* runs and return its metrics once the daemon task ended.

    For an agent whose ``run`` Harbor cancelled: *cancel* stops the daemon
    task, and the wait for it (bounded by the client's stop grace) absorbs a
    further cancellation, so the spend is always recorded before the
    caller re-raises.

    Args:
        job: The trial's :func:`in_trial_thread` future.
        cancel: The event the trial's daemon call stops on.
    """
    cancel.set()
    while not job.done():
        try:
            await asyncio.shield(job)
        except asyncio.CancelledError:
            continue
    return job.result()


def record_metrics(context: Any, logs_dir: Path, metrics: dict[str, Any]) -> None:
    """Report a trial's spend to Harbor and write ``result.json`` in its agent log dir.

    Only the cost is reported as a figure: the daemon's token count is a
    total, which Harbor's input/output token fields do not represent, so it
    stays in the metadata.

    Args:
        context: Harbor's ``AgentContext`` of the trial.
        logs_dir: The agent's log directory.
        metrics: The trial's metrics (:func:`run_trial`, ``run_vanilla_trial``).
    """
    context.cost_usd = metrics["cost_usd"]
    context.metadata = metrics
    atomic_write_text(logs_dir / "result.json", json.dumps(metrics, indent=1, default=str))


def run_daemon_task(
    prompt: str, endpoint_file: Path, cancel: threading.Event, **settings: Any,
) -> tuple[Any, str, bool]:
    """Run *prompt* as one benchmark task on the daemon; return ``(result, error, ended)``.

    The task runs without web tools, memory or task classification, and the
    client waits for it indefinitely: it ends when the agent finishes, its
    budget is spent or *cancel* is set (Harbor's timeout).

    Args:
        prompt: The task prompt.
        endpoint_file: The benchmark daemon's ``sorcar-local.json``.
        cancel: Set by the caller to stop the task.
        **settings: Further :func:`kiss.agents.sorcar.daemon_client.run` arguments.

    Returns:
        The daemon's ``TaskResult`` (the spend reported so far after an
        abort, zeros when nothing ran), ``""`` or the abort's
        ``<type>: <message>``, and whether the task is known to have ended:
        false for a stop the daemon did not confirm and for a lost
        connection whose run the daemon cannot say is over
        (:func:`~kiss.agents.sorcar.daemon_client.outcome_of`), when the
        task may still be working in the sandbox.
    """
    from kiss.agents.sorcar import daemon_client

    try:
        result = daemon_client.run(
            prompt, use_web_tools=False, use_memory=False, auto_classify=False,
            timeout=None, endpoint_file=endpoint_file, cancel=cancel, **settings,
        )
        return result, "", True
    except daemon_client.CancelledError as exc:  # Harbor's timeout: keep the spend so far
        return exc.result, f"CancelledError: {exc}"[:2000], exc.confirmed
    except Exception as exc:  # daemon failure: recorded, not fatal
        error = f"{type(exc).__name__}: {exc}"[:2000]
        lost = getattr(exc, "lost_run", None)
        outcome = daemon_client.outcome_of(lost) if lost is not None else None
        # An abort after the run was sent carries the spend reported so far
        # (``task_result``); a failure before it (no daemon) spent nothing.
        result = outcome or getattr(exc, "task_result", None) or daemon_client.TaskResult(
            text="", success=False, cost=0.0, tokens=0, steps=0)
        return result, error, lost is None or outcome is not None


def run_trial(
    directory: Path, config: dict[str, Any], endpoint_file: Path, cancel: threading.Event,
) -> dict[str, Any]:
    """Run one trial of the coding SEA on the benchmark daemon and return its metrics.

    The daemon call is :func:`run_daemon_task`.

    Args:
        directory: Trial directory (the SEA, its config and trajectory are written here).
        config: ``container``, ``workdir``, ``prompt``, ``model`` and ``max_budget``.
        endpoint_file: The benchmark daemon's ``sorcar-local.json``.
        cancel: Set by the caller to stop the task.

    Returns:
        ``model, container, agent_success, cost_usd, tokens, steps, task_id,
        final_text, error, seconds, review_cost_usd, submitted``; ``cost_usd``
        and ``tokens`` include the spend of the gate's side agents (the
        reviewer, the reading check, the blind verifier's author when
        one is configured:
        :func:`kiss.agents.seas.coding.coding_sea.review_usage`).
        ``agent_success`` is false for a run that ended on a text reply
        instead of a ``finish`` call (a content-filter refusal, a question)
        or on a finish let through after the verifier cap: nothing it
        delivered was checked.  ``submitted`` says whether the
        work tree was restored to the last verified checkpoint
        (:func:`kiss.agents.seas.coding.coding_sea.submit_best_checkpoint`);
        nothing is restored while the task may still be running.
    """
    from kiss.agents.seas.coding.coding_sea import (
        ended_unchecked,
        review_usage,
        submit_best_checkpoint,
        write_trial_sea,
    )

    sea_path = write_trial_sea(directory, config)
    trajectory = Path(config.get("trajectory") or directory.resolve() / "trajectory.jsonl")
    log_offset = trajectory.stat().st_size if trajectory.exists() else 0
    started = time.time()
    result, error, ended = run_daemon_task(
        config["prompt"], endpoint_file, cancel, sea_path=str(sea_path), model=config["model"],
        max_budget=float(config["max_budget"]),
    )
    success = (not error and bool(result.success)
               and not ended_unchecked(trajectory, log_offset))
    metrics: dict[str, Any] = {
        "model": config["model"], "container": config["container"], "agent_success": success,
        "cost_usd": float(result.cost), "tokens": int(result.tokens),
        "steps": int(result.steps), "task_id": result.task_id,
        "final_text": "" if error else (result.text or "")[:4000], "error": error,
    }
    try:
        if success:
            metrics["submitted"] = "accepted"
        elif not ended:  # a restore would race the agent still writing the work tree
            metrics["submitted"] = "none: the task may still be running"
        else:
            metrics["submitted"] = submit_best_checkpoint(directory / "config.json", log_offset)
    except Exception as exc:  # the restore is best effort; the work on disk stands
        metrics["submitted"] = f"error: {type(exc).__name__}: {exc}"[:500]
    review_cost, review_tokens = review_usage(trajectory, log_offset)
    metrics["review_cost_usd"] = review_cost
    metrics["cost_usd"] = float(metrics["cost_usd"]) + review_cost
    metrics["tokens"] = int(metrics["tokens"]) + review_tokens
    metrics["seconds"] = round(time.time() - started, 1)
    return metrics

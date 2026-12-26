#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)

"""Simple Flask server for visualizing agent trajectories."""

import argparse
import json
import logging
import os
import stat
import sys
import threading
import webbrowser
from datetime import datetime
from pathlib import Path

import yaml
from flask import Flask, Response, jsonify, render_template
from werkzeug.serving import make_server

from kiss.server.helpers import media_bytes

logger = logging.getLogger(__name__)

_ARTIFACTS_DIR_NAME = ".kiss.artifacts"

_WALK_SKIP_DIRS = frozenset(
    {".git", "node_modules", "__pycache__", ".venv", "venv", "site-packages"}
)

_WORKTREES_DIR_NAME = ".kiss-worktrees"

_SCRATCH_DIR_NAME = "tmp"
"""The scratch folder of the agents' tasks, in the checkout and in each of its worktrees.

:func:`discover_job_dirs` does not enter it: it holds no jobs of the
project, and on a machine that has run many tasks it holds millions of
directories, minutes of walking per ``/api/jobs`` request.  A directory
of this name anywhere else (a worktree, a folder of the project) is
searched like any other.
"""

app = Flask(__name__)
app.json.sort_keys = False  # type: ignore[attr-defined]  # Preserve key order in JSON
ARTIFACT_DIR: Path | None = None


def _parse_trajectory_yaml(file_path: Path) -> dict:
    """Parse a single saved agent trajectory YAML into the JSON shape used by the UI.

    This is intentionally minimal: only fields used by the browser UI are returned.

    Args:
        file_path: Path to the trajectory YAML file to parse.

    Returns:
        Dictionary containing trajectory metadata and messages formatted for the UI,
        including name, id, timestamps, model, command, step counts, budget info,
        and the actual messages.
    """
    # O_NONBLOCK: opening a FIFO named like a trajectory must not block
    # until a writer appears; the fstat then rejects anything not regular.
    fd = os.open(file_path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"{file_path} is not a regular file")
        with open(fd, encoding="utf-8", closefd=False) as f:
            data = yaml.safe_load(f) or {}
    finally:
        os.close(fd)

    agent_cfg = (data.get("config") or {}).get("agent") or {}
    # The effective budget of the run (``total_budget``) first, then the
    # keys of older trajectory files; ``is not None`` keeps a zero cap.
    agent_max_budget = next(
        (
            value
            for value in (
                data.get("total_budget"),
                data.get("max_agent_budget"),
                agent_cfg.get("max_agent_budget"),
            )
            if value is not None
        ),
        0.0,
    )

    record = {
        "name": data.get("name", "Unknown"),
        "id": data.get("id", 0),
        "run_start_timestamp": data.get("run_start_timestamp", 0),
        "run_end_timestamp": data.get("run_end_timestamp", 0),
        "model": data.get("model", "Unknown"),
        "command": data.get("command", "Unknown"),
        "step_count": data.get("step_count", 0),
        "max_steps": data.get("max_steps", 0),
        "tokens_used": data.get("tokens_used", 0),
        "max_tokens": data.get("max_tokens", 0),
        "agent_budget_used": data.get("budget_used", 0.0),
        "agent_max_budget": agent_max_budget,
        "messages": data.get("messages"),
    }
    # Strict JSON for both endpoints: YAML dates and binary become strings,
    # and a NaN or infinity (which browsers' JSON.parse rejects) raises here,
    # inside the caller's per-file error boundary.
    normalized: dict = json.loads(json.dumps(record, default=str, allow_nan=False))
    return normalized


def _parse_state_dir_timestamp(state_dir: str) -> datetime:
    """Parse state directory name (job_YYYY_MM_DD_HH_MM_SS_random) to datetime.

    Args:
        state_dir: Name of the state directory to parse.

    Returns:
        Datetime object parsed from the directory name, or datetime.min if parsing fails.
    """
    try:
        parts = state_dir.split("_")
        if len(parts) >= 7 and parts[0] == "job":
            yyyy, mo, dd, hh, mm, ss = map(int, parts[1:7])
            return datetime(yyyy, mo, dd, hh, mm, ss)
    except (ValueError, OverflowError):
        logger.debug("Exception caught", exc_info=True)
    return datetime.min


def _project_root_for(artifact_dir: Path) -> Path | None:
    """Return the project root for a standard jobs directory layout.

    Args:
        artifact_dir: Resolved path to the jobs directory.

    Returns:
        The project root (the parent of ``.kiss.artifacts``) when
        ``artifact_dir`` follows the standard ``<root>/.kiss.artifacts/jobs``
        layout, or ``None`` otherwise.
    """
    if artifact_dir.name == "jobs" and artifact_dir.parent.name == _ARTIFACTS_DIR_NAME:
        return artifact_dir.parent.parent
    return None


def _add_job_dirs(jobs_dir: Path, found: dict[str, Path]) -> None:
    """Record every ``job_*`` subdirectory of ``jobs_dir`` into ``found``.

    When a job name already exists, the most recently modified directory wins
    so the freshest copy of a job is displayed.

    Args:
        jobs_dir: A ``jobs`` directory containing ``job_*`` subdirectories.
        found: Mapping of job name to its absolute path, updated in place.
    """
    if not jobs_dir.is_dir():
        return
    for job_dir in jobs_dir.glob("job_*"):
        if not job_dir.is_dir():
            continue
        existing = found.get(job_dir.name)
        if existing is None:
            found[job_dir.name] = job_dir
            continue
        # Another process (e.g. a worktree cleanup) may prune either
        # directory between the glob and the stat; each side is stat-ed
        # separately so the walk neither crashes nor keeps pointing at a
        # copy that no longer exists.
        try:
            job_mtime = job_dir.stat().st_mtime_ns
        except OSError:
            # The candidate itself is gone; keep whatever was recorded.
            continue
        try:
            existing_mtime = existing.stat().st_mtime_ns
        except OSError:
            # The recorded copy was pruned but this same-named candidate
            # survives: adopt it instead of leaving a dead path mapped.
            found[job_dir.name] = job_dir
            continue
        if job_mtime > existing_mtime:
            found[job_dir.name] = job_dir


def _is_checkout_root(directory: Path, project_root: Path) -> bool:
    """Return whether *directory* is the checkout at *project_root* or one of its worktrees."""
    return directory == project_root or directory.parent == project_root / _WORKTREES_DIR_NAME


def discover_job_dirs(artifact_dir: Path) -> dict[str, Path]:
    """Find every job directory the viewer should display.

    Always includes ``job_*`` subdirectories of ``artifact_dir``.  When
    ``artifact_dir`` follows the standard ``<root>/.kiss.artifacts/jobs``
    layout, also discovers jobs stored in any other ``.kiss.artifacts/jobs``
    directory beneath the project root - including git worktrees under
    ``.kiss-worktrees/`` and nested artifact directories - so the viewer
    aggregates jobs from every run.  The directories named in
    :data:`_WALK_SKIP_DIRS` are not searched, nor is the scratch folder
    of the checkout and of each worktree (:data:`_SCRATCH_DIR_NAME`).

    Args:
        artifact_dir: The primary jobs directory.

    Returns:
        Mapping of job directory name to its absolute path.
    """
    primary = artifact_dir.resolve()
    found: dict[str, Path] = {}
    _add_job_dirs(primary, found)

    project_root = _project_root_for(primary)
    if project_root is not None:
        for dirpath, dirnames, _ in os.walk(project_root):
            current = Path(dirpath)
            if current.name == "jobs" and current.parent.name == _ARTIFACTS_DIR_NAME:
                if current != primary:  # already scanned above
                    _add_job_dirs(current, found)
                dirnames[:] = [d for d in dirnames if d == _ARTIFACTS_DIR_NAME]
            else:
                dirnames[:] = [d for d in dirnames if d not in _WALK_SKIP_DIRS]
                if _SCRATCH_DIR_NAME in dirnames and _is_checkout_root(current, project_root):
                    dirnames.remove(_SCRATCH_DIR_NAME)
    return found


def find_job_dir(artifact_dir: Path, job_name: str) -> Path | None:
    """Return the directory for ``job_name`` across all known job roots.

    Args:
        artifact_dir: The primary jobs directory.
        job_name: Name of the job directory to locate.

    Returns:
        The absolute path to the job directory the listing shows for
        ``job_name`` (the newest copy), or ``None`` if not listed.
    """
    return discover_job_dirs(artifact_dir).get(job_name)


def _trajectory_files(job_dir: Path) -> list[Path]:
    """Return the regular ``trajectories/trajectory_*.yaml`` files of a job, sorted.

    Args:
        job_dir: The job directory.

    Returns:
        The trajectory files (a directory or FIFO matching the pattern is skipped).
    """
    return sorted(
        path
        for path in (job_dir / "trajectories").glob("trajectory_*.yaml")
        if path.is_file()
    )


def list_jobs(artifact_dir: Path) -> list[dict]:
    """List all job directories with basic metadata.

    Aggregates jobs from every ``.kiss.artifacts/jobs`` root beneath the
    project (main directory, git worktrees, and nested artifact dirs).

    Args:
        artifact_dir: Path to the artifact directory containing job folders.

    Returns:
        List of job info dictionaries sorted by creation time (newest first),
        each containing 'name' and 'trajectory_count' keys.
    """
    jobs = [
        {"name": name, "trajectory_count": len(_trajectory_files(job_dir))}
        for name, job_dir in discover_job_dirs(artifact_dir).items()
    ]

    jobs.sort(key=lambda x: _parse_state_dir_timestamp(str(x["name"])), reverse=True)
    return jobs


def _trajectory_sort_key(trajectory: dict) -> float:
    """Sort key for trajectories: ascending run start timestamp (0 when missing or malformed)."""
    value = trajectory.get("run_start_timestamp", 0)
    try:
        return float(value) if isinstance(value, (int, float)) else 0.0
    except OverflowError:  # an integer beyond the float range
        return 0.0


def load_job_trajectories(
    artifact_dir: Path, job_name: str, job_dir: Path | None = None
) -> list[dict]:
    """Load all trajectory files for a specific job.

    Resolves ``job_name`` across all known job roots (unless the caller
    already resolved it) and loads from
    ``<job_dir>/trajectories/trajectory_*.yaml``.

    Args:
        artifact_dir: Path to the artifact directory containing job folders.
        job_name: Name of the job directory to load trajectories from.
        job_dir: Pre-resolved job directory, read as given (no
            re-resolution).  Callers that already ran
            :func:`find_job_dir` (the route handler, which checks
            existence first) or validated the directory against their
            own allow-list pass it here.

    Returns:
        List of trajectory dictionaries sorted by run_start_timestamp in ascending order.
    """
    trajectories: list[dict] = []
    if job_dir is None:
        job_dir = find_job_dir(artifact_dir, job_name)
    if job_dir is None:
        return trajectories
    for file_path in _trajectory_files(job_dir):
        try:
            trajectories.append(_parse_trajectory_yaml(file_path))
        except Exception:
            logger.debug("Error loading %s", file_path, exc_info=True)
    trajectories.sort(key=_trajectory_sort_key)
    return trajectories


@app.get("/media/theme.js")
def app_theme() -> Response:
    """Use the daemon's appearance script when this viewer runs on its own."""
    return Response(media_bytes("theme.js"), mimetype="text/javascript")


@app.route("/")
def index():
    """Serve the main HTML page.

    Returns:
        Rendered HTML template for the trajectory visualizer.
    """
    return render_template("index.html")


@app.route("/api/jobs")
def get_jobs():
    """API endpoint to list all job directories.

    Returns:
        JSON response containing a list of job info dictionaries, or an error
        response with status 500 if the artifact directory is not set.
    """
    if ARTIFACT_DIR is None:
        return jsonify({"error": "Artifact directory not set"}), 500

    return jsonify(list_jobs(ARTIFACT_DIR))


@app.route("/api/jobs/<job_name>/trajectories")
def get_job_trajectories(job_name: str):
    """API endpoint to get trajectories for a specific job.

    Args:
        job_name: Name of the job to retrieve trajectories for.

    Returns:
        JSON response containing a list of trajectory dictionaries, or an error
        response with status 404 if the job is not listed, or 500 if the
        artifact directory is not set.
    """
    if ARTIFACT_DIR is None:
        return jsonify({"error": "Artifact directory not set"}), 500

    # Exact membership in the listing's ``job_*`` names: no name with a
    # path separator or a ``.``/``..`` segment can match one.
    job_dir = find_job_dir(ARTIFACT_DIR, job_name)
    if job_dir is None:
        return jsonify({"error": f"Job '{job_name}' not found"}), 404

    return jsonify(load_job_trajectories(ARTIFACT_DIR, job_name, job_dir=job_dir))


def main():
    """Main entry point for the server.

    Parses command-line arguments, validates the artifact directory, binds
    the server, opens the browser at the bound address and serves until
    interrupted.

    Returns:
        None. Exits with status 1 if the artifact directory is not a directory.
    """
    global ARTIFACT_DIR

    parser = argparse.ArgumentParser(description="Visualize agent trajectories")
    parser.add_argument(
        "artifact_dir",
        type=str,
        help="Path to the jobs directory containing the job_* directories",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to bind to (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5050,
        help="Port to bind to, 0 for any free port (default: 5050)",
    )

    args = parser.parse_args()
    ARTIFACT_DIR = Path(args.artifact_dir)

    if not ARTIFACT_DIR.is_dir():
        print(f"Error: Artifact directory '{ARTIFACT_DIR}' is not a directory")
        sys.exit(1)

    server = make_server(args.host, args.port, app, threaded=True)
    host = f"[{args.host}]" if ":" in args.host else args.host  # IPv6 literal
    url = f"http://{host}:{server.server_port}"
    print(f"Artifact directory: {ARTIFACT_DIR}")
    print(f"Server running at {url}", flush=True)
    # The socket is already listening, so the browser's request waits in
    # its backlog; a thread, because a console browser blocks until it exits.
    threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

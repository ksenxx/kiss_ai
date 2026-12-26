# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Launch a private KISS Sorcar daemon for benchmark runs.

The daemon gets its own ``KISS_HOME`` (default ``~/.kiss-tb``) so benchmark
tasks never share chats, ledgers or settings with the user's interactive
daemon.  The API keys and the model catalog are copied from ``~/.kiss``
(the keys out of its sealed store, :mod:`kiss.core.key_store`, for the
private daemon to seal with keys of its own);
the persisted settings switch off everything an unattended benchmark agent
must not have: the browser and web-search tools, persistent memory, task
classification.

Usage (from the repo root)::

    uv run python -m kiss.benchmarks.terminal_bench.daemon --home ~/.kiss-tb --port 8797

The Harbor agent (:mod:`kiss.benchmarks.terminal_bench.harbor_agent`) reaches
it through ``<home>/sorcar-local.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from kiss.core import key_store
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.machine_keys import write_durably
from kiss.core.utils import atomic_write_text, seed_file_atomically

DEFAULT_HOME = Path("~/.kiss-tb").expanduser()
DEFAULT_PORT = 8797
#: Name of the endpoint file the daemon writes under its home.
ENDPOINT_FILE = "sorcar-local.json"

#: Settings written to the private ``config.json``: nothing interactive,
#: no task classification, no browser, no memory.
DAEMON_CONFIG = {
    "max_budget": 50,
    "use_web_browser": False,
    "classify_tasks": False,
    "use_memory": False,
    "last_model": "claude-opus-5-5",
}


def prepare_home(home: Path) -> Path:
    """Create the private KISS home and return the scratch work directory.

    A home without API keys gets those of ``~/.kiss``, as the plain
    ``api_keys.env`` (its owner's alone) that the daemon of the private
    home seals when it starts: what ``~/.kiss`` has sealed opens with
    the keys of that home only.  The seed and the ``config.json`` merge
    hold the locks the daemon's own writers of those files take, and two
    starts on one home prepare it one after the other.

    Args:
        home: The private ``KISS_HOME`` directory.

    Returns:
        A git-initialised scratch directory used as the daemon's work dir.

    Raises:
        OSError: The key store of ``~/.kiss`` cannot be opened.
        subprocess.CalledProcessError: ``git`` cannot make the scratch repository.
    """
    home.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(home / ".prepare_home.lock"):  # one start at a time
        return _prepare_home_locked(home)


def _prepare_home_locked(home: Path) -> Path:
    """The body of :func:`prepare_home`, run under its lock."""
    source = Path.home() / ".kiss"
    for name in ("MY_MODELS.json", "MODEL_INFO.json"):
        if not (home / name).exists() and (source / name).is_file():
            seed_file_atomically(home / name, (source / name).read_bytes())
    with exclusive_file_lock(home / f".{key_store.PLAIN_FILE}.kiss.lock"):
        if not any((home / name).exists()
                   for name in (key_store.PLAIN_FILE, key_store.SEALED_FILE)):
            keys = key_store.read(source).encode("utf-8", errors="surrogateescape")
            if keys:
                write_durably(home / key_store.PLAIN_FILE, [keys])
    work_dir = home / "scratch"
    work_dir.mkdir(exist_ok=True)
    if not (work_dir / ".git").exists():
        subprocess.run(["git", "-C", str(work_dir), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(work_dir), "-c", "user.email=bench@kiss",
                        "-c", "user.name=bench", "commit", "-q", "--allow-empty", "-m", "init"],
                       check=True)
    config_path = home / "config.json"
    with exclusive_file_lock(home / ".config.lock"):
        try:
            stored = json.loads(config_path.read_text())
        except (FileNotFoundError, ValueError):
            stored = {}
        config = {**(stored if isinstance(stored, dict) else {}), **DAEMON_CONFIG,
                  "work_dir": str(work_dir)}
        atomic_write_text(config_path, json.dumps(config, indent=2))
    return work_dir


def build_server(home: Path, port: int) -> Any:
    """The private daemon's server, configured for unattended benchmark clients.

    The server runs no cron scheduler: the user's scheduled jobs (and the
    default ones every installation gets) would spend money on unrelated
    work in the middle of a run, and the hand-over of jobs between homes
    must not see the benchmark home as the user's last daemon home.  It
    pins every task tree to the model the trial names
    (:data:`~kiss.agents.sorcar.agent_dispatch.PIN_TASK_MODEL_ENV`): a trial
    agent can neither ``set_model`` nor give a sub-task another model, and a
    refusal or provider error of the model is not handed to a fallback model
    (the trial ends on it), so the run scores the one model it is about.

    Args:
        home: The private ``KISS_HOME`` (prepared by :func:`prepare_home`).
        port: Local HTTP port of the daemon.

    Returns:
        A ``RemoteAccessServer`` that has not been started.
    """
    work_dir = prepare_home(home)
    os.environ["KISS_HOME"] = str(home)
    os.environ["KISS_SORCAR_LOCAL"] = str(home / ENDPOINT_FILE)

    from kiss.agents.sorcar.agent_dispatch import PIN_TASK_MODEL_ENV
    from kiss.server.web_server import RemoteAccessServer

    os.environ[PIN_TASK_MODEL_ENV] = "1"

    return RemoteAccessServer(
        host="127.0.0.1",
        port=port,
        use_tunnel=False,
        work_dir=str(work_dir),
        local_endpoint_file=home / ENDPOINT_FILE,
        scheduler=False,
    )


def main() -> None:
    """CLI entry point: prepare the private home and run the daemon (blocking)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=DEFAULT_HOME)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    build_server(args.home.expanduser().resolve(), args.port).start()


if __name__ == "__main__":
    main()

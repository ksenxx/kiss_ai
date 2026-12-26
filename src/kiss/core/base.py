# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Base agent class with common functionality for all KISS agents."""

import contextlib
import logging
import re
import shutil
import sys
import threading
import time
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from kiss.core import config as config_module
from kiss.core import user_context
from kiss.core.brand import render_brand
from kiss.core.locked import locked_call
from kiss.core.models.model_info import get_max_context_length
from kiss.core.printer import Printer
from kiss.core.utils import atomic_write_text, config_to_dict, dump_yaml

logger = logging.getLogger(__name__)

_kiss_pkg_dir = Path(__file__).parent.parent
# The prompt files carry the brand-specific identity sentence as a
# ``{{IDENTITY}}`` placeholder (see ``kiss.core.brand``).
SYSTEM_PROMPT = render_brand((_kiss_pkg_dir / "SYSTEM.md").read_text(encoding="utf-8"))
SYSTEM_PROMPT_LITE = render_brand(
    (_kiss_pkg_dir / "SYSTEM_LITE.md").read_text(encoding="utf-8")
)
"""Reduced system prompt used for tasks the pre-run classifier deems simple.

Same identity and output contract as ``SYSTEM.md`` without the software
development, testing, and web-research machinery; selected by
``SorcarAgent.run`` when the task classifier reports ``is_simple`` (see
``kiss.agents.sorcar.task_classifier``).
"""

if sys.platform == "win32":  # pragma: no branch
    if shutil.which("bash"):  # pragma: no branch
        _WINDOWS_SUFFIX = (
            "\n\n## Windows Environment\n"
            "- This machine runs Windows with Git Bash available. "
            "Use bash commands as normal.\n"
        )
    else:
        _WINDOWS_SUFFIX = (
            "\n\n## Windows Environment\n"
            "- This machine runs Windows without bash. "
            "Use PowerShell syntax for the Bash tool. "
            "Examples: `Get-ChildItem` instead of `ls`, "
            "`Select-String` instead of `grep`, "
            "`Get-Content` instead of `cat`.\n"
        )
    SYSTEM_PROMPT += _WINDOWS_SUFFIX
    SYSTEM_PROMPT_LITE += _WINDOWS_SUFFIX

#: UTF-8 bytes of an agent's name kept in its trajectory file name.  File
#: systems cap a name at 255 bytes, and the prefix, the id, the stamp and
#: the staging suffix of ``atomic_write_text`` share them with the name.
TRAJECTORY_NAME_BYTES = 120


@dataclass
class TrajectoryScope:
    """The trajectory files of one run, as :func:`collecting_trajectories` collects them.

    Attributes:
        paths: The trajectory file every agent created under the scope
            saved, in the order of the saves.
        save: Whether those agents write their trajectory at all;
            ``False`` leaves nothing on disk (a training loop that would
            only delete the files).
    """

    paths: list[Path] = field(default_factory=list)
    save: bool = True


_trajectory_scope: ContextVar[TrajectoryScope | None] = ContextVar(
    "kiss_trajectory_scope", default=None
)


@contextlib.contextmanager
def collecting_trajectories(save: bool = True) -> Iterator[TrajectoryScope]:
    """Collect the trajectory files of every agent created in the block.

    Every :class:`Base` agent constructed while the block is active, on
    the thread that entered it or on a thread the framework runs tools
    on under a copy of its context (the Codex tool bridge's threads) —
    a run's agent and every helper agent it creates (Sorcar's session
    executors, its summarizer, the task classifier, the commit-message
    writer, ...) — records the file it saves on the yielded
    :class:`TrajectoryScope`, or saves none when *save* is ``False``.
    An agent created outside every scope saves no trajectory: a scope
    is the only way to ask for trajectory files.  What a headless runner
    uses to know every file a run wrote without relying on the files'
    naming convention.  Scopes nest: the innermost
    one applies.  A sub-agent dispatched through the daemon
    (``run_agent``, ``run_parallel``) is another task, outside the scope.

    Args:
        save: Whether the agents of the block write their trajectories.
    """
    scope = TrajectoryScope(save=save)
    token = _trajectory_scope.set(scope)
    try:
        yield scope
    finally:
        _trajectory_scope.reset(token)


class Base:
    """Base class for all KISS agents with common state management and persistence."""

    agent_counter: ClassVar[int] = 1
    # Reentrant for ``locked_call``: a task thread's Stop injection can
    # land right after a plain ``with``'s ``__enter__`` and leak the lock.
    _class_lock: ClassVar[threading.RLock] = threading.RLock()

    model_name: str
    messages: list[dict[str, Any]]
    function_map: dict[str, Any]
    run_start_timestamp: int
    _trajectory_stamp: int
    budget_used: float
    total_tokens_used: int
    step_count: int
    printer: Printer | None

    def __init__(self, name: str) -> None:
        """Initialize a Base agent instance.

        Args:
            name: The name identifier for the agent.
        """
        self.name = name
        self.id = locked_call(Base._class_lock, Base._take_agent_id)
        self.printer: Printer | None = None
        self.model_name = ""
        self.messages: list[dict[str, Any]] = []
        self.function_map = {}
        self.run_start_timestamp = 0
        # Filename component of the trajectory path.  It is NOT the run
        # start time: ``run_start_timestamp`` must stay the real wall
        # clock (``run_end_timestamp`` is compared against it), while the
        # path must be distinct for every run of this instance even when
        # two runs start within the same second.
        self._trajectory_stamp = 0
        self.budget_used = 0.0
        self.total_tokens_used = 0
        self.step_count = 0
        # The run this agent was created for (see collecting_trajectories).
        self._trajectory_scope = _trajectory_scope.get()

    @staticmethod
    def _take_agent_id() -> int:
        """Return the next agent id; the caller holds ``_class_lock``."""
        agent_id = Base.agent_counter
        Base.agent_counter += 1
        return agent_id

    def set_printer(
        self,
        printer: Printer | None = None,
        verbose: bool | None = None,
    ) -> None:
        """Configure the output printer for this agent.

        If an explicit *printer* is provided, it is always used regardless
        of the verbose setting.  Otherwise a ``ConsolePrinter`` is created
        when verbose output is enabled.

        Args:
            printer: An existing Printer instance to use directly. If provided,
                verbose is ignored.
            verbose: Whether to print to the console. Defaults to True if None.
        """
        if printer:
            self.printer = printer
        elif verbose is not False:
            from kiss.core.print_to_console import ConsolePrinter

            self.printer = ConsolePrinter()
        else:
            self.printer = None

    def _build_state_dict(self) -> dict[str, Any]:
        """Build state dictionary for saving.

        Returns:
            dict[str, Any]: A dictionary containing all agent state for persistence.
        """
        # A run's model knows its own window whatever became of its
        # registration since (``Model.info``); an agent without a model
        # is looked up by name.
        model = getattr(self, "model", None)
        try:
            max_tokens = get_max_context_length(self.model_name if model is None else model)
        except Exception:
            logger.debug("Exception caught", exc_info=True)
            max_tokens = None

        return {
            "name": self.name,
            "id": self.id,
            "messages": self.messages,
            "function_map": list(self.function_map),
            "run_start_timestamp": self.run_start_timestamp,
            "run_end_timestamp": int(time.time()),
            "config": config_to_dict(),
            "arguments": getattr(self, "arguments", {}),
            "prompt_template": getattr(self, "prompt_template", ""),
            "is_agentic": getattr(self, "is_agentic", True),
            "model": self.model_name,
            "budget_used": self.budget_used,
            "total_budget": getattr(self, "max_budget", 10.0),
            "tokens_used": self.total_tokens_used,
            "max_tokens": max_tokens,
            "step_count": self.step_count,
            "max_steps": getattr(self, "max_steps", 10000),
            "command": " ".join(sys.argv),
        }

    def _save(self) -> None:
        """Save the agent's state to a YAML file in the artifacts directory, when asked to.

        Only an agent created under a ``collecting_trajectories(save=True)``
        scope writes its trajectory; with no scope, or a scope with
        ``save=False``, nothing is written and no artifacts directory is
        made.  The file is saved to
        {artifact_dir}/trajectories/trajectory_{name}_{id}_{timestamp}.yaml
        and its path is recorded on the scope.

        The write is atomic: this runs from the ``finally`` of every
        ``run()`` while the server may be serving the same file to the
        trajectory visualizer, and trajectories are large enough that a
        truncate-then-stream write leaves a wide window in which a
        reader sees an empty or half-written document.

        A run made for a guest of the machine
        (:mod:`kiss.core.user_context`) writes nothing either: the
        artifacts directory is the machine's, its files are served to
        the owner's trajectory page, and the prompts, messages and tool
        exchanges of a guest's run are the guest's.
        """
        scope = self._trajectory_scope
        if scope is None or not scope.save or user_context.current() is not None:
            return
        path = self.get_trajectory_path()
        atomic_write_text(path, dump_yaml(self._build_state_dict(), indent=2))
        if path not in scope.paths:
            scope.paths.append(path)

    def get_trajectory_path(self) -> Path:
        """Return the path where this agent's trajectory is/will be saved.

        The trailing integer is ``_trajectory_stamp``: whole seconds at the
        start of the run, bumped past the previous run's stamp when two
        runs of this instance start within the same second.

        Returns:
            Path: The file path for the trajectory YAML file.
        """
        folder_path = Path(config_module.get_artifact_dir()) / "trajectories"
        # Agent names can carry arbitrary text (``run_parallel`` names
        # its workers after the task); every character that is not a
        # word character, dot or dash becomes ``_`` so the file name is
        # valid on every platform (Windows rejects ``: \ * ? " < > |``).
        # A long name is cut on a character boundary: ``_save`` runs in
        # ``KISSAgent.run``'s ``finally``, where "File name too long"
        # would replace the run's result.
        name_bytes = re.sub(r"[^\w.-]", "_", self.name).encode()[:TRAJECTORY_NAME_BYTES]
        name_safe = name_bytes.decode(errors="ignore")
        return folder_path / f"trajectory_{name_safe}_{self.id}_{self._trajectory_stamp}.yaml"

    def _add_message(self, role: str, content: Any, timestamp: int | None = None) -> None:
        """Add a message to the history.

        Args:
            role: The role of the message sender (e.g., 'user', 'model').
            content: The content of the message.
            timestamp: Optional Unix timestamp. If None, uses current time.
        """
        self.messages.append(
            {
                "unique_id": len(self.messages),
                "role": role,
                "content": content,
                "timestamp": timestamp if timestamp is not None else int(time.time()),
            }
        )

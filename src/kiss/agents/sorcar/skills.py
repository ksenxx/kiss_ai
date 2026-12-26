# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Agent Skills support for the Sorcar agent.

Implements the `Agent Skills <https://agentskills.io>`_ open standard
with Claude Code compatibility: a *skill* is a directory containing a
``SKILL.md`` file whose YAML frontmatter provides ``name`` and
``description``.  Skills are disclosed progressively for token
efficiency:

1. **Catalog** — only each skill's name and description are embedded in
   the ``skill`` tool's definition (~50-100 tokens per skill).
2. **Instructions** — the full ``SKILL.md`` body is loaded into context
   only when the agent activates the skill by calling the tool.
3. **Resources** — bundled files (``scripts/``, ``references/``,
   ``assets/``) are listed (not read) in the activation result so the
   agent can load them on demand with its file tools.

Discovery paths (low → high precedence; later wins on a name clash):

* **Bundled** — plugins shipped with Sorcar at
  ``kiss/agents/claude_skills/<plugin>/skills/<name>/SKILL.md``,
  namespaced as ``<plugin>:<name>`` (mirrors Claude Code plugin skills).
* **Packages** — the extensions, then the plugins, the user installed
  (:mod:`kiss.agents.sorcar.packages`): the skills, commands,
  sub-agents and context file of each, namespaced as
  ``<package>:<part>``.
* ``~/.claude/skills/<name>/SKILL.md`` (respecting
  ``CLAUDE_CONFIG_DIR``) — Claude Code user skills work unchanged.
* ``~/.agents/skills/<name>/SKILL.md`` — the cross-client convention.
* ``$KISS_HOME/skills/<name>/SKILL.md`` — native user skills.
* ``<work_dir>/.claude/skills/``, ``<work_dir>/.agents/skills/``, and
  ``<work_dir>/.kiss/skills/`` — project skills (override user skills).

A skills folder of the user's or of the project that another user of
this machine can write
(:func:`kiss.agents.sorcar.project_files.others_write`) holds no skill
of the caller's: whoever wrote one would instruct the caller's tasks.
It is not read, so its skills are in no catalog, replace no skill and
cannot be activated, and :func:`skill_refusals` says so.  The question
is put before a reading and once more after it, so what was read of a
folder that became somebody else's to write meanwhile is dropped.

Pattern-based permissions control which skills the agent may load.  The
``skill_permissions`` key in ``$KISS_HOME/config.json`` maps wildcard
patterns to ``"allow"`` or ``"deny"`` (e.g. ``{"*": "allow",
"internal-*": "deny"}``).  Rules are evaluated in order with the *last*
matching rule winning (OpenCode semantics); denied skills are hidden
from the catalog entirely.
"""

from __future__ import annotations

import errno
import fnmatch
import io
import logging
import os
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple
from xml.sax.saxutils import escape as xml_escape

import yaml

from kiss.agents.sorcar import project_files
from kiss.agents.sorcar.useful_tools import _open_regular, _unstopped
from kiss.core import guest
from kiss.core.config import machine_home
from kiss.core.tool_schema import tool_schema

logger = logging.getLogger(__name__)

_FRONTMATTER_RE = re.compile(r"\A---[^\S\n]*\n((?:.*\n)*?)---[^\S\n]*\n?")

#: The pairs the ``<<`` keys of one frontmatter block may merge, all told.
#: Metadata merges a handful; a mapping that merges the one before it
#: copies all its pairs, level after level, and before PyYAML 6.0.4 each
#: level of ``m1: {<<: [*m0, *m0]}`` held twice the pairs of the one
#: before it, written out in full.
_MAX_MERGED_PAIRS = 10_000

#: The characters of one frontmatter block.  Metadata is a few hundred
#: (the longest of 250 published skills, commands and sub-agents: 3,570),
#: and the parser takes 4 to 10 ms for each thousand.  The install check
#: refuses a file with more (``skill_rules``: ``oversized-frontmatter``);
#: this bounds the files nothing checked: a project's, one put there by hand.
_MAX_FRONTMATTER_CHARS = 16_384

#: The flow collections (``[...]``, ``{...}``) of one frontmatter block
#: open at a time.  The scanner goes through all of them for each token
#: it reads: nested by the hundred, a block takes six times as long.
_MAX_FLOW_DEPTH = 32

#: The characters of a frontmatter block that one step of a
#: :class:`ReadBudget` pays for (of a package's TOML and JSON files too).
_PARSED_CHARS_PER_STEP = 8

#: The characters of a description, as the Agent Skills standard caps one.
_MAX_DESCRIPTION = 1024


@dataclass
class ReadBudget:
    """What reading the definitions of one package may still take, in steps.

    A step is what a parser does in 14 microseconds at its slowest.
    Loading a frontmatter block takes one for each token scanned, one
    for each pair a ``<<`` key merges and one for each
    :data:`_PARSED_CHARS_PER_STEP` characters of the block; the reader
    of a package (:mod:`kiss.agents.sorcar.packages`) takes the steps
    of its other files from the same budget.

    Attributes:
        steps: The steps left; below zero once more were needed.
    """

    steps: int


class _FrontmatterLoader(yaml.SafeLoader):
    """A safe loader that refuses a block no metadata is: one that takes long to load.

    Such a block merges more than :data:`_MAX_MERGED_PAIRS` pairs,
    nests more than :data:`_MAX_FLOW_DEPTH` flow collections, or needs
    more steps than its budget has left.
    """

    flattening = 0  #: the :meth:`flatten_mapping` calls in progress
    merged = 0  #: the pairs the block's ``<<`` keys have merged so far

    def __init__(self, stream: str, budget: ReadBudget) -> None:
        """Load *stream* on the steps of *budget*: one a token, one a merged pair."""
        self.budget = budget
        super().__init__(stream)

    def fetch_more_tokens(self) -> None:
        """Scan the next tokens as ``SafeLoader`` does, each for a step of the budget.

        Raises:
            yaml.MarkedYAMLError: The budget has not as many steps left.
        """
        scanned = len(self.tokens)
        super().fetch_more_tokens()
        self.budget.steps -= len(self.tokens) - scanned
        if self.budget.steps < 0:
            raise yaml.MarkedYAMLError(
                problem="the package's definitions take more steps to read than any package's",
                problem_mark=self.get_mark())

    def fetch_flow_collection_start(self, TokenClass: Any) -> None:  # noqa: N803 - PyYAML naming
        """Scan a ``[`` or a ``{`` as ``SafeLoader`` does, unless it is nested too deep.

        Raises:
            yaml.MarkedYAMLError: :data:`_MAX_FLOW_DEPTH` flow collections are open.
        """
        if self.flow_level >= _MAX_FLOW_DEPTH:
            raise yaml.MarkedYAMLError(
                problem="the flow collections nest past any metadata's depth",
                problem_mark=self.get_mark())
        super().fetch_flow_collection_start(TokenClass)

    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        """Merge the ``<<`` keys of *node* as ``SafeLoader`` does, each pair for a step.

        ``SafeLoader`` flattens each mapping a key merges through this
        method, then copies its pairs: a call inside another is such a
        mapping, counted before the copy, so no merge past
        :data:`_MAX_MERGED_PAIRS` is built.

        Raises:
            yaml.MarkedYAMLError: The block's merges exceed that bound.
        """
        self.flattening += 1
        super().flatten_mapping(node)
        self.flattening -= 1
        if self.flattening:
            self.merged += len(node.value)
            self.budget.steps -= len(node.value)
            if self.merged > _MAX_MERGED_PAIRS:
                raise yaml.MarkedYAMLError(
                    problem="the merge keys expand past any metadata's size",
                    problem_mark=node.start_mark)


@_unstopped
def _read_regular_file(path: Path, work_dir: str = "", limit: int = -1) -> str:
    """Return the UTF-8 text of *path*, which must be a regular file.

    ``Path.read_text`` on a FIFO (or a device) named ``SKILL.md``
    blocks in ``open`` with no deadline and no bytecode boundary where
    the runner's Stop could land, and every agent's tool setup runs
    discovery.  The type is checked on the descriptor, opened without
    blocking (:func:`~kiss.agents.sorcar.useful_tools._open_regular`),
    so a symlink to a regular file still reads while one to a FIFO is
    refused; the descriptor is held where no Stop can part it from its
    close (:func:`~kiss.agents.sorcar.useful_tools._unstopped`).

    Args:
        path: The file to read.
        work_dir: The work folder the read is one of, for a guest of the
            machine (:func:`_guest_work_dir`); ``""`` for none.
        limit: The most bytes the file may have, counted as it is
            read, so a file replaced or grown since a look at its size
            is bounded too; negative for no limit.

    Raises:
        OSError: *path* is missing, unreadable, not a regular file
            (``PermissionError`` for one a guest may not read) or
            longer than *limit*.
        UnicodeDecodeError: The content is not UTF-8.
    """
    fd = _open_regular(path, os.O_RDONLY, work_dir)
    if fd is None:
        raise OSError(errno.EINVAL, "not a regular file", str(path))
    with open(fd, "rb") as file:
        data = file.read(limit + 1 if limit >= 0 else -1)
    if len(data) > limit >= 0:
        raise OSError(errno.EFBIG, f"longer than {limit} bytes", str(path))
    # Decoded as a text-mode read of the file decodes it: line ends made "\n".
    return io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig").read()


def _frontmatter_block(text: str) -> re.Match[str] | None:
    """Return the frontmatter block that opens *text*, ``None`` when it opens with none.

    *text* is a file's text as a text-mode read gives it, every line
    ending a ``\\n``.  Group 1 of the match is the block's YAML, which
    is what :data:`_MAX_FRONTMATTER_CHARS` bounds: for the loader
    (:func:`parse_frontmatter`) and for the install check's
    ``oversized-frontmatter`` rule alike.
    """
    # Not the pattern alone: it reads a block that no line closes to the
    # end of the text, line by line, to find that out.
    return _FRONTMATTER_RE.match(text) if "\n---" in text else None


def parse_frontmatter(
    path: Path, budget: ReadBudget | None = None, work_dir: str = "", limit: int = -1,
) -> tuple[dict[str, Any], str] | None:
    """Read *path* and split its YAML frontmatter from the Markdown body.

    Args:
        path: The Markdown file to read and split.
        budget: What the frontmatter block may take to load, when the
            file is one of a package's; its steps are taken, and a
            block that needs more than it has is empty metadata.
        work_dir: The work folder the read is one of, for a guest of the
            machine (:func:`_guest_work_dir`); ``""`` for none.
        limit: The most bytes the file may have (:func:`_read_regular_file`);
            negative for no limit.

    Returns:
        A ``(meta, body)`` pair — *meta* is the frontmatter mapping
        (empty when the block is absent, malformed YAML, or not a
        mapping) and *body* is the text after the frontmatter block
        (the whole text when no block is present) — or ``None`` when
        the file is unreadable or longer than *limit*.
    """
    try:
        text = _read_regular_file(path, work_dir, limit)
    except (OSError, UnicodeDecodeError):
        logger.debug("unreadable definition file: %s", path, exc_info=True)
        return None
    if budget is None:
        budget = ReadBudget(sys.maxsize)
    meta: dict[str, Any] = {}
    match = _frontmatter_block(text)
    body = text
    if match:
        body = text[match.end():]
        budget.steps -= len(match.group(1)) // _PARSED_CHARS_PER_STEP
        try:
            if len(match.group(1)) > _MAX_FRONTMATTER_CHARS:
                raise yaml.YAMLError("the block is longer than any metadata")
            loader = _FrontmatterLoader(match.group(1), budget)
            try:  # what ``yaml.load`` does, with a loader that takes the budget
                loaded = loader.get_single_data()
            finally:
                loader.dispose()
            if isinstance(loaded, dict):
                meta = loaded
        # Not only YAMLError (a block that takes long to load is one:
        # :class:`_FrontmatterLoader`): an impossible date or an over-long
        # integer raises ValueError, a base-60 float past a float's range
        # OverflowError, a deeply nested block RecursionError.
        except (yaml.YAMLError, ValueError, OverflowError, RecursionError):
            logger.debug("bad frontmatter in %s", path, exc_info=True)
    return meta, body


def collapse_whitespace(value: object) -> str:
    """Collapse all whitespace in *value* into single spaces.

    A YAML block scalar may span lines; the one-line
    ``<available_skills>`` catalog embedded in the ``skill`` tool's
    definition requires single-line strings.

    Args:
        value: Any value; ``None``/falsy becomes ``""``.

    Returns:
        The whitespace-collapsed single-line string.
    """
    return " ".join(str(value or "").split())


_MAX_RESOURCE_LISTING = 50

_RESOURCE_SKIP_DIRS = {".git", "node_modules", "__pycache__"}


@dataclass(frozen=True)
class Skill:
    """A skill discovered from a ``SKILL.md`` file, or a part of an installed package.

    Attributes:
        name: Unique skill name used to activate it (bundled plugin
            skills are namespaced ``<plugin>:<name>``, the parts of an
            installed package ``<package>:<part>``).
        description: One-line summary from the frontmatter, shown in
            the catalog so the agent can decide when to load the skill.
        path: Absolute path of the defining ``SKILL.md`` file (of the
            file that defines a package's command, sub-agent or
            context).
        source: Where the skill was found — ``"bundled"``,
            ``"extension"``, ``"plugin"``, ``"claude-user"``,
            ``"agents-user"``, ``"user"``, ``"claude-project"``,
            ``"agents-project"``, or ``"project"``.
        part: What the skill is: ``"skill"`` (a ``SKILL.md``), or a
            package's ``"command"``, ``"agent"`` (sub-agent) or
            ``"context"`` (:mod:`kiss.agents.sorcar.packages`).
        root: The folder of the package the skill is a part of;
            ``""`` for a skill of no package.
    """

    name: str
    description: str
    path: str
    source: str
    part: str = "skill"
    root: str = ""

    @property
    def directory(self) -> Path:
        """Return the skill's directory (the parent of ``SKILL.md``)."""
        return Path(self.path).parent


def bundled_skills_dir() -> Path:
    """Return the directory of skills bundled with Sorcar.

    These are the official Claude Code plugins downloaded into
    ``kiss/agents/claude_skills`` by ``scripts/fetch-claude-skills.sh``
    (each plugin holds skills at ``<plugin>/skills/<name>/SKILL.md``).
    The directory may be absent in development checkouts.
    """
    return Path(__file__).resolve().parent.parent / "claude_skills"


def claude_user_skills_dir() -> Path:
    """Return Claude Code's user skills directory (``~/.claude/skills``).

    Honours the ``CLAUDE_CONFIG_DIR`` environment variable, the same
    override Claude Code itself uses for its ``~/.claude`` directory.
    """
    config_dir = os.environ.get("CLAUDE_CONFIG_DIR")
    return (Path(config_dir) if config_dir else Path.home() / ".claude") / "skills"


def agents_user_skills_dir() -> Path:
    """Return the cross-client user skills directory (``~/.agents/skills``)."""
    return Path.home() / ".agents" / "skills"


def user_skills_dir() -> Path:
    """Return the native user skills directory (``$KISS_HOME/skills``)."""
    return machine_home() / "skills"


def skill_dirs(work_dir: str) -> dict[str, Path]:
    """Return the skills directory of each source of the user's and of the project's skills.

    In load order, low to high precedence (:func:`discover_skills`).
    The user's home directory as *work_dir* has no ``project``
    directory: ``~/.kiss`` is the stock brand's global home, not a
    project directory, and a task working in the user's home must not
    load the stale skills of an install this brand's
    ``machine_home()`` replaced over the live user skills.

    Args:
        work_dir: The project directory.

    Returns:
        Source → the directory whose ``<name>/SKILL.md`` folders are
        that source's skills.
    """
    wd = Path(work_dir)
    directories = {
        "claude-user": claude_user_skills_dir(),
        "agents-user": agents_user_skills_dir(),
        "user": user_skills_dir(),
        "claude-project": wd / ".claude" / "skills",
        "agents-project": wd / ".agents" / "skills",
    }
    if wd.resolve() != Path.home().resolve():
        directories["project"] = wd / ".kiss" / "skills"
    return directories


def _guest_work_dir(source: str, work_dir: str) -> str:
    """Return the work folder a read of a skill of *source* is one of: *work_dir* for a project's.

    Only a guest of the machine is asked about it
    (:func:`kiss.core.guest.open_file`): a file of the run's work folder
    is theirs to read when the read names that folder and the folder is
    their own or one shared with them.  Every other skill is read with
    no work folder, as a file of the guest's home or of the installed
    programs; the user-level skills are the owner's, which no guest
    reads.

    Args:
        source: The source of the skill (:attr:`Skill.source`).
        work_dir: The folder the agent works in.
    """
    return work_dir if source.endswith("project") else ""


_AS_OWN = ", and a skill there would instruct your tasks as a skill of your own does."
"""Why a skill that another user can write is not loaded."""
_NOT_LOADED = "The skills of {path} were not loaded: " + project_files.OTHERS_WRITE + _AS_OWN
"""What is said of a skills folder that another user can write."""
_LINK_NOT_LOADED = (
    "The skill {name} of {path} was not loaded: " + project_files.OTHERS_WRITE + _AS_OWN
)
"""What is said of a skill that a link leads to such a place for."""


def _others_link(source: str, skill_md: Path) -> bool:
    """Whether a link leads to the skill *skill_md* of *source*, to where another user can write.

    A skills folder of the user's or of the project is asked about
    before anything of it is read
    (:func:`kiss.agents.sorcar.project_files.others_write`), and the
    answer holds for every skill of it that no link leads out of the
    folder for.  One that is a link, or whose folder is one, is asked
    about by itself, before it is read and after.  The skills that come
    installed are the machine's: none of them is asked about.
    """
    return (
        source != "bundled"
        and (skill_md.parent.is_symlink() or skill_md.is_symlink())
        and project_files.others_write(str(skill_md))
    )


def _others_part(skill: Skill) -> bool:
    """Whether a link leads to the file of the package part *skill*, to where others can write.

    The folder of the installed packages is lent to nobody, and a
    package that a link leads out of it for is asked about before it
    is read (:func:`~kiss.agents.sorcar.packages.package_skills`).  A
    file of a package may be such a link by itself, and the folder a
    link leads to may be handed on while the package is read, so each
    part is asked about once it was read
    (:func:`kiss.agents.sorcar.project_files.others_write_by_link`).
    """
    if not project_files.others_write_by_link(skill.path):
        return False
    led = project_files.OTHERS_WRITE.format(folder=project_files.LINKED)
    logger.debug("no part %s of the %s in %s: %s", skill.name, skill.source, skill.root, led)
    return True


def _others_skill(skill: Skill, work_dir: str) -> bool:
    """Whether another user can write the skill *skill* found from *work_dir*, or could before.

    What :func:`discover_skills` asks about a skills folder, about a
    link to a skill and about a part of a package, asked of one skill
    after it was read: a yes means that somebody else may have written
    what the reading took.
    """
    if skill.root:
        return _others_part(skill)
    root = skill_dirs(work_dir).get(skill.source)
    return root is not None and (
        project_files.others_write(str(root)) or _others_link(skill.source, Path(skill.path))
    )


def _description(raw: object, body: str) -> str:
    """Return a definition's one-line description: *raw*, else the first paragraph of *body*.

    Args:
        raw: The ``description`` the definition writes (a frontmatter
            or TOML value of any type, ``None`` for none).
        body: The definition's text.

    Returns:
        The description, cut to :data:`_MAX_DESCRIPTION` characters (the
        catalog every request to a model carries holds it); ``""`` when
        the definition has neither.
    """
    # A scalar only: an alias tree (lists sharing lists) is a few hundred
    # bytes of YAML and gigabytes as text.  A scalar with no text counts
    # as none too: YAML loads a ``0x...`` integer of any length, and
    # ``str`` refuses one past the interpreter's digit limit (ValueError).
    try:
        description = "" if isinstance(raw, (list, dict, set)) else collapse_whitespace(raw)
    except ValueError:
        description = ""
    description = description or collapse_whitespace(body.strip().split("\n\n", 1)[0])
    return description[:_MAX_DESCRIPTION]


def _parse_skill_file(path: Path, name: str, source: str, work_dir: str = "") -> Skill | None:
    """Parse one ``SKILL.md`` file into a :class:`Skill`.

    Validation is deliberately lenient (per the Agent Skills
    implementor guide): a frontmatter ``name`` that disagrees with the
    directory name is tolerated (the directory-derived *name* wins for
    lookup stability), but a skill with no usable description is
    skipped because the description is essential for disclosure.

    Args:
        path: The ``SKILL.md`` file to parse.
        name: The skill name derived from the directory layout.
        source: Discovery source label (e.g. ``"user"``).
        work_dir: The work folder the read is one of, for a guest of the
            machine (:func:`_guest_work_dir`); ``""`` for none.

    Returns:
        The parsed skill, or ``None`` when the file is unreadable or
        has no description.
    """
    parsed = parse_frontmatter(path, work_dir=work_dir)
    if parsed is None:
        return None
    meta, body = parsed
    description = _description(meta.get("description"), body)
    if not description:
        logger.debug("skill %s has no description; skipping", path)
        return None
    return Skill(
        name=name,
        description=description,
        path=str(path),
        source=source,
    )


def _load_skill_files(
    root: Path, pattern: str, name_of: Callable[[Path], str], source: str, work_dir: str = "",
) -> dict[str, Skill]:
    """Parse every ``SKILL.md`` matching *pattern* under *root*, named by *name_of*.

    A skill that a link leads elsewhere for is asked about before it is
    read, and once more when all were read (:func:`_others_link`).
    """
    skills: dict[str, Skill] = {}
    if not root.is_dir():
        return skills
    for skill_md in sorted(root.glob(pattern)):
        if _others_link(source, skill_md):
            continue
        skill = _parse_skill_file(skill_md, name_of(skill_md), source, work_dir)
        if skill is not None:
            skills[skill.name] = skill
    return {
        name: skill for name, skill in skills.items()
        if not _others_link(source, Path(skill.path))
    }


def _dir_skill_name(skill_md: Path) -> str:
    """Name of a ``<name>/SKILL.md`` skill: its directory name."""
    return skill_md.parent.name


def _bundled_skill_name(skill_md: Path) -> str:
    """Name of a ``<plugin>/skills/<name>/SKILL.md`` skill: ``<plugin>:<name>``.

    The namespace (Claude Code's plugin convention) keeps bundled skills
    from ever clashing with user or project skills.
    """
    return f"{skill_md.parent.parent.parent.name}:{skill_md.parent.name}"


def _load_skills_dir(root: Path, source: str, work_dir: str = "") -> dict[str, Skill]:
    """Load every ``<name>/SKILL.md`` directly under *root*."""
    return _load_skill_files(root, "*/SKILL.md", _dir_skill_name, source, work_dir)


def _load_bundled_skills(root: Path) -> dict[str, Skill]:
    """Load plugin-shipped skills under *root* (``<plugin>/skills/<name>/``)."""
    return _load_skill_files(root, "*/skills/*/SKILL.md", _bundled_skill_name, "bundled")


def load_permission_rules(key: str) -> dict[str, str]:
    """Load one wildcard permission mapping from ``$KISS_HOME/config.json``.

    Shared loader for ``skill_permissions`` and ``mcp_permissions``,
    which use identical shapes and normalization.

    Args:
        key: The top-level config key holding the rules.

    Returns:
        Mapping of wildcard pattern → ``"allow"``/``"deny"``, in file
        order.  Empty when the config or key is missing/malformed.
    """
    try:
        from kiss.core.user_config import load_config

        raw = load_config().get(key)
    except Exception:
        logger.debug("could not load %s", key, exc_info=True)
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v).strip().lower() for k, v in raw.items()}


def skill_permission(name: str, rules: dict[str, str]) -> str:
    """Resolve the permission for skill *name* against *rules*.

    Rules are evaluated in insertion order; the **last** matching
    pattern wins (OpenCode semantics).  Patterns use shell-style
    wildcards (``*`` matches any run of characters, ``?`` one
    character).  When no rule matches, the skill is allowed.

    Args:
        name: The skill name (e.g. ``"internal-docs"``).
        rules: Mapping of pattern → ``"allow"``/``"deny"``.

    Returns:
        ``"allow"`` or ``"deny"``.
    """
    decision = "allow"
    for pattern, action in rules.items():
        if fnmatch.fnmatchcase(name, pattern):
            decision = "deny" if action == "deny" else "allow"
    return decision


def discover_skills(work_dir: str) -> dict[str, Skill]:
    """Discover all skills visible from *work_dir*, honouring permissions.

    Claude Code skill directories (``~/.claude/skills`` and
    ``<work_dir>/.claude/skills``) and the cross-client
    ``.agents/skills`` convention are scanned alongside the native
    ``.kiss`` directories, the skills bundled with Sorcar and the
    parts of the installed extensions and plugins
    (:func:`~kiss.agents.sorcar.packages.package_skills`).  Later
    directories override earlier ones on a name clash; the load order
    (low → high precedence) is: bundled, extension, plugin,
    claude-user, agents-user, user, claude-project, agents-project,
    project — so project skills win over user skills, and a native
    ``.kiss`` skill wins over a Claude Code skill at the same level.
    The user's home directory as *work_dir* contributes no ``.kiss``
    project skills: ``~/.kiss`` is the stock brand's global home, whose
    live counterpart is :func:`user_skills_dir`.

    A directory of the user's or of the project that another user of
    this machine can write is not read
    (:func:`kiss.agents.sorcar.project_files.others_write`), and a skill
    that a link leads to such a place for is not either
    (:func:`_others_link`): a skill of the same name from an earlier
    directory stays.  The question is "can they, or could they before",
    so a directory that gave skills is asked about once more after it
    was read, and its skills are dropped when it became somebody else's
    to write meanwhile.  :func:`skill_refusals` says which.  A part of
    a package is asked about after it was read too (:func:`_others_part`).

    Skills denied by the ``skill_permissions`` config rules are
    excluded entirely (hidden from the catalog rather than blocked at
    activation time).

    Args:
        work_dir: The project directory whose skills to include.

    Returns:
        Mapping of skill name → :class:`Skill`.
    """
    # Imported here: ``packages`` imports this module.
    from kiss.agents.sorcar.packages import package_skills

    skills = _load_bundled_skills(bundled_skills_dir())
    skills.update(
        (name, part) for name, part in package_skills().items() if not _others_part(part)
    )
    for source, root in skill_dirs(work_dir).items():
        if project_files.others_write(str(root)):
            continue
        found = _load_skills_dir(root, source, _guest_work_dir(source, work_dir))
        if found and not project_files.others_write(str(root)):
            skills.update(found)
    rules = load_permission_rules("skill_permissions")
    if rules:
        skills = {
            name: skill
            for name, skill in skills.items()
            if skill_permission(name, rules) == "allow"
        }
    return skills


def skill_refusals(work_dir: str) -> list[str]:
    """Return which skills of the user's folders and of *work_dir*'s were not loaded, to be read.

    A sentence for each skills directory that :func:`discover_skills`
    does not read because another user of this machine can write it,
    and for each skill of another directory that a link leads to such a
    place for.  Each names the folder.  Nothing of a refused directory
    is read for it.  A guest of the machine is told of the project's
    directories only: the others are the owner's, which no guest reads.
    Of a directory that is not there nothing is said (:func:`_is_there`).

    Args:
        work_dir: The project directory.

    Returns:
        The sentences; none on a machine of one user, and none where
        nobody but the caller can write.
    """
    told: list[str] = []
    for source, root in skill_dirs(work_dir).items():
        if guest.active() and not source.endswith("project"):
            continue
        if not project_files.others_write(str(root)):
            told += _link_refusals(source, root)
        elif _is_there(root, work_dir):
            told.append(_NOT_LOADED.format(path=root, folder=_place(root)))
    return told


def user_skill_refusal(name: str) -> str:
    """Return why a skill *name* of the caller's own skills folder is not loaded, ``""`` if it is.

    The sentence of :func:`skill_refusals` for that folder
    (:func:`user_skills_dir`), or for a link in the skill's place, with
    no look at whether the folder or the skill is there: what is asked
    before a skill is put there.

    Args:
        name: The skill's name, the name of its folder.
    """
    root = user_skills_dir()
    if project_files.others_write(str(root)):
        return _NOT_LOADED.format(path=root, folder=_place(root))
    if _others_link("user", root / name / "SKILL.md"):
        return _LINK_NOT_LOADED.format(name=name, path=root, folder=project_files.LINKED)
    return ""


def _is_there(root: Path, work_dir: str) -> bool:
    """Whether there is something at the skills folder *root*, as far as the caller is to know.

    A link there counts and is not followed.  A guest of the machine is
    told so only where the folder that holds *root* is one they may
    read with *work_dir* as the work folder
    (:func:`kiss.core.guest.open_file`): a link they put in that
    folder's place tells them nothing of what there is where it leads.
    """
    if not guest.active():
        return os.path.lexists(root)
    try:
        holder = guest.open_file(root.parent, os.O_RDONLY | os.O_DIRECTORY, work_dir)
    except (OSError, guest.Refused):
        return False
    try:
        os.lstat(root.name, dir_fd=holder)
    except OSError:
        return False
    finally:
        os.close(holder)
    return True


def _place(root: Path) -> str:
    """Return what a sentence calls the place of the skills folder *root* that others can write."""
    led = os.path.realpath(root) != os.path.abspath(root)
    return project_files.LINKED if led else "that folder"


def _link_refusals(source: str, root: Path) -> list[str]:
    """Return a sentence for each skill of the folder *root* that :func:`_others_link` holds for.

    A folder of *root* that is a link is asked about without a look at
    what it leads to: whether a skill is there is not the caller's to
    learn from a sentence.
    """
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return []
    return [
        _LINK_NOT_LOADED.format(name=name, path=root, folder=project_files.LINKED)
        for name in names
        if _others_link(source, root / name / "SKILL.md")
    ]


def _catalog_xml(skills: dict[str, Skill]) -> str:
    """Render the token-efficient ``<available_skills>`` catalog."""
    lines = ["<available_skills>"]
    for skill in sorted(skills.values(), key=lambda s: s.name):
        lines.append("<skill>")
        lines.append(f"<name>{xml_escape(skill.name)}</name>")
        lines.append(f"<description>{xml_escape(skill.description)}</description>")
        lines.append("</skill>")
    lines.append("</available_skills>")
    return "\n".join(lines)


class _Resource(NamedTuple):
    """An entry of a skill's folder, as :func:`_walk_resources` takes it."""

    path: Path
    is_dir: bool  #: a folder itself (a link to one is not): the walk enters it
    is_file: bool  #: a file to list


def _walk_resources(root: Path, resources: list[str], work_dir: str = "") -> bool:
    """Append the resource files under *root* to *resources*; return whether the cap cut one.

    Files are listed — never read — so the agent can load specific
    resources on demand with its file tools.  ``SKILL.md`` itself and
    bookkeeping directories (:data:`_RESOURCE_SKIP_DIRS`, never entered:
    a vendored ``node_modules`` is not walked to list at most
    ``_MAX_RESOURCE_LISTING`` files) are excluded.  The result is
    ``True`` only when at least one further resource file exists
    beyond the ``_MAX_RESOURCE_LISTING`` cap.

    Entries in name order, a subdirectory's files where its name sorts
    (the order ``sorted(root.rglob("*"))`` gives), skipping every entry
    named in :data:`_RESOURCE_SKIP_DIRS` (a worktree's ``.git`` is a
    file), ``SKILL.md`` and symlinked directories; an unreadable
    directory contributes nothing, and an entry that cannot be
    examined (a looping symlink) is skipped so the rest still lists.
    The directories being read are a stack, not a recursion: a tree may
    be deeper than the interpreter's recursion limit.

    For a guest of the machine the files listed are those of folders
    the guest may read with *work_dir* as the work folder (as for
    :func:`_read_regular_file`), and no link is followed or listed
    (:func:`_guest_resources`).
    """
    pending = [_resources_in(root, work_dir)]
    while pending:
        entry = next(pending[-1], None)
        if entry is None:
            pending.pop()
        elif entry.path.name in _RESOURCE_SKIP_DIRS:
            continue
        elif entry.is_dir:
            pending.append(_resources_in(entry.path, work_dir))
        elif entry.path.name != "SKILL.md" and entry.is_file:
            if len(resources) >= _MAX_RESOURCE_LISTING:
                return True
            resources.append(entry.path.relative_to(root).as_posix())  # docs use '/'
    return False


def _resources_in(directory: Path, work_dir: str) -> Iterator[_Resource]:
    """Return the entries of *directory* in name order, for whoever is current.

    None when it cannot be read, nor, for a guest of the machine, when
    it is not a folder the guest may read.
    """
    if not guest.active():
        return map(_resource_of, _sorted_entries(directory))
    try:
        return iter(_guest_resources(directory, work_dir))
    except OSError:
        logger.debug("could not list resources in %s", directory, exc_info=True)
        return iter(())


def _resource_of(entry: os.DirEntry[str]) -> _Resource:
    """Return *entry* as the owner's listing takes it: a link to a file is a file to list."""
    is_dir = entry.is_dir(follow_symlinks=False)
    return _Resource(Path(entry.path), is_dir, not is_dir and _is_resource_file(entry))


@_unstopped
def _guest_resources(directory: Path, work_dir: str) -> list[_Resource]:
    """Return the entries of *directory* in name order for a guest: of the folder really opened.

    The folder is one the guest may read (:func:`kiss.core.guest.open_file`,
    with *work_dir* as the work folder), and its entries are told apart
    through its descriptor, a link never followed.  So a link that a
    program of the guest puts in the folder, or in the folder's place,
    gets nothing of another user's listed: no name of their folders,
    nor whether a file of theirs exists.

    Raises:
        OSError: When the folder cannot be opened (``PermissionError``
            for one the guest may not read) or read.
    """
    try:
        fd = guest.open_file(directory, os.O_RDONLY | os.O_DIRECTORY, work_dir)
    except guest.Refused as e:
        raise PermissionError(str(e)) from e
    try:
        # An entry is examined through ``fd``, not the copy ``scandir`` reads: before the close.
        with os.scandir(fd) as entries:
            return [
                _Resource(
                    directory / entry.name,
                    entry.is_dir(follow_symlinks=False),
                    entry.is_file(follow_symlinks=False),
                )
                for entry in sorted(entries, key=_entry_name)
            ]
    finally:
        os.close(fd)


def _sorted_entries(directory: Path) -> Iterator[os.DirEntry[str]]:
    """Return the entries of *directory* in name order; none when it cannot be read."""
    try:
        with os.scandir(directory) as entries:
            return iter(sorted(entries, key=_entry_name))
    except OSError:
        logger.debug("could not list resources in %s", directory, exc_info=True)
        return iter(())


def _entry_name(entry: os.DirEntry[str]) -> str:
    """Return the name of a directory entry (the sort key of :func:`_sorted_entries`)."""
    return entry.name


def _is_resource_file(entry: os.DirEntry[str]) -> bool:
    """Whether *entry* is a file (a symlink to one included); one that cannot be examined is not.

    ``is_dir(follow_symlinks=False)`` never fails, but ``is_file()``
    follows the link and a looping symlink (``loop -> loop``) raises
    ``OSError`` (``ELOOP``) from the ``stat``; such an entry is no
    resource and must not stop the listing.
    """
    try:
        return entry.is_file()
    except OSError:
        logger.debug("could not examine resource %s", entry.path, exc_info=True)
        return False


def _skill_content(name: str, lines: list[str]) -> str:
    """Wrap *lines* in the ``<skill_content>`` tags of the skill *name*."""
    escaped_name = xml_escape(name, {'"': "&quot;"})
    return "\n".join([f'<skill_content name="{escaped_name}">', *lines, "</skill_content>"])


def load_skill_content(skill: Skill, work_dir: str = "") -> str:
    """Load *skill*'s full instructions for injection into the context.

    Reads ``SKILL.md`` at activation time (so edits between activations
    are picked up), strips the YAML frontmatter, and wraps the body in
    ``<skill_content>`` tags together with the skill directory and a
    capped listing of bundled resource files.  In the skill of an
    installed package the package variables are written out
    (:func:`~kiss.agents.sorcar.packages.substitute`); a package's
    command, sub-agent or context is loaded by
    :func:`~kiss.agents.sorcar.packages.load_part`.

    Args:
        skill: The skill to load.
        work_dir: The directory the agent works in (a package's
            variable for it stays as written when empty).

    Returns:
        The structured skill content string, or an error message when
        the file has become unreadable.
    """
    # Imported here: ``packages`` imports this module.
    from kiss.agents.sorcar.packages import _texts, load_part, substitute

    if skill.part != "skill":
        return load_part(skill, work_dir)
    guest_dir = _guest_work_dir(skill.source, work_dir)
    if skill.root:  # a package's: read as the package installed now lists it
        texts = _texts(skill)
        body = substitute(skill, texts[0].strip(), work_dir) if texts else None
    else:
        parsed = parse_frontmatter(Path(skill.path), work_dir=guest_dir)
        body = None if parsed is None else parsed[1].strip()
    if body is None:
        return f"Error: skill file is no longer readable: {skill.path}"
    skill_dir = skill.directory
    parts = [body, ""]
    parts.append(f"Skill directory: {skill_dir}")
    parts.append(
        "Relative paths in this skill are relative to the skill directory."
    )
    resources: list[str] = []
    truncated = _walk_resources(skill_dir, resources, guest_dir)
    if resources:
        parts.append("<skill_resources>")
        parts.extend(f"<file>{xml_escape(r)}</file>" for r in resources)
        if truncated:
            parts.append("<note>listing truncated</note>")
        parts.append("</skill_resources>")
    return _skill_content(skill.name, parts)


def make_skill_tool(work_dir: str, agent: Any = None) -> Callable[[str], str] | None:
    """Build the ``skill`` tool for the agent running in *work_dir*.

    The available skills are embedded — name and description only — in
    the description of the tool's ``name`` parameter, so the agent can
    choose a relevant skill without paying the token cost of every
    skill's full instructions (progressive disclosure).  Calling the
    tool loads the named skill's complete ``SKILL.md`` body.

    The tool declares its schema: a derived one carries the first line
    of the docstring only, which left the list out of every request.
    The list is not in the description of the tool itself, which some
    OpenAI models reject past 1024 characters.

    The catalog is the one of the task's set-up.  A folder that becomes
    another user's to write while the task runs keeps its rows there,
    read while it was the caller's alone; a call asks again, before it
    reads the skill (:func:`discover_skills`) and after
    (:func:`_others_skill`), so none of them is activated any more.
    The answer to a name that is no skill's begins with what was not
    loaded (:func:`skill_refusals`) and ends, as before, with the names
    of the skills there are.  A skill that became somebody else's to
    write while the call read it is answered that way too; the names
    are then those of a discovery after it, where a skill of the same
    name from another folder may be among them for the next call.

    Args:
        work_dir: The project directory whose skills to expose.
        agent: The agent the tool is built for, when there is one: a
            call reads its ``work_dir`` then (a task's moves into its
            worktree with ``create_worktree``), so the project skills
            loaded are those of the directory the task works in.

    Returns:
        The tool callable, or ``None`` when no user or project skills
        are configured and no installed package has a part (per the
        Agent Skills implementor guide, no tool should be registered
        when there is nothing to activate).
        Bundled plugin skills alone do not cause the tool to be
        registered: they are infrastructural defaults that the user
        opts into by creating a skill in their user or project
        directories, or by installing an extension or a plugin.
    """
    skills = discover_skills(work_dir)
    if not any(s.source != "bundled" for s in skills.values()):
        return None

    def skill(name: str) -> str:
        live = getattr(agent, "work_dir", None)
        current_dir = str(live) if live else work_dir
        current = discover_skills(current_dir)
        found = current.get(name)
        if found is not None:
            content = load_skill_content(found, current_dir)
            if not _others_skill(found, current_dir):
                return content
            current = discover_skills(current_dir)
        available = ", ".join(sorted(current)) or "(none)"
        unknown = f"Error: unknown or unavailable skill {name!r}. Available skills: {available}"
        return "\n".join((*skill_refusals(current_dir), unknown))

    purpose = (
        "Load a skill's full instructions into the conversation. "
        "Skills provide specialized instructions for specific tasks. "
        "When the current task matches the description of a skill in "
        "available_skills (listed for the name parameter), call this "
        "tool with that skill's name to load its complete SKILL.md "
        "instructions before proceeding. Bundled resource files listed "
        "in the result can be read or executed on demand with the file "
        "and bash tools."
    )
    name_doc = (
        "The name of the skill to load, exactly as listed in "
        f"available_skills:\n{_catalog_xml(skills)}"
    )
    skill.__doc__ = (
        f"{purpose}\n\n"
        f"Args:\n    name: {name_doc}\n\n"
        "Returns:\n"
        "    The skill's full instructions, its directory, and a "
        "listing of its bundled resource files."
    )
    parameters = {
        "type": "object",
        "properties": {"name": {"type": "string", "description": name_doc}},
        "required": ["name"],
    }
    return tool_schema(parameters, description=purpose)(skill)

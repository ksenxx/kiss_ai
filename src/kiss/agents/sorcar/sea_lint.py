# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``sea lint``: a deterministic checker (and codemod) over every SEA.

The SEA contract lives in :class:`kiss.agents.seas.base.base_sea.BaseSea`
(the methods and the ``WorkerSea`` / ``ChannelSea`` base classes),
:mod:`kiss.agents.sorcar.sea_settings` (``settings`` keys) and
:mod:`kiss.agents.sorcar.sea_commands`
(the launcher, the ``/command`` registry).  This module checks every script against
it, so a contract change is enforced by ``uv run check`` instead of by
hand-grepping scripts and docstrings
(``reports/sea-run-agent-semantics-and-automation-2026-10-04.md``, A1).

Rules, each a :class:`Finding` code:

``broken``
    The script does not load or its settings / methods violate the
    contract (import error, no or several ``BaseSea`` subclasses,
    unknown, renamed or removed key, ill-typed value, a method
    returning the wrong type).  A renamed key is reported as
    ``renamed-key`` and a removed one as ``base-class`` or
    ``removed-key`` instead.
``renamed-key``
    ``settings()`` uses a former key name
    (:data:`~kiss.agents.sorcar.sea_settings.RENAMED_SETTINGS`);
    ``--fix`` rewrites it, unless the same dict sets the current name
    too (it would hold the key twice): keep one of the two by hand.
``verdict``
    A ``tool_call_hook`` returns a literal ``None`` or string, the
    allow / refuse spellings of older hooks.  The contract is a
    :class:`~kiss.core.tool_verdict.Verdict`: ``ALLOW`` allows,
    ``refuse(text)`` refuses.  ``--fix`` rewrites ``None`` to ``ALLOW``
    and ``"text"`` to ``refuse("text")`` and imports both names from
    ``kiss.agents.seas.base.base_sea``, unless the hook may read
    something else under the name (an unrelated import, a variable of
    the hook, a star import after the ``base_sea`` one).
``base-class``
    ``settings()`` writes ``"kind": ...``, ``"preset": ...`` or
    ``"channel": True``: what a SEA is became its base class
    (``WorkerSea``, ``ChannelSea``).  ``--fix`` drops the entry and
    rewrites the class's base and its import.
``removed-key``
    ``settings()`` writes ``allow_fan_out`` or ``is_parallel``, which
    mean nothing now that ``run_parallel`` is N ``run_agent`` calls.
    ``--fix`` drops the entry.
``redundant-key``
    A declared key merely repeats the value the script's base classes
    lay (``WorkerSea``'s worker defaults, a parent SEA's settings).
``no-description``
    A ``/command``, bundled or registered, whose script defines no
    ``description()``.
``unknown-model``
    ``settings()["model"]`` names neither a catalogued model nor a
    model-picker SEA: a bundled one for a bundled script, a registered
    one for any other.
``lock-without-value``
    A ``locked`` key the merged settings give no value, so the lock
    protects nothing.
``hidden-not-literal``
    ``settings()["hidden"]`` evaluates to ``True`` but is not written
    as the literal ``True``, so the command registry (which reads the
    source, never runs it) still lists the script.
``hidden-not-returned``
    The reverse: a ``settings`` method of the file writes the literal
    ``"hidden": True``, so the command registry hides the script, but
    the script's ``settings()`` do not return it.  The registry reads
    every method of that name, a helper class's too
    (:func:`~kiss.agents.sorcar.sea_settings.sea_methods`), and every
    path through it, a branch the run does not take too.
``stale-docstring``
    A docstring of the script (module, class, function or constant)
    mentions a getter the contract no longer has (``model()``,
    ``tool_profile()``, ``add_to_tools()``, ``add_to_system_prompt()``,
    ``add_to_prompt()``, ... as ``name()`` or ``:func:`name```), or
    makes one of the ``stale-prose`` claims
    below (a ``~/.kiss/`` path, settings that "win over" a call, a
    timeout that "stops" the sub-task).
``home-literal``
    A ``~/.kiss`` path in a code string (not prose): the home directory
    is the brand's (``~/.s10s`` for Seamless Loop) and ``$KISS_HOME``
    may move it; use :func:`kiss.core.config.kiss_home`.
``stale-prose``
    A sentence about SEA semantics that the code no longer backs, in
    the documentation pages ``sea docs`` generates into and in the
    dispatcher modules (:data:`PROSE_FILES`): a ``~/.kiss/`` home path
    (write ``$KISS_HOME/``), the pre-2026-10-04 claim that a SEA's
    settings "still win" / "win over" a call (the one rule is
    :data:`~kiss.agents.sorcar.sea_settings.PRECEDENCE_RULE`), or a
    "``/name`` declares ``{...}``" claim whose dict is not what the
    command's ``settings()`` returns.  Text inside a generated
    ``<!-- sea-docs: ... -->`` block is skipped.

Cost and duration rules (a ``max_budget`` below the script's observed
cost, a ``timeout`` below its observed duration) need the task history
and are not checked here: this checker is environment-free so that
``uv run check`` is deterministic.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import io
import json
import re
import tokenize
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from kiss.agents.sorcar.sea_commands import (
    BASE_FOLDER,
    bundled_commands,
    check_sea,
    defines,
    inherited_settings,
    load_sea,
    model_sea,
    own_settings,
    registered_entries,
    sea_script_in,
)
from kiss.agents.sorcar.sea_docs import (
    BLOCK,
    GENERATED_FILES,
    REPO_ROOT,
    RewriteConflictError,
    publish_rewrite,
    read_original,
)
from kiss.agents.sorcar.sea_settings import (
    META_SETTINGS,
    PARSE_ERRORS,
    RENAMED_SETTINGS,
    SEA_BASES,
    SeaError,
    expand_user,
    own_statements,
    sea_methods,
    settings_dicts,
    settings_literals,
)

REMOVED_GETTERS = (
    "model",
    "tool_profile",
    "is_parallel",
    "dispatch_timeout",
    "work_dir",
    "max_budget",
    "use_worktree",
    "auto_commit",
    "append_to_system_prompt",
    "append_to_prompt",
    "add_to_system_prompt",
    "add_to_prompt",
    "add_to_tools",
    "docker_image",
)
"""Former getter names: a docstring mentioning ``<name>()`` describes a contract that no longer
exists (the ``add_to_*`` getters became the ``prompt``, ``system_prompt`` and ``tools``
methods, which receive the current value and return the new one)."""

BUNDLED_SEA_DIRS = ("agents/seas", "agents/sorcar", "agents/third_party_agents")
"""Where the bundled scripts live, relative to the ``kiss`` package."""


@dataclass(frozen=True)
class Finding:
    """One lint finding.

    Attributes:
        path: The script.
        code: The rule (see the module docstring).
        message: What is wrong, in one sentence.
        fixable: Whether ``--fix`` rewrites it.
    """

    path: Path
    code: str
    message: str
    fixable: bool = False

    def __str__(self) -> str:
        """Return ``path: code: message`` (``[fixable]`` when ``--fix`` handles it)."""
        tag = " [fixable]" if self.fixable else ""
        return f"{self.path}: {self.code}: {self.message}{tag}"


def bundled_seas() -> list[Path]:
    """Return every bundled script, sorted: the ``*_sea.py`` files and the built-in commands."""
    package = Path(__file__).resolve().parents[2]
    scripts = {
        path for sub in BUNDLED_SEA_DIRS for path in (package / sub).rglob("*_sea.py")
        if path.parent.name != BASE_FOLDER  # base_sea.py is the contract, not a SEA
    }
    return sorted(scripts | set(bundled_commands().values()))


def registered_commands() -> dict[Path, str]:
    """Return ``script -> /command name`` of every command, bundled and registered.

    A bundled script keeps its bundled name when a ``SEAS.md`` script is
    registered in its place, so what is checked of it (``no-description``)
    is the same on every machine.
    """
    return {path: name for name, path in [*bundled_commands().items(), *registered_entries()]}


def default_targets(registered: bool, commands: Mapping[Path, str]) -> list[Path]:
    """Return the scripts ``sea lint`` checks when no path is given.

    The bundled scripts always; the user's registered ``SEAS.md``
    scripts (the keys of *commands*, :func:`registered_commands`) only
    when *registered* is true (``--registered``), so ``uv run check``
    never fails on, and ``--fix`` never rewrites, a file outside this
    checkout.
    """
    scripts = set(bundled_seas())
    if registered:
        scripts |= set(commands)
    return sorted(scripts)


def lint_all(
    paths: Iterable[Path] | None = None,
    registered: bool = False,
    fix: bool = False,
) -> list[Finding]:
    """Lint *paths*, or the default targets (then also the prose of :data:`PROSE_FILES`).

    Args:
        paths: Scripts (or SEA folders) to check; ``None`` checks
            :func:`default_targets` and the prose files.
        registered: With ``paths=None``, also check the user's
            registered scripts.
        fix: Rewrite the fixable findings first (:func:`fix_sea`; each
            rewrite is printed as ``fixed <path>:<line>: <note>``, a
            script the codemod cannot rewrite as ``not fixed <path>:
            <why>``) and report what is left.

    Returns:
        The findings, in path order.
    """
    commands = registered_commands()
    if paths is None:
        scripts = default_targets(registered, commands)
    else:
        scripts = [_script_of(Path(p)) for p in paths]
    if fix:
        for script in scripts:
            try:
                fixed = fix_sea(script)
            except (OSError, *PARSE_ERRORS):
                continue  # lint_sea reports it below as ``broken: cannot parse``
            except SeaError as exc:
                print(f"not fixed {exc}")  # the script is as it was, or as saved meanwhile
                continue
            for line in fixed:
                print(f"fixed {line}")
    findings: list[Finding] = []
    for script in scripts:
        findings.extend(lint_sea(script, commands.get(script)))
    if paths is None:
        findings.extend(lint_prose())
    return findings


PROSE_FILES = (
    *GENERATED_FILES,
    "src/kiss/agents/sorcar/sea_settings.py",
    "src/kiss/agents/sorcar/agent_dispatch.py",
    "src/kiss/agents/sorcar/sorcar_agent.py",
    "src/kiss/agents/sorcar/run_config.py",
    "src/kiss/agents/sorcar/sea_apply.py",
    "src/kiss/agents/sorcar/skills.py",
)
"""Files (relative to the checkout) whose prose the ``stale-prose`` rule reads."""

STALE_PROSE = (
    (re.compile(r"~/\.kiss/"), "a `~/.kiss/` home path; write `$KISS_HOME/`"),
    (
        re.compile(r"(?i)\b(?:settings|script|SEA)(?:'s)?(?: \w+){0,3} (?:still )?wins? over\b"
                   r"|\bstill wins?\b"),
        "claims a SEA's settings win over a call; state sea_settings.PRECEDENCE_RULE instead",
    ),
    (
        re.compile(r"(?i)\b(?:then|before) stop(?:s|ping) (?:it|the sub-task)\b"
                   r"|\bstops it when the wait runs out\b"
                   r"|\bon expiry the sub-task is stopped\b"),
        "claims a run_agent timeout stops the sub-task; since U1 the call returns the "
        "agent_job id and the sub-task keeps running",
    ),
)
"""``(pattern, message)`` pairs of the ``stale-prose`` rule."""

_DECLARES_CLAIM = re.compile(
    r"`/([A-Za-z0-9_-]+)` declares `(\{[^`]*\})`"
    r"|`(\{[^`]*\})` \(what `/([A-Za-z0-9_-]+)` declares\)"
)
"""A prose claim about a command's ``settings()`` literal, in either word order."""


def _stale_declares_claim(match: re.Match[str]) -> str:
    """Return why a "`/name` declares `{...}`" claim is stale, or ``""`` when the SEA agrees.

    The claim is compared with what the command's script's
    ``settings()`` returns as written (before its base class's defaults
    are laid under it), so a settings change of a bundled SEA is caught in
    every page that quotes it.  The command is the bundled one
    (:func:`bundled_commands` without the private package, as ``sea
    docs`` renders it): a user's ``SEAS.md`` script of the same name
    must not make the checkout's pages stale, and the pages name no
    private SEA.
    """
    name = match.group(1) or match.group(4)
    claim = match.group(2) or match.group(3)
    path = bundled_commands(private=False).get(name)
    if path is None:
        return f"`/{name}` is not a registered command"
    try:
        claimed = json.loads(claim)
    except ValueError:
        try:
            claimed = ast.literal_eval(claim)
        except (ValueError, SyntaxError):
            return f"the quoted settings of `/{name}` are not a dict literal"
    try:
        declared = own_settings(load_sea(path))
    except SeaError as exc:
        return f"`/{name}` does not load: {exc}"
    if claimed != declared:
        return f"`/{name}` declares `{json.dumps(declared)}`"
    return ""


def _blank_lines(match: re.Match[str]) -> str:
    """Return as many newlines as *match* spans, so line numbers after it stay right."""
    return "\n" * match.group(0).count("\n")


def lint_prose(root: Path | None = None) -> list[Finding]:
    """Return the ``stale-prose`` findings of :data:`PROSE_FILES` under *root* (the checkout).

    A file that does not exist (an installed package without the
    website) is skipped.
    """
    root = root or REPO_ROOT
    findings: list[Finding] = []
    for rel in PROSE_FILES:
        path = root / rel
        if not path.is_file():
            continue
        text = BLOCK.sub(_blank_lines, path.read_text("utf-8"))
        for number, line in enumerate(text.splitlines(), 1):
            for pattern, message in STALE_PROSE:
                if pattern.search(line):
                    findings.append(Finding(path, "stale-prose", f"line {number}: {message}"))
            for match in _DECLARES_CLAIM.finditer(line):
                why = _stale_declares_claim(match)
                if why:
                    findings.append(Finding(path, "stale-prose", f"line {number}: {why}"))
    return findings


def _script_of(path: Path) -> Path:
    """Return the script of a folder (``xxx/xxx_sea.py``, else its first ``*_sea.py``) or *path*."""
    path = Path(expand_user(str(path))).resolve()
    if path.is_dir():
        script = sea_script_in(path)
        if script.is_file():
            return script
        candidates = sorted(path.glob("*_sea.py"))
        if candidates:
            return candidates[0]
    return path


def lint_sea(path: Path, command: str | None = None) -> list[Finding]:
    """Return the findings for one script.

    Args:
        path: The SEA module. A compiled module gets runtime checks only.
        command: The ``/command`` name the script is registered under,
            or ``None`` when it is not a command.
    """
    findings: list[Finding] = []
    tree = None
    if path.suffix == ".py":
        try:
            source, _ = _decoded(path.read_bytes())
            tree = ast.parse(source, filename=str(path))
        except (OSError, *PARSE_ERRORS) as exc:
            return [Finding(path, "broken", f"cannot parse: {exc}")]
        findings.extend(_lint_source(path, source, tree))
    if any(f.code in ("renamed-key", "base-class", "removed-key") for f in findings):
        # The loader refuses renamed and removed keys; the rest needs the loaded script.
        return findings
    try:
        # Exactly what the daemon does for a run of the script, plus the
        # method checks ``/<name> check`` makes.
        check = check_sea(path, require_description=False)
    except SeaError as exc:
        findings.append(Finding(path, "broken", str(exc)))
        return findings
    seas, merged = check.seas, check.settings
    # The per-class dicts (the script's own ``settings`` over ``{}``
    # and what its bases lay under it) are not in ``check``, which
    # carries the merge a run gets: the ``settings`` methods run once
    # more for the ``redundant-key`` comparison.
    try:
        declared = own_settings(seas[-1])
    except SeaError:
        # The script's ``settings`` reads what its bases lay under it
        # (``not settings["use_web_tools"]``), which ``{}`` lacks.  The
        # run's merge above passed, so the script is not broken; it
        # just has no own dict to compare, and the checks below that
        # read one find nothing.
        declared = {}
    try:
        inherited = inherited_settings(seas[-1])
    except SeaError:
        # A base's ``settings`` that keeps state refuses a second call
        # on the instance: not broken either, nothing to compare with.
        inherited = {}
    for key, value in declared.items():
        if key not in META_SETTINGS and key in inherited and inherited[key] == value:
            findings.append(
                Finding(
                    path,
                    "redundant-key",
                    f"settings()[{key!r}] = {value!r} repeats what the base classes lay",
                )
            )
    if command is not None and not defines(seas, "description"):
        findings.append(
            Finding(
                path,
                "no-description",
                f"/{command} has no description() for its help text",
            )
        )
    model = merged.get("model")
    if isinstance(model, str) and model and not _known_model(model, path):
        findings.append(
            Finding(
                path,
                "unknown-model",
                f"settings()['model'] = {model!r} is no catalogued model or model-picker SEA",
            )
        )
    for key in merged.get("locked") or ():
        if key not in merged:
            findings.append(
                Finding(
                    path,
                    "lock-without-value",
                    f"locked key {key!r} has no value to protect",
                )
            )
    if tree is None:  # No source literals in a compiled SEA.
        return findings
    # What the command registry reads (``declares_hidden``), from the tree at hand.
    literal = settings_literals(tree).get("hidden")
    hidden_line = literal.lineno if literal is not None and literal.value is True else 0
    if declared.get("hidden") is True and not hidden_line:
        findings.append(
            Finding(
                path,
                "hidden-not-literal",
                "settings()['hidden'] is computed; only a literal `\"hidden\": True` hides the "
                "script",
            )
        )
    if hidden_line and merged.get("hidden") is not True:
        findings.append(
            Finding(
                path,
                "hidden-not-returned",
                f"line {hidden_line}: this literal `\"hidden\": True` hides the script (every "
                "settings method of the file is read), but the script's settings() do not "
                "return it",
            )
        )
    return findings


def _known_model(name: str, script: Path) -> bool:
    """Return whether *name* is in the model catalogue or names a model-picker SEA.

    The catalogue is read as a run reads it (``is_known_model``): with
    the user's custom models as they are registered now, not as they
    were when this process started.

    For a bundled *script* the SEA is the bundled command of that name,
    whatever ``SEAS.md`` registers in its place, so the checkout's own
    scripts lint alike on every machine; for any other script it is the
    registered command, which is what the script's run resolves the name to.
    """
    from kiss.core.models.model_info import is_known_model

    if is_known_model(name):
        return True
    return model_sea(name, bundled=script.resolve() in bundled_seas()) is not None


def _lint_source(path: Path, source: str, tree: ast.Module) -> list[Finding]:
    """Return the findings that need only the script's text and AST."""
    findings: list[Finding] = []
    for _key, old, fixable in _renamed_keys(tree):
        clash = "" if fixable else ", which the same dict sets too: keep one"
        findings.append(
            Finding(
                path,
                "renamed-key",
                f"settings() key {old!r} is now {RENAMED_SETTINGS[old]!r}{clash}",
                fixable=fixable,
            )
        )
    for node, name, fixable in _literal_verdicts(tree):
        by_hand = "" if fixable else (
            f"; the script binds {name!r} to something else: import it from "
            "kiss.agents.seas.base.base_sea under another name by hand"
        )
        findings.append(
            Finding(
                path,
                "verdict",
                f"line {node.lineno}: tool_call_hook returns {node.value!r}; return ALLOW or "
                f"refuse(text) (a Verdict, from kiss.agents.seas.base.base_sea){by_hand}",
                fixable=fixable,
            )
        )
    for entry in _removed_entries(tree):
        key = entry.dict.keys[entry.index]
        assert isinstance(key, ast.Constant)
        if key.value in _DROPPED_KEYS:
            message = (
                f"line {key.lineno}: settings() writes {key.value!r}, a removed key "
                f"(run_parallel is N run_agent calls, so there is nothing to allow or forbid)"
            )
            code = "removed-key"
            fixable = True
        else:
            fixable = entry.base is not None and (not entry.base or _sea_class_found(tree))
            if entry.base is None:
                becomes = "derive from WorkerSea or ChannelSea by hand (the value is not a literal)"
            elif not entry.base:
                becomes = "drop it"
            elif fixable:
                becomes = f"derive from {entry.base}"
            else:
                becomes = (
                    f"derive from {entry.base} by hand "
                    "(no class of the script derives from BaseSea)"
                )
            message = (
                f"line {key.lineno}: settings() writes {key.value!r}; what a SEA is became "
                f"its base class: {becomes}"
            )
            code = "base-class"
        findings.append(Finding(path, code, message, fixable=fixable))
    for lineno, doc in _docstrings(tree, source):
        stale = sorted(
            name for name in REMOVED_GETTERS
            if re.search(rf"\b{name}\(\)|:func:`~?(?:[\w.]+\.)?{name}`", doc)
        )
        if stale:
            findings.append(
                Finding(
                    path,
                    "stale-docstring",
                    f"line {lineno}: docstring mentions removed getters: "
                    + ", ".join(f"{n}()" for n in stale),
                )
            )
        for pattern, message in STALE_PROSE:
            match = pattern.search(doc)
            if match:
                line = lineno + doc.count("\n", 0, match.start())
                findings.append(Finding(path, "stale-docstring", f"line {line}: {message}"))
    for node in _code_strings(tree):
        if isinstance(node.value, str) and "~/.kiss" in node.value:
            findings.append(
                Finding(
                    path,
                    "home-literal",
                    f"line {node.lineno}: '~/.kiss' in a code string; use kiss_home()",
                )
            )
    return findings


def _prose_nodes(tree: ast.Module) -> list[ast.Constant]:
    """Return the docstrings of *tree*: every string that is a bare expression statement.

    That is the module, class and function docstrings plus the strings
    documenting a module-level constant (the line after its assignment).
    """
    return [
        stmt.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        for stmt in node.body
        if isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    ]


def _docstrings(tree: ast.Module, source: str) -> list[tuple[int, str]]:
    """Return ``(line, text)`` of every docstring of *tree* (see :func:`_prose_nodes`).

    *text* is the docstring as written in *source*, quotes included, so
    a newline in it is a physical line and ``line + text.count("\\n",
    0, offset)`` is the source line of a match; an escaped newline in
    the decoded value would make that count drift.
    """
    return [
        (node.lineno, ast.get_source_segment(source, node) or str(node.value))
        for node in _prose_nodes(tree)
    ]


def _code_strings(tree: ast.Module) -> list[ast.Constant]:
    """Return the string constants of *tree* that are not docstrings (expression statements)."""
    prose = {id(node) for node in _prose_nodes(tree)}
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in prose
    ]


def _renamed_keys(tree: ast.Module) -> list[tuple[ast.Constant, str, bool]]:
    """Return the string constants inside the SEA's ``settings`` method that name a renamed
    settings key, each with that name and whether ``--fix`` may write the current name in
    its place.

    The keys of every settings dict of the method (:func:`settings_dicts`:
    a dict the return value is built from, not ``model_config``'s
    contents nor a dict the method only reads), plus the string
    elements of a ``locked`` list, which name keys too.  A key whose
    dict has the current name as a key as well is not renamed: the dict
    would hold that key twice and Python keep the later value,
    whichever the author meant.
    """
    renamed: list[tuple[ast.Constant, str, bool]] = []
    for sub in settings_dicts(tree):
        names = {key.value for key in sub.keys if isinstance(key, ast.Constant)}
        for key, value in zip(sub.keys, sub.values, strict=True):
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                continue
            if key.value in RENAMED_SETTINGS:
                renamed.append((key, key.value, RENAMED_SETTINGS[key.value] not in names))
            if key.value == "locked" and isinstance(value, ast.List | ast.Tuple):
                renamed.extend(
                    (e, e.value, True)
                    for e in value.elts
                    if isinstance(e, ast.Constant)
                    and isinstance(e.value, str)
                    and e.value in RENAMED_SETTINGS
                )
    return renamed


def _literal_verdicts(tree: ast.Module) -> list[tuple[ast.Constant, str, bool]]:
    """Return every ``None`` or string literal a ``tool_call_hook`` method of the script
    (:func:`~kiss.agents.sorcar.sea_settings.sea_methods`) returns itself, each with the
    ``base_sea`` name that says it now (``ALLOW`` for ``None``, ``refuse`` for a string) and
    whether ``--fix`` may write that name: not where the hook may read something else under
    it (:func:`_taken`)."""
    return [
        (ret.value, name, not _taken(tree, hook, name))
        for hook in sea_methods(tree, "tool_call_hook")
        for ret in own_statements(hook)
        if isinstance(ret, ast.Return) and isinstance(ret.value, ast.Constant)
        and (ret.value.value is None or isinstance(ret.value.value, str))
        for name in ("ALLOW" if ret.value.value is None else "refuse",)
    ]


def _taken(tree: ast.Module, hook: ast.FunctionDef, name: str) -> bool:
    """Return whether *name*, read in *hook*, may be anything but the ``base_sea`` object of
    that name.

    It may where a scope the hook reads names from (:func:`_visible`)
    binds it to something else: an assignment, a parameter, a ``def``,
    a ``class`` or an import of anything but the ``base_sea`` object.
    So it may where any function assigns it as a ``global``, and where
    a star import, which binds names the source does not show, runs
    after the ``base_sea`` import: the script's own, or the one
    ``--fix`` adds below the leading imports (:func:`_leading_lines`).
    The reference ``--fix`` wrote could name that instead, so the
    rewrite is left to the author.
    """
    ours = {
        id(alias): (imp.lineno, imp.col_offset)
        for imp in tree.body if isinstance(imp, ast.ImportFrom)
        and imp.module == "kiss.agents.seas.base.base_sea"
        for alias in imp.names if alias.name == name and alias.asname in (None, name)
    }
    imported_at = max(ours.values(), default=(_leading_lines(tree) + 1, 0))
    for node in _visible(tree, hook):
        if isinstance(node, ast.alias) and node.name == "*":
            if (node.lineno, node.col_offset) >= imported_at:
                return True
        elif id(node) not in ours and _bound(node) == name:
            return True
    return any(isinstance(node, ast.Global) and name in node.names for node in ast.walk(tree))


def _visible(scope: ast.AST, hook: ast.FunctionDef) -> Iterator[ast.AST]:
    """Yield the nodes of *scope* that can bind a name read in *hook*, which it contains.

    The nodes of the module's own namespace, of every function around
    the hook and of the hook itself.  Not the body of a class (its
    names are attributes, not variables of its methods) nor the inside
    of any other function, lambda or class: a parameter of another
    method shadows nothing in the hook.  What one of those has
    evaluated in the scope around it is of that scope
    (:func:`_evaluated_outside`).
    """
    todo = list(ast.iter_child_nodes(scope))
    while todo:
        node = todo.pop()
        if not isinstance(scope, ast.ClassDef):
            yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef):
            todo.extend(ast.iter_child_nodes(node))
            continue
        todo.extend(_evaluated_outside(node))
        if node.lineno <= hook.lineno and (hook.end_lineno or 0) <= (node.end_lineno or 0):
            yield from _visible(node, hook)


def _evaluated_outside(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef,
) -> list[ast.AST]:
    """Return what the function, lambda or class *node* has evaluated in the scope around it,
    where a ``:=`` in it binds: its decorators, the defaults of its parameters, its bases and
    its class keywords."""
    if isinstance(node, ast.ClassDef):
        return [*node.decorator_list, *node.bases, *node.keywords]
    defaults: list[ast.AST] = [*node.args.defaults, *filter(None, node.args.kw_defaults)]
    return defaults if isinstance(node, ast.Lambda) else [*node.decorator_list, *defaults]


def _leading_lines(tree: ast.Module) -> int:
    """Return the line the module docstring and the imports *tree* starts with end on (0
    without them): ``--fix`` puts the import it adds below it."""
    end = 0
    for index, statement in enumerate(tree.body):
        docstring = index == 0 and isinstance(statement, ast.Expr) and isinstance(
            statement.value, ast.Constant
        ) and isinstance(statement.value.value, str)
        if not docstring and not isinstance(statement, ast.Import | ast.ImportFrom):
            break
        end = statement.end_lineno or 0
    return end


def _bound(node: ast.AST) -> str | None:
    """Return the name *node* binds (``None`` when it binds none)."""
    if isinstance(node, ast.Name):
        return None if isinstance(node.ctx, ast.Load) else node.id
    if isinstance(node, ast.alias):
        return node.asname or node.name.partition(".")[0]
    if isinstance(node, ast.arg):
        return node.arg
    if isinstance(node, ast.MatchMapping):
        return node.rest
    # A ``def``, a ``class``, ``except ... as``, a ``match`` capture, a type parameter.
    bound = getattr(node, "name", None)
    return bound if isinstance(bound, str) else None


_BASE_CLASS_OF: dict[str, dict[object, str]] = {
    "kind": {"worker": "WorkerSea", "channel": "ChannelSea", "session": ""},
    "preset": {"worker": "WorkerSea", "channel": "ChannelSea", "session": ""},
    "channel": {True: "ChannelSea", False: ""},
}
"""Removed ``settings()`` key -> its literal value -> the base class that says it now."""

_DROPPED_KEYS = ("allow_fan_out", "is_parallel")
"""Removed ``settings()`` keys with no replacement."""


@dataclass(frozen=True)
class _RemovedEntry:
    """One ``settings()`` dict entry of a removed key: the dict, the entry's index, and the
    base class the entry's value asks for (``""`` for none, ``None`` when the value is
    not a literal the table knows, so the entry must be migrated by hand)."""

    dict: ast.Dict
    index: int
    base: str | None


def _removed_entries(tree: ast.Module) -> list[_RemovedEntry]:
    """Return every ``kind`` / ``preset`` / ``channel`` / ``allow_fan_out`` / ``is_parallel``
    entry of a ``settings()`` dict.

    Nested dicts (``model_config``'s contents) are not settings and are
    left alone, as in :func:`_renamed_keys`.  A ``kind`` or
    ``channel`` literal the table does not know asks for no base class
    (the entry is still dropped); a value that is not a literal cannot
    be read here, so the entry is left for a hand migration.
    """
    entries: list[_RemovedEntry] = []
    for sub in settings_dicts(tree):
        for index, (key, value) in enumerate(zip(sub.keys, sub.values, strict=True)):
            if not isinstance(key, ast.Constant):
                continue
            if key.value in _DROPPED_KEYS:
                entries.append(_RemovedEntry(sub, index, ""))
            elif key.value in _BASE_CLASS_OF:
                base = (
                    _BASE_CLASS_OF[key.value].get(value.value, "")
                    if isinstance(value, ast.Constant) else None
                )
                entries.append(_RemovedEntry(sub, index, base))
    return entries


def _drop_spans(
    container: ast.expr, starts: list[int], ends: list[int], indexes: set[int],
    offsets: list[int], empty: str,
) -> list[tuple[int, int, str, list[int]]]:
    """Return the non-overlapping ``(start, end, replacement, dropped indexes)`` edits that
    drop the items *indexes* of a literal whose items span ``starts[i]``..``ends[i]``.

    Each run of adjacent dropped items is one edit: a run followed by
    a kept item goes up to that item's start; a run at the end goes
    from the previous kept item's end (taking its comma); dropping
    every item leaves *empty* in place of the whole literal.
    """
    if indexes == set(range(len(starts))):
        return [(*_span(container, offsets), empty, sorted(indexes))]
    edits: list[tuple[int, int, str, list[int]]] = []
    run: list[int] = []
    for index in range(len(starts) + 1):
        if index in indexes:
            run.append(index)
            continue
        if run and index < len(starts):
            edits.append((starts[run[0]], starts[index], "", run))
        elif run:
            edits.append((ends[run[0] - 1], ends[run[-1]], "", run))
        run = []
    return edits


def _byte_offset(position: tuple[int, int], data: bytes, offsets: list[int]) -> int:
    """Return the byte offset in *data* of the ``(row, column)`` token *position*
    (:mod:`tokenize` counts characters, ``ast`` and *offsets* UTF-8 bytes)."""
    row, column = position
    line = data[offsets[row - 1]:offsets[row]].decode("utf-8")
    return offsets[row - 1] + len(line[:column].encode("utf-8"))


def _entry_spans(
    literal: ast.Dict | ast.List, data: bytes, offsets: list[int],
) -> tuple[list[int], list[int]]:
    """Return where each entry of the dict or list *literal* starts and ends in *data*.

    An entry runs from its key (the ``**`` of an unpack) to the end of
    its value, parentheses included: the AST spans leave those out
    (``**(settings)``, ``"timeout": (5.0)``), so each span is widened
    over the ``(`` and ``)`` tokens around it.
    """
    # ``newline=""``: a line ends where Python ends it, at a lone ``\r`` too, so the token
    # rows are the lines ``ast`` and *offsets* count.
    lines = io.StringIO(data.decode("utf-8"), newline="")
    tokens = [
        (_byte_offset(tok.start, data, offsets), _byte_offset(tok.end, data, offsets), tok.string)
        for tok in tokenize.generate_tokens(lines.readline)
        if tok.type not in (tokenize.NL, tokenize.COMMENT)
        and literal.lineno <= tok.start[0] <= (literal.end_lineno or 0)
    ]
    token_starts = [token[0] for token in tokens]
    token_ends = [token[1] for token in tokens]
    entries = (
        zip(literal.keys, literal.values, strict=True) if isinstance(literal, ast.Dict)
        else ((element, element) for element in literal.elts)
    )
    starts: list[int] = []
    ends: list[int] = []
    for key, value in entries:
        index = bisect.bisect_left(token_starts, _span(key or value, offsets)[0])
        while tokens[index - 1][2] == "(":
            index -= 1
        if key is None:
            index -= 1
            assert tokens[index][2] == "**", tokens[index]
        starts.append(tokens[index][0])
        index = bisect.bisect_left(token_ends, _span(value, offsets)[1])
        while index + 1 < len(tokens) and tokens[index + 1][2] == ")":
            index += 1
        ends.append(tokens[index][1])
    return starts, ends


def _removed_lock_names(tree: ast.Module) -> dict[ast.List, set[int]]:
    """Return, per ``settings()`` ``locked`` list literal, the indexes of its elements that
    name a removed key."""
    removed = set(_DROPPED_KEYS) | set(_BASE_CLASS_OF)
    found: dict[ast.List, set[int]] = {}
    for sub in settings_dicts(tree):
        for key, value in zip(sub.keys, sub.values, strict=True):
            if not (isinstance(key, ast.Constant) and key.value == "locked"):
                continue
            if not isinstance(value, ast.List):
                continue
            indexes = {
                index for index, element in enumerate(value.elts)
                if isinstance(element, ast.Constant) and element.value in removed
            }
            if indexes:
                found[value] = indexes
    return found


def _sea_base_name(tree: ast.Module, base: ast.expr) -> str:
    """Return the :data:`SEA_BASES` entry the class base *base* names, or ``""``.

    The base may be named directly, through an ``import ... as`` alias
    of the ``base_sea`` import, or as an attribute (``base_sea.BaseSea``).
    """
    if isinstance(base, ast.Attribute):
        return base.attr if base.attr in SEA_BASES else ""
    if not isinstance(base, ast.Name):
        return ""
    return next(
        (
            alias.name
            for imp in tree.body if isinstance(imp, ast.ImportFrom)
            and imp.module == "kiss.agents.seas.base.base_sea"
            for alias in imp.names
            if alias.name in SEA_BASES and (alias.asname or alias.name) == base.id
        ),
        "",
    )


def _sea_class_found(tree: ast.Module) -> bool:
    """Return whether a class of the script derives from a :data:`SEA_BASES` entry."""
    return any(
        _sea_base_name(tree, base)
        for node in tree.body if isinstance(node, ast.ClassDef)
        for base in node.bases
    )


def _base_rewrites(
    tree: ast.Module, base: str, offsets: list[int], data: bytes, needed: set[str],
) -> tuple[list[tuple[int, int, str, str]], bool]:
    """Return the edits that make the script's SEA class derive from *base*, and whether
    a class deriving from a :data:`SEA_BASES` entry was found at all (:func:`_sea_base_name`).

    A base already as specific as *base* needs no edit.  A direct name
    is rewritten in place together with its import unless the old name
    is used elsewhere in the script (a type annotation, or a string
    that names it: a quoted annotation, ``cast("BaseSea", ...)``,
    ``__all__``; a docstring is no use); otherwise *base* is added to
    *needed* for a new import line.
    """
    edits: list[tuple[int, int, str, str]] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for old in node.bases:
            name = _sea_base_name(tree, old)
            if not name:
                continue
            if SEA_BASES.index(name) >= SEA_BASES.index(base):
                return edits, True
            start, end = _span(old, offsets)
            note = f"class base {name} -> {base}"
            if not isinstance(old, ast.Name):
                text = data[start:end].decode("utf-8")
                edits.append((start, end, text[: -len(name)] + base, note))
                return edits, True
            edits.append((start, end, base, note))
            used = old.id
            named = re.compile(rf"\b{used}\b")
            uses = sum(
                1 for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == used
            ) + sum(1 for n in _code_strings(tree) if named.search(str(n.value)))
            alias = next(
                (
                    alias for imp in tree.body if isinstance(imp, ast.ImportFrom)
                    and imp.module == "kiss.agents.seas.base.base_sea"
                    for alias in imp.names if alias.name == name and alias.asname is None
                ),
                None,
            )
            if (
                alias is not None and uses == 1
                and alias.end_lineno is not None and alias.end_col_offset is not None
            ):
                start = offsets[alias.lineno - 1] + alias.col_offset
                end = offsets[alias.end_lineno - 1] + alias.end_col_offset
                edits.append((start, end, base, f"import {name} -> {base}"))
            else:
                needed.add(base)
            return edits, True
    return edits, False


def _span(node: ast.expr, offsets: list[int]) -> tuple[int, int]:
    """Return the ``(start, end)`` byte offsets of *node* in the source *offsets* index."""
    assert node.end_lineno is not None and node.end_col_offset is not None
    return (
        offsets[node.lineno - 1] + node.col_offset,
        offsets[node.end_lineno - 1] + node.end_col_offset,
    )


def _renamed_literal(literal: str, old: str, new: str) -> str:
    """Return the source of a string literal that reads *new*, given one that reads *old*.

    *new* goes inside *literal*'s own quotes and prefix when *old* is
    spelled out there; a spelling that only decodes to *old* (adjacent
    literals, an escape) becomes ``repr(new)``.
    """
    renamed = literal.replace(old, new, 1)
    return renamed if ast.literal_eval(f"({renamed})") == new else repr(new)


def _rewrites(tree: ast.Module, data: bytes) -> list[tuple[int, int, str, str]]:
    """Return the byte-span edits ``--fix`` makes to the source *data*, as
    ``(start, end, new text, note)``.

    A renamed ``settings()`` key gets its current name inside its own
    quotes (:func:`_renamed_literal`);
    a ``kind`` / ``preset`` / ``channel`` entry with a literal
    value is dropped once the class derives from the base class it
    asked for (:func:`_base_rewrites`); an ``allow_fan_out`` /
    ``is_parallel`` entry is dropped, as is a removed key named in a
    ``locked`` list;
    a ``tool_call_hook``'s literal ``None`` becomes
    ``ALLOW`` and its
    literal string ``refuse(<the literal>)``, with ``from
    kiss.agents.seas.base.base_sea import ...`` of the names the
    script does not import yet inserted after its leading imports,
    below the comments it starts with.
    """
    lines = data.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def text(node: ast.expr) -> str:
        start, end = _span(node, offsets)
        return data[start:end].decode("utf-8")

    edits: list[tuple[int, int, str, str]] = []
    for key, old, fixable in _renamed_keys(tree):
        if fixable:
            new = RENAMED_SETTINGS[old]
            edits.append((*_span(key, offsets), _renamed_literal(text(key), old, new),
                          f"{old!r} -> {new!r}"))
    needed: set[str] = set()
    entries = [entry for entry in _removed_entries(tree) if entry.base is not None]
    base = max((entry.base for entry in entries if entry.base), key=SEA_BASES.index, default="")
    found = True
    if base:
        base_edits, found = _base_rewrites(tree, base, offsets, data, needed)
        edits.extend(base_edits)
    # An entry asking for a base class is dropped only once the class
    # derives from it; a script whose SEA class the rewrite cannot find
    # keeps the entry (and its ``base-class`` finding) for a hand migration.
    for sub in settings_dicts(tree):
        indexes = {
            entry.index for entry in entries if entry.dict is sub and (found or not entry.base)
        }
        if not indexes:
            continue
        starts, ends = _entry_spans(sub, data, offsets)
        for start, end, new, run in _drop_spans(sub, starts, ends, indexes, offsets, "{}"):
            keys = ", ".join(repr(cast(ast.Constant, sub.keys[i]).value) for i in run)
            edits.append((start, end, new, f"drop {keys}"))
    for locked, indexes in _removed_lock_names(tree).items():
        starts, ends = _entry_spans(locked, data, offsets)
        for start, end, new, run in _drop_spans(locked, starts, ends, indexes, offsets, "[]"):
            names = ", ".join(repr(cast(ast.Constant, locked.elts[i]).value) for i in run)
            edits.append((start, end, new, f"unlock {names}"))
    for node, name, fixable in _literal_verdicts(tree):
        if not fixable:
            continue
        if node.value is None:
            edits.append((*_span(node, offsets), "ALLOW", "None -> ALLOW"))
        else:
            edits.append((*_span(node, offsets), f"refuse({text(node)})",
                          f"{node.value!r} -> refuse({node.value!r})"))
        needed.add(name)
    imported = {
        alias.asname or alias.name
        for node in tree.body if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    missing = sorted(needed - imported)
    if missing:
        # After the module docstring and the leading imports: an import
        # after the class would leave the class's new base undefined.
        # Without them, where the first statement starts (there is one:
        # the class or the hook the names are for), below the comments
        # ahead of it: a shebang counts on line 1 only, a ``coding``
        # cookie on lines 1 and 2.
        at = offsets[_leading_lines(tree)] or next(
            offset for offset, line in zip(offsets, lines)
            if line.strip() and not line.lstrip().startswith(b"#")
        )
        import_line = f"from kiss.agents.seas.base.base_sea import {', '.join(missing)}\n"
        edits.append((at, at, import_line, f"import {', '.join(missing)}"))
    return edits


def _decoded(data: bytes) -> tuple[str, str]:
    """Return the text of the script whose bytes are *data* and the name of its encoding.

    Decoded as ``import`` decodes it (PEP 263): a UTF-8 byte-order mark
    is skipped (the encoding is then ``utf-8-sig``), a ``coding`` cookie
    honoured.

    Raises:
        SyntaxError: The cookie names an unknown encoding.
        ValueError: The bytes do not decode (``UnicodeDecodeError``).
    """
    encoding = tokenize.detect_encoding(io.BytesIO(data).readline)[0]
    return data.decode(encoding), encoding


def fix_sea(path: Path) -> list[str]:
    """Rewrite the fixable findings of the script at *path* in place (:func:`_rewrites`).

    The rewritten script replaces the file atomically
    (:func:`~kiss.agents.sorcar.sea_docs.publish_rewrite`), so a daemon loading
    the script meanwhile reads the old or the new text, never a
    truncated one; it is written in the script's own encoding, a
    byte-order mark included (:func:`_decoded`).

    Args:
        path: The ``*_sea.py`` file.

    Returns:
        One line per rewrite (empty when nothing changed).

    Raises:
        SeaError: The rewritten bytes no longer parse as ``import`` reads
            them (a failure of the codemod itself, not of the script), or
            the script was saved, removed or replaced while it was
            rewritten or the rewrite staged (writing the rewrite of the
            script as read would undo that); the file is left as it is.
    """
    if path.suffix != ".py":
        return []
    original = read_original(path)
    source, encoding = _decoded(original.data)
    tree = ast.parse(source, filename=str(path))
    # ``ast`` columns are UTF-8 byte offsets: slice the encoded source.
    data = source.encode("utf-8")
    changed: list[str] = []
    # Applied last span first, so earlier offsets stay valid; the spans are distinct.
    for start, end, new, note in sorted(_rewrites(tree, data), reverse=True):
        lineno = len((data[:start] + b".").splitlines())  # the line of *start*, as ``ast`` counts
        data = data[:start] + new.encode("utf-8") + data[end:]
        changed.append(f"{path}:{lineno}: {note}")
    if changed:
        try:
            # The script's own bytes (the rewrite inserts ASCII only), parsed
            # as ``import`` will read them, the declared encoding included:
            # never save a script that no longer parses.
            rewritten = data.decode("utf-8").encode(encoding)
            ast.parse(rewritten, filename=str(path))
        except PARSE_ERRORS as exc:
            raise SeaError(
                f"{path}: the rewrite no longer parses and was not saved: {exc}"
            ) from exc
        try:
            publish_rewrite(original, rewritten)
        except RewriteConflictError as exc:
            raise SeaError(f"{path}: {exc} while it was rewritten; run the fix again") from exc
    return list(reversed(changed))


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach the ``sea lint`` arguments to *parser*."""
    parser.add_argument(
        "paths", nargs="*", help="scripts or SEA folders; default: every bundled script"
    )
    parser.add_argument(
        "--fix", action="store_true",
        help="rewrite the fixable findings (renamed-key, base-class, removed-key, verdict)",
    )
    parser.add_argument(
        "--registered", action="store_true", help="also check the scripts your SEAS.md registers"
    )


def run(args: argparse.Namespace) -> int:
    """Execute ``sea lint`` with parsed *args* (:func:`add_arguments`); return the exit code."""
    findings = lint_all([Path(p) for p in args.paths] or None, args.registered, args.fix)
    for finding in findings:
        print(finding)
    print(f"sea lint: {len(findings)} finding(s)")
    return 1 if findings else 0

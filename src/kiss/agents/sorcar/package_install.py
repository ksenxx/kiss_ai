# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The four replies of the right sidebar's Extensions and Plugins tabs.

``packages`` lists what is installed (:func:`packages_reply`),
``packageSearch`` what the gallery of Gemini CLI extensions or the
plugin marketplaces offer (:func:`search_reply`), ``packageInstall``
reports an install (:func:`install_reply`): the package is downloaded
into a staging folder beside the installed ones, checked there
(:mod:`kiss.agents.sorcar.package_check`) and renamed into place only
when the check allows it; ``packageDelete`` reports the removal of an
installed package (:func:`delete_reply`).  Each function blocks on the
network, on a model call or on the disk, so the server runs it in a
thread.

An install is counted, and what the user was asked to review is
remembered, with the installs of skills
(:mod:`kiss.agents.sorcar.skill_install`).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import package_registry
from kiss.agents.sorcar.package_check import check_package
from kiss.agents.sorcar.packages import (
    INSTALL_RECORD,
    KINDS,
    NAME_RE,
    SETTINGS_FILE,
    Package,
    PackageError,
    installed_packages,
    load_package,
    missing_files,
    missing_variables,
    packages_dir,
)
from kiss.agents.sorcar.skill_check import CheckError, _one_line
from kiss.agents.sorcar.skill_install import (
    _begin,
    _digest,
    _end,
    _installed,
    _refusal,
    _remove,
    _reviewed,
    _shown,
    _staged_files,
)
from kiss.agents.sorcar.skill_registry import RegistryError
from kiss.agents.sorcar.skill_rules import Finding

logger = logging.getLogger(__name__)

_NOT_A_KIND = "Not a kind of package: an extension or a plugin."
# The record of an install is three short strings.
_MAX_RECORD_BYTES = 4096
# The most findings a reply carries, the most severe ones: a repository
# of thousands of files can have thousands.
_MAX_FINDINGS = 200
# The most names one phrase lists.
_MAX_LISTED = 10
# Where a plugin's manifest is, as packages.py looks for it; the entry
# of a marketplace is written as the second (:func:`_take_entry`).
_PLUGIN_MANIFESTS = (".claude-plugin/plugin.json", "plugin.json")
# What the agent takes from a package besides its instructions, as
# (one of them, several of them), in the order of a summary.
_PARTS = {
    "skill": ("skill", "skills"),
    "command": ("command", "commands"),
    "agent": ("sub-agent", "sub-agents"),
}


def _listed(items: Sequence[str]) -> str:
    """Return *items* as one printable phrase that names at most :data:`_MAX_LISTED` of them."""
    named = [_one_line(item, 80) for item in items[:_MAX_LISTED]]
    if len(items) > _MAX_LISTED:
        named.append(f"{len(items) - _MAX_LISTED:,} more")
    return ", ".join(named)


def _recorded(root: Path) -> tuple[str, str, str]:
    """Return where the package in the folder *root* was installed from.

    Returns:
        ``(repo, ref, path)`` as its install wrote them into
        :data:`~kiss.agents.sorcar.packages.INSTALL_RECORD`; three
        empty strings without a record of such a place.
    """
    try:
        with open(root / INSTALL_RECORD, "rb") as file:
            record = json.loads(file.read(_MAX_RECORD_BYTES))
        repo, ref, path = record["repo"], record["ref"], record["path"]
    # RecursionError: a record of nothing but opening brackets.
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return "", "", ""
    return (repo, ref, path) if package_registry.placed(repo, ref, path) else ("", "", "")


def _summary(package: Package) -> str:
    """Return what the agent uses of *package*: ``2 skills, 1 MCP server (context7)``."""
    count = Counter(skill.part for skill in package.skills)
    used = ["instructions"] if count["context"] else []
    used += [f"{count[part]} {words[count[part] > 1]}" for part, words in _PARTS.items()
             if count[part]]
    if package.servers:
        servers = ("MCP server", "MCP servers")[len(package.servers) > 1]
        names = _listed([server.name for server in package.servers])
        used.append(f"{len(package.servers)} {servers} ({names})")
    return ", ".join(used) or "nothing the agent uses"


def _notes(package: Package) -> list[str]:
    """Return what the user should know about the installed *package*, a sentence each.

    What Sorcar does not use of it, which variables its servers need
    and where to set them, and which file a server needs that is not
    there.
    """
    notes = []
    if package.unused:
        notes.append(f"Not used by Sorcar: {', '.join(package.unused)}.")
    missing = missing_variables(package)
    if missing:
        settings = _shown(package.root / SETTINGS_FILE)
        it = "them" if len(missing) > 1 else "it"
        notes.append(f"Needs {_listed(missing)}: set {it} in {settings}.")
    for server, path in missing_files(package):
        notes.append(
            f"The MCP server {_one_line(server, 80)} needs {_one_line(path, 200)}, which is not "
            f"there: the {package.kind} may have to be built."
        )
    return notes


def packages_reply(kind: str) -> dict[str, Any]:
    """Return the ``packages`` event: the installed extensions, or the installed plugins.

    Args:
        kind: ``"extension"`` or ``"plugin"``.

    Returns:
        ``{"type": "packages", "kind", "packages": [{"name",
        "description", "version", "source", "url", "summary",
        "notes"}, ...], "error": ""}``, by name: ``source`` and ``url``
        say where the package was installed from (``""`` when its
        folder has no record of it), ``summary`` what the agent uses
        of it and ``notes`` what else the user should know, a sentence
        each.  No rows and the ``error`` sentence for another *kind*.
    """
    if kind not in KINDS:
        return {"type": "packages", "kind": kind, "packages": [], "error": _NOT_A_KIND}
    rows = []
    for package in installed_packages(kind):
        repo, ref, path = _recorded(package.root)
        source, url = package_registry.origin(repo, ref, path) if repo else ("", "")
        rows.append({
            "name": package.name, "description": package.description, "version": package.version,
            "source": source, "url": url, "summary": _summary(package), "notes": _notes(package),
        })
    return {"type": "packages", "kind": kind, "packages": rows, "error": ""}


def search_reply(kind: str, query: str) -> dict[str, Any]:
    """Return the ``packageSearch`` event: what can be installed for *query*.

    Args:
        kind: ``"extension"`` or ``"plugin"``.
        query: What the user typed: words, or a GitHub repository.

    Returns:
        ``{"type": "packageSearch", "kind", "query", "results",
        "error"}``: the rows of
        :func:`~kiss.agents.sorcar.package_registry.search`, each with
        ``installed`` (an installed package of the kind has the row's
        name, or was installed from its repository and folder), and
        as ``error`` the search's sentence when the rows may not be
        all there are; or no rows and the ``error`` sentence of the
        search or for another *kind*.
    """
    reply = {"type": "packageSearch", "kind": kind, "query": query, "results": [], "error": ""}
    if kind not in KINDS:
        return {**reply, "error": _NOT_A_KIND}
    try:
        rows, note = package_registry.search(kind, query)
    except RegistryError as error:
        return {**reply, "error": str(error)}
    names, places = set(), set()
    for package in installed_packages(kind):
        repo, _, path = _recorded(package.root)
        names.add(package.name)
        places.add((repo.lower(), path))
    for row in rows:
        row["installed"] = row["name"] in names or (row["repo"].lower(), row["path"]) in places
    return {**reply, "results": rows, "error": note}


def _reply(
    kind: str, package: str, status: str, name: str, message: str, findings: list[Finding],
) -> dict[str, Any]:
    """Return the ``packageInstall`` event."""
    return {
        "type": "packageInstall", "kind": kind, "id": package, "status": status, "name": name,
        "message": message, "findings": [dataclasses.asdict(finding) for finding in findings],
    }


def _most_severe(findings: list[Finding]) -> list[Finding]:
    """Return the first :data:`_MAX_FINDINGS` of *findings*, and a note of how many follow them."""
    if len(findings) <= _MAX_FINDINGS:
        return findings
    more = len(findings) - _MAX_FINDINGS
    message = f"{more:,} more findings, none of them more severe, are not listed."
    return [*findings[:_MAX_FINDINGS], Finding("info", "more-findings", message)]


def _without_reserved(folder: Path) -> list[str]:
    """Remove from the unpacked *folder* the two files that are not a package's to bring.

    Its settings are the user's to write, its record the install's; a
    package that came with either would have set its servers' variables
    itself, or said where it is from.

    Returns:
        What was removed, a phrase each.
    """
    removed = []
    for name in (SETTINGS_FILE, INSTALL_RECORD):
        path = folder / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
        else:
            continue
        removed.append(f"its own {name}")
    return removed


def _take_entry(folder: Path, repo: str, ref: str, path: str, name: str) -> None:
    """Give the unpacked plugin in *folder* the manifest its marketplace has for it, if it has none.

    A plugin without a manifest of its own has the entry of its
    marketplace as one
    (:func:`~kiss.agents.sorcar.package_registry.entry_manifest`): only
    the entry says where its skills are, or which MCP servers it has.
    Written before the plugin is read, the entry is checked, and
    counted in what a review is about, as the plugin's own files are.

    Args:
        folder: The unpacked plugin.
        repo: The repository, ``ref`` the version and ``path`` the
            folder it was unpacked from, ``name`` the name of its row.
    """
    if any(os.path.lexists(folder / manifest) for manifest in _PLUGIN_MANIFESTS):
        return
    entry = package_registry.entry_manifest(repo, ref, path, name)
    if entry:
        (folder / _PLUGIN_MANIFESTS[1]).write_text(json.dumps(entry), encoding="utf-8")


def _install(
    kind: str, package: str, key: str, repo: str, ref: str, path: str, name: str, force: bool,
) -> dict[str, Any]:
    """Download, check and install one package; see :func:`install_reply`.

    Raises:
        OSError: The packages folder cannot be written, or a package
            of the name appeared in it while this one was checked.
    """
    directory = packages_dir(kind)
    taken = "The {} {} is already installed."
    if os.path.lexists(directory / name):
        return _reply(kind, package, "error", name, taken.format(kind, name), [])
    directory.mkdir(parents=True, exist_ok=True)
    # Cleanup errors ignored: a leftover must not turn an install into a failure.
    with tempfile.TemporaryDirectory(
        dir=directory, prefix=".installing-", ignore_cleanup_errors=True,
    ) as staging:
        try:
            folder, left_out = package_registry.fetch_package(repo, ref, path, Path(staging), kind)
            left_out += _without_reserved(folder)
            if kind == "plugin":
                _take_entry(folder, repo, ref, path, name)
            staged = load_package(kind, folder, name)
            name = staged.name  # its own, which the row's may not be
            if os.path.lexists(directory / name):
                return _reply(kind, package, "error", name, taken.format(kind, name), [])
            files = _staged_files(folder)
            digest = _digest(files)
            findings = _reviewed(key, digest, force)
            approved = findings is not None
            if findings is None:
                findings = _most_severe(check_package(staged, files, left_out))
        except (RegistryError, PackageError, CheckError) as error:
            return _reply(kind, package, "error", name, str(error), [])
        status, message = _refusal(key, name, digest, force, approved, findings)
        if not status:
            record = {"repo": repo, "ref": ref, "path": path}
            (folder / INSTALL_RECORD).write_text(json.dumps(record), encoding="utf-8")
            # Fails when a file or a folder with files took the name
            # while the check ran; an empty folder is replaced, and
            # nothing is lost with it.
            os.rename(folder, directory / name)
            status, message = "installed", _installed(name, approved)
    return _reply(kind, package, status, name, message, findings)


def install_reply(
    kind: str, package: str, repo: str, ref: str, path: str, name: str, force: bool,
) -> dict[str, Any]:
    """Install the package of one search row; return the ``packageInstall`` event.

    The folder *path* of the repository *repo* is unpacked into a
    staging folder beside the installed packages, read as a package and
    checked; when the check allows it, it is renamed to the package's
    own name.  The MCP servers of a package are findings of the check,
    so a package that has one is installed only with *force*.

    Args:
        kind: ``"extension"`` or ``"plugin"``.
        package: The row's ``id``, returned as the reply's ``id``.
        repo: The row's GitHub repository, ``owner/repo``.
        ref: The row's commit, tag or branch, ``""`` for the default branch.
        path: The row's folder in the repository, ``""`` for its root.
        name: The row's name: the name of a plugin whose manifest
            gives none.
        force: Install what the last ``review`` reply about this row
            was about: files that changed since are checked first.

    Returns:
        ``{"type": "packageInstall", "kind", "id", "status", "name",
        "message", "findings"}``.  ``status`` is ``installed``,
        ``review`` (nothing was installed; a ``force`` request installs
        it), ``blocked`` (never installed) or ``error`` (unknown kind,
        row or repository, a repository that is no package of the
        kind, a name that is installed already, a busy installer, a
        check that could not run); ``name`` is the package's own once
        it was read; ``findings`` the at most :data:`_MAX_FINDINGS`
        most severe ones.
    """
    if kind not in KINDS:
        return _reply(kind, package, "error", "", _NOT_A_KIND, [])
    if not (NAME_RE.fullmatch(name) and package_registry.placed(repo, ref, path)):
        message = (
            "Not a package in a GitHub repository (a repository, a version of it, a folder in it "
            "and a name)."
        )
        return _reply(kind, package, "error", "", message, [])
    # The kind and the place, not the id: what was reviewed as a plugin
    # of one repository is not approved as anything else.
    key = f"{kind}:{repo.lower()}:{ref}:{path}:{name}"
    busy = _begin(key, name)
    if busy:
        return _reply(kind, package, "error", name, busy, [])
    try:
        reply = _install(kind, package, key, repo, ref, path, name, force)
    # Whatever fails (a packages folder that cannot be written, a bug
    # in a check), nothing was installed and the page is told so.
    except Exception as error:  # noqa: BLE001
        logger.warning("%s install %s failed", kind, key, exc_info=True)
        message = f"The {kind} could not be installed ({error})."
        reply = _reply(kind, package, "error", name, message, [])
    finally:
        _end(key)
    logger.info("%s install %s: %s (%s)", kind, key, reply["status"], reply["message"])
    return reply


def delete_reply(kind: str, name: str) -> dict[str, Any]:
    """Delete an installed package; return the ``packageDelete`` event.

    Args:
        kind: ``"extension"`` or ``"plugin"``.
        name: The package's name, as its row of :func:`packages_reply` has it.

    Returns:
        ``{"type": "packageDelete", "kind", "name", "ok", "message"}``:
        ``ok`` when the package's folder was removed (a symbolic link
        is unlinked, what it names is left alone), else ``message``
        says why not: another *kind*, no installed package of the
        name, or a folder that could not be removed.
    """
    ok = False
    if kind not in KINDS:
        message = _NOT_A_KIND
    elif not NAME_RE.fullmatch(name) or name not in {
        package.name for package in installed_packages(kind)
    }:
        message = f"There is no {kind} named {_one_line(name, 80)} to delete."
    else:
        try:
            _remove(packages_dir(kind) / name)
            ok, message = True, f"Deleted the {kind} {name}."
        except OSError as error:
            message = f"The {kind} {name} could not be deleted ({error})."
    logger.info("%s delete %s: %s", kind, _one_line(name, 80), message)
    return {"type": "packageDelete", "kind": kind, "name": name, "ok": ok, "message": message}

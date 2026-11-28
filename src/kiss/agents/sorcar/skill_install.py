# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The four replies of the right sidebar's Skills tab.

``skills`` lists what the agent can use (:func:`skills_reply`),
``skillSearch`` what the skills.sh registry offers
(:func:`search_reply`), ``skillInstall`` reports an install
(:func:`install_reply`): the skill is downloaded into a staging
directory beside the user's skills, checked there
(:mod:`kiss.agents.sorcar.skill_check`) and renamed into place only
when the check allows it; ``skillDelete`` reports the removal of a
skill of the user's or of the project (:func:`delete_reply`).  Each
function blocks on the network, on a model call or on the disk, so the
server runs it in a thread.

The bookkeeping of an install (which installs run, what the user was
asked to review) is shared with the installs of extensions and plugins
(:mod:`kiss.agents.sorcar.package_install`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import skill_check, skill_registry
from kiss.agents.sorcar.skill_rules import Finding
from kiss.agents.sorcar.skills import (
    Skill,
    _parse_skill_file,
    agents_user_skills_dir,
    claude_user_skills_dir,
    discover_skills,
    user_skills_dir,
)

logger = logging.getLogger(__name__)

# The installs that are running, of skills (by name) and of extensions
# and plugins: two installs of one thing must not both download, pay
# for a check and race for the directory.  Each install holds a thread
# of the server for a minute or more, so only a few run at once.
_MAX_INSTALLS = 4
_installing: set[str] = set()
_installing_lock = threading.Lock()
# What the last ``review`` reply said about a skill id (or about a
# package): the digest of the files it was about, and its findings.
# ``force`` installs those files and no others, because a repository
# can change between the review and the user's answer to it.
_MAX_REVIEWS = 64
_reviews: dict[str, tuple[str, list[Finding]]] = {}


def _skill_name(skill: Skill) -> str:
    """Sort key of :func:`skills_reply`."""
    return skill.name


def _discover(work_dir: str) -> dict[str, Skill]:
    """Return every skill the agent can use in *work_dir*, by name.

    Raises:
        OSError, ValueError: *work_dir* is a path the file system
            refuses: over-long, or with a NUL in it.
    """
    # Windows resolves a path with a NUL in it without complaint.
    if "\x00" in work_dir:
        raise ValueError("embedded null character in the path of the work folder")
    return discover_skills(work_dir)


def _skills_dirs(work_dir: str) -> dict[str, Path]:
    """Return the skills directory of each source whose skills the user may delete.

    The user's own and those of the project in *work_dir*; not the
    skills that come with Sorcar, an extension or a plugin.
    """
    project = Path(work_dir)
    return {
        "claude-user": claude_user_skills_dir(),
        "agents-user": agents_user_skills_dir(),
        "user": user_skills_dir(),
        "claude-project": project / ".claude" / "skills",
        "agents-project": project / ".agents" / "skills",
        "project": project / ".kiss" / "skills",
    }


def _deletable(skill: Skill, directories: dict[str, Path]) -> bool:
    """Return whether *skill* is a folder directly inside the skills directory of its source."""
    directory = directories.get(skill.source)
    return directory is not None and skill.directory == directory / skill.name


def _shown(path: Path) -> str:
    """Return *path* as a row shows it: the user's home directory written ``~``."""
    home = Path.home()
    return str(Path("~") / path.relative_to(home)) if path.is_relative_to(home) else str(path)


def _remove(folder: Path) -> None:
    """Delete *folder* and what is in it; a symbolic link is unlinked, never followed.

    Raises:
        OSError: It could not be deleted.
    """
    if folder.is_symlink():
        folder.unlink()
    else:
        shutil.rmtree(folder)


def skills_reply(work_dir: str) -> dict[str, Any]:
    """Return the ``skills`` event: every skill the agent can use in *work_dir*.

    Args:
        work_dir: The folder whose project skills are included.

    Returns:
        ``{"type": "skills", "skills": [{"name", "description",
        "source", "deletable", "location"}, ...], "error": ""}``,
        sorted by name: ``deletable`` says whether
        :func:`delete_reply` deletes the skill, ``location`` is its
        folder with the user's home directory written ``~``.  No rows
        and the ``error`` sentence when *work_dir* is no usable path.
    """
    try:
        skills = sorted(_discover(work_dir).values(), key=_skill_name)
    except (OSError, ValueError):
        message = "The skills could not be listed: the path of the work folder is not usable."
        return {"type": "skills", "skills": [], "error": message}
    directories = _skills_dirs(work_dir)
    rows = [
        {
            "name": skill.name, "description": skill.description, "source": skill.source,
            "deletable": _deletable(skill, directories), "location": _shown(skill.directory),
        }
        for skill in skills
    ]
    return {"type": "skills", "skills": rows, "error": ""}


def delete_reply(name: str, source: str, work_dir: str) -> dict[str, Any]:
    """Delete a skill of the user's or of the project; return the ``skillDelete`` event.

    Args:
        name: The skill's name.
        source: The source its row of :func:`skills_reply` names.  Of
            two skills of one name the agent uses one, and only that
            one is deleted.
        work_dir: The folder whose project skills are included.

    Returns:
        ``{"type": "skillDelete", "name", "source", "ok",
        "message"}``: ``ok`` when the skill's folder was removed (a
        symbolic link is unlinked, what it names is left alone), else
        ``message`` says why not: no such skill, a skill that comes
        with Sorcar, an extension or a plugin, a folder that could not
        be removed, or a *work_dir* that is no usable path.
    """
    ok = False
    shown = skill_check._one_line(name, 80)  # a name that is no skill's may be any text
    try:
        skill = _discover(work_dir).get(name)
        if skill is None or skill.source != source:
            message = f"There is no skill named {shown} to delete."
        elif not _deletable(skill, _skills_dirs(work_dir)):
            message = (
                f"The skill {shown} cannot be deleted: it comes with Sorcar, an extension or a "
                "plugin."
            )
        else:
            _remove(skill.directory)
            ok, message = True, f"Deleted the skill {shown}."
    except (OSError, ValueError) as error:
        message = f"The skill {shown} could not be deleted ({error})."
    logger.info("skill delete %s (%s): %s", shown, skill_check._one_line(source, 80), message)
    return {"type": "skillDelete", "name": name, "source": source, "ok": ok, "message": message}


def search_reply(query: str, work_dir: str) -> dict[str, Any]:
    """Return the ``skillSearch`` event: the registry's skills for *query*.

    Args:
        query: What the user typed; fewer than two characters ask for
            the registry's most installed skills.
        work_dir: The folder whose skills count as installed.

    Returns:
        ``{"type": "skillSearch", "query", "results", "error"}``: the
        rows of :func:`~kiss.agents.sorcar.skill_registry.search`, each
        with ``installed`` (a skill of that name is available already),
        or no rows and the ``error`` sentence of the registry or of
        :func:`skills_reply`.
    """
    listed = skills_reply(work_dir)
    error = listed["error"]
    rows: list[dict[str, Any]] = []
    if not error:
        try:
            rows = skill_registry.search(query)
        except skill_registry.RegistryError as failure:
            error = str(failure)
    available = {row["name"] for row in listed["skills"]}
    for row in rows:
        row["installed"] = row["name"] in available
    return {"type": "skillSearch", "query": query, "results": rows, "error": error}


def _reply(
    skill: str, status: str, name: str, message: str, findings: list[Finding],
) -> dict[str, Any]:
    """Return the ``skillInstall`` event."""
    return {
        "type": "skillInstall", "id": skill, "status": status, "name": name, "message": message,
        "findings": [dataclasses.asdict(finding) for finding in findings],
    }


def _staged_files(folder: Path) -> dict[str, bytes]:
    """Return the files of the unpacked skill in *folder*: path relative to it -> content."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def _digest(files: dict[str, bytes]) -> str:
    """Return a digest of the names and contents of *files*."""
    digest = hashlib.sha256()
    for name, data in files.items():
        digest.update(f"{len(name.encode())} {len(data)} ".encode() + name.encode() + data)
    return digest.hexdigest()


def _remember_review(skill: str, digest: str, findings: list[Finding]) -> None:
    """Keep what a ``review`` reply said about *skill* for the ``force`` that may answer it."""
    with _installing_lock:
        _reviews.pop(skill, None)
        _reviews[skill] = (digest, findings)
        if len(_reviews) > _MAX_REVIEWS:
            del _reviews[next(iter(_reviews))]  # the oldest


def _begin(key: str, name: str) -> str:
    """Count the install *key* of *name* in; return why it may not run, ``""`` when it may.

    An install that may run is counted out again by :func:`_end`.
    """
    with _installing_lock:
        if key in _installing:
            return f"{name} is already being installed."
        if len(_installing) >= _MAX_INSTALLS:
            return f"{_MAX_INSTALLS} installs are running; try again when one has finished."
        _installing.add(key)
    return ""


def _end(key: str) -> None:
    """Count the install *key* out."""
    with _installing_lock:
        _installing.discard(key)


def _reviewed(key: str, digest: str, force: bool) -> list[Finding] | None:
    """Return the findings of the review that *force* answers, ``None`` when it answers none.

    ``force`` answers the last ``review`` reply about *key*: the files
    that reply was about (*digest*) are installed as they were checked,
    any others are checked first.
    """
    review = _reviews.get(key)
    return review[1] if force and review and review[0] == digest else None


def _refusal(
    key: str, name: str, digest: str, force: bool, approved: bool, findings: list[Finding],
) -> tuple[str, str]:
    """Return the status and the message of the reply when *findings* keep *name* out.

    Args:
        key: What a review of the files is remembered under.
        name: What the message calls them.
        digest: The digest of the files.
        force: The user answered a ``review`` reply.
        approved: That reply was about these files (:func:`_reviewed`).
        findings: What the check found, or what that reply had found.

    Returns:
        ``("blocked", message)``, ``("review", message)`` (the review
        is then remembered for the ``force`` that may answer it), or
        ``("", "")`` when the findings allow the install.
    """
    status = skill_check.verdict(findings)
    if status == "blocked":
        return status, f"{name} was not installed: the security check found a serious problem."
    if status == "review" and not approved:
        changed = force and key in _reviews
        _remember_review(key, digest, findings)
        return status, (
            f"{name} was not installed: it changed after your review, and the security check "
            "found something to review again."
            if changed else
            f"{name} was not installed: the security check found something to review."
        )
    return "", ""


def _installed(name: str, approved: bool) -> str:
    """Return the message of the reply that says *name* was installed."""
    if approved:
        return f"Installed {name} after your review of the findings."
    return f"Installed {name}: the security check passed."


def _install(skill: str, source: str, name: str, force: bool, work_dir: str) -> dict[str, Any]:
    """Install the skill *name* of repository *source* (the body of :func:`install_reply`)."""
    listed = skills_reply(work_dir)
    if listed["error"]:
        return _reply(skill, "error", name, listed["error"], [])
    dest = user_skills_dir() / name
    # A name the agent already has, from any source, is what a search
    # row calls installed: the new skill would replace it unasked.
    if os.path.lexists(dest) or any(row["name"] == name for row in listed["skills"]):
        return _reply(skill, "error", name, f"A skill named {name} is already installed.", [])
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Cleanup errors ignored: a leftover must not turn an install into a failure.
    with tempfile.TemporaryDirectory(
        dir=dest.parent, prefix=".installing-", ignore_cleanup_errors=True,
    ) as staging:
        try:
            folder = skill_registry.fetch_skill(source, name, Path(staging))
            files = _staged_files(folder)
            digest = _digest(files)
            findings = _reviewed(skill, digest, force)
            approved = findings is not None
            if findings is None:
                findings = skill_check.check_skill(skill, files)
        except (skill_registry.RegistryError, skill_check.CheckError) as error:
            return _reply(skill, "error", name, str(error), [])
        status, message = _refusal(skill, name, digest, force, approved, findings)
        # Only now, after the rules bounded its frontmatter, is SKILL.md
        # parsed: a skill that discovery would skip is not installed.
        if not status and _parse_skill_file(folder / "SKILL.md", name, "user") is None:
            status = "error"
            message = "The skill's SKILL.md cannot be read or has no description."
        if not status:
            # Fails when a file or a directory with files took the name
            # while the check ran; an empty directory is replaced, and
            # nothing is lost with it.
            os.rename(folder, dest)
            status, message = "installed", _installed(name, approved)
    return _reply(skill, status, name, message, findings)


def install_reply(skill: str, force: bool, work_dir: str) -> dict[str, Any]:
    """Fetch, check and install a registry skill; return the ``skillInstall`` event.

    The skill's folder is unpacked from its GitHub repository into a
    staging directory inside the user's skills directory (same file
    system, never seen by skill discovery), checked there, and renamed
    to ``<user skills>/<name>`` only when the check allows it; the
    staging directory is removed whatever happens.

    Args:
        skill: The registry id, ``owner/repo/skill``.
        force: The user's answer to a ``review`` reply: install the
            files that reply was about, without a second check.  Files
            that changed since, or that no ``review`` reply of this
            process was about, are checked as without *force*.  A
            ``blocked`` skill is never installed.
        work_dir: The folder whose project skills count as installed.

    Returns:
        ``{"type": "skillInstall", "id", "status", "name", "message",
        "findings"}``: ``status`` is ``installed``, ``review`` (medium
        findings; nothing installed), ``blocked`` (high or critical
        findings) or ``error`` (not a GitHub skill id, a name the
        agent already has or that is being installed, too many
        installs at once, a failed download, a skills directory that
        cannot be written, the check could not run, a ``SKILL.md`` the
        agent could not load); ``findings`` are the check's, the most
        severe first.
    """
    parsed = skill_registry.parse_skill_id(skill)
    if parsed is None:
        return _reply(
            skill, "error", "", "Not the id of a skill in a GitHub repository (owner/repo/skill).",
            [],
        )
    source, name = parsed
    busy = _begin(name, name)
    if busy:
        return _reply(skill, "error", name, busy, [])
    try:
        reply = _install(skill, source, name, force, work_dir)
    # Whatever fails (a skills directory that cannot be written, a bug
    # in a check), nothing was installed and the page is told so.
    except Exception as error:  # noqa: BLE001
        logger.warning("skill install %s failed", skill, exc_info=True)
        reply = _reply(skill, "error", name, f"The skill could not be installed ({error}).", [])
    finally:
        _end(name)
    logger.info("skill install %s: %s (%s)", skill, reply["status"], reply["message"])
    return reply

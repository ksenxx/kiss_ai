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
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import skill_check, skill_registry
from kiss.agents.sorcar.skill_rules import Finding
from kiss.agents.sorcar.skills import (
    Skill,
    _parse_skill_file,
    discover_skills,
    skill_dirs,
    user_skill_refusal,
    user_skills_dir,
)
from kiss.core.file_lock import exclusive_file_lock

logger = logging.getLogger(__name__)

# The installs that are running, of skills (by name) and of extensions
# and plugins: two installs of one thing must not both download, pay
# for a check and race for the directory.  Each install holds a thread
# of the server for a minute or more, so only a few run at once.
_MAX_INSTALLS = 4
_installing: set[str] = set()
_installing_lock = threading.Lock()
# What the last ``review`` reply said about a skill id (or about a
# package): the digest of the files it was about, its findings and
# the reply's ``review``, which names the three together
# (:func:`_review_id`).  The user's answer names that review and
# installs those files and no others: a repository can change between
# the review and the answer to it, and what a later check found, for
# another page, is not what this user answered unless it found the
# same.  A check that finds a serious problem leaves none.
_MAX_REVIEWS = 64
_reviews: dict[str, tuple[str, list[Finding], str]] = {}
# How long an install about to put its skill in place waits for
# another change of the skills.
_CHANGE_LOCK_SECONDS = 30.0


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


def _changing(wait: bool) -> AbstractContextManager[bool]:
    """Return the lock that whoever changes which skills there are holds meanwhile.

    A delete holds it from looking its skill up to removing it, an
    install from its last look at the names in use to putting its
    skill in place, in whichever process: a delete removes the folder
    it found and not one installed under the name since, and an
    install does not put its skill beside one that took the name
    while it was checked.

    Args:
        wait: Whether to wait for another change that holds the lock,
            for :data:`_CHANGE_LOCK_SECONDS` at most (``OSError``
            after that).  An install does: it only adds, and looks at
            what is there once it holds the lock.  A delete does not:
            what it found after the wait could be a skill installed
            since it was asked for, which nobody asked it to remove.

    Returns:
        The lock; its block gets whether it holds it, ``False`` only
        without *wait*.
    """
    return exclusive_file_lock(
        Path(f"{user_skills_dir()}.lock"), blocking=wait, timeout=_CHANGE_LOCK_SECONDS,
    )


def _deletable(skill: Skill, directories: dict[str, Path]) -> bool:
    """Return whether *skill* is a folder directly inside the skills directory of its source.

    One of *directories* (:func:`~kiss.agents.sorcar.skills.skill_dirs`):
    the user's own and the project's, not the skills that come with
    Sorcar, an extension or a plugin.
    """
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
        directories = skill_dirs(work_dir)
    except (OSError, ValueError):
        message = "The skills could not be listed: the path of the work folder is not usable."
        return {"type": "skills", "skills": [], "error": message}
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
        be removed, a *work_dir* that is no usable path, or another
        delete or an install that is changing the skills right now.
        The skill is looked up and removed with no other delete and no
        install putting a skill in place in between
        (:func:`_changing`): the folder that goes is the one that was
        found.
    """
    ok = False
    shown = skill_check._one_line(name, 80)  # a name that is no skill's may be any text
    try:
        with _changing(wait=False) as alone:
            skill = _discover(work_dir).get(name) if alone else None
            if not alone:
                message = (
                    f"The skill {shown} was not deleted: the skills are being changed. Try again."
                )
            elif skill is None or skill.source != source:
                message = f"There is no skill named {shown} to delete."
            elif not _deletable(skill, skill_dirs(work_dir)):
                message = (
                    f"The skill {shown} cannot be deleted: it comes with Sorcar, an extension "
                    "or a plugin."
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
        with ``installed`` (a skill of that name is available once
        the registry has answered), or no rows and the ``error``
        sentence of the registry or of :func:`skills_reply`.
    """
    error = skills_reply(work_dir)["error"]
    rows: list[dict[str, Any]] = []
    if not error:
        try:
            rows = skill_registry.search(query)
        except skill_registry.RegistryError as failure:
            error = str(failure)
    if rows:
        # Listed anew: the registry may take a while to answer, and a skill
        # deleted or installed meanwhile is not what the rows are shown beside.
        available = {row["name"] for row in skills_reply(work_dir)["skills"]}
        for row in rows:
            row["installed"] = row["name"] in available
    return {"type": "skillSearch", "query": query, "results": rows, "error": error}


def _reply(
    skill: str, status: str, name: str, message: str, findings: list[Finding], review: str = "",
) -> dict[str, Any]:
    """Return the ``skillInstall`` event; a ``review`` one names itself (:func:`_refusal`)."""
    return {
        "type": "skillInstall", "id": skill, "status": status, "name": name, "message": message,
        "findings": [dataclasses.asdict(finding) for finding in findings],
        **({"review": review} if status == "review" else {}),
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


def _review_id(key: str, digest: str, findings: list[Finding]) -> str:
    """Return the ``review`` of a ``review`` reply about *key*: its files (*digest*) and *findings*.

    Two checks of the same files need not find the same, so the files
    alone do not say which review a user answers; and the same files
    with the same findings are another review as another kind of
    package (*key* says which), which the answer to this one is not for.
    """
    review = hashlib.sha256(f"{len(key.encode())} {key} {digest}".encode())
    for finding in findings:
        review.update(repr(dataclasses.astuple(finding)).encode())
    return review.hexdigest()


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


def _reviewed(key: str, digest: str, review: str) -> list[Finding] | None:
    """Return the findings of the review that the user answered, ``None`` when it answered none.

    *review* is the ``review`` of the reply the user answered (``""``
    for a request that answers none).  It counts when it is the last
    ``review`` reply about *key* and that one was about the files at
    hand (*digest*): those files are installed as they were checked.
    Any others, and the files of a review that a later check replaced,
    are checked first.
    """
    with _installing_lock:
        remembered = _reviews.get(key)
    if remembered and remembered[0] == digest and review == remembered[2]:
        return remembered[1]
    return None


def _refusal(
    key: str, name: str, digest: str, review: str, approved: bool, findings: list[Finding],
) -> tuple[str, str, str]:
    """Return the status, message and ``review`` of the reply when *findings* keep *name* out.

    Args:
        key: What a review of the files is remembered under.
        name: What the message calls them.
        digest: The digest of the files.
        review: The ``review`` of the reply the user answered, ``""``
            for none.
        approved: That reply was about these files (:func:`_reviewed`).
        findings: What the check found, or what that reply had found.

    Returns:
        ``("blocked", message, "")``, ``("review", message, review)``
        (the review is then remembered for the answer that may follow
        it), or ``("", "", "")`` when the findings allow the install.
        A check that ran replaces what was remembered about *key*,
        whatever it found: the answer to an earlier review that found
        something else is checked again.
    """
    if approved:
        return "", "", ""
    status = skill_check.verdict(findings)
    asked = _review_id(key, digest, findings) if status == "review" else ""
    with _installing_lock:
        replaced = _reviews.pop(key, None)
        if asked:
            _reviews[key] = (digest, findings, asked)
            if len(_reviews) > _MAX_REVIEWS:
                del _reviews[next(iter(_reviews))]  # the oldest
    if status == "blocked":
        return status, f"{name} was not installed: the security check found a serious problem.", ""
    if not asked:
        return "", "", ""
    if not review or replaced is None:
        message = f"{name} was not installed: the security check found something to review."
    else:
        what = "changed" if replaced[0] != digest else "was checked again"
        message = (
            f"{name} was not installed: it {what} after your review, and the security check "
            "found something to review again."
        )
    return status, message, asked


def _installed(name: str, approved: bool) -> str:
    """Return the message of the reply that says *name* was installed."""
    if approved:
        return f"Installed {name} after your review of the findings."
    return f"Installed {name}: the security check passed."


def _not_loaded(name: str) -> str:
    """Return why the skill *name* is not installed where the agent would not load it, else ``""``.

    The user's skills folder, or a link in the skill's place, is where
    another user of this machine can write
    (:func:`~kiss.agents.sorcar.skills.user_skill_refusal`): the agent
    is given no skill from there, and a skill staged there could be
    changed after its check.
    """
    refusal = user_skill_refusal(name)
    return f"{name} was not installed. {refusal}" if refusal else ""


def _install(skill: str, source: str, name: str, review: str, work_dir: str) -> dict[str, Any]:
    """Install the skill *name* of repository *source* (the body of :func:`install_reply`)."""
    listed = skills_reply(work_dir)
    if listed["error"]:
        return _reply(skill, "error", name, listed["error"], [])
    # Asked before anything is fetched or made there, and before the name
    # is looked for: a link that is not followed is no skill of that name.
    refused = _not_loaded(name)
    if refused:
        return _reply(skill, "error", name, refused, [])
    dest = user_skills_dir() / name
    # A name the agent already has, from any source, is what a search
    # row calls installed: the new skill would replace it unasked.
    taken = f"A skill named {name} is already installed."
    if os.path.lexists(dest) or any(row["name"] == name for row in listed["skills"]):
        return _reply(skill, "error", name, taken, [])
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Cleanup errors ignored: a leftover must not turn an install into a failure.
    with tempfile.TemporaryDirectory(
        dir=dest.parent, prefix=".installing-", ignore_cleanup_errors=True,
    ) as staging:
        try:
            folder = skill_registry.fetch_skill(source, name, Path(staging))
            files = _staged_files(folder)
            digest = _digest(files)
            findings = _reviewed(skill, digest, review)
            approved = findings is not None
            if findings is None:
                findings = skill_check.check_skill(skill, files)
        except (skill_registry.RegistryError, skill_check.CheckError) as error:
            return _reply(skill, "error", name, str(error), [])
        status, message, asked = _refusal(skill, name, digest, review, approved, findings)
        # Only now, after the rules bounded its frontmatter, is SKILL.md
        # parsed: a skill that discovery would skip is not installed.
        if not status and _parse_skill_file(folder / "SKILL.md", name, "user") is None:
            status = "error"
            message = "The skill's SKILL.md cannot be read or has no description."
        if not status:
            with _changing(wait=True):
                # The check took a while: the folder may have been handed to
                # another user since, and a skill that got the name from
                # another source since would be replaced unasked, or hide
                # the new one.
                refused = _not_loaded(name)
                if refused:
                    status, message = "error", refused
                elif name in _discover(work_dir):
                    status, message = "error", taken
                else:
                    # Fails when a file or a directory with files took the name
                    # while the check ran; an empty directory is replaced, and
                    # nothing is lost with it.
                    os.rename(folder, dest)
                    status, message = "installed", _installed(name, approved)
    return _reply(skill, status, name, message, findings, asked)


def install_reply(skill: str, review: str, work_dir: str) -> dict[str, Any]:
    """Fetch, check and install a registry skill; return the ``skillInstall`` event.

    The skill's folder is unpacked from its GitHub repository into a
    staging directory inside the user's skills directory (same file
    system, never seen by skill discovery), checked there, and renamed
    to ``<user skills>/<name>`` only when the check allows it; the
    staging directory is removed whatever happens.  Where another user
    of this machine can write that directory, or where a link in the
    skill's place leads, the agent loads no skill: nothing is fetched
    or put there, and the reply says what the loader says of the place
    (:func:`_not_loaded`, asked first and once more as the skill is
    put in place).

    Args:
        skill: The registry id, ``owner/repo/skill``.
        review: The user's answer to a ``review`` reply, that reply's
            ``review``: install the files it was about, without a
            second check.  ``""`` answers none.  Files that changed
            since, or that the last ``review`` reply of this process
            about the skill was not about (another page was shown a
            later one), are checked as without an answer.  A
            ``blocked`` skill is never installed.
        work_dir: The folder whose project skills count as installed.

    Returns:
        ``{"type": "skillInstall", "id", "status", "name", "message",
        "findings"}``: ``status`` is ``installed``, ``review`` (medium
        findings; nothing installed), ``blocked`` (high or critical
        findings) or ``error`` (not a GitHub skill id, a name the
        agent already has or that is being installed, too many
        installs at once, a failed download, a skills directory that
        cannot be written or that another user can write, the check
        could not run, a ``SKILL.md`` the agent could not load);
        ``findings`` are the check's, the most
        severe first.  A ``review`` reply also has ``review``, which
        names the files it is about for the request that answers it.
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
        reply = _install(skill, source, name, review, work_dir)
    # Whatever fails (a skills directory that cannot be written, a bug
    # in a check), nothing was installed and the page is told so.
    except Exception as error:  # noqa: BLE001
        logger.warning("skill install %s failed", skill, exc_info=True)
        reply = _reply(skill, "error", name, f"The skill could not be installed ({error}).", [])
    finally:
        _end(name)
    logger.info("skill install %s: %s (%s)", skill, reply["status"], reply["message"])
    return reply

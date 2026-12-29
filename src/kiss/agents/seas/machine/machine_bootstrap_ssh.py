# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``machine_bootstrap_ssh``: get this machine's public key onto a machine that refuses its login.

``machine_add user@host`` fails with ``Permission denied (publickey)``
when the account there does not hold this machine's public key.  A
machine that can already log in there can add it, and the registered
SSH machines are the ones this machine can ask: the tool logs in to
one after the other and tries the login to the target from there,
until one can.  Told to (``confirm``), it appends the key to the
target's ``~/.ssh/authorized_keys`` through that one, the way
``ssh-copy-id`` does, and then tries its own login again.

The logins are made one at a time on the thread that runs the tool: a
Stop ends the one under way
(:func:`kiss.core.processes.run_process_group`) and no pool of workers
is left waiting.

The login a registered machine makes uses that machine's own ssh
configuration and keys, or the file its ``$KISS_SSH_CONFIG`` names, as
:func:`kiss.agents.sorcar.machines.ssh_command` does here, and accepts
an unknown host key on first use, as that does; unlike that it notes
the key nowhere, so a look writes nothing on the registered machine
either.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit

from kiss.agents.seas.machine.machine_remote import reason, run_script
from kiss.agents.sorcar.machines import Machine, MachineError, load_machines, normalize_ssh

HOP_SECONDS = 45.0
"""Seconds a login made through a registered machine may take: two connections and the command."""

_PREFERRED = ("id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub")
"""The public key files tried first, in this order; the other ``id_*.pub`` follow by name."""
_PUBLIC_KEY = re.compile(r"([a-z0-9@.-]+) (AAAA[A-Za-z0-9+/=]+)(?: (.*))?")
"""A public key line: its type, its base64 value (which begins ``AAAA``) and a comment."""
_LOGIN = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9._-]*@)?[A-Za-z0-9][A-Za-z0-9._:-]*")
"""A login that is safe as a word of another machine's shell command."""

NO_KEY = (
    "Nothing done: this machine has no public key (~/.ssh/id_*.pub). Ask the user to make one "
    "with `ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519`, then call this tool again."
)

INSTALL_KEY = """\
key="%KEY%"
cd || exit 1
umask 077
f=.ssh/authorized_keys
if grep -v "^[[:space:]]*#" "$f" 2>/dev/null | grep -qF -- "${key% *}"; then
  echo present
else
  mkdir -p .ssh || exit 1
  if [ -f "$f" ]; then cp -p "$f" "$f.bak-$(date +%Y%m%d%H%M%S)" || exit 1; fi
  if [ -z "$(tail -c 1 "$f" 2>/dev/null)" ]; then printf "%s\\n" "$key" >> "$f" || exit 1
  else printf "\\n%s\\n" "$key" >> "$f" || exit 1; fi
  if type restorecon >/dev/null 2>&1; then restorecon -F .ssh "$f"; fi
  echo installed
fi
if grep -q "Google Compute Engine" /sys/class/dmi/id/product_name 2>/dev/null; then
  m=http://metadata.google.internal/computeMetadata/v1
  n=$(curl -sf -m 3 -H "Metadata-Flavor: Google" $m/instance/name 2>/dev/null)
  z=$(curl -sf -m 3 -H "Metadata-Flavor: Google" $m/instance/zone 2>/dev/null)
  q=$(curl -sf -m 3 -H "Metadata-Flavor: Google" $m/project/project-id 2>/dev/null)
  echo "google|$n|${z##*/}|$q"
fi
"""
"""The script the target's ``sh`` reads from its standard input; ``%KEY%`` is the key line.

What ``ssh-copy-id`` runs there (``umask 077``, ``mkdir -p``, a newline
after a last line that lacks one, ``restorecon`` under SELinux), plus:
a key whose type and value are in a line of the file that is no comment
is not added again (``present``), a file that is changed is copied first
(``authorized_keys.bak-<date>``), and the key goes in with one write,
the newline a last line lacks included.  A last line ``google|name|zone|project``
says that the machine is a Google Compute Engine VM (its DMI product
name, which every account can read) and what its metadata server calls
it; a part it does not tell is empty.
"""
_GOOGLE_LINE = re.compile(r"^google\|([^|\n]*)\|([^|\n]*)\|([^|\n]*)$", re.MULTILINE)
"""That last line of :data:`INSTALL_KEY`: the instance's name, its zone and its project."""
_GOOGLE_NAME = re.compile(r"[a-z0-9][a-z0-9.:-]*")
"""A name as Google gives them to instances, zones and projects: safe in a command line."""

MANUAL = (
    "Nothing was changed: no registered machine can install the key. Ask the user to run this "
    "on {ssh}, from a machine or console that can log in there, then call machine_add again:\n"
    "  umask 077; mkdir -p ~/.ssh && echo '{key}' >> ~/.ssh/authorized_keys\n"
    "(A Google Compute Engine VM takes the key in its instance metadata instead: its guest "
    "agent can overwrite that file.)"
)

GOOGLE = (
    "\n{ssh} is a Google Compute Engine VM. Its guest agent keeps ~/.ssh/authorized_keys in "
    "step with the ssh-keys of the instance and project metadata and can overwrite or delete "
    "the file, so this key may disappear. Unless the VM uses OS Login, the user should add it "
    "to the metadata too, where gcloud is signed in:\n"
    "  gcloud compute instances add-metadata {name} --zone={zone} --project={project} "
    "--metadata-from-file ssh-keys=KEYS_FILE\n"
    "KEYS_FILE must hold every ssh-keys line the instance has now (the upload replaces them "
    "all; `gcloud compute instances describe {name} --zone={zone} --project={project}` shows "
    "them) and this line:\n"
    "  {user}:{key}"
)


def machine_bootstrap_ssh(address: str, confirm: bool = False) -> str:
    """Find out why this machine cannot log in to an SSH machine; install its key when told to.

    For a ``machine_add`` that failed with ``Permission denied
    (publickey)``.  Without *confirm* nothing on the other machine is
    changed: the result names this machine's public key and the first
    registered machine that can log in to the address.

    Args:
        address: The login that was refused, ``user@host`` or ``user@host:port``.
        confirm: True, only after the user agreed, adds this machine's
            public key to ``~/.ssh/authorized_keys`` of the address
            through that registered machine
            (the file it changes is copied first, a key that is there is
            not added again) and tries this machine's login again.

    Returns:
        What was found and done, and what to do next: call ``machine_add``
        again, ask the user for the confirmation, or give the user the
        command to run on the machine when no registered machine can log
        in.  For a Google Compute Engine VM also the ``gcloud`` command
        that puts the key into its metadata.
    """
    try:
        ssh = normalize_ssh(address)
        probe = _nested(ssh, "true")
        direct = run_script(ssh, "true")
    except MachineError as exc:
        return f"Nothing done: {exc}"
    if direct.returncode == 0:
        return (
            f"This machine can log in to {ssh}: there is nothing to repair. "
            "Call machine_add again."
        )
    keys = _public_keys()
    if not keys:
        return NO_KEY
    hop, unable = _first_able(probe, ssh)
    path, key = keys[0]
    report = (
        f"This machine cannot log in to {ssh}: {reason(direct)}\n"
        f"Its public keys: {', '.join(str(file) for file, _ in keys)}. The one to install "
        f"({path}): {key}\n"
        f"A registered machine that can log in to {ssh}: {hop.name if hop else 'none'}"
        + (f". They cannot: {', '.join(unable)}" if unable else "") + "\n"
    )
    if hop is None:
        return report + MANUAL.format(ssh=ssh, key=key)
    if not confirm:
        return report + (
            f"Nothing was changed. Ask the user whether to add this key to "
            f"~/.ssh/authorized_keys of {ssh} through {hop.name}; after a yes call this "
            "tool again with confirm=True."
        )
    return report + _install(ssh, hop, key)


def _first_able(probe: str, ssh: str) -> tuple[Machine | None, list[str]]:
    """Return the first registered SSH machine that can make the login *probe* to *ssh*.

    Returns:
        That machine (``None`` when there is none) and, for each machine
        tried before it, ``name (why it cannot)``.
    """
    unable: list[str] = []
    for machine in load_machines():
        if not machine.ssh or machine.ssh == ssh:
            continue
        refusal = _refusal(probe, machine)
        if not refusal:
            return machine, unable
        unable.append(f"{machine.name} ({refusal})")
    return None, unable


def _public_keys() -> list[tuple[Path, str]]:
    """Return this machine's public keys, each with its file, the one to install first.

    A key is the line ``type value comment`` of an ``~/.ssh/id_*.pub``
    file; a character of the comment that a shell could read as more
    than text is replaced, and a file that holds no such line is left out.
    """
    found = {path.name: path for path in (Path.home() / ".ssh").glob("id_*.pub")}
    names = [name for name in _PREFERRED if name in found] + sorted(set(found) - set(_PREFERRED))
    keys = []
    for name in names:
        match = _PUBLIC_KEY.fullmatch(found[name].read_text(encoding="utf-8").strip())
        if match:
            comment = re.sub(r"[^A-Za-z0-9@._+-]", "_", match[3] or "sorcar")
            keys.append((found[name], f"{match[1]} {match[2]} {comment}"))
    return keys


def _nested(ssh: str, command: str) -> str:
    """Return the shell command with which a registered machine runs *command* in a login to *ssh*.

    The login leaves nothing on the registered machine: it checks the
    target's host key against the files that machine's ssh
    configuration names (``ssh -G`` tells them) and notes a key it
    sees for the first time in ``/dev/null``, the first of the files.

    Raises:
        MachineError: When *ssh* has a character that is not passed on
            to another machine's shell.
    """
    parts = urlsplit("ssh://" + ssh)
    login = f"{parts.username}@{parts.hostname}" if parts.username else str(parts.hostname)
    if not _LOGIN.fullmatch(login):
        raise MachineError(f"'{ssh}' is not a login that can be tried from another machine")
    client = 'ssh ${KISS_SSH_CONFIG:+-F "$KISS_SSH_CONFIG"} '
    where = f"-p {parts.port} {login}" if parts.port else login
    return (
        f'k=$({client}-G {where} 2>/dev/null </dev/null | sed -n "s/^userknownhostsfile //p"); '
        f"{client}-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new "
        f'-o "UserKnownHostsFile=/dev/null $k" {where} {command}'
    )


def _refusal(probe: str, hop: Machine) -> str:
    """Return why the registered machine *hop* cannot make the login *probe*; empty when it can."""
    try:
        done = run_script(hop.ssh, probe, HOP_SECONDS)
    except MachineError as exc:
        return str(exc)
    return "" if done.returncode == 0 else reason(done)


def _install(ssh: str, hop: Machine, key: str) -> str:
    """Add *key* to the authorized keys of *ssh* through *hop*; return what came of it.

    What :data:`INSTALL_KEY` did is a line of its own in the output
    (``installed`` or ``present``), wherever a login shell that greets
    leaves it.
    """
    try:
        done = run_script(
            hop.ssh, _nested(ssh, "sh"), HOP_SECONDS, INSTALL_KEY.replace("%KEY%", key),
        )
        lines = done.stdout.splitlines()
        if done.returncode != 0 or not {"installed", "present"} & set(lines):
            return f"Nothing was installed through {hop.name}: {reason(done)}"
        check = run_script(ssh, "true")
    except MachineError as exc:
        return f"Not finished: {exc}"
    did = (
        f"Added the key to ~/.ssh/authorized_keys of {ssh} through {hop.name} (a file that was "
        "there is kept beside it as authorized_keys.bak-<date>)."
        if "installed" in lines
        else f"The key is already in ~/.ssh/authorized_keys of {ssh}."
    )
    can = (
        " This machine can now log in: call machine_add again."
        if check.returncode == 0
        else f" This machine still cannot log in: {reason(check)}"
    )
    google = _GOOGLE_LINE.search(done.stdout)
    return did + can + (_google_note(ssh, key, *google.groups()) if google else "")


def _google_note(ssh: str, key: str, name: str, zone: str, project: str) -> str:
    """Return what the user of the Google Compute Engine VM *ssh* is told about *key*.

    Args:
        ssh: The VM's login.
        key: The key line that was installed.
        name: The instance's name, as the VM told it.  What is not a
            name of Google's (empty: its metadata server told none) is
            shown as a word for the user to replace.
        zone: Its zone, likewise.
        project: Its project id, likewise.
    """
    return GOOGLE.format(
        ssh=ssh, key=key, user=urlsplit("ssh://" + ssh).username or "USER",
        name=name if _GOOGLE_NAME.fullmatch(name) else "INSTANCE",
        zone=zone if _GOOGLE_NAME.fullmatch(zone) else "ZONE",
        project=project if _GOOGLE_NAME.fullmatch(project) else "PROJECT",
    )

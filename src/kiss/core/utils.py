# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Utility functions for the KISS core module."""

import contextlib
import functools
import html as html_module
import importlib
import logging
import ntpath
import os
import posixpath
import re
import shutil
import socket
import stat
import string
import time
import uuid
from pathlib import Path
from typing import Any

import yaml
from yaml.nodes import ScalarNode

from kiss.core import config as config_module

logger = logging.getLogger(__name__)


class _KissDumper(yaml.Dumper):
    """PyYAML dumper carrying KISS's formatting, and only KISS's.

    Registering a representer on ``yaml.Dumper`` (what
    ``yaml.add_representer`` does by default) mutates PyYAML for the
    whole process, so every unrelated ``yaml.dump`` in the interpreter —
    including an embedding application's own — silently changes shape
    the moment anything imports KISS.  Subclassing keeps the change
    where it belongs.
    """


def _str_presenter(dumper: yaml.Dumper, data: str) -> ScalarNode:
    """Represent genuinely multi-line strings as literal blocks.

    Trajectories and agent results are read by humans, so a prompt or a
    tool result is far more legible as a ``|`` block than as one long
    escaped line.  Single-line values (and every mapping key) keep the
    default style: forcing a block scalar on them adds two lines of
    noise per key for no benefit.
    """
    style = "|" if "\n" in data else None
    return dumper.represent_scalar(  # type: ignore[reportUnknownMemberType]
        "tag:yaml.org,2002:str",
        data,
        style=style,
    )


_KissDumper.add_representer(str, _str_presenter)


def dump_yaml(data: Any, **kwargs: Any) -> str:
    """Serialize *data* to YAML with KISS's human-readable string style.

    Args:
        data: The object to serialize.
        **kwargs: Extra options forwarded to :func:`yaml.dump` (e.g.
            ``indent``, ``sort_keys``).

    Returns:
        The YAML string.
    """
    dumped: str = yaml.dump(data, Dumper=_KissDumper, **kwargs)
    return dumped


def seed_file_atomically(path: Path, content: str | bytes) -> None:
    """Create *path* holding *content*, if it does not exist yet.

    The seed is **atomic and non-clobbering**: *content* is staged in a
    sibling temp file and hard-linked into place, so a concurrent reader
    never observes the empty file that a plain ``write_text`` exposes
    between creating the target and writing to it (the autocomplete
    worker once read a torn ``MY_INJECTION.md`` that way).  If the
    target appears between the existence check and the link (a
    concurrent seeder, or a user edit), the existing file wins.
    :func:`atomic_write_text` is the replacing counterpart.

    Args:
        path: The file to create.
        content: What is written on first creation only: bytes as they
            are, text as UTF-8.

    Raises:
        OSError: When the directory cannot be created or written.
    """
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = _staging_path(path)
    try:
        data = content.encode("utf-8") if isinstance(content, str) else content
        _write_staged(staged, data, 0o600)
        os.link(staged, path)
    except FileExistsError:
        logger.debug("Exception caught", exc_info=True)
    finally:
        # The removal is this block's first call and a C function on a
        # ``str`` (see :func:`_staging_path`): a Stop landing anywhere
        # in this function still finds the staging file gone.
        try:
            os.unlink(staged)
        except FileNotFoundError:
            pass
        except PermissionError:
            # Windows sharing modes belong to the file, not the name: a
            # reader that opened *path* the instant the link published it
            # (the autocomplete worker) makes unlinking the staging name a
            # PermissionError until it closes.  Wait that out; the seed is
            # already in place, so a staging name that outlives the budget
            # is left behind rather than reported as a failed seed.
            with contextlib.suppress(PermissionError):
                unlink_waiting_for_holders(Path(staged))
        except BaseException:
            # A Stop raised inside the call, before it removed anything
            # (see :func:`_staging_path`): the removal is made again, the
            # wait for a reader included, and whatever comes of it the
            # Stop goes on.
            try:
                os.unlink(staged)
            except OSError:
                with contextlib.suppress(OSError):
                    unlink_waiting_for_holders(Path(staged))
            raise


def atomic_write_text(
    target: Path,
    content: str,
    mode: int | None = None,
    create_mode: int = 0o600,
    errors: str = "strict",
    follow_symlink: bool = True,
) -> None:
    """Write *content* to *target* so readers never see a partial file.

    The content is staged in a sibling temp file and then
    ``os.replace``-d into position, which is atomic on every supported
    platform.  A plain ``open(path, "w")`` truncates immediately and
    then fills the file incrementally, so a concurrent reader — the
    trajectory visualizer, another daemon — can
    observe an empty or half-written document.

    A *target* that is a symlink to a regular file is written where it
    really lives: renamed over the link, the new content would replace
    the link and leave the file it names (a ``config.json`` kept in a
    dotfiles checkout) with its old content.  Any other link (dangling,
    looping, to a directory) is replaced, and so is every link when
    *follow_symlink* is false.

    Permission semantics, in priority order:

    1. An explicit *mode* always wins, for new AND existing targets
       (secret-bearing callers force ``0o600`` regardless of history).
    2. An existing target keeps its current bits — a deliberately
       ``chmod``-ed file is never clobbered on update (``os.replace``
       publishes the STAGED inode's mode, so this must be copied over
       explicitly).
    3. A NEW target is created with *create_mode* filtered by the
       process umask.  The default is ``0o600``: several callers store
       secrets (``config.json`` holds ``remote_password`` and
       ``tunnel_token``, trajectories hold prompts and tool results,
       ``MY_MODELS.json`` holds API keys), so private-by-default is the
       only safe default — exactly what the pre-consolidation
       ``mkstemp``-staged helper published.  Callers whose files are
       meant to be group/world-readable (memory pages) pass
       ``create_mode=0o666`` to get plain ``Path.write_text`` umask
       semantics for fresh files.

    Args:
        target: Destination path; its parent directory is created.
        content: The full text to write.
        mode: Optional permission bits to force on the result (e.g.
            ``0o600`` for files holding secrets).  Best effort: a
            filesystem that refuses ``chmod`` is not treated as a write
            failure.
        create_mode: Permission bits (before the process umask) used
            only when *target* does not exist and *mode* is ``None``.
        errors: The UTF-8 encoding's error handler; ``"surrogateescape"``
            writes back unchanged the undecodable bytes of a file read
            with that handler.
        follow_symlink: ``False`` replaces a symlinked *target* instead
            of writing the file it names: for a caller whose writes must
            stay inside one directory (memory pages and tombstones).
    """
    if follow_symlink and os.path.islink(target):
        real = os.path.realpath(target)
        if os.path.isfile(real):
            target = Path(real)
    target.parent.mkdir(parents=True, exist_ok=True)
    preserved: int | None = mode
    if preserved is None:
        with contextlib.suppress(OSError):  # new file: created with create_mode below
            preserved = stat.S_IMODE(target.stat().st_mode)
    # A new file is staged with create_mode so the kernel applies the
    # process umask at creation, exactly like Path.write_text — without
    # the process-global (and thread-racy) os.umask() probe.  An existing
    # file is staged privately; its bits are applied only once the
    # content is complete, just before publication.
    tmp = _staging_path(target)
    try:
        _write_staged(
            tmp, content.encode("utf-8", errors), create_mode if preserved is None else 0o600
        )
        # Applied to the staged file only: os.replace moves the inode,
        # mode included, so a second chmod on the target would be a no-op.
        if preserved is not None:
            _try_chmod(tmp, preserved)
        replace_waiting_for_readers(tmp, target)
    except BaseException:
        # The handler's first call, a C function on a ``str``: see
        # :func:`_staging_path`.
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        except BaseException:
            # A Stop raised inside the call, before it removed anything
            # (see :func:`_staging_path`): the removal is made again, and
            # whatever comes of it the Stop goes on.
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        raise


# Budget for waiting out a transient Windows sharing violation.  Measured
# on a loaded 16-vCPU Windows Server 2022 VM with Defender's real-time
# scanning on: a single ``os.replace`` can stall for over 2 s while the
# filter driver scans the file, and with a 1 s budget eight concurrent
# writers lost up to 5 % of their writes with no reader on the file at
# all (17 % with a hot reader).  Ten seconds covers a chain of such
# stalls; a handle that is never released still surfaces as the
# original ``PermissionError``.
SHARING_RETRY_SECONDS = 10.0
_SHARING_RETRY_INTERVAL = 0.005


def _sharing_violation_may_clear(path: Path, deadline: float) -> bool:
    """Whether a ``PermissionError`` on *path* is worth another attempt.

    Only Windows raises ``PermissionError`` for a transient condition (a
    handle open without ``FILE_SHARE_DELETE``, a rename in flight, an
    antivirus scan).  A directory at *path* is denied forever, so it is
    reported at once instead of after the full budget -- ``load_config``
    on a ``config.json`` that is a directory otherwise costs the whole
    budget on every call.

    Args:
        path: The file the failed operation targeted.
        deadline: ``time.monotonic()`` value after which to give up.

    Returns:
        ``True`` when the caller should sleep briefly and retry.
    """
    return os.name == "nt" and time.monotonic() < deadline and not path.is_dir()


def replace_waiting_for_readers(tmp: str | Path, target: Path) -> None:
    """``os.replace`` that, on Windows, waits out a reader holding *target*.

    Windows refuses to replace a file while another handle opened without
    ``FILE_SHARE_DELETE`` is on it -- and Python's ``open`` never sets
    that flag -- so a concurrent ``read_bytes`` of the target, another
    writer's rename of the same target, or the antivirus filter scanning
    the file makes ``os.replace`` raise ``PermissionError`` for the
    duration.  Retrying for :data:`SHARING_RETRY_SECONDS` gives callers
    the POSIX semantics they rely on; a holder that never lets go still
    raises, and a directory at *target* raises immediately.
    """
    deadline = time.monotonic() + SHARING_RETRY_SECONDS
    while True:
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            if not _sharing_violation_may_clear(target, deadline):
                raise
            time.sleep(_SHARING_RETRY_INTERVAL)


def unlink_waiting_for_holders(path: Path) -> None:
    """``Path.unlink(missing_ok=True)`` that, on Windows, waits out a concurrent holder.

    Windows keeps a file's name visible, and makes ``DeleteFile`` on it
    fail with ``PermissionError``, while another handle is on it: a
    second thread or process unlinking the same file at the same moment
    (the file is pending deletion until its handle closes), a reader
    opened without ``FILE_SHARE_DELETE``, or the antivirus filter.
    Retrying for :data:`SHARING_RETRY_SECONDS` turns that into the POSIX
    outcome -- the file is gone, whoever removed it; a holder that never
    lets go still raises, as does a directory at *path*.
    """
    deadline = time.monotonic() + SHARING_RETRY_SECONDS
    while True:
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if not _sharing_violation_may_clear(path, deadline):
                raise
            time.sleep(_SHARING_RETRY_INTERVAL)


def read_bytes_waiting_for_writer(path: Path) -> bytes:
    """``Path.read_bytes`` that, on Windows, waits out an in-flight replace.

    The mirror image of :func:`atomic_write_text`'s publish step: while
    ``os.replace`` is swapping *path* to its new content, Windows denies
    a concurrent ``open`` of the name with ``PermissionError`` for a few
    milliseconds -- so a reader racing the writer would fail instead of
    seeing either the old or the new document, which is the very
    guarantee the atomic write exists to give.  On POSIX ``open`` never
    fails that way and the first attempt is the only one.

    Windows's replace (``MoveFileEx``) is not atomic for a concurrent
    opener either: it unlinks the old name before the staged file takes
    it, and under load that gap is wide enough for ``open`` to fail with
    ``FileNotFoundError`` (seen on a loaded 80-vCPU Windows Server 2022
    VM, where a hot reader of a file four threads kept rewriting got
    "no such file" on most of its reads).  A missing *path* is retried
    only while a staged ``.<name>-*`` sibling (the file
    :func:`atomic_write_text` is about to publish) exists or *path* has
    reappeared since the failed open, so a file that is genuinely absent
    still raises at once.  The sibling is looked for first: a publish
    that ends between the two looks has made *path* reappear by the
    second, while in the other order neither look would see it.

    Args:
        path: The file to read.

    Returns:
        The file's bytes.

    Raises:
        PermissionError: If *path* is a directory, or stays unopenable
            for :data:`SHARING_RETRY_SECONDS` (a real permission
            problem, not a replace in progress).
        FileNotFoundError: If *path* does not exist and no write is in
            flight (or one stays in flight for the whole budget).
        OSError: Any other read failure, unchanged.
    """
    deadline = time.monotonic() + SHARING_RETRY_SECONDS
    while True:
        try:
            return path.read_bytes()
        except PermissionError:
            if not _sharing_violation_may_clear(path, deadline):
                raise
        except FileNotFoundError:
            if not _sharing_violation_may_clear(path, deadline) or not (
                _publish_in_flight(path) or path.exists()
            ):
                raise
        time.sleep(_SHARING_RETRY_INTERVAL)


def _publish_in_flight(path: Path) -> bool:
    """Whether a staged file of *path* (:func:`_staging_prefix`) sits next to it.

    :func:`atomic_write_text` stages under that name and publishes with
    ``os.replace``; the sibling exists exactly while a write is between
    the two.  A literal prefix comparison, not a glob: ``[`` and ``*``
    are legal in file names.

    Args:
        path: The file a write may be about to publish.

    Returns:
        ``True`` when such a sibling exists (``False`` when the directory
        itself cannot be listed).
    """
    prefix = _staging_prefix(path)
    try:
        return any(name.startswith(prefix) for name in os.listdir(path.parent))
    except OSError:
        return False


def read_text_waiting_for_writer(path: Path, errors: str = "strict") -> str:
    """``Path.read_text`` (UTF-8, universal newlines) that waits out an in-flight replace.

    See :func:`read_bytes_waiting_for_writer` for the Windows race this
    covers; the result matches ``path.read_text(encoding="utf-8")``,
    including ``\\r\\n`` and ``\\r`` translated to ``\\n``.

    Args:
        path: The file to read.
        errors: The decoding error handler.

    Returns:
        The file's text.
    """
    text = read_bytes_waiting_for_writer(path).decode("utf-8", errors=errors)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _make_writable_and_retry(
    root: str, attempted: set[str], func: Any, path: str, exc: BaseException
) -> None:
    """``shutil.rmtree`` ``onexc`` hook: grant the missing write bit and retry once.

    Windows refuses to unlink a read-only file (the bit is on the file);
    POSIX refuses to unlink or rmdir inside a directory without the write
    bit (the bit is on the parent), so both get ``u+rwx`` -- the parent
    only below *root*, and a symlink not at all (``chmod`` would follow
    it to its target; its own bits never block its unlink), so nothing
    outside the tree changes.  An unlink or
    rmdir is then retried; a directory that could not be opened or listed
    is removed as a tree of its own.  Each path gets one retry
    (*attempted*); a file that is already gone is fine (another remover
    got there first); any other failure raises the original *exc*.
    """
    if isinstance(exc, FileNotFoundError):
        return
    if path in attempted:
        raise exc
    attempted.add(path)
    try:
        if path != root:
            os.chmod(os.path.dirname(path), stat.S_IRWXU)
        if not os.path.islink(path):
            os.chmod(path, stat.S_IRWXU)
        if func in (os.unlink, os.rmdir):
            func(path)
        else:
            shutil.rmtree(path, onexc=functools.partial(_make_writable_and_retry, root, attempted))
    except FileNotFoundError:
        return
    except OSError:
        raise exc from None


def rmtree_force(path: str | Path) -> None:
    """Remove the directory tree *path*, including read-only parts; absent is fine.

    ``shutil.rmtree`` stops at the first read-only file on Windows, and
    every ``.git/objects`` file git writes is read-only -- so a git clone
    or checkout cannot be deleted with plain ``rmtree`` there; on POSIX
    it stops at a directory without the write bit.  Failures other than
    missing write bits propagate.

    Args:
        path: The directory to remove.
    """
    root = str(path)
    shutil.rmtree(root, onexc=functools.partial(_make_writable_and_retry, root, set()))


def _staging_prefix(target: Path) -> str:
    """Return ``.<name>-``, the start of the name of every staging file of *target*.

    The name is cut, at a character, so that the prefix and the 32 hex
    digits :func:`_staging_path` appends fit the 255 bytes a file name
    may have: the whole name plus 34 characters refused a target whose
    own name is legal but longer than 221 bytes.

    On Windows the name is cut again, to what the staging path leaves
    it of the 259 UTF-16 units a path may have (``MAX_PATH`` less its
    NUL, on a machine that does not enable long paths): the separator,
    the dot, the dash and the digits take 35.  The whole name refused,
    with ``FileNotFoundError``, a target whose own path is legal but
    longer than 225 units.  A folder deeper than 224 units leaves the
    name nothing: see :func:`_staging_path`.
    """
    name = os.fsencode(target.name)[:221].decode("utf-8", "ignore")
    if os.name == "nt":
        folder = os.path.abspath(target.parent).encode("utf-16-le", "surrogatepass")
        room = max(259 - len(folder) // 2 - 35, 0)
        name = name.encode("utf-16-le")[: 2 * room].decode("utf-16-le", "ignore")
    return f".{name}-"


def _staging_path(target: Path) -> str:
    """Return a unique sibling name under which *target*'s new content is staged.

    :func:`_staging_prefix` and 128 random bits.  Only the name is
    chosen here.  The caller creates the file with :func:`_write_staged`
    inside the ``try`` that removes it, so an exception raised as the
    file is created still finds its name.

    The name is a ``str`` and the caller's cleanup begins with
    ``os.unlink`` of it.  A task's Stop is raised only at a check point
    of the bytecode (after a call returns, at the entry of a Python
    function), and there is none between the start of an ``except`` or
    ``finally`` block and its first call into C.  A cleanup that began
    with a Python-level call (``Path.unlink``, ``contextlib.suppress``,
    the ``__fspath__`` of a ``Path`` argument) had one: a Stop landing
    there, a second one in a handler or the only one in a ``finally``
    reached without an exception, skipped the removal and left the
    staging file behind.

    The call into C has a check point of its own in a process with a
    Python audit hook (``sys.addaudithook``; importing ``filelock``
    registers one): ``os.unlink`` raises the audit event ``os.remove``
    before it removes anything, and the hook's entry raises a pending
    Stop, which comes out of the call with the file still in place.  An
    exception that comes out of the removal is therefore followed by a
    second removal, the first call of its handler, before it goes on:
    that Stop is raised by then, and no other can be set before the
    second call enters the hook (the thread neither passes a check
    point nor lets go of the GIL in between).

    On Windows a folder deeper than 224 UTF-16 units has no room for
    the 35 of the shortest staging name (:func:`_staging_prefix`),
    though it may hold files of its own: every write into it answered
    ``FileNotFoundError``.  The name is spelled in the extended-length
    form there, which the limit of a path does not apply to.
    """
    staged = str(target.parent / (_staging_prefix(target) + uuid.uuid4().hex))
    if os.name == "nt":
        staged = _past_max_path(staged)
    return staged


def _past_max_path(path: str) -> str:
    r"""Return *path* as Windows takes it whatever its length.

    A path of at most 259 UTF-16 units, or one already in the
    extended-length form, is returned as it is.  A longer one is
    returned absolute and in that form: ``\\?\C:\...``, for a share
    ``\\?\UNC\server\share\...``.
    """
    full = os.path.abspath(path)
    if len(full.encode("utf-16-le", "surrogatepass")) <= 2 * 259 or full.startswith("\\\\?\\"):
        return path
    if full.startswith("\\\\"):
        return "\\\\?\\UNC" + full[1:]
    return "\\\\?\\" + full


def _write_staged(staged: str, data: bytes, create_mode: int) -> None:
    """Create the staging file *staged* holding *data*.

    The one staging primitive of this module: every atomic write and
    seed uses it.  Like ``tempfile.mkstemp`` the file is created
    exclusively, but with a caller-chosen creation mode (``mkstemp``
    hardwires ``0o600``), so the kernel derives the final bits from the
    process umask at creation time.

    The opener is a C callable, so no bytecode runs between the
    descriptor's creation and the file object that owns and closes it.
    A task's Stop is a ``KeyboardInterrupt`` raised in its thread as a
    blocking call returns: a bare ``os.open`` here handed it a
    descriptor that nothing closed any more.  The file object is
    buffered rather than a bare ``os.write``, whose POSIX-legal short
    return count would be published as a permanently truncated file.

    Args:
        staged: A name from :func:`_staging_path`.
        data: The complete content.
        create_mode: Mode bits passed to ``os.open`` (umask applies).
    """
    with open(staged, "xb", opener=functools.partial(os.open, mode=create_mode)) as file:
        file.write(data)


def _try_chmod(path: str | Path, mode: int) -> None:
    """Apply *mode* to *path*, ignoring filesystems that refuse it."""
    try:
        os.chmod(path, mode)
    except OSError:
        logger.debug("chmod %o failed on %s", mode, path, exc_info=True)


def default_route_ip() -> str | None:
    """Return the IPv4 address of this host's default outbound interface.

    Opens a UDP socket "connected" to a public address, which selects
    the outbound interface without sending any packet (the numeric
    destination also avoids DNS), and reads the socket's own address.
    No hostname-resolution fallback: that could stall on a broken
    resolver or report loopback.

    Returns:
        The address, or ``None`` when the host has no route.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return str(sock.getsockname()[0])
    except OSError:
        return None


def is_root_dir(path: str) -> bool:
    """Return whether *path* names a filesystem root.

    Roots — POSIX ``/`` (or ``//``), Windows drive roots such as
    ``C:\\`` / ``C:/`` (including a bare drive ``C:``), and bare
    backslashes — are never legitimate workspace folders: they reach
    the daemon only when a GUI-launched process inherited the root as
    its cwd (a Dock/Finder-launched process with no folder open).
    Rooting a task or the ``@``-mention file scan there would span the
    whole disk, so callers treat a root exactly like "no work dir" and
    fall back to a properly configured folder.

    Root-equivalent spellings (``/./``, ``/..``, ``C:\\.\\``, ``C:\\..``)
    are normalized before the check so they cannot slip past a literal
    comparison: a drive path with Windows semantics (``..`` clamps at
    the drive root), any other with POSIX ones.  Windows UNC roots
    (``\\\\server\\share``) are NOT
    detected: on POSIX a double-slash prefix is a legal path, so
    classifying it as a root would blank legitimate directories.

    Args:
        path: The candidate directory path (any string).

    Returns:
        ``True`` when *path* is a filesystem root; ``False`` for every
        other string, including empty or whitespace-only ones.
    """
    p = path.strip()
    # A drive path ('C:', 'C:\', 'C:/', 'C:\..') from a Windows-side
    # client.  ASCII letters only, as Windows itself recognizes no other
    # drive letters.
    if len(p) >= 2 and p[1] == ":" and p[0] in string.ascii_letters:
        return ntpath.splitdrive(ntpath.normpath(p))[1] in ("", "\\")
    return posixpath.normpath(p.replace("\\", "/")) in ("/", "//")


def substitute_prompt_args(template: str, arguments: dict[str, str] | None) -> str:
    """Substitute ``{key}`` placeholders in *template* in a single pass.

    Unlike ``str.format()``, literal braces in the template (JSON, code,
    ``${VAR}``) are left untouched instead of raising ``KeyError`` /
    ``ValueError``.  All keys are substituted in ONE pass over the
    template: sequential per-key ``str.replace`` calls would rescan
    previously substituted values, so an argument value that literally
    contains another key's placeholder (e.g. a task string quoting
    ``{result}``) would be re-expanded — leaking the other argument into
    it, dependent on dict insertion order.

    Args:
        template: The prompt template containing ``{key}`` placeholders.
        arguments: Mapping of placeholder names to replacement values.

    Returns:
        The template with every ``{key}`` placeholder replaced.
    """
    if not arguments:
        return template
    pattern = re.compile("|".join(re.escape("{" + key + "}") for key in arguments))
    return pattern.sub(lambda m: str(arguments[m.group(0)[1:-1]]), template)


def _is_secret_config_field(name: str) -> bool:
    """Return True for config field names holding credentials.

    ``WORKSPACE_ID`` covers ``ANTHROPIC_WORKSPACE_ID``: not a key itself,
    but account-identifying and managed alongside the API keys, so it must
    not be serialized into trajectories either.  The ``AWS_`` fields are
    the Bedrock credentials (bearer token, access key pair, session
    token); ``AWS_REGION`` is not a secret but travels with them.
    ``CLAUDE_CODE_OAUTH_TOKEN`` and ``CODEX_ACCESS_TOKEN`` are the
    subscription credentials of the ``cc/`` and ``codex/`` models.

    Args:
        name: The config field name to classify.

    Returns:
        bool: True when the field must be excluded from serialization.
    """
    return (
        "API_KEY" in name
        or "WORKSPACE_ID" in name
        or name.startswith("AWS_")
        or name in ("CLAUDE_CODE_OAUTH_TOKEN", "CODEX_ACCESS_TOKEN")
    )


def config_to_dict() -> dict[str, Any]:
    """Convert the default config to a dictionary, without its secret fields.

    Returns:
        dict[str, Any]: The default config's fields (every value is a
        ``str``, ``bool``, ``int`` or ``float``) minus the API keys.
    """
    return {
        k: v
        for k, v in config_module.DEFAULT_CONFIG.model_dump().items()
        if not _is_secret_config_field(k)
    }


def coerce_bool(value: bool | str) -> bool:
    """Coerce a string or bool tool argument to a Python bool.

    Args:
        value: A string ("true", "1", "yes" → True; anything else → False)
            or an already-boolean value.

    Returns:
        The boolean interpretation of *value*.
    """
    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes")
    return bool(value)


def optional_module(name: str) -> Any:
    """Import module *name*, or return None when this installation ships without it.

    A release may leave modules of the repository out.  The code that is
    released imports such a module through this function and runs without
    it: an ``import`` statement would fail there, at run time and in the
    type check.

    Only the absence of *name* itself, or of a package it is in, reads as
    "not shipped".  A module that is there and cannot import something it
    needs raises, as an ``import`` statement would.

    Args:
        name: The dotted name of the module.

    Returns:
        The module, or None when it is not part of this installation.
    """
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name and (name == error.name or name.startswith(error.name + ".")):
            return None
        raise


_HTML_TAG_RE = re.compile(
    r"</?(?:p|div|h[1-6]|ul|ol|li|br|hr|table|thead|tbody|tr|td|th|pre|code|"
    r"span|b|i|u|strong|em|a|img|blockquote|section|article|details|summary)"
    r"(?:\s[^<>]*)?/?>",
    re.IGNORECASE,
)


def _looks_like_html(text: str, tag_at_start: bool) -> bool:
    """Whether *text* is an HTML document or carries a known HTML tag.

    A DOCTYPE at the start (modulo whitespace) always counts.  With
    *tag_at_start* the tag must open the text; otherwise it may appear
    anywhere outside Markdown code (a fenced or indented block, a code
    span), where a tag is an example rather than markup.  The Markdown is
    read unstripped: leading indentation is what makes an opening example
    an indented code block.
    """
    stripped = text.lstrip()
    if stripped[:9].lower() == "<!doctype":
        return True
    if tag_at_start:
        return _HTML_TAG_RE.match(stripped) is not None
    return any(_HTML_TAG_RE.search(markup) for markup in _html_markup(text))


def _html_markup(text: str) -> list[str]:
    """The raw HTML of *text* read as Markdown: its HTML blocks and inline
    tags, which excludes code (a fenced or indented block, a code span).
    Without ``markdown_it`` the whole text counts as markup."""
    try:
        tokens = _markdown().parse(text)
    except ImportError:
        return [text]
    markup = [token.content for token in tokens if token.type == "html_block"]
    for token in tokens:
        for child in token.children or ():
            if child.type == "html_inline":
                markup.append(child.content)
    return markup


def _unescape_escaped_html(text: str) -> str | None:
    """Recover HTML from text whose tags were entity-escaped by mistake.

    Some LLMs emit ``summary_in_html`` with every tag pre-escaped
    (``&lt;h3&gt;`` instead of ``<h3>``), sometimes escaped more than once
    (``&amp;lt;h3&amp;gt;``).  Such a summary contains no real tags, so it
    would otherwise be rendered as plain text and reach the user as
    literal tag soup.  The double-escaping signature is that the text
    *begins* with an entity-escaped HTML tag; escaped entities elsewhere
    (e.g. prose showing ``&lt;h3&gt;`` as an example) are intentional and
    must be preserved.

    Args:
        text: Candidate summary text containing no real HTML tags.

    Returns:
        The fully unescaped HTML if *text* starts (modulo whitespace) with
        an entity-escaped known HTML tag or DOCTYPE, otherwise ``None``.
    """
    candidate = text
    for _ in range(3):
        unescaped = html_module.unescape(candidate)
        if unescaped == candidate:
            return None
        candidate = unescaped
        if _looks_like_html(candidate, tag_at_start=True):
            return candidate
    return None


def ensure_html(text: str) -> str:
    """Return *text* as HTML, converting from Markdown/plain text if needed.

    Text that already contains HTML markup (a known HTML tag or a full
    document) is passed through unchanged.  Text that is HTML with every
    tag entity-escaped (``&lt;h3&gt;`` instead of ``<h3>``, a known LLM
    mistake) is unescaped back to real HTML.  Anything else is treated as
    Markdown and rendered to HTML, which also HTML-escapes special
    characters in plain text.

    Args:
        text: The summary text: HTML, Markdown, or plain text.  Non-string
            input (some LLMs pass numbers/lists) is coerced with ``str()``.

    Returns:
        The HTML representation of *text* (empty input is returned as-is).
    """
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return text
    if _looks_like_html(text, tag_at_start=False):
        return text
    unescaped = _unescape_escaped_html(text)
    if unescaped is not None:
        return unescaped
    try:
        parser = _markdown()
    except ImportError:
        # markdown_it can be momentarily unimportable (e.g. the installer
        # is rebuilding the venv with `uv sync`).  finish() runs on error
        # reporting paths, so it must NEVER raise here — degrade to
        # HTML-escaped text instead of masking the original error.
        escaped = html_module.escape(text).replace("\n", "<br/>")
        return f"<p>{escaped}</p>"
    rendered: str = parser.render(text)
    return rendered.strip()


def _markdown() -> Any:
    """A new Markdown parser for :func:`ensure_html`, built when
    ``markdown_it`` imports.  One per call, never shared: markdown-it fills
    a parser's rule caches lazily on its first use and publishes each
    cache empty before filling it, so a parser shared across threads hands
    a concurrent first render no rules (an empty result, or an endless
    loop in the block parser)."""
    from markdown_it import MarkdownIt

    return MarkdownIt("commonmark", {"breaks": False}).enable("table")


def finish(
    success: bool,
    is_continue: bool = False,
    summary_in_html: str = "",
    suggested_next_task: str = "",
) -> str:
    """Finish execution with status and summary.

    The agent must call this function when it has solved (or cannot solve)
    the given task, passing the final result in ``summary_in_html``.

    Args:
        success: True if the agent has successfully completed the task, False otherwise.
        is_continue: True if the task is incomplete and should continue, False otherwise.
        summary_in_html: The agent's final result, formatted as HTML (never Markdown).
            Use e.g. ``<h3>``, ``<p>``, ``<ul>``, ``<pre><code>``; Markdown or
            plain-text input is converted to HTML.
        suggested_next_task: ONE concrete follow-up task for the user, as one plain-text sentence.
            Shown to the user as "Suggested next"; leave empty when nothing
            sensible follows.

    Returns:
        A YAML string with 'success', 'is_continue' and 'summary' keys, where
        'summary' always holds HTML, plus a 'suggested_next_task' key when a
        non-empty suggestion was given.
    """
    result: dict[str, Any] = {
        "success": coerce_bool(success),
        "is_continue": coerce_bool(is_continue),
        "summary": ensure_html(summary_in_html),
    }
    suggestion = str(suggested_next_task).strip() if suggested_next_task else ""
    if suggestion:
        result["suggested_next_task"] = suggestion
    return dump_yaml(result, sort_keys=False)

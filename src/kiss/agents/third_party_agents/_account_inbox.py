# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The inbox file of a channel account: received messages that no poll has handed on yet.

A gateway is a one-shot tick: it polls its adapter once, handles that
batch and exits.  An adapter whose source hands a message over only
once (a webhook that was answered 200, a websocket event, an update that
the next request confirms, a ``signal-cli receive``) keeps what the poll
did not return in this file, in the account's folder, so the next tick
finds it: of the same chat, or of another chat of the same account.
"""

from __future__ import annotations

import contextlib
import json
import logging
import secrets
from collections.abc import Callable, Iterator
from typing import Any

from kiss.agents.sorcar.channel_workspace import current_workspace
from kiss.agents.third_party_agents import channel_accounts
from kiss.agents.third_party_agents._channel_agent_utils import (
    AccountDeletedError,
    ChannelConfig,
    ToolMethodBackend,
    config_file_lock,
    has_gateway_state,
    state_changes,
    tick_account_deleted,
    write_private_file,
)

logger = logging.getLogger(__name__)

INBOX_FILE = "inbox.json"
SIGN_IN_ID_FILE = "sign_in_id"


def sign_in_id(config: ChannelConfig) -> str:
    """Return the id of the bound account's sign-in, which a replacement or a clear changes.

    A receiver (a backend that polls, a listener that keeps) reads it
    before the configuration it is wired from and names it to
    :func:`account_inbox`: once the sign-in was replaced or cleared
    (:func:`drop_account_inbox`) the id is another one, and the receiver
    of the earlier sign-in neither adds to the inbox nor takes from it.

    Args:
        config: The channel's config, which names the account's folder.

    Returns:
        The id, which is no secret; ``""`` while no sign-in of the
        account was replaced or cleared yet.
    """
    try:
        return config.account_path(SIGN_IN_ID_FILE).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return ""


@contextlib.contextmanager
def account_inbox(
    config: ChannelConfig, sign_in: str | None = None
) -> Iterator[list[dict[str, Any]]]:
    """Yield the bound account's kept messages, oldest first, to change in place.

    The list is read and, when the block changed it, written back under
    the lock of the inbox file, so appends and takes of the threads and
    processes of one account never lose each other's messages.  The
    block must be short (no network): :func:`state_changes` is held too,
    so the deletion of the account comes before the block or after it.

    Args:
        config: The channel's config, which names the account's folder.
        sign_in: The :func:`sign_in_id` the caller is wired from;
            ``None`` for a caller that is bound to no sign-in.

    Yields:
        The kept messages; none when there is no inbox file.

    Raises:
        OSError: The inbox file cannot be read or is not a list of
            messages.  It is left as it is: taking it for empty would
            have the next append replace what it holds.
        AccountDeletedError: A :class:`FileNotFoundError`.  When the bound
            account is a named one whose folder is gone (it was deleted
            meanwhile): nothing is kept for it, and its folder is not
            made anew.  Or when the account of the gateway tick that
            asks was deleted since the tick started, whatever is under
            its name now: the inbox there is another account's, and is
            neither read nor changed.  Or when *sign_in* is not the id
            of the account's sign-in any more: the inbox is that of the
            sign-in that replaced the caller's.
    """
    path = config.account_path(INBOX_FILE)
    with state_changes():
        gone = current_workspace() != channel_accounts.DEFAULT and not path.parent.is_dir()
        if gone or tick_account_deleted():
            raise AccountDeletedError(f"The account of {path} was deleted")
        with config_file_lock(path):
            if sign_in is not None and sign_in_id(config) != sign_in:
                raise AccountDeletedError(f"The sign-in of {path} was replaced or cleared")
            try:
                messages = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                messages = []
            except ValueError as exc:  # not JSON, or not UTF-8
                raise OSError(f"The inbox file {path} is damaged: {exc}") from exc
            if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
                raise OSError(f"The inbox file {path} is damaged: not a list of messages")
            before = list(messages)
            yield messages
            if messages == before:
                return
            if messages:
                write_private_file(path, json.dumps(messages))
            else:
                path.unlink(missing_ok=True)


def keep_message(
    config: ChannelConfig, message: dict[str, Any], cap: int, sign_in: str | None = None
) -> bool:
    """Append a received message to the bound account's inbox, for a poll to take.

    A gateway tick polls once and exits; the message waits in the file
    for the poll of a later tick's backend.

    Args:
        config: The channel's config, which names the account's folder.
        message: The normalized channel message.
        cap: Most messages the inbox holds.
        sign_in: The :func:`sign_in_id` the receiver is wired from.

    Returns:
        False when the message was not kept and so must not be
        acknowledged: the inbox is full, the configuration was cleared
        or replaced meanwhile, or the file cannot be read or written.
    """
    try:
        with account_inbox(config, sign_in) as inbox:
            if len(inbox) >= cap or not config.path.exists():
                return False
            inbox.append(message)
    except OSError:
        return False
    return True


def trim_inbox(
    config: ChannelConfig,
    inbox: list[dict[str, Any]],
    cap: int,
    chat_of: Callable[[dict[str, Any]], Any],
) -> None:
    """Take the oldest messages out of *inbox* until it holds *cap*, those nobody asks for first.

    For an inbox whose source cannot be made to wait (a bot's one stream
    of updates, a ``receive`` that hands a message over once).  Every
    chat of the account writes to it and only the gateways of some take
    from it, so at the cap the messages of the chats no gateway watches
    go first, oldest first: they cannot push out what a gateway has yet
    to ask for.  A watched chat's go, oldest first, only when the
    watched ones alone are above the cap.  A chat is watched once a
    gateway of the account has saved a state for it
    (:func:`has_gateway_state`), which its first tick does.

    Args:
        config: The channel's config, which names the account's folder.
        inbox: The kept messages, oldest first; changed in place.
        cap: Most messages it may hold.
        chat_of: Returns the chat of a kept message.
    """
    over = len(inbox) - cap
    if over <= 0:
        return
    chats = [str(chat_of(message)) for message in inbox]
    watched = {chat: has_gateway_state(config, chat) for chat in set(chats)}
    oldest = [at for at, chat in enumerate(chats) if not watched[chat]]
    oldest += [at for at, chat in enumerate(chats) if watched[chat]]
    gone = set(oldest[:over])
    logger.warning(
        "Dropping the %d oldest message(s) kept in %s, %d of them of chats a gateway watches: "
        "the inbox is capped at %d",
        over,
        config.account_path(INBOX_FILE),
        sum(watched[chats[at]] for at in gone),
        cap,
    )
    inbox[:] = [message for at, message in enumerate(inbox) if at not in gone]


@contextlib.contextmanager
def sign_in_change(config: ChannelConfig) -> Iterator[None]:
    """Hold the lock under which the sign-in of the bound account is replaced or cleared.

    A sign-in is saved, and a clear removes it together with the inbox
    (:func:`drop_account_inbox`), each whole under this lock, in any
    thread or process.  So the inbox a clear removes holds nothing of a
    sign-in saved after that clear began, settings a sign-in keeps are
    those stored when it is saved, and what a tool publishes to its own
    backend inside the block comes in the order of the files.  The new
    credential is checked before the block: no request to the service
    is made under the lock.  Keeping or taking a message does not wait
    for it.

    Args:
        config: The channel's config, which names the account's folder.
    """
    with config_file_lock(config.account_path("sign_in")):
        yield


def drop_account_inbox(config: ChannelConfig) -> None:
    """Remove the bound account's inbox, as the last file step of a clear (:func:`sign_in_change`).

    The clear has removed the config by then, so no further message is
    kept (the keeper looks for the config under the inbox's lock) and,
    until the block ends, no sign-in is saved: what is removed was
    received for the cleared sign-in.  The :func:`sign_in_id` changes
    under the same lock, so a receiver of that sign-in which is still
    running keeps and takes nothing from then on.  :func:`state_changes`
    is not taken, since the deletion of a named account, which holds it,
    calls the clear.

    Args:
        config: The channel's config, which names the account's folder.
    """
    with config_file_lock(config.account_path(INBOX_FILE)):  # one being kept is written first
        _remove_inbox(config)


@contextlib.contextmanager
def saving_sign_in(config: ChannelConfig, identity: tuple[str, ...]) -> Iterator[None]:
    """Hold the inbox while the block saves a sign-in; drop it once another one is stored.

    Call under :func:`sign_in_change`.  No message is kept or taken
    while the block runs, so none verified with the new settings is kept
    for the old sign-in and then removed with its inbox.  Whether the
    block returns or raises, the inbox goes exactly when the stored
    *identity* fields differ from those stored on entry: a refused save
    that put the old config back keeps the old sign-in's inbox and
    :func:`sign_in_id`, a save that landed before it raised (a Stop as
    the store returned) still drops them, and a change of other fields
    meanwhile (a legacy token moved to the vault) is no other sign-in.

    Args:
        config: The channel's config, which names the account's folder.
        identity: The config keys that tell one sign-in from another
            (an absent key reads as ``""``).
    """
    with config_file_lock(config.account_path(INBOX_FILE)):
        stored = _stored_identity(config, identity)
        try:
            yield
        finally:
            if _stored_identity(config, identity) != stored:
                _remove_inbox(config)


def _stored_identity(config: ChannelConfig, identity: tuple[str, ...]) -> list[str]:
    """Return the stored values of the *identity* keys, ``""`` for each absent one."""
    stored = config.load_metadata() or {}
    return [stored.get(key, "") for key in identity]


def _remove_inbox(config: ChannelConfig) -> None:
    """Remove the inbox file and change the :func:`sign_in_id`; call under the inbox's lock."""
    config.account_path(INBOX_FILE).unlink(missing_ok=True)
    write_private_file(config.account_path(SIGN_IN_ID_FILE), secrets.token_hex(8))


def replace_sign_in(config: ChannelConfig, data: dict[str, str], identity: str) -> None:
    """Save *data* as the bound account's sign-in; call under :func:`sign_in_change`.

    When the stored sign-in is another one (its ``identity`` field
    differs: another endpoint, bot or number), the config is cleared
    and the inbox removed before the new one is saved, so what was
    received for the old sign-in is never handed on as the new one's.
    The caller publishes the sign-in to its live backend, with the
    :func:`sign_in_id` read after the save, inside the same block: two
    tools of an agent then leave the backend on the sign-in the files
    name.

    Args:
        config: The channel's config, which names the account's folder.
        data: The config to save.
        identity: The key of *data* that tells one sign-in from another.
    """
    if (config.load() or {}).get(identity) != data[identity]:
        clear_sign_in_files(config)
    config.save(data)


def clear_sign_in_files(config: ChannelConfig) -> None:
    """Remove the bound account's config, then its inbox; call under :func:`sign_in_change`.

    Args:
        config: The channel's config, which names the account's folder.
    """
    config.clear()
    drop_account_inbox(config)


def parked_envelopes(state: dict[str, Any] | None, sign_in: str | None) -> list[dict[str, Any]]:
    """Return what a stopped tick left parked in the gateway's *state* for the next poll.

    A poll marks the state with the :func:`sign_in_id` of its backend
    (``state["sign_in"]``).  What was parked under another id was
    received for a sign-in that was replaced since: it is dropped with a
    warning instead of being answered through the new sign-in.

    Args:
        state: The runner's channel-state dict, or ``None``.
        sign_in: The id the polling backend is wired from; ``None`` for
            a backend that is bound to no sign-in (nothing is dropped).
    """
    parked = [m for m in (state or {}).get("pending_envelopes", []) if isinstance(m, dict)]
    if parked and sign_in is not None and (state or {}).get("sign_in", "") != sign_in:
        logger.warning(
            "Dropping %d message(s) a stopped tick had parked: "
            "they were received for a sign-in that was replaced since",
            len(parked),
        )
        return []
    return parked


def release_claim(inbox: list[dict[str, Any]], state: dict[str, Any], sign_in: str | None) -> None:
    """Take out of *inbox* the batch that the gateway of *state* has saved as parked.

    A poll leaves its batch in the inbox and names it in the state
    (``state["inbox_claim"]``); the runner saves the state with the
    batch parked in it, and only then does the batch leave the inbox,
    here.  A tick that dies before that save has left the batch in the
    inbox, where the next poll takes it again.  One that dies after it
    has left the claim in the saved state, and the next poll releases
    it before it looks at the inbox.  A claim on the inbox of a sign-in
    that was replaced since names nothing in the inbox of the new one.

    One message goes for each claimed one, compared as the files hold
    them: a message that holds a NaN is not equal to itself.  The claim
    stays in the state, for the caller to replace once the inbox is
    written: a claim emptied ahead of a write that fails would leave
    the batch both parked and in the inbox.

    Args:
        inbox: The messages of :func:`account_inbox`, changed in place.
        state: The gateway's channel-state dict.
        sign_in: The id the polling backend is wired from, or ``None``.
    """
    if sign_in is not None and state.get("sign_in", "") != sign_in:
        return
    claimed = [json.dumps(m, sort_keys=True) for m in state.get("inbox_claim") or []]
    kept = []
    for message in inbox:
        text = json.dumps(message, sort_keys=True)
        if text in claimed:
            claimed.remove(text)
        else:
            kept.append(message)
    inbox[:] = kept


def release_saved_claim(
    config: ChannelConfig, state: dict[str, Any] | None, sign_in: str | None
) -> bool:
    """Take the last poll's batch out of the bound account's inbox, once its state is saved.

    The runner calls it, as the backend's ``poll_saved``, right after
    the save that parks the batch in the gateway's state
    (``ChannelRunner._run_tick``).

    Args:
        config: The channel's config, which names the account's folder.
        state: The gateway's channel-state dict, or ``None``.
        sign_in: The id the polling backend is wired from, or ``None``.

    Returns:
        Whether a batch left the inbox (:func:`release_claim`): the
        runner then saves the state again, without its claim.

    Raises:
        OSError: As :func:`account_inbox`.  The claim stays in the
            state, for the next poll to release.
    """
    if state is None or not state.get("inbox_claim"):
        return False
    with account_inbox(config, sign_in) as inbox:
        release_claim(inbox, state, sign_in)
    state["inbox_claim"] = []
    return True


class InboxBackend(ToolMethodBackend):
    """Channel backend whose gateway polls the inbox of the bound account.

    What a poll returns leaves the inbox once the runner has saved it in
    the gateway's state (:meth:`poll_saved`), where it stays until each
    message is settled (``ChannelRunner._run_tick``).  The backend is
    given that state before the poll and returns first what a stopped
    tick left in it.  Without a state the batch leaves the inbox with
    the poll.
    """

    _inbox_config: ChannelConfig
    # The message field a poll's channel id is compared with.
    _inbox_chat_key = "user"
    # Whether a poll leaves the messages of other chats for the polls of their gateways.
    _inbox_keeps_other_chats = False
    # The id of the sign-in the backend is wired from (:func:`sign_in_id`); None: bound to none.
    _sign_in: str | None = None
    _channel_state: dict[str, Any] | None = None

    def bind_channel_state(self, state: dict[str, Any]) -> None:
        """Receive the gateway's state, where the runner parks a polled batch until it is settled.

        Args:
            state: The runner's loaded channel-state dict.
        """
        self._channel_state = state

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Return up to *limit* messages: those still parked in the state, then the inbox's.

        Messages of other chats than *channel_id* (when given) are
        discarded, or stay for their own gateways' polls
        (``_inbox_keeps_other_chats``); matching ones beyond *limit*
        stay in the inbox for the next poll.
        """
        state = self._channel_state
        parked = parked_envelopes(state, self._sign_in)
        with account_inbox(self._inbox_config, self._sign_in) as inbox:
            if state is not None:  # the batch of a tick that died after it had saved it
                release_claim(inbox, state, self._sign_in)
            matching = [
                m for m in inbox if not channel_id or m.get(self._inbox_chat_key) == channel_id
            ]
            taken = matching[: max(limit - len(parked), 0)]
            others = [m for m in inbox if self._inbox_keeps_other_chats and m not in matching]
            inbox[:] = others + (matching if state is not None else matching[len(taken) :])
        if state is not None:
            state["inbox_claim"] = taken
            state["pending_envelopes"] = parked[limit:]
            if self._sign_in is not None:
                state["sign_in"] = self._sign_in
        return parked[:limit] + taken, oldest

    def poll_saved(self) -> bool:
        """Take the last poll's batch out of the inbox (:func:`release_saved_claim`).

        Returns:
            Whether a batch left the inbox: the state is then to be saved again.
        """
        return release_saved_claim(self._inbox_config, self._channel_state, self._sign_in)

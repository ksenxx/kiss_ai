# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Made-up data of the showcase's ``users`` area: who may sign in to each machine, and a chat.

Maya's laptop lets two teammates sign in: Dev, who runs the builds on
the studio workstation, and Lena, the designer.  Each registered
machine answers ``getUsers`` with its own roster, so the Users
subpanel shows on which machines each person may work.  Maya and Dev
have a direct conversation, Slack-style: the stored messages are
here, and the film plays Dev's replies (``demo.py``).  Every reply has
the shape of the daemon's (``src/kiss/server/user_chat.py``,
``web_server.py: _users_event``).
"""

from __future__ import annotations

from typing import Any

from showcase import world

MAYA = "maya@northwind.dev"
DEV = "dev.patel@northwind.dev"
LENA = "lena.ortiz@northwind.dev"
CONVERSATION = 12
MINUTE = 60_000

# Who may sign in to each machine, by machine ('' is Maya's laptop): (email, online).
ROSTERS: dict[str, tuple[tuple[str, bool], ...]] = {
    "": ((MAYA, True), (DEV, True), (LENA, False)),
    "studio-gpu": ((DEV, True), (MAYA, True)),
    "office-mini": ((MAYA, True), (LENA, False)),
    "cloud-builder": ((MAYA, True), (DEV, True)),
}
# Machines whose owner is not Maya.
OWNERS = {"studio-gpu": DEV}

# The conversation so far: (minutes before now, sender, text, files, reactions).
HISTORY = (
    (17 * 60 + 25, DEV, (
        "Wallet checkout is merged behind `wallet_checkout`. The e2e suite ran on "
        "studio-gpu, all 48 green."
    ), [], [{"emoji": "\U0001f389", "users": [MAYA]}]),
    (17 * 60 + 22, DEV, "Review notes from the run are attached.", [
        {"id": 301, "name": "wallet-review.md", "type": "text/markdown", "size": 6_412,
         "meta": None},
    ], []),
    (17 * 60 + 5, MAYA, "Thanks! I'll try it on staging first thing tomorrow.", [], []),
)

# What Maya sends in the film, and Dev's answer to it.
MAYA_SAYS = (
    "Staging works, card stays the default :white_check_mark: I ran /timeline on 4193 and "
    "saved that chat as a page for the release notes."
)
DEV_SAYS = (
    "Nice. The two gpt-6-astra reviews ran on studio-gpu, so my box did its share. "
    "Turn the flag on Friday?"
)


def _message(number: int, ago: int, sender: str, text: str, files: list[Any],
             reactions: list[Any]) -> dict[str, Any]:
    """Return one stored message of the conversation, as ``user_chat.py`` sends it."""
    return {
        "id": number, "conversation": CONVERSATION, "sender": sender,
        "ts": world.NOW_MS - ago * MINUTE, "text": text, "thread": 0, "replies": 0,
        "last_reply": 0, "edited": 0, "deleted": False, "rev": 0, "client_id": "",
        "files": files or None, "reactions": reactions or None, "previews": None,
    }


def build() -> dict[str, Any]:
    """Return the area's data, read by ``daemon_users.js`` as ``window.__daemon.data.users``.

    Returns:
        ``me``: Maya's address; ``rosters``: the ``users`` reply of each
        machine; ``peer`` and ``conversation``: Dev and the chat with
        him; ``messages``: what it holds; ``reply``: Dev's answer that
        the film sends.
    """
    rosters = {
        machine: {
            "type": "users", "me": MAYA, "isOwner": machine not in OWNERS, "chat": True,
            "users": [
                {"email": email, "owner": email == OWNERS.get(machine, MAYA), "online": online}
                for email, online in roster
            ],
        }
        for machine, roster in ROSTERS.items()
    }
    messages = [_message(n, *entry) for n, entry in enumerate(HISTORY, start=1)]
    return {
        "me": MAYA, "peer": DEV, "conversation": CONVERSATION, "rosters": rosters,
        "messages": messages, "says": MAYA_SAYS,
        "reply": {**_message(len(messages) + 2, 0, DEV, DEV_SAYS, [], []), "ts": "@now"},
    }

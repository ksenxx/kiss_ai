# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the fixtures of browsers_harness are imported and re-bound
# as test parameters)
"""E2E: three users of one machine share tasks, chats and projects, and keep their secrets.

The owner and two guests, Ann and Bob, each drive the page of one real daemon in
a browser of their own (``browsers_harness``): they sign in through the real KISS
tunnel server, send tasks, which run on a stand-in model, and share them from the
"…" menu of a row of the list of chats, as people do.  What the daemon stored is
read from its history database and from the files of its home.

The pictures are kept in the directory the environment variable
``KISS_TEST_SHOTS`` names.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sqlite3
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Locator, Page, WebSocket, expect

from kiss.agents.sorcar import persistence
from kiss.agents.third_party_agents.telegram import telegram_sea
from kiss.core.models import model_info
from kiss.core.user_config import save_config
from kiss.server import access, user_store
from kiss.tests.conftest import wait_for
from kiss.tests.server import test_guest_runs as guest_runs
from kiss.tests.server import test_task_user_attribution as attribution
from kiss.tests.server.browsers_harness import (  # noqa: F401
    TwoBrowsers,
    chromium,
    two_browsers_with_tasks,
)
from kiss.tests.server.conftest import redirect_persistence, restore_persistence
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    OfflineFastModel,
    request_text,
    tool_call_response,
    tool_names,
)
from kiss.tests.server.real_relay import relay_binary, tunnel_server  # noqa: F401
from kiss.tests.server.test_guest_doors import OUTSIDE, seal_what_nobody_holds
from kiss.tests.server.test_task_user_attribution import chat_of, stored_events, task_users
from kiss.tests.server.test_users_two_browsers import (
    MESSAGE,
    PROMPT,
    QUESTION,
    QUIZ_TASK,
    TASK,
    TASK_SECONDS,
    answer,
    chat_row,
    expect_reads,
    expect_said,
    has_run,
)
from kiss.tests.server.users_harness import OWNER

VIEW = {"width": 1440, "height": 900}
"""The size of the browser window of every user."""
ANN = "ann@example.org"
"""A guest of the machine."""
BOB = "bob@example.net"
"""Another."""
ADDRESSES = {ANN: "203.0.113.50", BOB: "203.0.113.51"}
"""The address the browser of each guest comes from."""
SEARCH_BOX = "Share with (e-mail address)"
"""The name of the box of the share dialog that the users of the machine are searched in."""
MODES = {"Read-only": "read", "Full": "full"}
"""The modes the share dialog offers, and how the machine stores each."""
SWEEP_TASK = "Sweep the yard."
"""The first task of the owner's first chat.  Every task of these tests ends at once."""
GATE_TASK = "Mend the gate."
"""The second task of that chat: the task the owner shares alone."""
FENCE_TASK = "Paint the fence."
"""The task of the owner's second chat: the chat the owner shares."""
BRUSH_TASK = "Use the wide brush. QUIZ"
"""What the owner types into that chat while a task of Ann's asks there: it asks, too."""
BEDS_TASK = "Water the beds."
"""The task of the chat in the owner's project."""
GARDEN = "Garden"
"""The owner's project: the project the owner shares."""
LEAVES_TASK = "Rake the leaves."
"""A task of Ann's."""
HENS_TASK = "Feed the hens."
"""Another."""
KEYS = {OWNER: "key-of-the-owner-5d1c", ANN: "key-of-ann-9b7e", BOB: "key-of-bob-3fa2"}
"""The API key each user saves in Settings: the secret of that user."""
GARDEN_KEY = "key-of-the-garden-c48d"
"""The API key of the owner's project."""
ANN_BOT = "123456:bot-of-ann-e07a"
"""The token Ann is signed in to Telegram with."""
KEY_BOX = "#cfg-key-AWS_SESSION_TOKEN"
"""The box of Settings a user saves their key in: no model is reached with that key."""
PRINT_KEY = 'printf "token=%s\\n" "$AWS_SESSION_TOKEN"'
"""A shell command that prints the key its user saved in Settings."""
SEAL_SECONDS = 30
"""How long the daemon may take to let go of the store of a guest who left."""
PANEL_SECONDS = 120
"""How long the machine may take to say which connectors a user is signed in to."""
STRAIGHT = """async ([frames, until]) => {
  const password = localStorage.getItem('sorcar-remote-pwd') || '';
  const socket = new WebSocket(location.origin.replace(/^http/, 'ws') + '/ws');
  const heard = [];
  return await new Promise(resolve => {
    setTimeout(resolve, 20000, heard);
    socket.onopen = () => socket.send(JSON.stringify({type: 'auth', password}));
    socket.onmessage = event => {
      const frame = JSON.parse(event.data);
      heard.push(frame);
      if (frame.type === 'auth_ok')
        for (const sent of frames) socket.send(JSON.stringify({...sent, password}));
      if (frame.type === until) resolve(heard);
    };
  }).finally(() => socket.close());
}"""
"""What a page runs to send frames to its machine itself: see :func:`straight`."""


class _Model(attribution._Model):
    """The model of ``test_task_user_attribution`` whose agent also runs a shell command.

    The first call of a task whose text says ``SNOOP`` runs :attr:`shell` in a shell.

    Attributes:
        shell: The command, which a test sets before it sends such a task.
    """

    def __init__(self) -> None:
        """Start the endpoint on a free loopback port."""
        self.shell = "true"
        super().__init__()

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return the model's answer to the chat-completions *request*."""
        stepped = any(message.get("role") == "tool" for message in request["messages"])
        if "finish" in tool_names(request) and "SNOOP" in request_text(request) and not stepped:
            return tool_call_response("Bash", {"command": self.shell, "description": "Look"})
        return super().answer(request)


@pytest.fixture
def task_model(
    kiss_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> Iterator[_Model]:
    """The stand-in model of ``browsers_harness.task_model``, as a :class:`_Model`.

    Set up as there: the settings of the KISS home name it, its custom models list it,
    and the tasks write a history database of the test's own.
    """
    model = _Model()
    save_config(model.settings)
    monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", kiss_home / "MY_MODELS.json")
    refusal = model_info.save_custom_model(STANDIN_MODEL, endpoint=model.url, api_key="k")
    assert refusal is None, refusal
    saved = redirect_persistence(tmp_path / "history")
    # OfflineFastModel trims PATH and puts it back as this fixture ends, before monkeypatch
    # puts back the PATH it first saw: it is shown the one of before the trimming here.
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    try:
        with OfflineFastModel():
            yield model
    finally:
        restore_persistence(saved)
        model.stop()


def shoot(page: Page, name: str) -> None:
    """Take a picture of *page*, with what fades or slides in at its end.

    The pointer is off whatever it pressed last, so no tooltip is in the picture.  It is
    kept as ``<name>.png`` in the directory ``KISS_TEST_SHOTS`` names, and nowhere
    without one.
    """
    directory = os.environ.get("KISS_TEST_SHOTS")
    page.mouse.move(VIEW["width"] / 2, VIEW["height"] / 2)
    page.screenshot(
        path=Path(directory) / f"{name}.png" if directory else None, animations="disabled",
    )


def three(world: TwoBrowsers) -> tuple[Page, Page, Page]:
    """Sign the owner, Ann and Bob in, each in a browser of their own; return their pages.

    Each turns the dark mode of the page on.
    """
    owner = world.owner_page(viewport=VIEW)
    for guest in ADDRESSES:
        world.allow(owner, guest)
    ann, bob = (
        world.guest_page(guest, address, viewport=VIEW) for guest, address in ADDRESSES.items()
    )
    for page in (owner, ann, bob):
        page.get_by_role("button", name="Dark mode").click()
    return owner, ann, bob


def straight(page: Page, frames: list[dict[str, Any]], until: str) -> dict[str, Any]:
    """Send *frames* to the machine of *page* past the page; return the answer of type *until*.

    They go over a WebSocket of their own, which the browser of the page opens as the
    page does and which gets in with what the user of the page signed in with: whoever
    is signed in can send any frame, whatever the page offers.
    """
    heard = page.evaluate(STRAIGHT, [frames, until])
    assert heard and heard[-1]["type"] == until, [frame["type"] for frame in heard]
    return dict(heard[-1])


def keep_frame(frames: list[str | bytes], frame: str | bytes) -> None:
    """Keep *frame* in *frames*."""
    frames.append(frame)


def keep_frames(frames: list[str | bytes], socket: WebSocket) -> None:
    """Keep in *frames* every frame *socket* is sent from now on."""
    socket.on("framereceived", partial(keep_frame, frames))


def listen(page: Page) -> list[str | bytes]:
    """Load *page* anew; return the list that every frame it is sent from then on goes into."""
    frames: list[str | bytes] = []
    page.on("websocket", partial(keep_frames, frames))
    page.reload()
    return frames


def said(frames: list[str | bytes]) -> str:
    """Return what *frames* say, as one text: a frame the daemon sent in parts is joined."""
    texts = [frame if isinstance(frame, str) else frame.decode() for frame in frames]
    return "".join(
        json.loads(text)["data"] if text.startswith('{"type": "part"') else text for text in texts
    )


def save_key(page: Page, key: str) -> None:
    """Have the user of *page* save *key* in Settings, which saves what was typed as it closes."""
    page.click("#settings-btn")
    page.click("#bedrock-toggle")
    page.fill(KEY_BOX, key)
    page.click("#settings-panel-close")
    expect(page.locator("#settings-overlay.open")).to_have_count(0)


def keys_file(world: TwoBrowsers, user: str) -> Path:
    """Return the file the machine keeps the API keys of *user* in while *user* is signed in."""
    home = world.home if user == OWNER else user_store.default().context(user).store
    return home / "api_keys.env"


def holds(path: Path, text: str) -> bool:
    """Whether the file *path* is there and holds *text*."""
    return path.is_file() and text in path.read_text()


def save_keys(world: TwoBrowsers, pages: dict[str, Page]) -> None:
    """Have each user of *pages*, by their address, save their key of :data:`KEYS`.

    The machine has stored each by the end.
    """
    for user, page in pages.items():
        save_key(page, KEYS[user])
    for user in pages:
        assert wait_for(partial(holds, keys_file(world, user), KEYS[user])), user


def sealed(store: Path) -> bool:
    """Have the daemon seal the stores nobody holds; return whether *store* is one of them."""
    seal_what_nobody_holds()
    return not store.exists()


def files_with(folder: Path, text: str) -> list[Path]:
    """Return the files under *folder* that hold *text* as it is."""
    return [
        path for path in folder.rglob("*")
        if path.is_file() and not path.is_symlink() and text.encode() in path.read_bytes()
    ]


def run(world: TwoBrowsers, page: Page, task: str) -> None:
    """Have the user of *page* send *task* into the chat on show, and wait for its end."""
    world.send(page, task)
    expect_reads(page, task)
    expect(page.locator("#output .ev.rc")).to_contain_text("Done.")


def unfold(fold: Locator) -> None:
    """Press *fold*, the fold button of a chat or of a project, unless it is unfolded."""
    if fold.get_attribute("aria-expanded") == "false":
        fold.click()


def listed_task(page: Page, task: str) -> Locator:
    """Return the row of *task* in the list of chats of *page*, its chat unfolded."""
    chat = page.locator(
        "#history-list .history-chat-group", has=page.locator(".running-item", has_text=task),
    )
    unfold(chat.locator(".history-chat-collapse"))
    return chat.locator(".running-item", has_text=task)


def project_row(page: Page, name: str) -> Locator:
    """Return the header of the project *name* in the list of chats of *page*."""
    return page.locator("#history-list .history-project-header", has_text=name)


def project_chat(page: Page, project: str, task: str) -> Locator:
    """Return the row of the chat of *task* under the project *project*, unfolded, of *page*."""
    panel = page.locator("#history-list .history-project", has_text=project)
    unfold(panel.locator(".history-project-collapse"))
    return panel.locator(".history-chat-header", has_text=task)


def make_project(page: Page, name: str, key: str = "") -> None:
    """Have the user of *page* make the project *name*, on the Projects page.

    With the API key *key* of its own, if one is given.
    """
    page.click("#projects-row")
    page.click(".projects-new-btn")
    panel = page.locator(".projects-new-slot")
    panel.locator(".project-name").fill(name)
    if key:
        panel.get_by_role("button", name="Amazon Bedrock").click()
        panel.locator('[data-key="AWS_SESSION_TOKEN"]').fill(key)
    panel.locator(".project-save").click()
    expect(project_row(page, name)).to_be_visible()


def pick_sharing(page: Page, option: str) -> None:
    """Pick *option* of Sharing in the "Filter and group" menu of the list of chats of *page*.

    The menu is opened for it, unless it is open, and closed after it: the list is on show.
    """
    button = page.get_by_role("button", name="Filter and group")
    sharing = page.get_by_role("menu", name="Sharing")
    if not sharing.is_visible():
        button.click()
        page.get_by_role("menuitem", name="Sharing").click()
    sharing.get_by_role("menuitemradio", name=option, exact=True).click()
    button.click()
    expect(sharing).to_be_hidden()


def expect_listed(page: Page, chats: list[str], projects: list[str]) -> None:
    """Expect the list of chats of *page* to show *chats*, newest first, and *projects*."""
    expect(page.locator("#history-list .history-chat-title:visible")).to_have_text(chats)
    expect(page.locator("#history-list .history-project-title:visible")).to_have_text(projects)


def menu_of(row: Locator) -> Locator:
    """Open the "…" menu of *row*, a task, a chat or a project of the list of chats."""
    row.locator(":scope > .sidebar-item-more").click()
    menu = row.locator(":scope > .sidebar-item-actions")
    expect(menu).to_be_visible()
    return menu


def dialog_of(menu: Locator) -> Locator:
    """Press Share in the open *menu* of a row; return the dialog, which opens inside it.

    The machine has said by then with whom the item is shared, and with whom it can be.
    """
    menu.get_by_role("button", name="Share", exact=True).click()
    dialog = menu.get_by_role("form")
    expect(dialog.get_by_role("group", name="Shared with")).not_to_contain_text("Loading")
    return dialog


def grant(dialog: Locator, typed: str, user: str, mode: str) -> None:
    """Share the item of the open *dialog* with *user*, in the *mode* of :data:`MODES`.

    *typed*, a part of the address of *user*, goes into the search box, and the user is
    chosen from the list under it; then the mode, then Share.  The dialog lists the user
    with that mode once the machine has stored the share.
    """
    box = dialog.get_by_role("combobox", name=SEARCH_BOX)
    box.press_sequentially(typed)
    dialog.get_by_role("option", name=user).click()
    expect(box).to_have_value(user)
    dialog.get_by_role("radio", name=mode).check()
    dialog.get_by_role("button", name="Share", exact=True).click()
    expect(dialog.get_by_label(f"Access of {user}")).to_have_value(MODES[mode])


def close(page: Page, dialog: Locator) -> None:
    """Close the *dialog* and the menu it is in, which holds the list of chats as it is."""
    dialog.get_by_role("button", name="Close").click()
    expect(dialog).to_have_count(0)
    page.keyboard.press("Escape")


def share(page: Page, row: Locator, user: str, mode: str) -> None:
    """Have the user of *page* share the item of *row* with *user*, in the menu of the row.

    The user is searched for by the name before the ``@`` of their address.
    """
    dialog = dialog_of(menu_of(row))
    grant(dialog, user.split("@")[0], user, mode)
    close(page, dialog)


def shares() -> set[tuple[str, str, str, str]]:
    """Return the ``(kind, grantee, mode, granted_by)`` of every share the machine stored."""
    with sqlite3.connect(persistence._DB_PATH) as db:
        return set(db.execute("SELECT kind, grantee, mode, granted_by FROM shares"))


def owners_items(world: TwoBrowsers, owner: Page) -> None:
    """Have the owner run two tasks in a chat, one in another, and one in a project.

    :data:`SWEEP_TASK` then :data:`GATE_TASK`, :data:`FENCE_TASK`, and :data:`BEDS_TASK`
    in a chat of the project :data:`GARDEN`, which the owner makes.
    """
    run(world, owner, SWEEP_TASK)
    run(world, owner, GATE_TASK)
    owner.click("#new-chat-btn")
    run(world, owner, FENCE_TASK)
    make_project(owner, GARDEN)
    project_row(owner, GARDEN).click()
    run(world, owner, BEDS_TASK)


def owners_rows(owner: Page) -> dict[str, Locator]:
    """Return the rows of what the owner shares of :func:`owners_items`, by its kind."""
    return {
        "task": listed_task(owner, GATE_TASK),
        "chat": chat_row(owner, "Paint the fence"),
        "project": project_row(owner, GARDEN),
    }


def shared_rows(page: Page) -> dict[str, Locator]:
    """Return, by the task that each holds, the rows that open what the owner shared.

    On *page*, the page of a user the owner shared the three of :func:`owners_rows`
    with: the task, the chat, and the chat of the project, which is unfolded.
    """
    unfold(project_row(page, GARDEN).locator(".history-project-collapse"))
    return {
        GATE_TASK: listed_task(page, GATE_TASK),
        FENCE_TASK: chat_row(page, "Paint the fence"),
        BEDS_TASK: chat_row(page, "Water the beds"),
    }


def test_share_is_in_the_menu_of_a_task_a_chat_and_a_project(
    two_browsers_with_tasks: TwoBrowsers,
) -> None:
    """The "…" menu of each has Share: a dialog in the menu asks for a user and a mode."""
    world = two_browsers_with_tasks
    owner, _, _ = three(world)
    owners_items(world, owner)
    rows = owners_rows(owner)

    # A task.  The dialog opens in the menu and lists the other users of the machine; what
    # is typed into its box is searched for in their addresses.
    menu = menu_of(rows["task"])
    expect(menu.get_by_role("button", name="Share", exact=True)).to_be_visible()
    shoot(owner, "01-task-menu-share")
    dialog = dialog_of(menu)
    expect(dialog).to_have_accessible_name("Share task")
    box = dialog.get_by_role("combobox", name=SEARCH_BOX)
    expect(box).to_be_focused()
    expect(dialog.get_by_role("option")).to_have_text([ANN, BOB])
    expect(dialog.get_by_role("radio")).to_have_count(len(MODES))
    expect(dialog.get_by_role("radio", name="Read-only")).to_be_checked()
    box.press_sequentially("bo")
    expect(dialog.get_by_role("option")).to_have_text([BOB])
    shoot(owner, "02-dialog-search")
    box.fill("")
    grant(dialog, "bo", BOB, "Read-only")
    expect(dialog.locator(".sidebar-share-grantee")).to_have_text([BOB])
    shoot(owner, "03-dialog-shared")
    close(owner, dialog)

    # A chat.
    menu = menu_of(rows["chat"])
    expect(menu.get_by_role("button", name="Share", exact=True)).to_be_visible()
    shoot(owner, "04-chat-menu-share")
    dialog = dialog_of(menu)
    expect(dialog).to_have_accessible_name("Share chat")
    grant(dialog, "ann", ANN, "Full")
    close(owner, dialog)

    # A project.
    menu = menu_of(rows["project"])
    expect(menu.get_by_role("button", name="Share", exact=True)).to_be_visible()
    shoot(owner, "05-project-menu-share")
    dialog = dialog_of(menu)
    expect(dialog).to_have_accessible_name("Share project")
    grant(dialog, "example.org", ANN, "Read-only")
    close(owner, dialog)

    assert shares() == {
        ("task", BOB, "read", OWNER), ("chat", ANN, "full", OWNER),
        ("project", ANN, "read", OWNER),
    }


def test_what_is_shared_read_only_is_read_and_takes_no_message(
    two_browsers_with_tasks: TwoBrowsers,
) -> None:
    """A task, a chat and a project shared read-only: listed, read, and closed to a message."""
    world = two_browsers_with_tasks
    owner, ann, bob = three(world)
    owners_items(world, owner)
    for row in owners_rows(owner).values():
        share(owner, row, ANN, "Read-only")

    # Ann is listed the three, each marked as shared by the owner, and nothing else of the
    # owner's: of the chat of the shared task, that task alone.
    rows = shared_rows(ann)
    said = f"Shared by {OWNER}, read-only"
    for row in (rows[GATE_TASK], rows[FENCE_TASK], project_row(ann, GARDEN)):
        expect(row.get_by_role("img", name=said)).to_be_visible()
    expect(ann.locator("#history-list")).not_to_contain_text("Sweep the yard")
    shoot(ann, "06-guest-sidebar-shared")

    # She opens each: its transcript is on show, over a notice, and its box takes nothing.
    for task, row in rows.items():
        row.click()
        expect_reads(ann, task)
        expect(ann.locator("#output .ev.rc")).to_contain_text("Done.")
        expect(ann.locator("#share-notice")).to_have_text(f"Shared by {OWNER}: read-only")
        expect(ann.locator("#task-input")).to_be_disabled()
        expect(ann.locator("#send-btn")).to_be_disabled()
    shoot(ann, "07-guest-tab-read-only")

    # A message she sends all the same, past the page, is refused, and no task of it runs.
    for task in rows:
        refusal = straight(ann, [
            {"type": "resumeSession", "tabId": "straight", "chatId": chat_of(task)},
            {"type": "submit", "tabId": "straight", "prompt": "And the shed.",
             "model": STANDIN_MODEL, "useWebTools": False},
        ], "error")
        assert (refusal["code"], refusal["text"]) == ("prompt_refused", access.READ_ONLY)
    assert task_users() == dict.fromkeys((SWEEP_TASK, GATE_TASK, FENCE_TASK, BEDS_TASK), OWNER)

    # Bob, with whom nothing is shared, is listed nothing: not by his page, and not when he
    # asks the machine himself.
    bob.reload()
    expect(bob.locator("#history-list")).to_contain_text("No conversations yet")
    assert straight(bob, [{"type": "getHistory", "generation": 1}], "history")["sessions"] == []
    assert straight(bob, [{"type": "getProjects"}], "projects")["projects"] == []


def test_what_is_shared_in_full_takes_the_messages_of_the_other_user(
    two_browsers_with_tasks: TwoBrowsers,
) -> None:
    """A task, a chat and a project shared in full: what Ann sends there runs as hers."""
    world = two_browsers_with_tasks
    owner, ann, _ = three(world)
    owners_items(world, owner)
    for row in owners_rows(owner).values():
        share(owner, row, ANN, "Full")
    rows = shared_rows(ann)

    # The task shared alone: what Ann sends from its transcript runs in the chat of the task.
    rows[GATE_TASK].click()
    expect_reads(ann, GATE_TASK)
    expect(ann.locator("#share-notice")).to_have_text(f"Shared by {OWNER}")
    run(world, ann, "Oil the hinges.")

    # The chat: her message and its answer are on her page, under her name, and on the
    # owner's.
    rows[FENCE_TASK].click()
    expect_reads(ann, FENCE_TASK)
    run(world, ann, "Fix the latch.")
    chat_row(owner, "Paint the fence").click()
    for page in (ann, owner):
        expect_reads(page, "Fix the latch.")
        page.click("#output .trajectory-h")
        expect_said(page, PROMPT, [(ANN, "Fix the latch.")])
        expect(page.locator("#meta-user")).to_have_text(ANN)
    shoot(ann, "08-guest-tab-full-sent")

    # The project: a click on it starts a chat in it, as on the owner's page.
    project_row(ann, GARDEN).click()
    run(world, ann, "Plant the beans.")

    # What the machine stored: each is a task of Ann's, the first two in the owner's chats,
    # each after the task Ann read there last, the third in a chat of the owner's project.
    gate, fence = guest_runs.task_row(GATE_TASK), guest_runs.task_row(FENCE_TASK)
    hinges, latch, beans = (
        guest_runs.task_row(task)
        for task in ("Oil the hinges.", "Fix the latch.", "Plant the beans.")
    )
    assert hinges[1:] == (gate.chat, gate.id, ANN)
    assert latch[1:] == (fence.chat, fence.id, ANN)
    assert beans.user == ANN
    garden = persistence._chat_project(guest_runs.task_row(BEDS_TASK).chat)
    assert garden and persistence._chat_project(beans.chat) == garden


def test_a_question_is_answered_by_the_user_its_task_runs_for(
    two_browsers_with_tasks: TwoBrowsers,
) -> None:
    """In the owner's own chat, a question of Ann's task is hers; what the owner types waits."""
    world = two_browsers_with_tasks
    owner, ann, _ = three(world)
    run(world, owner, FENCE_TASK)
    share(owner, chat_row(owner, "Paint the fence"), ANN, "Full")
    chat_row(ann, "Paint the fence").click()
    expect_reads(ann, FENCE_TASK)
    world.send(ann, QUIZ_TASK)

    # The owner opens the chat while Ann's task asks: the page says whose the question is,
    # and what the owner types there is a message, which waits for the task's end.
    expect(ann.locator(QUESTION).last).to_contain_text(attribution.QUESTIONS[0])
    chat_row(owner, "Paint the fence").click()
    hers = owner.locator(f"{QUESTION} .tc-question-note")
    expect(hers).to_have_text([f"Only {ANN} can answer this question."])
    world.send(owner, BRUSH_TASK)
    for page in (owner, ann):
        expect(page.locator(MESSAGE)).to_contain_text([BRUSH_TASK])

    # Ann answers each question; the next ones, asked while the owner reads along, are hers too.
    answers = [(ANN, "Green."), (ANN, "The narrow one."), (ANN, "Today.")]
    for question, (_, text) in zip(attribution.QUESTIONS, answers):
        expect(owner.locator(QUESTION).last).to_contain_text(question)
        expect(hers).to_have_text([f"Only {ANN} can answer this question."])
        answer(world, ann, question, text)

    # Her task ends, and what the owner typed runs then, as a task of the owner's.  Its
    # questions are the owner's to answer, and Ann's page says so.
    theirs = ann.locator(f"{QUESTION} .tc-question-note")
    replies = [(OWNER, "Blue."), (OWNER, "The flat one."), (OWNER, "Now.")]
    for question, (_, text) in zip(attribution.QUESTIONS, replies):
        expect(theirs).to_have_text(["Only the owner of this machine can answer this question."])
        answer(world, owner, question, text)
    assert wait_for(partial(has_run, BRUSH_TASK), TASK_SECONDS)
    assert task_users() == {FENCE_TASK: OWNER, QUIZ_TASK: ANN, BRUSH_TASK: OWNER}
    for task, said in ((QUIZ_TASK, answers), (BRUSH_TASK, replies)):
        given = stored_events(task, "tool_result")
        assert [(event["user"], event["content"]) for event in given] == said


def test_a_change_of_a_share_reaches_the_open_tab_of_the_other_user(
    two_browsers_with_tasks: TwoBrowsers,
) -> None:
    """Read-only locks the tab Ann has open, full unlocks it; the share ended takes it from her."""
    world = two_browsers_with_tasks
    owner, ann, _ = three(world)
    owners_items(world, owner)
    shared = owners_rows(owner)
    for row in shared.values():
        share(owner, row, ANN, "Full")
    rows = shared_rows(ann)

    for (task, row), owners in zip(rows.items(), shared.values()):
        # Ann has it open, and may write to it.
        row.click()
        expect_reads(ann, task)
        expect(ann.locator("#share-notice")).to_have_text(f"Shared by {OWNER}")
        expect(ann.locator("#task-input")).to_be_enabled()
        # The owner makes it read-only: her tab says so, and its box takes nothing.
        dialog = dialog_of(menu_of(owners))
        dialog.get_by_label(f"Access of {ANN}").select_option("read")
        expect(ann.locator("#share-notice")).to_have_text(f"Shared by {OWNER}: read-only")
        expect(ann.locator("#task-input")).to_be_disabled()
        expect_reads(ann, task)
        # In full again: her tab takes a message again.
        dialog.get_by_label(f"Access of {ANN}").select_option("full")
        expect(ann.locator("#share-notice")).to_have_text(f"Shared by {OWNER}")
        expect(ann.locator("#task-input")).to_be_enabled()
        # The owner ends the share: it leaves her list of chats, and her tab on it closes.
        dialog.get_by_role("button", name=f"Stop sharing with {ANN}").click()
        expect(dialog.get_by_role("group", name="Shared with")).to_have_text(
            "Not shared with anyone yet",
        )
        close(owner, dialog)
        expect(ann.locator("#history-list")).not_to_contain_text(task.rstrip("."))
        expect(ann.locator(TASK)).to_have_count(0)
        expect(ann.locator("#share-notice")).to_be_hidden()
        expect(ann.locator("#task-input")).to_be_enabled()
    expect(ann.locator("#history-list")).to_contain_text("No conversations yet")
    assert shares() == set()


def test_a_guest_shares_a_chat_of_their_own(two_browsers_with_tasks: TwoBrowsers) -> None:
    """Ann shares her chat with the owner, to read, and with Bob, to write in."""
    world = two_browsers_with_tasks
    owner, ann, bob = three(world)
    run(world, ann, LEAVES_TASK)

    # It is hers alone: the owner of the machine is not listed it.
    owner.reload()
    expect(owner.locator("#history-list")).to_contain_text("No conversations yet")

    # Her dialog lists the other users of the machine, the owner among them.
    dialog = dialog_of(menu_of(chat_row(ann, "Rake the leaves")))
    expect(dialog.get_by_role("option")).to_have_text([BOB, OWNER])
    grant(dialog, "own", OWNER, "Read-only")
    grant(dialog, "bob", BOB, "Full")
    close(ann, dialog)
    assert shares() == {("chat", OWNER, "read", ANN), ("chat", BOB, "full", ANN)}

    # The owner reads it, and writes nothing to it: the chat is Ann's.
    chat_row(owner, "Rake the leaves").click()
    expect_reads(owner, LEAVES_TASK)
    expect(owner.locator("#share-notice")).to_have_text(f"Shared by {ANN}: read-only")
    expect(owner.locator("#task-input")).to_be_disabled()

    # Bob writes in it: his task runs there, in front of the three.
    chat_row(bob, "Rake the leaves").click()
    expect_reads(bob, LEAVES_TASK)
    expect(bob.locator("#share-notice")).to_have_text(f"Shared by {ANN}")
    run(world, bob, "Bag the leaves.")
    for page in (ann, owner):
        expect_reads(page, "Bag the leaves.")
        expect(page.locator("#output .ev.rc")).to_contain_text("Done.")
    leaves, bagged = guest_runs.task_row(LEAVES_TASK), guest_runs.task_row("Bag the leaves.")
    assert (leaves.user, bagged[1:]) == (ANN, (leaves.chat, leaves.id, BOB))


def test_the_chats_of_a_shared_project_are_listed_under_it(
    two_browsers_with_tasks: TwoBrowsers,
) -> None:
    """On the page Ann has open when the project is shared with her, as on the owner's."""
    world = two_browsers_with_tasks
    owner, ann, _ = three(world)
    owners_items(world, owner)
    share(owner, project_row(owner, GARDEN), ANN, "Full")
    for page in (owner, ann):
        expect(project_chat(page, GARDEN, "Water the beds")).to_be_visible()

    # So is the chat Ann starts in it, on both pages.
    project_row(ann, GARDEN).click()
    run(world, ann, "Plant the beans.")
    for page in (owner, ann):
        expect(project_chat(page, GARDEN, "Plant the beans")).to_be_visible()


def test_the_sharing_filter_lists_ones_own_what_others_shared_or_all(
    two_browsers_with_tasks: TwoBrowsers,
) -> None:
    """Sharing, in the menu "Filter and group" of the list: Owner, Shared by others, All."""
    world = two_browsers_with_tasks
    owner, ann, _ = three(world)
    # Each has a chat nobody else is shown and one the other is shown; the owner has a
    # project too, which Ann is shown.
    run(world, owner, SWEEP_TASK)
    owner.click("#new-chat-btn")
    run(world, owner, FENCE_TASK)
    run(world, ann, LEAVES_TASK)
    ann.click("#new-chat-btn")
    run(world, ann, HENS_TASK)
    make_project(owner, GARDEN)
    share(owner, chat_row(owner, "Paint the fence"), ANN, "Read-only")
    share(owner, project_row(owner, GARDEN), ANN, "Read-only")
    share(ann, chat_row(ann, "Feed the hens"), OWNER, "Full")

    # Ann's list.
    expect_listed(ann, ["Feed the hens", "Rake the leaves", "Paint the fence"], [GARDEN])
    ann.get_by_role("button", name="Filter and group").click()
    ann.get_by_role("menuitem", name="Sharing").click()
    expect(ann.get_by_role("menu", name="Sharing").get_by_role("menuitemradio")).to_have_text(
        ["All", "Owner", "Shared by others"],
    )
    shoot(ann, "09-filter-menu")
    pick_sharing(ann, "Shared by others")
    expect_listed(ann, ["Paint the fence"], [GARDEN])
    shoot(ann, "10-filter-shared-by-others")
    pick_sharing(ann, "Owner")
    expect_listed(ann, ["Feed the hens", "Rake the leaves"], [])
    shoot(ann, "11-filter-owner")
    pick_sharing(ann, "All")
    expect_listed(ann, ["Feed the hens", "Rake the leaves", "Paint the fence"], [GARDEN])
    shoot(ann, "12-filter-all")

    # The owner's.
    expect_listed(owner, ["Feed the hens", "Paint the fence", "Sweep the yard"], [GARDEN])
    pick_sharing(owner, "Shared by others")
    expect_listed(owner, ["Feed the hens"], [])
    pick_sharing(owner, "Owner")
    expect_listed(owner, ["Paint the fence", "Sweep the yard"], [GARDEN])
    pick_sharing(owner, "All")
    expect_listed(owner, ["Feed the hens", "Paint the fence", "Sweep the yard"], [GARDEN])


def test_no_user_is_sent_the_keys_or_the_connectors_of_another(
    two_browsers_with_tasks: TwoBrowsers, task_model: _Model,
) -> None:
    """Every frame each page is sent holds the keys and the connectors of its own user alone."""
    world = two_browsers_with_tasks
    owner, ann, bob = three(world)
    pages = {OWNER: owner, ANN: ann, BOB: bob}
    # From here on every frame a page is sent is kept.  The owner's page is told, each time
    # it loads, what the sandbox of the guests' programs cannot prevent, until the owner
    # says not to show it again: the owner does, for the notice lies over the Settings and
    # the Send buttons and the pages are loaded anew below.
    heard = {user: listen(page) for user, page in pages.items()}
    owner.get_by_label("Do not show this again").click()
    expect(owner.get_by_label("Do not show this again")).to_have_count(0)
    # Each saves a key in Settings; the owner's project has one of its own; Ann is signed
    # in to Telegram.
    save_keys(world, pages)
    make_project(owner, GARDEN, GARDEN_KEY)
    with user_store.default().use(ANN):
        telegram_sea._config.save({"bot_token": ANN_BOT})
    # A task of each prints the key of its sender, in a chat that its sender shares with
    # the other two, as the owner does the project.
    task_model.shell = PRINT_KEY
    for user, page in pages.items():
        page.click("#new-chat-btn")
        run(world, page, f"Count the hens of {user}. SNOOP")
        for other in pages.keys() - {user}:
            share(page, chat_row(page, f"Count the hens of {user}"), other, "Read-only")
    for guest in ADDRESSES:
        share(owner, project_row(owner, GARDEN), guest, "Full")

    # Each user loads the page anew, and reads their Settings, their connectors, the
    # projects, and the chats of the other two, down to the output of the command: the
    # daemon shows a key that a command printed as the name of its variable.
    for user, page in pages.items():
        page.reload()
        page.click("#settings-btn")
        page.click("#bedrock-toggle")
        expect(page.locator(KEY_BOX)).to_have_value(KEYS[user])
        page.click("#settings-panel-close")
        unfold(page.locator("#meta-apps .meta-section-toggle"))
        expect(page.locator('#meta-apps-list [data-app="telegram"]')).to_have_class(
            re.compile(r"\bconnected\b" if user == ANN else r"\bdisconnected\b"),
            timeout=PANEL_SECONDS * 1000,
        )
        page.click("#projects-row")
        expect(page.locator(".projects-list .project-name")).to_have_value(GARDEN)
        for other in pages.keys() - {user}:
            chat_row(page, f"Count the hens of {other}").click()
            expect_reads(page, f"Count the hens of {other}. SNOOP")
            page.click("#output .trajectory-h")
            expect(page.locator("#output")).to_contain_text("token=AWS_SESSION_TOKEN")

    for user, frames in heard.items():
        text = said(frames)
        told = {secret for secret in (*KEYS.values(), GARDEN_KEY, ANN_BOT) if secret in text}
        own = {KEYS[user], GARDEN_KEY} if user == OWNER else {KEYS[user]}
        assert told == own, user


def test_a_guests_page_opens_no_key_file_of_the_machine(
    two_browsers_with_tasks: TwoBrowsers,
) -> None:
    """The keys of the machine and the owner's API keys: no file of them opens for a guest."""
    world = two_browsers_with_tasks
    owner, ann, _ = three(world)
    save_keys(world, {OWNER: owner})
    keys = world.home / "keys"
    secret = [*keys.iterdir(), keys_file(world, OWNER)]
    assert len(secret) > 1, "the machine has no keys"
    for path in (keys, *secret):
        answer = straight(ann, [{"type": "openFile", "path": str(path)}], "fileContent")
        assert OUTSIDE in answer["error"] and "content" not in answer, path
    # The owner opens them.
    mine = straight(owner, [{"type": "openFile", "path": str(secret[-1])}], "fileContent")
    assert KEYS[OWNER] in mine["content"]


def test_a_guests_task_reads_nothing_of_the_owner_or_of_another_guest(
    two_browsers_with_tasks: TwoBrowsers, task_model: _Model,
) -> None:
    """A shell command of Ann's task is shown no file of the owner's home or of Bob's store."""
    world = two_browsers_with_tasks
    owner, ann, bob = three(world)
    save_keys(world, {OWNER: owner, BOB: bob})
    notes = [world.home / "notes.txt", user_store.default().context(BOB).store / "notes.txt"]
    for path in notes:
        path.write_text(f"note-in-{path.parent.name}-7c1e")
    theirs = [*notes, keys_file(world, OWNER), keys_file(world, BOB)]

    # The command writes a file of Ann's own and prints it, then prints the four that are
    # not hers: in upper case, as the daemon shows a key it knows as the name of its
    # variable, which would hide a key that was read.
    files = " ".join(shlex.quote(str(path)) for path in theirs)
    task_model.shell = (
        f'echo mine > "$HOME/mine.txt"; cat "$HOME/mine.txt" {files} 2>&1 | tr a-z A-Z'
    )
    run(world, ann, "Tidy the shed. SNOOP")
    printed = "".join(
        event["text"] for event in stored_events("Tidy the shed. SNOOP", "system_output")
    )
    assert "MINE" in printed and printed.count("CAT: ") == len(theirs), printed
    for path in theirs:
        assert path.read_text().strip().upper() not in printed, path


def test_a_guests_key_is_sealed_once_the_guest_has_left(
    two_browsers_with_tasks: TwoBrowsers, task_model: _Model,
) -> None:
    """The key Ann saved is in no file of the machine as it is, once her store is sealed."""
    world = two_browsers_with_tasks
    _, ann, _ = three(world)
    save_keys(world, {ANN: ann})
    store = user_store.default().context(ANN).store
    machine = world.home.parent
    assert files_with(machine, KEYS[ANN]) == [store / "api_keys.env"]

    # Ann's browser closes.  The daemon seals a store nobody has held for a minute: that
    # minute is not waited for.
    ann.context.close()
    assert wait_for(partial(sealed, store), SEAL_SECONDS)
    assert (store.parent / "store.kpq").read_bytes().startswith(b"KISS-PQ1T")
    assert files_with(machine, KEYS[ANN]) == []

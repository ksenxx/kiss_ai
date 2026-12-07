# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the fixtures of browsers_harness are imported and re-bound
# as test parameters)
"""E2E: two users of one machine, each in a real browser.

The owner and a guest drive the page of one real daemon as people do
(``browsers_harness``): they sign in through the real KISS tunnel server
(``kiss-relay`` of ``src/kiss/relay``, built from this tree), open Settings,
read the Users subpanel of the right sidebar, open chats and send tasks, which
run on a stand-in model.  What the daemon stored is read from its history
database.

Every scenario is shot at its end; the pictures are kept in the directory the
environment variable ``KISS_TEST_SHOTS`` names.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Locator, Page, expect

from kiss.agents.sorcar import machines
from kiss.agents.sorcar.local_endpoint import LOCAL_ENDPOINT_ENV
from kiss.tests.conftest import wait_for
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.browsers_harness import (  # noqa: F401
    TASK_SECONDS,
    TwoBrowsers,
    chromium,
    task_model,
    two_browsers,
    two_browsers_with_tasks,
)
from kiss.tests.server.identity_provider import Person
from kiss.tests.server.real_relay import relay_binary, tunnel_server  # noqa: F401
from kiss.tests.server.test_task_user_attribution import (
    QUESTIONS,
    _Model,
    no_task_runs,
    stored_events,
    task_users,
)
from kiss.tests.server.test_visitor_login import PASSWORD
from kiss.tests.server.users_harness import GUEST, OWNER

DESKTOP = {"width": 1400, "height": 900}
"""The size of a browser window on a desk."""
PHONE: dict[str, Any] = {
    "viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True,
    "user_agent": (
        "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/130.0.0.0 Mobile Safari/537.36"
    ),
}
"""The browser of a phone, as the options of its context: the page knows a phone by its name."""
SWIPE_NOTICE = "Swipe to see the other panels"
"""The title of the notice that tells the user of a phone how its other screens are reached."""
OPEN = re.compile(r"\bopen\b")
"""The class of the task info of a phone while it is the screen on show."""
SHED = "shed"
"""The name the daemon's machine registers its second machine under."""
BARN = "barn"
"""The name of a registered machine whose settings let somebody sign in."""
BARN_USER = "dan@example.org"
"""Who may sign in to the barn."""
ALLOWED_NOTE = (
    "They sign in with their own Google or Okta account. Each of them gets their own chats, "
    "settings, keys and connected apps and sees nothing of yours unless you share it. The "
    "programs they start run confined to their own folders. Removing someone ends their sessions."
)
"""What the owner reads under "People who can sign in"."""
GUEST_NOTE = "Only the owner can change how this machine is reached and who can sign in."
"""What a guest reads in place of the owner's controls."""
OWNER_CONTROLS = (
    "#tunnel-logout", "#cfg-tunnel-mode", "#cfg-remote-password", "#allowed-users-new",
    "#allowed-users-add",
)
"""The controls of Settings that sign the machine out and change its tunnel, its password
and who may sign in."""
HOLD_TASK = "Paint the fence. HOLD"
"""A task whose first call the stand-in model holds back: it runs until the model lets go."""
QUIZ_TASK = "Pick the paint. QUIZ"
"""A task whose agent asks the user :data:`QUESTIONS`, one after the other."""
ANSWERS = [(GUEST, "Red."), (GUEST, "The wide one."), (GUEST, "Tomorrow.")]
"""Who answers each of :data:`QUESTIONS` in the test of both users, and with what: the
agent of a task is answered by the user it runs for."""
PROMPT = "#output .ev.prompt"
"""The panels of a transcript that hold the prompt of a task."""
MESSAGE = "#output .ev.user-msg:not(.tc-question-answer)"
"""The panels that hold a message typed into a running task."""
QUESTION = "#output .ev.tc-question"
"""The panels that hold a question of the agent."""
ANSWER = "#output .ev.tc-question-answer"
"""The panels that hold the answer to a question of the agent."""
TASK = "#output .ev.task-panel"
"""The panel that heads the transcript of a task with its text: the chat a page has on show."""
TABS = "#tab-list .chat-tab"
"""The tabs of a page: its chats, and under a chat the sub-agents at work for its task."""
SWEEP_TASK = "Sweep the yard."
"""A task that ends at once."""
GATE_TASK = "Mend the gate."
"""Another."""
DELEGATE_TASK = "Have a sub-agent sort the nails. DELEGATE"
"""A task whose agent starts a sub-agent, which runs until the stand-in model lets go."""
DRAFT = "And the porch."
"""What a user typed into the chat box and has not sent."""
STRANGER = "stranger@example.net"
"""An account that is not on the owner's list."""
STRANGER_ADDRESS = "203.0.113.77"
"""The address the stranger's browser comes from."""
VISIT_REQUESTS = ("POST /v1/visit/start", "POST /v1/visit/poll")
"""What the daemon asks the tunnel server when a visitor signs in."""


def shoot(page: Page, name: str) -> None:
    """Take a picture of *page*, with what fades or slides in at its end.

    It is kept as ``users-<name>.png`` in the directory ``KISS_TEST_SHOTS`` names, and
    nowhere without one.
    """
    directory = os.environ.get("KISS_TEST_SHOTS")
    page.screenshot(
        path=Path(directory) / f"users-{name}.png" if directory else None, animations="disabled",
    )


def expect_users(world: TwoBrowsers, page: Page, me: str, guest_online: bool = True) -> None:
    """Expect the Users subpanel of *page*, the page of *me*, to list the owner, then the guest."""
    world.user_row(page, me)
    rows = page.locator("#meta-users-list li")
    expect(rows.locator(".sidebar-panel-name")).to_have_text([OWNER, GUEST])
    expect(rows.locator(".sidebar-panel-badge")).to_have_text(["owner"])
    expect(rows.nth(0).locator(".sidebar-panel-badge")).to_be_visible()
    expect(rows.locator(".user-you")).to_have_text(["(you)"])
    expect(world.user_row(page, me)).to_contain_text("(you)")
    expect(rows.nth(0).get_by_role("img")).to_have_accessible_name("online")
    expect(rows.nth(1).get_by_role("img")).to_have_accessible_name(
        "online" if guest_online else "offline",
    )


def press_refresh(page: Page) -> None:
    """Press the refresh button of the Users subpanel of *page*.

    It turns, and cannot be pressed, from the click on, and stops once this
    machine and every registered machine that answers have told their users.
    """
    turning = page.evaluate(
        "() => { const b = document.getElementById('meta-users-refresh'); b.click();"
        " return b.disabled && b.classList.contains('spinning'); }"
    )
    assert turning, "the refresh button does not turn"
    expect(page.locator("#meta-users-refresh")).to_be_enabled()


def expect_said(
    page: Page, panels: str, said: list[tuple[str, str]], named: bool = True,
) -> None:
    """Expect the *panels* of the transcript of *page* to hold *said*: each sender and text.

    The sender's address is on show when *named*, and is not otherwise.
    """
    rows = page.locator(panels)
    expect(rows).to_have_count(len(said))
    for row, (sender, text) in zip(rows.all(), said):
        expect(row).to_contain_text(text)
        expect(row.locator(".prompt-user")).to_have_text(sender)
        expect(row.locator(".prompt-user")).to_be_visible(visible=named)


def answer(world: TwoBrowsers, page: Page, question: str, text: str) -> None:
    """Have the user of *page* answer *question*, the agent's last, with *text*."""
    expect(page.locator(QUESTION).last).to_contain_text(question)
    expect(page.locator("#task-input")).to_have_attribute(
        "placeholder", "Type your answer and press Enter",
    )
    world.send(page, text)


def chat_row(page: Page, task: str) -> Locator:
    """Return the row of the chat of *task* in the list of chats of *page*."""
    return page.locator("#history-list .history-chat-header", has_text=task)


def open_chat(page: Page, task: str) -> None:
    """Open the chat of *task* from the list of chats of *page*."""
    chat_row(page, task).click()


def share_chat(page: Page, task: str, user: str, full: bool = False) -> None:
    """Have the user of *page* share the chat of *task* with *user*, in the menu of its row.

    Read-only, or to write in when *full*.  The dialog lists *user* once the machine has
    stored the share; it is closed then, and so is the menu, which holds the list of chats
    as it is for as long as it is open.
    """
    row = chat_row(page, task)
    row.locator(":scope > .sidebar-item-more").click()
    menu = row.locator(":scope > .sidebar-item-actions")
    menu.locator(":scope > .sidebar-item-share").click()
    form = menu.locator(":scope > .sidebar-share-form")
    form.locator('input[name="grantee"]').fill(user)
    form.locator(f'input[name="mode"][value="{"full" if full else "read"}"]').check()
    form.get_by_role("button", name="Share", exact=True).click()
    expect(form.locator(".sidebar-share-grantee")).to_have_text([user])
    form.get_by_role("button", name="Close").click()
    expect(form).to_have_count(0)
    page.keyboard.press("Escape")
    expect(menu).to_be_hidden()


def has_run(task: str) -> bool:
    """Whether *task* is in the history database, and no task runs any more."""
    return task in task_users() and no_task_runs()


def expect_reads(page: Page, task: str) -> None:
    """Expect the transcript on show on *page* to be that of *task*, and of no other."""
    expect(page.locator(TASK)).to_have_text([re.compile(re.escape(task))])


@pytest.fixture
def shed(kiss_home: Path, tmp_path: Path) -> Iterator[str]:
    """A second machine with a daemon of its own, registered as :data:`SHED`; its work directory."""
    work_dir = tmp_path / "shed-work"
    work_dir.mkdir()
    daemon = start_remote_daemon(
        tmp_path / "shed-home", password="pw-shed", config={"work_dir": str(work_dir)},
    )
    try:
        machines.add_machine(SHED, daemon.url, "pw-shed")
        yield str(work_dir)
    finally:
        daemon.stop()


@pytest.fixture
def barn(kiss_home: Path, tmp_path: Path) -> Iterator[None]:
    """A second machine with a daemon of its own, registered as :data:`BARN`.

    Nobody is signed in to the tunnel server there, and its settings let
    :data:`BARN_USER` sign in.
    """
    daemon = start_remote_daemon(
        tmp_path / "barn-home", password="pw-barn", config={"allowed_users": [BARN_USER]},
    )
    try:
        machines.add_machine(BARN, daemon.url, "pw-barn")
        yield
    finally:
        daemon.stop()


class TestTrimmedPath:
    """The ``PATH`` that ``task_model`` trims is the test's alone."""

    @pytest.fixture(scope="class")
    def path_kept(self) -> Iterator[None]:
        """Fail the test whose fixtures leave another ``PATH`` behind than they found.

        A fixture of the class ends after every fixture of its one test,
        ``monkeypatch`` among them (the fixtures every test uses start it
        first, so no fixture of the test's own can end after it).  The
        ``PATH`` it found is put back before it fails.
        """
        before = os.environ["PATH"]
        yield
        after, os.environ["PATH"] = os.environ["PATH"], before
        assert after == before

    def test_it_ends_with_the_test_whoever_sets_the_path_next(
        self, path_kept: None, task_model: _Model, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A ``PATH`` set through ``monkeypatch`` while the model runs is undone to the first.

        ``tunnel_server`` puts its program first in ``PATH`` through
        ``monkeypatch``, which ends after ``task_model`` and puts back what
        it saw: once that was the trimmed ``PATH``, and every later test
        of the process ran without ``node``.
        """
        trimmed = os.environ["PATH"]
        monkeypatch.setenv("PATH", f"/nowhere{os.pathsep}{trimmed}")


def test_sign_in(two_browsers: TwoBrowsers) -> None:
    """Who gets in, with what, and who is shut out."""
    world = two_browsers
    assert world.real.issuer is not None, "the tunnel server signs nobody in"
    # Nobody is on the owner's list: a visitor is offered the owner's provider alone.
    stranger = world.visitor(STRANGER_ADDRESS, viewport=DESKTOP)
    expect(stranger.locator(".auth-modal-sign-in")).to_have_text(["Sign in with Okta"])

    # The owner gets in with the remote password and lets the guest sign in.
    owner = world.owner_page(viewport=DESKTOP)
    world.allow(owner, GUEST)

    # Now a visitor may pick either provider.  An account the owner did not list is refused.
    stranger.reload()
    expect(stranger.locator(".auth-modal-sign-in")).to_have_text(
        ["Sign in with Okta", "Sign in with Google"],
    )
    world.real.issuer.approve(world.one_time_code(stranger), Person(STRANGER))
    expect(stranger.locator("#auth-modal-error")).to_have_text(
        "That account is not allowed to sign in to this machine.",
    )
    expect(stranger.locator("#auth-modal")).to_be_visible()
    shoot(stranger, "sign-in-refused-stranger")

    # The guest gets in with the sign-in button, and again after a reload without signing in.
    guest = world.guest_page(viewport=DESKTOP)
    expect(world.user_row(guest, GUEST)).to_contain_text("(you)")
    asked = [world.real.asked(request) for request in VISIT_REQUESTS]
    assert all(asked), f"the sign-ins did not ask the tunnel server: {asked}"
    guest.reload()
    expect(guest.locator("#app")).to_be_visible()
    expect(guest.locator("#auth-modal")).to_be_hidden()
    expect(world.user_row(guest, GUEST)).to_contain_text("(you)")
    again = [world.real.asked(request) for request in VISIT_REQUESTS]
    assert again == asked, "the reload asked the tunnel server again"
    shoot(guest, "sign-in-after-reload-guest")

    # The owner takes the guest off the list: the guest's open page is shut out at once.
    world.internet_settings(owner)
    row = owner.locator("#allowed-users-list li", has_text=GUEST)
    row.get_by_label(f"Remove {GUEST}").click()
    row.get_by_text("Delete", exact=True).click()
    expect(owner.locator("#allowed-users-list li")).to_have_count(0)
    expect(guest.locator("#auth-modal")).to_be_visible()
    shoot(owner, "sign-in-guest-removed-owner")
    shoot(guest, "sign-in-shut-out-guest")


def test_owner_only_settings(two_browsers: TwoBrowsers) -> None:
    """What Settings offer the owner for the Internet, and what they do not offer a guest."""
    world = two_browsers
    owner = world.owner_page(viewport=DESKTOP)
    world.allow(owner, GUEST)
    guest = world.guest_page(viewport=DESKTOP)

    # The owner: the account and the way out, the mode, the password, the people, and the note.
    world.internet_settings(owner)
    expect(owner.locator("#tunnel-account")).to_have_text(f"Signed in as {OWNER}")
    for control in OWNER_CONTROLS:
        expect(owner.locator(control)).to_be_visible()
    expect(owner.locator("#cfg-remote-password")).to_have_value(PASSWORD)
    expect(owner.locator("#allowed-users-list .allowed-user-email")).to_have_text([GUEST])
    expect(owner.locator("#allowed-users-note")).to_have_text(ALLOWED_NOTE)
    expect(owner.locator("#tunnel-guest-note")).to_be_hidden()
    budget = owner.locator("#cfg-max-budget").input_value()
    assert budget != "7"
    shoot(owner, "owner-only-settings-owner")
    owner.click("#settings-panel-close")

    # The guest: a note in their place, and the password nowhere.
    world.internet_settings(guest)
    expect(guest.locator("#tunnel-account")).to_have_text(f"The owner of this machine is {OWNER}")
    expect(guest.locator("#tunnel-guest-note")).to_have_text(GUEST_NOTE)
    for control in (*OWNER_CONTROLS, "#tunnel-login-google", "#tunnel-login-okta"):
        expect(guest.locator(control)).to_be_hidden()
    expect(guest.locator("#allowed-users-list")).to_be_hidden()
    expect(guest.locator("#cfg-remote-password")).to_have_value("")
    expect(guest.locator("#settings-panel")).not_to_contain_text(PASSWORD)
    shoot(guest, "owner-only-settings-guest")

    # The settings of the machine are its owner's: what a guest types into one is not saved.
    guest.fill("#cfg-max-budget", "7")
    guest.click("#settings-panel-close")
    world.internet_settings(guest)
    expect(guest.locator("#cfg-max-budget")).to_have_value(budget)
    world.internet_settings(owner)
    expect(owner.locator("#cfg-max-budget")).to_have_value(budget)
    expect(owner.locator("#cfg-remote-password")).to_have_value(PASSWORD)


def test_users_subpanel(two_browsers: TwoBrowsers, shed: str) -> None:
    """Who the Users subpanel lists, and what took the place of the Machines subpanel."""
    world = two_browsers
    owner = world.owner_page(viewport=DESKTOP)
    # The owner alone is listed; a user the owner lets in is listed at once, offline.
    expect(owner.locator("#meta-panel")).to_be_visible()
    expect(world.user_row(owner, OWNER)).to_contain_text("(you)")
    expect(owner.locator("#meta-users-list li .sidebar-panel-name")).to_have_text([OWNER])
    world.allow(owner, GUEST)
    expect_users(world, owner, OWNER, guest_online=False)
    shoot(owner, "subpanel-guest-allowed-owner")

    # The guest's first sign-in: both pages list both.
    guest = world.guest_page(viewport=DESKTOP)
    expect_users(world, owner, OWNER)
    expect_users(world, guest, GUEST)
    shoot(owner, "subpanel-both-owner")
    shoot(guest, "subpanel-both-guest")

    # No Machines subpanel; the machine drop-down of the chat header lists the machines.  The
    # registered ones are the owner's: a guest is offered this machine alone.
    here = machines.local_machine_name()
    for page, offered in ((owner, [here, SHED]), (guest, [here])):
        headers = page.locator("#meta-panel .meta-section-toggle")
        expect(headers.filter(has_text="Machines")).to_have_count(0)
        expect(page.locator("#chat-machine option")).to_have_text(offered)
    owner.select_option("#chat-machine", SHED)
    expect(owner.locator("#chat-machine")).to_have_value(SHED)
    expect(owner.locator("#chat-workdir")).to_have_attribute(
        "title", f"The next task runs in {shed} on {SHED}",
    )
    expect(owner.locator("#model-name")).to_have_text(re.compile(r"\w"))
    shoot(owner, "subpanel-machine-picked-owner")
    owner.select_option("#chat-machine", label=here)
    expect(owner.locator("#chat-machine")).to_have_value("")
    expect(guest.locator("#chat-machine option")).to_have_text([here])
    shoot(guest, "subpanel-one-machine-guest")

    # The guest's browser closes: offline on the owner's page, and still listed.
    guest.context.close()
    expect_users(world, owner, OWNER, guest_online=False)
    shoot(owner, "subpanel-guest-offline-owner")

    # The guest comes back in another browser: online again.
    guest = world.guest_page(viewport=DESKTOP)
    expect_users(world, owner, OWNER)
    expect_users(world, guest, GUEST)
    shoot(owner, "subpanel-guest-back-owner")
    shoot(guest, "subpanel-guest-back-guest")


def test_the_plus_of_the_users_subpanel(two_browsers: TwoBrowsers, barn: None) -> None:
    """The owner adds a user in the subpanel itself, which lists the users of every machine
    and has them asked again at its refresh button."""
    world = two_browsers
    owner = world.owner_page(viewport=DESKTOP)
    here = machines.local_machine_name()
    names = owner.locator("#meta-users-list .sidebar-panel-name")
    of_machines = owner.locator("#meta-users-list .user-machine")

    # The owner of this machine and the user of the barn, each under the name of its machine.
    expect(world.user_row(owner, OWNER)).to_contain_text("(you)")
    expect(names).to_have_text([OWNER, BARN_USER])
    expect(of_machines).to_have_text([here, BARN])
    shoot(owner, "plus-two-machines-owner")

    # The header's refresh button has both machines asked again: both answer, the rows stay.
    press_refresh(owner)
    expect(names).to_have_text([OWNER, BARN_USER])
    expect(of_machines).to_have_text([here, BARN])

    # The + asks for the address in the subpanel, over the rows.  What is no address stays
    # in the box, with the reason under it.
    add = owner.locator("#meta-users-add")
    add.click()
    form = owner.locator("#meta-users-body > #meta-users-add-form")
    box = form.get_by_label(f"E-mail address of the new user of {here}")
    expect(box).to_be_focused()
    box.fill("guest at example")
    box.press("Enter")
    expect(form.get_by_role("alert")).to_have_text("That is not an e-mail address.")
    shoot(owner, "plus-form-owner")

    # The guest's address is taken: the form goes, and the guest is listed, offline.
    box.fill(GUEST)
    box.press("Enter")
    expect(form).to_have_count(0)
    expect(names).to_have_text([OWNER, GUEST, BARN_USER])
    expect(of_machines).to_have_text([here, here, BARN])
    expect(world.user_row(owner, GUEST).get_by_role("img")).to_have_accessible_name("offline")
    shoot(owner, "plus-added-owner")

    # The barn has no owner, for nobody is signed in there: no + while the header shows it.
    owner.select_option("#chat-machine", BARN)
    expect(add).to_be_hidden()
    owner.select_option("#chat-machine", label=here)
    expect(add).to_be_visible()

    # The header of the folded subpanel has the + too: it unfolds the subpanel on its form.
    owner.click("#meta-users .meta-section-toggle")
    expect(owner.locator("#meta-users-body")).to_be_hidden()
    shoot(owner, "plus-folded-owner")
    add.click()
    expect(box).to_be_focused()
    box.press("Escape")
    expect(form).to_have_count(0)
    expect(names).to_have_text([OWNER, GUEST, BARN_USER])

    # The guest can sign in now and has no +.  The barn is a machine of the owner's: the
    # guest reads the users of this machine alone, also at the refresh button.
    guest = world.guest_page(viewport=DESKTOP)
    expect(world.user_row(guest, GUEST)).to_contain_text("(you)")
    of_here = guest.locator("#meta-users-list .sidebar-panel-name")
    expect(of_here).to_have_text([OWNER, GUEST])
    expect(guest.locator("#meta-users-add")).to_be_hidden()
    expect(world.user_row(owner, GUEST).get_by_role("img")).to_have_accessible_name("online")
    press_refresh(guest)
    expect(of_here).to_have_text([OWNER, GUEST])
    shoot(guest, "plus-added-guest")


def test_one_user_is_not_named(two_browsers_with_tasks: TwoBrowsers) -> None:
    """Alone on the machine the owner reads no sender in a transcript; with a guest, their own."""
    world = two_browsers_with_tasks
    owner = world.owner_page(viewport=DESKTOP)

    # The agent asks and the owner answers.
    world.send(owner, QUIZ_TASK)
    answer(world, owner, QUESTIONS[0], "Oak.")
    expect(owner.locator(QUESTION).last).to_contain_text(QUESTIONS[1])
    expect_said(owner, PROMPT, [(OWNER, QUIZ_TASK)], named=False)
    expect_said(owner, ANSWER, [(OWNER, "Oak.")], named=False)
    shoot(owner, "one-user-answer-owner")
    answer(world, owner, QUESTIONS[1], "The narrow one.")
    answer(world, owner, QUESTIONS[2], "Today.")
    expect(owner.locator("#output .ev.rc")).to_contain_text("Done.")

    # In another chat, a task that runs on, and a message typed into it.
    owner.click("#new-chat-btn")
    world.send(owner, HOLD_TASK)
    expect(owner.locator(PROMPT)).to_have_count(1)
    world.send(owner, "Use a wide brush.")
    expect_said(owner, PROMPT, [(OWNER, HOLD_TASK)], named=False)
    expect_said(owner, MESSAGE, [(OWNER, "Use a wide brush.")], named=False)
    shoot(owner, "one-user-message-owner")
    assert task_users() == {QUIZ_TASK: OWNER, HOLD_TASK: OWNER}

    # A guest signs in, and opens the chat once the owner shares it: now both pages name
    # the owner.
    world.allow(owner, GUEST)
    guest = world.guest_page(viewport=DESKTOP)
    expect(guest.locator("#history-list")).to_contain_text("No conversations yet")
    share_chat(owner, HOLD_TASK, GUEST)
    open_chat(guest, HOLD_TASK)
    for page in (owner, guest):
        expect_said(page, PROMPT, [(OWNER, HOLD_TASK)])
        expect_said(page, MESSAGE, [(OWNER, "Use a wide brush.")])
    shoot(owner, "second-user-signed-in-owner")
    shoot(guest, "second-user-signed-in-guest")


def test_attribution(two_browsers_with_tasks: TwoBrowsers, task_model: _Model) -> None:
    """Who sent each task, message and answer: on both pages, and in the history database."""
    world = two_browsers_with_tasks
    owner = world.owner_page(viewport=DESKTOP)
    world.allow(owner, GUEST)
    guest = world.guest_page(viewport=DESKTOP)

    # The owner's task runs, in a chat the owner shares to write in.  The guest opens it and
    # types a message, which waits there: the agent of a task is told what the user it runs
    # for writes, and nobody else.
    world.send(owner, HOLD_TASK)
    share_chat(owner, HOLD_TASK, GUEST, full=True)
    open_chat(guest, HOLD_TASK)
    expect_said(guest, PROMPT, [(OWNER, HOLD_TASK)])
    world.send(guest, "Blue, please.")
    for page in (owner, guest):
        expect_said(page, PROMPT, [(OWNER, HOLD_TASK)])
        expect_said(page, MESSAGE, [(GUEST, "Blue, please.")])
        expect(page.locator("#meta-user")).to_have_text(OWNER)
    shoot(owner, "attribution-message-owner")
    shoot(guest, "attribution-message-guest")

    # The guest's task, in a chat of its own that the guest shares, asks three questions.  The
    # first waits in that chat: the owner, who reads another, is not taken there.
    guest.click("#new-chat-btn")
    world.send(guest, QUIZ_TASK)
    share_chat(guest, QUIZ_TASK, OWNER)
    expect(chat_row(owner, QUIZ_TASK)).to_be_visible()
    expect(owner.locator(TASK)).to_contain_text([HOLD_TASK])

    # The owner opens the guest's chat, and reads there what the guest answers.
    open_chat(owner, QUIZ_TASK)
    for number, (_, text) in enumerate(ANSWERS[:2]):
        answer(world, guest, QUESTIONS[number], text)
        for page in (owner, guest):
            expect_said(page, PROMPT, [(GUEST, QUIZ_TASK)])
            expect_said(page, ANSWER, ANSWERS[: number + 1])
            expect(page.locator("#meta-user")).to_have_text(GUEST)
    shoot(owner, "attribution-answers-owner")
    shoot(guest, "attribution-answers-guest")
    answer(world, guest, QUESTIONS[2], ANSWERS[2][1])
    for page in (owner, guest):
        expect(page.locator("#output .ev.rc")).to_contain_text("Done.")

    # The owner's task ends, and what the guest typed into it runs then, as a task of the
    # guest's in that chat.
    task_model.released.set()
    assert wait_for(partial(has_run, "Blue, please."), TASK_SECONDS)
    for page in (owner, guest):
        expect(chat_row(page, "Paint the fence").get_by_label("Task completed")).to_be_visible()

    # What the history database holds: the guest's message in the transcript of the owner's
    # task, where it waited, and as the prompt of the task of the guest's that it became.
    assert task_users() == {HOLD_TASK: OWNER, QUIZ_TASK: GUEST, "Blue, please.": GUEST}
    prompts = stored_events(HOLD_TASK, "prompt")
    assert [(event["user"], event.get("steer", False)) for event in prompts] == [
        (OWNER, False), (GUEST, True),
    ]
    assert "Blue, please." in prompts[1]["text"]
    became = stored_events("Blue, please.", "prompt")
    assert [(event["user"], event.get("steer", False)) for event in became] == [(GUEST, False)]
    answers = stored_events(QUIZ_TASK, "tool_result")
    assert [(event["user"], event["content"]) for event in answers] == ANSWERS

    # The chats of the ended tasks, read again from the database, name the same senders.
    guest.reload()
    open_chat(guest, "Pick the paint")
    guest.click("#output .trajectory-h")
    expect_said(guest, PROMPT, [(GUEST, QUIZ_TASK)])
    expect_said(guest, ANSWER, ANSWERS)
    open_chat(owner, "Paint the fence")
    owner.click("#output .trajectory-h")
    expect_said(owner, PROMPT, [(GUEST, "Blue, please.")])
    shoot(owner, "attribution-read-again-owner")
    shoot(guest, "attribution-read-again-guest")


def test_each_user_has_chats_of_their_own(
    two_browsers_with_tasks: TwoBrowsers, task_model: _Model,
) -> None:
    """A guest starts in a blank chat, and no chat one user opens or runs moves the other's page.

    What a page was sent is seen in its list of chats, which names every task of the
    machine: a task of the other user that is listed there ended after everything before it.
    """
    world = two_browsers_with_tasks
    # The machine is in use: a task of the owner has ended, and its chat is on show.
    owner = world.owner_page(viewport=DESKTOP)
    world.send(owner, SWEEP_TASK)
    expect(owner.locator("#output .ev.rc")).to_contain_text("Done.")
    world.allow(owner, GUEST)

    # The guest signs in to a blank chat, and is listed no chat: the owner's is the owner's.
    guest = world.guest_page(viewport=DESKTOP)
    expect(guest.locator("#history-list")).to_contain_text("No conversations yet")
    expect(guest.locator("#welcome")).to_be_visible()
    expect(guest.locator(TABS)).to_have_count(1)
    shoot(guest, "own-chats-signed-in-guest")

    # The guest's New chat and the task the guest sends there leave the owner the chat on
    # show, and the words the owner has not sent.
    owner.fill("#task-input", DRAFT)
    guest.click("#new-chat-btn")
    world.send(guest, GATE_TASK)
    expect(guest.locator("#output .ev.rc")).to_contain_text("Done.")
    expect(chat_row(owner, "Mend the gate")).to_have_count(0)
    share_chat(guest, "Mend the gate", OWNER)
    expect(chat_row(owner, "Mend the gate").get_by_label("Task completed")).to_be_visible()
    expect_reads(owner, SWEEP_TASK)
    expect(owner.locator("#task-input")).to_have_value(DRAFT)
    expect(owner.locator(TABS)).to_have_count(1)
    shoot(owner, "own-chats-guests-task-owner")

    # The guest types into a blank chat; the owner's next task runs where the owner is.
    guest.click("#new-chat-btn")
    expect(guest.locator("#welcome")).to_be_visible()
    guest.fill("#task-input", DRAFT)
    world.send(owner, HOLD_TASK)
    expect_reads(owner, HOLD_TASK)
    task_model.released.set()
    expect(owner.locator("#output .ev.rc")).to_contain_text("Done.")
    share_chat(owner, "Paint the fence", GUEST)
    expect(chat_row(guest, "Paint the fence").get_by_label("Task completed")).to_be_visible()
    expect(guest.locator("#welcome")).to_be_visible()
    expect(guest.locator("#task-input")).to_have_value(DRAFT)
    expect(guest.locator(TABS)).to_have_count(1)
    shoot(guest, "own-chats-owners-task-guest")


def test_two_users_read_one_chat(two_browsers_with_tasks: TwoBrowsers, task_model: _Model) -> None:
    """A chat both users have open: each has a tab of their own on it, and sees what runs there."""
    world = two_browsers_with_tasks
    owner = world.owner_page(viewport=DESKTOP)
    world.send(owner, SWEEP_TASK)
    expect(owner.locator("#output .ev.rc")).to_contain_text("Done.")
    world.allow(owner, GUEST)
    guest = world.guest_page(viewport=DESKTOP)
    owner.fill("#task-input", DRAFT)
    owners_tab = owner.locator(f"{TABS}.active").get_attribute("data-tab-id")
    assert owners_tab

    # The owner shares the chat, to write in.  The guest opens it from the list of chats and
    # reads it.
    share_chat(owner, "Sweep the yard", GUEST, full=True)
    open_chat(guest, "Sweep the yard")
    expect_reads(guest, SWEEP_TASK)
    expect(guest.locator("#output .ev.rc")).to_contain_text("Done.")

    # A task the guest sends there runs in front of the owner too, in the tab the owner had,
    # over the words the owner has not sent.
    world.send(guest, GATE_TASK)
    for page in (owner, guest):
        expect_reads(page, GATE_TASK)
        expect(page.locator("#output .ev.rc")).to_contain_text("Done.")
    expect(owner.locator(f"{TABS}.active")).to_have_attribute("data-tab-id", owners_tab)
    expect(guest.locator(f"{TABS}.active")).not_to_have_attribute("data-tab-id", owners_tab)
    expect(owner.locator("#task-input")).to_have_value(DRAFT)
    shoot(owner, "one-chat-guests-task-owner")

    # The owner sends a task there: the guest sees it run, and end.
    world.send(owner, HOLD_TASK)
    for page in (owner, guest):
        expect_reads(page, HOLD_TASK)
        expect(page.locator("#stop-btn")).to_be_visible()
    shoot(guest, "one-chat-owners-task-runs-guest")
    task_model.released.set()
    for page in (owner, guest):
        expect(page.locator("#output .ev.rc")).to_contain_text("Done.")
        expect(page.locator("#stop-btn")).to_be_hidden()

    # The guest's New chat closes the guest's tab on the chat, not the owner's: once the
    # guest's next task, whose chat the guest shares, is in the owner's list of chats, the
    # owner still reads this one.
    guest.click("#new-chat-btn")
    world.send(guest, "Rake the leaves.")
    expect(guest.locator("#output .ev.rc")).to_contain_text("Done.")
    share_chat(guest, "Rake the leaves", OWNER)
    expect(chat_row(owner, "Rake the leaves").get_by_label("Task completed")).to_be_visible()
    expect(owner.locator(f"{TABS}.active")).to_have_attribute("data-tab-id", owners_tab)
    expect_reads(owner, HOLD_TASK)
    shoot(owner, "one-chat-guest-left-owner")


def test_a_sub_agent_shows_to_the_user_of_its_task_alone(
    two_browsers_with_tasks: TwoBrowsers, task_model: _Model, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While a task of the owner has a sub-agent at work, the guest's page shows neither."""
    world = two_browsers_with_tasks
    # An agent reaches the daemon it runs in through the daemon's endpoint file.
    monkeypatch.setenv(LOCAL_ENDPOINT_ENV, str(world.server._local_endpoint_file))
    owner = world.owner_page(viewport=DESKTOP)
    world.allow(owner, GUEST)
    guest = world.guest_page(viewport=DESKTOP)

    # The owner's task starts a sub-agent, whose tab opens under the owner's.
    world.send(owner, DELEGATE_TASK)
    expect(owner.locator(f"{TABS}.subagent-tab")).to_have_count(1)
    assert task_model.holding.wait(TASK_SECONDS), "the sub-agent did not start"
    shoot(owner, "sub-agent-at-work-owner")

    # A task the guest sends meanwhile runs and ends in the guest's chat: the guest's page
    # has that one tab and that one transcript.
    world.send(guest, GATE_TASK)
    expect(guest.locator("#output .ev.rc")).to_contain_text("Done.")
    expect(guest.locator(TABS)).to_have_count(1)
    expect_reads(guest, GATE_TASK)
    shoot(guest, "sub-agent-at-work-guest")

    # The sub-agent and the owner's task end: the guest's page is as it was.
    task_model.released.set()
    expect(owner.locator("#output .ev.rc")).to_contain_text("Done.")
    expect(owner.locator(f"{TABS}.subagent-tab")).to_have_count(0)
    # The owner shares the chat: listed for the guest, it was sent after all that ran in it.
    share_chat(owner, "Have a sub-agent", GUEST)
    expect(chat_row(guest, "Have a sub-agent").get_by_label("Task completed")).to_be_visible()
    expect(guest.locator(TABS)).to_have_count(1)
    expect_reads(guest, GATE_TASK)


def to_task_info(world: TwoBrowsers, page: Page) -> None:
    """Have the user of the phone *page* swipe from the chat to the screen of the task info."""
    world.swipe(page, "left")
    expect(page.locator("#meta-panel")).to_have_class(OPEN)


def test_phone(two_browsers: TwoBrowsers) -> None:
    """On two phones the Users subpanel is a swipe away and lists both; a row's tap opens the chat.

    A phone is known by its user agent: it has no buttons for its other screens.
    """
    world = two_browsers
    owner = world.owner_page(**PHONE)
    # A phone has no button for the task info: a notice says that it is swiped to.
    expect(owner.locator("#meta-drawer-btn")).to_be_hidden()
    expect(owner.locator(".kiss-notification")).to_contain_text(SWIPE_NOTICE)
    owner.get_by_role("button", name="Dismiss notification").tap()
    expect(owner.locator(".kiss-notification")).to_have_count(0)

    # Settings are behind the gear of that screen; closing them shows the chat again.
    to_task_info(world, owner)
    world.allow(owner, GUEST)
    guest = world.guest_page(**PHONE)
    guest.get_by_role("button", name="Dismiss notification").tap()
    expect(guest.locator(".kiss-notification")).to_have_count(0)
    for page, me in ((owner, OWNER), (guest, GUEST)):
        to_task_info(world, page)
        expect_users(world, page, me)
    shoot(owner, "phone-owner")
    shoot(guest, "phone-guest")

    # A tap on the other user's row: the screen of the task info goes, and the chat with
    # them has the screen to itself (its text box takes a tap).
    world.user_row(guest, OWNER).tap()
    expect(guest.locator("#meta-panel")).not_to_have_class(OPEN)
    expect(guest.locator("#meta-panel")).not_to_be_in_viewport()
    chat = guest.locator(".user-chat-tab-view .uc-view")
    expect(chat.locator(".uc-main .uc-peer")).to_have_text(OWNER)
    chat.locator(".uc-main textarea.uc-input").tap()
    expect(chat.locator(".uc-main textarea.uc-input")).to_be_focused()
    shoot(guest, "phone-chat-guest")

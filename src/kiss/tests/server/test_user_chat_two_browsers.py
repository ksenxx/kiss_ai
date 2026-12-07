# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the fixtures of browsers_harness are imported and re-bound
# as test parameters)
"""E2E: the chat between two users of one machine, in two real browsers.

One real daemon, the real KISS tunnel server (``kiss-relay`` of
``src/kiss/relay``, built from this tree) and a Chromium of their own for the
owner and for a guest.  The machine is signed in to the tunnel server by the
tunnel server's client, the guest signs in through it, and the chat is
stored on it; the identity provider alone is the test's own.  From there on
each test does what a person does with the page: it clicks a user's row,
types, presses keys, chooses files, records.  What the other user's page
shows is what the test asserts.

No time of the product is shortened: a test that needs one to pass waits for
it, and names it where it does.

Every scenario ends with a screenshot of both pages, in the directory the
environment variable ``KISS_TEST_SHOTS`` names (else in the test's own
temporary directory).
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from playwright.sync_api import Locator, Page, expect

from kiss.server import user_chat
from kiss.tests.server.browsers_harness import TwoBrowsers, chromium, two_browsers  # noqa: F401
from kiss.tests.server.pause import Pause
from kiss.tests.server.real_relay import relay_binary, tunnel_server  # noqa: F401
from kiss.tests.server.users_harness import GUEST, OWNER

DESKTOP = {"width": 1920, "height": 1080}
"""A desktop's window: the chat in the editor tab is wide enough to show a thread beside it."""
PHONE = {"width": 390, "height": 844}
ANDROID = (
    "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/130.0.0.0 Mobile Safari/537.36"
)
"""What a phone's browser says it is: the page lays itself out for a phone by it."""
LINK = "https://nowhere.invalid/x"
"""A link that names no site: the daemon looks every link up for its preview."""
SHRUG = "¯\\_(ツ)_/¯"
SNIPPET = '''def fib(n):
    """The n-th Fibonacci number."""
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


for i in range(10):
    print(i, fib(i))
print("done")
'''
"""A text of more lines than a snippet shows before "Show all" is pressed."""
PDF = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]>>endobj\n"
    b"trailer<</Root 1 0 R>>\n%%EOF\n"
)
"""A document of one empty page."""
CONFIG = json.dumps(
    {
        "name": "kiss", "debug": False, "ports": [8787, 8788], "relay": {"retry": 5},
        "last": "the end",
    },
    indent=2,
) + "\n"
"""A JSON text of more lines than a text file shows before "Show all" is pressed."""
HTML = (
    "<!doctype html>\n<title>Hello</title>\n<h1 id=\"shouted\">Hello</h1>\n"
    "<script>document.title = \"taken over\"</script>\n"
)
"""A page that would show a heading and rename the window it is rendered in."""
UNREACHABLE = "The KISS tunnel server cannot be reached; try again later."
NO_CHAT = "This KISS tunnel server has no chat yet."
OPENS = "POST /v1/chat/open"
"""The request with which the daemon asks the tunnel server for a conversation."""
SENDS = "POST /v1/chat/send"
"""The request with which the daemon hands the tunnel server a message."""
LOOKS = "GET /v1/chat/events"
"""The request with which the daemon looks for what is new in the chats."""
TYPING_SHOWN_SECONDS = 5.0
"""How long a page says that the other user is typing after it was last told so."""
UPLOADING = "uc-chip uc-chip-uploading"
WAITING = "uc-chip uc-chip-waiting"
"""What the chip of a file is while the file goes to the daemon, and while it waits its turn."""
GIVEN_UP_MS = 90_000
"""How long the daemon may take to give up a browser that answers no more.

It asks every browser each 15 seconds whether it is there and waits 10 seconds
for the answer.  A Chromium whose network the test took away answers the
first time all the same and is given up the second time, 40 seconds later at
most; the rest is for a busy machine.
"""
FOUND_MS = 90_000
"""How long the daemon may take to find a tunnel server that is back, and to tell the pages.

It looks again after a pause that doubles with every look that failed, a
minute at most; the rest is for a busy machine.
"""


class Shots:
    """The screenshots of a test: both pages, as each scenario leaves them."""

    def __init__(self, directory: Path) -> None:
        """Keep the screenshots in *directory*, which is made when it is missing."""
        directory.mkdir(parents=True, exist_ok=True)
        self._directory = directory

    def take(self, scenario: str, owner: Page, guest: Page | None = None) -> None:
        """Save ``chat-<scenario>-owner.png`` and, when *guest* is given, its ``-guest.png``.

        A slide or a fade that is under way is shown as it ends.
        """
        for who, page in (("owner", owner), ("guest", guest)):
            if page is not None:
                page.screenshot(
                    path=self._directory / f"chat-{scenario}-{who}.png", animations="disabled",
                )


class StoresHeld:
    """Hold every file at the door of the tunnel server until the block ends.

    A :class:`Pause` hook at ``UserChat._stored``, where a worker of the
    daemon begins to send a file on that the daemon has taken whole: nothing
    is replaced, the tunnel server only gets the file later, as it does from
    a busy machine or over a slow line.
    """

    def __init__(self) -> None:
        """Hold nothing yet."""
        self._held = threading.Semaphore(0)
        self._go = threading.Event()
        self._pause = Pause(user_chat.UserChat._stored.__code__, self._hold)

    def __enter__(self) -> StoresHeld:
        self._pause.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self._go.set()
        self._pause.__exit__(*exc)

    def _hold(self, _local: dict[str, Any]) -> bool:
        self._held.release()
        self._go.wait(60)
        return False

    def wait_for(self, files: int) -> None:
        """Return once *files* more files are held, each being sent on by the daemon."""
        for _ in range(files):
            assert self._held.acquire(timeout=30), "the daemon did not begin to send a file on"


@pytest.fixture(autouse=True)
def patience() -> Iterator[None]:
    """Let what a page is expected to show take as long as a busy machine may need."""
    expect.set_options(timeout=20_000)
    yield
    expect.set_options(timeout=None)


@pytest.fixture
def shots(tmp_path: Path) -> Shots:
    """Where this test's screenshots go."""
    return Shots(Path(os.environ.get("KISS_TEST_SHOTS") or tmp_path / "shots"))


def sign_in_both(world: TwoBrowsers, **options: Any) -> tuple[Page, Page]:
    """Sign the owner and the guest in, each in a browser of their own.

    Args:
        world: The daemon and its tunnel server.
        options: Options of both browsers' contexts; a desktop's window when none names one.

    Returns:
        The owner's page and the guest's.
    """
    options.setdefault("viewport", DESKTOP)
    owner = world.owner_page(**options)
    world.allow(owner, GUEST)
    guest = world.guest_page(**options)
    return owner, guest


def open_chat(world: TwoBrowsers, page: Page, peer: str) -> Locator:
    """Click *peer*'s row in the Users subpanel of *page*; return the chat it opens, loaded."""
    world.user_row(page, peer).click()
    expect(page.locator("#content-tab-list .chat-tab-label")).to_have_text(peer)
    view = page.locator(".user-chat-tab-view .uc-view")
    expect(view.locator(".uc-main .uc-peer")).to_have_text(peer)
    expect(view.locator(".uc-blank")).to_be_hidden()
    return view


def expect_no_chat(view: Locator, why: str) -> Locator:
    """Expect the tab of *view* to say that there is no chat now, and *why*; return what says so."""
    said = view.locator(".uc-blank")
    expect(said.locator(".uc-blank-title")).to_have_text("The chat is not available")
    expect(said.locator(".uc-blank-text")).to_have_text(why)
    return said


def just_looked(world: TwoBrowsers) -> None:
    """Wait for the daemon's next look for news of the chats, at a time when it gets none.

    The daemon looks again after a pause that doubles with every look that
    failed: 1, 2, 4 seconds and so on.  The first look that succeeds makes
    it tell every page to load its chats again, which opens a tab that said
    there is no chat.  Right after a failed look the next one is seconds
    away: what a person does with such a tab now is done before it.
    """
    looks = world.real.asked(LOOKS)
    assert world.real.asked(LOOKS, looks + 1) > looks, "the daemon looks for news no more"


def type_and_send(box: Locator, status: Locator, first: str, rest: str) -> float:
    """Type *first* and *rest* into the guest's text box *box*, then press Enter.

    The header line *status* of the owner's page says that the guest types
    once *first* is typed.

    Returns:
        A time (``time.monotonic()``) before the guest's first key.
    """
    began = time.monotonic()
    box.press_sequentially(first)
    expect(status).to_have_text("guest is typing…")
    box.press_sequentially(rest)
    box.press("Enter")
    return began


def expect_typing_ended(status: Locator, began: float) -> None:
    """Expect the header line *status* to have stopped saying that the other user types, early.

    By itself the line goes :data:`TYPING_SHOWN_SECONDS` after the page was
    last told that the user types, and that was after *began*: gone sooner,
    it was ended by what the user sent.
    """
    expect(status).to_have_text("Online")
    assert time.monotonic() - began < TYPING_SHOWN_SECONDS, "the line had the time to go by itself"


def show_side_panel(page: Page) -> None:
    """Bring the right sidebar back, which slides away when an editor tab is opened or used."""
    page.click("#meta-drawer")
    expect(page.locator("#meta-panel")).to_be_in_viewport(ratio=1)


def click_into(node: Locator) -> None:
    """Click *node* near its left end, which the right sidebar never covers; the sidebar goes."""
    node.click(position={"x": 24, "y": 12})
    expect(node.page.locator("body")).to_have_class(re.compile(r"\bmeta-hidden\b"))


def text_box(view: Locator, pane: str = "main") -> Locator:
    """The text box of the conversation (``main``) or of the thread pane (``thread``)."""
    return view.locator(f".uc-{pane} textarea.uc-input")


def rows(view: Locator, pane: str = "main") -> Locator:
    """The messages of a pane, in the order they are shown."""
    return view.locator(f".uc-{pane} .uc-list .uc-row")


def send(view: Locator, text: str, pane: str = "main") -> Locator:
    """Put *text* into a text box, press Enter and return the message's row once it is stored."""
    box = text_box(view, pane)
    box.fill(text)
    box.press("Enter")
    expect(box).to_have_value("")
    expect(view.locator(".uc-row.uc-unsent")).to_have_count(0)
    return rows(view, pane).last


def choose_files(view: Locator, *paths: Path) -> None:
    """Press "Attach files" under the conversation's text box and choose the files at *paths*."""
    with view.page.expect_file_chooser() as chooser:
        view.locator(".uc-main .uc-actions").get_by_role("button", name="Attach files").click()
    chooser.value.set_files(list(paths))


def send_files(view: Locator, text: str = "", count: int = 1) -> Locator:
    """Send the next message's *count* files with *text* once they are uploaded; return its row."""
    expect(view.locator(".uc-main .uc-chip")).to_have_class(["uc-chip uc-chip-done"] * count)
    return send(view, text)


def downloaded(button: Locator) -> tuple[str, bytes]:
    """Press a download button; return the name and the bytes of the file the browser saves."""
    with button.page.expect_download() as download:
        button.click()
    return download.value.suggested_filename, Path(download.value.path()).read_bytes()


def copy(page: Page, kind: str, data: bytes) -> None:
    """Put *data* of type *kind* on the clipboard, as a person does who copies it elsewhere.

    Only a page can fill the clipboard of a browser without a window.
    """
    page.evaluate(
        """async ([kind, data]) => {
            const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0));
            const blob = new Blob([bytes], {type: kind});
            await navigator.clipboard.write([new ClipboardItem({[kind]: blob})]);
        }""",
        [kind, base64.b64encode(data).decode()],
    )


def drag_files(target: Locator, paths: list[Path], *steps: str) -> None:
    """Drag the files at *paths* from outside the browser to the middle of *target*.

    Chromium takes each step (``dragEnter``, ``dragOver``, ``drop``, ``dragCancel``) as it
    takes a drag from the desktop, and gives the page its own events and files.
    """
    box = target.bounding_box()
    assert box is not None
    session = target.page.context.new_cdp_session(target.page)
    for step in steps:
        session.send("Input.dispatchDragEvent", {
            "type": step, "x": box["x"] + box["width"] / 2, "y": box["y"] + box["height"] / 2,
            "data": {"items": [], "files": [str(path) for path in paths], "dragOperationsMask": 1},
        })
    session.detach()


def record(view: Locator, button: str, clip: str) -> Locator:
    """Press a recording button under the conversation's text box; return the bar once it records.

    Args:
        view: The chat.
        button: What the button is called.
        clip: What the bar calls the clip that is being recorded.

    Returns:
        The recording bar, a second into the recording.
    """
    bar = view.locator(".uc-main .uc-rec")
    view.locator(".uc-main .uc-actions").get_by_role("button", name=button).click()
    expect(bar.locator(".uc-rec-label")).to_have_text(clip)
    expect(bar.get_by_role("timer")).to_have_text(re.compile(r"^0:0[1-9] / 5:00$"))
    return bar


def played_seconds(player: Locator) -> float:
    """Wait until an audio or a video player has played its clip; return the clip's length."""
    expect(player).to_have_js_property("ended", True)
    return float(player.evaluate("node => node.duration"))


def bar_button(row: Locator, name: str) -> Locator:
    """Point at a message; return the button called *name* of the bar that shows over it then."""
    row.hover()
    return row.locator(".uc-bar").get_by_role("button", name=name, exact=True)


def react(row: Locator, name: str) -> None:
    """Open the emoji picker from a message's bar and take the first emoji found for *name*."""
    bar_button(row, "Add a reaction").click()
    search = row.page.locator(".uc-picker-search")
    search.fill(name)
    search.press("Enter")
    expect(search).to_have_count(0)


def delete(row: Locator, peer: str) -> None:
    """Press Delete in a message's bar and say yes to the question, which names *peer*."""
    bar_button(row, "Delete").click()
    dialog = row.page.get_by_role("dialog", name="Delete this message?")
    expect(dialog.locator(".uc-dialog-text")).to_have_text(
        f"It is deleted for {peer} too, and it cannot be brought back."
    )
    dialog.get_by_role("button", name="Delete").click()
    expect(dialog).to_have_count(0)


def swipe(page: Page, direction: str) -> None:
    """Move a finger across the middle of a phone's screen, to the ``left`` or to the ``right``.

    Chromium takes the finger's steps as it takes a finger on a touch screen.
    """
    size = page.viewport_size
    assert size is not None
    start, end = (0.85, 0.15) if direction == "left" else (0.15, 0.85)
    session = page.context.new_cdp_session(page)
    for step, kind in enumerate(["touchStart"] + ["touchMove"] * 4):
        at = (start + (end - start) * step / 4) * size["width"]
        session.send("Input.dispatchTouchEvent", {
            "type": kind, "touchPoints": [{"x": at, "y": size["height"] / 2}],
        })
    session.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    session.detach()


def colour(node: Locator, of: str = "color") -> str:
    """The colour the browser paints *node*'s text in, or another part (``borderTopColor``)."""
    return str(node.evaluate("(node, of) => getComputedStyle(node)[of]", of))


def font_size(node: Locator) -> float:
    """The size, in pixels, of the letters of *node*."""
    return float(node.evaluate("node => parseFloat(getComputedStyle(node).fontSize)"))


def break_line(box: Locator, times: int = 1) -> None:
    """Press Shift+Enter in a text box: a new line; twice in a list or a quote leaves it."""
    for _ in range(times):
        box.press("Shift+Enter")


def test_formatted_text_arrives_and_is_unread_until_the_chat_is_opened(
    two_browsers: TwoBrowsers, shots: Shots,
) -> None:
    """Every kind of formatting, ``/me``, ``/shrug`` and emoji arrive; the unread count follows."""
    world = two_browsers
    owner, guest = sign_in_both(world)

    # The owner clicks the guest's row: the chat opens in an editor tab.
    mine = open_chat(world, owner, GUEST)
    expect(mine.locator(".uc-main .uc-status")).to_have_text("Online")
    expect(rows(mine)).to_have_count(0)

    # One message with everything, typed line by line.  The list of
    # suggestions finishes the mention; Shift+Enter breaks a line, goes on
    # with the quote or the list, and on an empty item leaves it.
    box = text_box(mine)
    box.press_sequentially("*bold* _italic_ ~strike~ `inline` :tada: @gu")
    expect(mine.locator(".uc-main .uc-suggest [role=option]")).to_have_count(1)
    box.press("Enter")
    break_line(box)
    box.press_sequentially(f"see {LINK}")
    break_line(box)
    box.press_sequentially("> a quote")
    break_line(box, 2)
    box.press_sequentially("- first")
    break_line(box)
    box.press_sequentially("second")
    break_line(box, 2)
    box.press_sequentially("```python")
    break_line(box)
    box.press_sequentially('print("hi")')
    break_line(box)
    box.press_sequentially("```")
    expect(box).to_have_value(
        "*bold* _italic_ ~strike~ `inline` :tada: @guest \n"
        f"see {LINK}\n> a quote\n- first\n- second\n```python\nprint(\"hi\")\n```"
    )
    box.press("Enter")
    expect(rows(mine)).to_have_count(1)

    # "/me" with an emoji the list of suggestions finishes, "/shrug", and
    # one emoji alone, picked in the emoji picker.
    box.press_sequentially("/me waves :wav")
    expect(mine.locator(".uc-main .uc-suggest [role=option]").first).to_contain_text(":wave:")
    box.press("Enter")
    expect(box).to_have_value("/me waves :wave: ")
    box.press("Enter")
    send(mine, "/shrug who knows")
    mine.locator('.uc-main .uc-actions [data-act="emoji"]').click()
    owner.locator(".uc-picker-search").fill("tada")
    owner.locator(".uc-picker-search").press("Enter")
    expect(box).to_have_value("🎉")
    box.press("Enter")
    expect(rows(mine)).to_have_count(4)
    expect(mine.locator(".uc-row.uc-unsent")).to_have_count(0)

    # The guest has four unread messages: the folded subpanel's header says
    # so, and the owner's row does once the subpanel is unfolded.
    expect(guest.locator("#meta-users-unread")).to_be_visible()
    expect(guest.locator("#meta-users-unread")).to_have_text("4")
    owners_row = world.user_row(guest, OWNER)
    expect(owners_row.locator(".user-unread")).to_have_text("4")

    # The guest opens the chat: the messages are there, formatted, and
    # nothing is unread any more, on the row and on the folded header.
    theirs = open_chat(world, guest, OWNER)
    expect(rows(theirs)).to_have_count(4)
    show_side_panel(guest)
    expect(owners_row).to_be_visible()
    expect(owners_row.locator(".user-unread")).to_have_count(0)
    guest.click("#meta-users .meta-section-toggle")
    expect(owners_row).to_be_hidden()
    expect(guest.locator("#meta-users-unread")).to_be_hidden()
    expect(owner.locator("#meta-users-unread")).to_be_hidden()

    for view, mention in ((theirs, ".uc-mention.uc-mention-own"), (mine, ".uc-mention")):
        text = rows(view).nth(0).locator(".uc-body .uc-text")
        expect(text.locator("strong")).to_have_text("bold")
        expect(text.locator("em")).to_have_text("italic")
        expect(text.locator("s")).to_have_text("strike")
        expect(text.locator("code.uc-code-inline")).to_have_text("inline")
        expect(text.locator(".uc-emoji")).to_have_text("🎉")
        expect(text.locator(mention)).to_have_text("@guest")
        expect(text.locator("a.uc-link")).to_have_text(LINK)
        expect(text.locator("a.uc-link")).to_have_attribute("href", LINK)
        expect(text.locator("blockquote")).to_have_text("a quote")
        expect(text.locator("ul > li")).to_have_text(["first", "second"])
        code = text.locator("pre.uc-code code.hljs")
        expect(code).to_have_text('print("hi")')
        expect(code.locator(".hljs-string")).to_have_text('"hi"')
        assert colour(code.locator(".hljs-string")) != colour(code)
        action = rows(view).nth(1).locator(".uc-text")
        expect(action).to_have_class("uc-text uc-action")
        expect(action).to_have_text("waves 👋")
        expect(action).to_have_css("font-style", "italic")
        expect(rows(view).nth(2).locator(".uc-text")).to_have_text(f"who knows {SHRUG}")
        jumbo = rows(view).nth(3).locator(".uc-text")
        expect(jumbo).to_have_class("uc-text uc-jumbo")
        expect(jumbo).to_have_text("🎉")
        assert font_size(jumbo) > 1.5 * font_size(action)
    expect(mine.locator(".uc-mention-own")).to_have_count(0)

    click_into(text_box(theirs))
    shots.take("text", owner, guest)


def test_a_thread_reactions_an_edit_and_a_deletion_are_the_same_on_both_pages(
    two_browsers: TwoBrowsers, shots: Shots,
) -> None:
    """What is done to a message reaches the other user: replies, reactions, an edit, a deletion."""
    world = two_browsers
    owner, guest = sign_in_both(world)
    mine = open_chat(world, owner, GUEST)
    theirs = open_chat(world, guest, OWNER)
    texts = [
        "Shall we ship on Friday?", "The build is green.", "Lunch at noon?", "Wrong window, sorry.",
    ]
    for text in texts:
        send(mine, text)
    expect(rows(theirs).locator(".uc-text")).to_have_text(texts)
    both = (mine, theirs)

    # The guest answers the first message in a thread: the thread pane
    # opens beside the conversation with the message in it, the reply
    # stays out of the conversation, and both pages count it there.
    bar_button(rows(theirs).nth(0), "Reply in thread").click()
    expect(theirs.locator(".uc-thread")).to_be_visible()
    expect(rows(theirs, "thread").locator(".uc-text")).to_have_text(texts[:1])
    send(theirs, "Friday is fine.", "thread")
    for view in both:
        expect(rows(view).nth(0).locator(".uc-thread-link")).to_have_text(
            re.compile(r"^1 reply\s*Last reply \d")
        )
        expect(rows(view)).to_have_count(4)

    # The owner opens the thread with a click on "1 reply" and answers
    # too: two replies on both pages, in both thread panes.
    rows(mine).nth(0).locator(".uc-thread-link").click()
    expect(rows(mine, "thread").locator(".uc-text")).to_have_text([texts[0], "Friday is fine."])
    send(mine, "Then Friday it is.", "thread")
    for view in both:
        expect(rows(view).nth(0).locator(".uc-thread-link")).to_have_text(
            re.compile(r"^2 replies\s*Last reply \d")
        )
        expect(rows(view, "thread").locator(".uc-text")).to_have_text(
            [texts[0], "Friday is fine.", "Then Friday it is."]
        )

    # The guest deletes their reply: it is a tombstone in both thread
    # panes, and one reply is counted on both pages.
    delete(rows(theirs, "thread").nth(1), "owner")
    for view in both:
        expect(rows(view).nth(0).locator(".uc-thread-link")).to_have_text(
            re.compile(r"^1 reply\s*Last reply \d")
        )
        expect(rows(view, "thread").nth(1).locator(".uc-tombstone")).to_have_text(
            "This message was deleted."
        )
        expect(rows(view, "thread").locator(".uc-text")).to_have_text(
            [texts[0], "Then Friday it is."]
        )

    # A reaction of each user on the second message.  The guest takes a
    # thumb from the picker, the owner a party popper and then presses
    # the guest's pill: a pill counts who gave it, and is highlighted
    # for the one who did.
    react(rows(theirs).nth(1), "thumbsup")
    for view, pressed in ((theirs, "true"), (mine, "false")):
        pill = rows(view).nth(1).locator(".uc-reaction[data-emoji]")
        expect(pill).to_have_count(1)
        expect(pill.locator(".uc-reaction-emoji")).to_have_text("👍")
        expect(pill.locator(".uc-reaction-count")).to_have_text("1")
        expect(pill).to_have_attribute("aria-pressed", pressed)
        expect(pill).to_have_attribute("aria-label", "guest reacted with :+1:")
    react(rows(mine).nth(1), "tada")
    for view, thumb, popper in ((theirs, "true", "false"), (mine, "false", "true")):
        pills = rows(view).nth(1).locator(".uc-reaction[data-emoji]")
        expect(pills.locator(".uc-reaction-emoji")).to_have_text(["👍", "🎉"])
        expect(pills.locator(".uc-reaction-count")).to_have_text(["1", "1"])
        expect(pills.nth(0)).to_have_attribute("aria-pressed", thumb)
        expect(pills.nth(1)).to_have_attribute("aria-pressed", popper)
        order = (0, 1) if thumb == "true" else (1, 0)
        own, other = pills.nth(order[0]), pills.nth(order[1])
        assert colour(own, "borderTopColor") != colour(other, "borderTopColor")
        assert colour(own, "backgroundColor") != colour(other, "backgroundColor")
    rows(mine).nth(1).locator('.uc-reaction[data-emoji="👍"]').click()
    for view in both:
        pills = rows(view).nth(1).locator(".uc-reaction[data-emoji]")
        expect(pills.locator(".uc-reaction-count")).to_have_text(["2", "1"])
        expect(pills.nth(0)).to_have_attribute("aria-pressed", "true")
        expect(pills.nth(0)).to_have_attribute("aria-label", "guest, owner reacted with :+1:")

    # The owner edits the third message with the Edit button: the text
    # box holds the text under "Editing a message", Enter saves it, and
    # both pages show the new text as edited.
    bar_button(rows(mine).nth(2), "Edit").click()
    expect(mine.locator(".uc-main .uc-edit-bar")).to_be_visible()
    expect(mine.locator(".uc-main .uc-edit-label")).to_have_text("Editing a message")
    expect(text_box(mine)).to_have_value(texts[2])
    text_box(mine).fill("Lunch at one?")
    text_box(mine).press("Enter")
    expect(mine.locator(".uc-main .uc-edit-bar")).to_be_hidden()
    for view in both:
        expect(rows(view).nth(2).locator(".uc-text")).to_have_text("Lunch at one? (edited)")
        expect(rows(view).nth(2).locator(".uc-edited")).to_have_text("(edited)")

    # The owner deletes the fourth message: a tombstone on both pages,
    # with nothing to do to it any more.
    delete(rows(mine).nth(3), "guest")
    for view in both:
        gone = rows(view).nth(3)
        expect(gone).to_have_class(re.compile(r"\buc-deleted\b"))
        expect(gone.locator(".uc-tombstone")).to_have_text("This message was deleted.")
        expect(gone.locator(".uc-text")).to_have_count(0)
        gone.hover()
        expect(gone.locator(".uc-bar button")).to_have_count(0)
        expect(rows(view)).to_have_count(4)

    shots.take("around", owner, guest)


def test_typing_a_quote_the_up_arrow_mark_unread_and_the_presence_dot(
    two_browsers: TwoBrowsers, shots: Shots,
) -> None:
    """What one user sees of the other (typing, online or not), and a conversation's small tools."""
    world = two_browsers
    owner, guest = sign_in_both(world)
    mine = open_chat(world, owner, GUEST)
    theirs = open_chat(world, guest, OWNER)
    status = mine.locator(".uc-main .uc-status")
    dot = mine.locator(".uc-main .uc-dot")
    both = (mine, theirs)

    # While the guest types, the owner's header says so; the message
    # that was typed ends it, sooner than it ends by itself.
    expect(status).to_have_text("Online")
    began = type_and_send(text_box(theirs), status, "Are you", " there?")
    expect(rows(mine).locator(".uc-text")).to_have_text(["Are you there?"])
    expect_typing_ended(status, began)

    # The owner quotes the message into the text box and answers under
    # the quote.
    bar_button(rows(mine).nth(0), "Quote in a reply").click()
    expect(text_box(mine)).to_be_focused()
    expect(text_box(mine)).to_have_value("> Are you there?\n")
    text_box(mine).press_sequentially("Yes, here.")
    text_box(mine).press("Enter")
    for view in both:
        answer = rows(view).nth(1).locator(".uc-text")
        expect(answer.locator("blockquote")).to_have_text("Are you there?")
        expect(answer.locator(":scope > p")).to_have_text("Yes, here.")

    # Up-arrow in the empty text box takes the owner's last message
    # into it; Escape leaves the message as it is.  Up-arrow again, a
    # sentence more and Enter: both pages show the message as edited.
    edit_bar = mine.locator(".uc-main .uc-edit-bar")
    text_box(mine).press("ArrowUp")
    expect(edit_bar).to_be_visible()
    expect(text_box(mine)).to_have_value("> Are you there?\nYes, here.")
    text_box(mine).press("Escape")
    expect(edit_bar).to_be_hidden()
    expect(text_box(mine)).to_have_value("")
    text_box(mine).press("ArrowUp")
    text_box(mine).press_sequentially(" Just back.")
    text_box(mine).press("Enter")
    expect(edit_bar).to_be_hidden()
    for view in both:
        answer = rows(view).nth(1).locator(".uc-text")
        expect(answer.locator("blockquote")).to_have_text("Are you there?")
        expect(answer.locator(":scope > p")).to_have_text("Yes, here. Just back. (edited)")
        expect(rows(view)).to_have_count(2)

    # The guest answers that in a thread, which the owner does not open:
    # the owner's header says that the guest types all the same, and the
    # reply ends it as a message of the conversation does.
    bar_button(rows(theirs).nth(1), "Reply in thread").click()
    expect(theirs.locator(".uc-thread")).to_be_visible()
    began = type_and_send(text_box(theirs, "thread"), status, "Good", " to know.")
    expect(rows(mine).nth(1).locator(".uc-thread-link")).to_have_text(re.compile(r"^1 reply"))
    expect_typing_ended(status, began)
    expect(mine.locator(".uc-thread")).to_be_hidden()
    theirs.locator(".uc-thread").get_by_role("button", name="Close the thread").click()
    expect(theirs.locator(".uc-thread")).to_be_hidden()

    # The guest marks the answer as unread: the page says so, "New"
    # stands over the message, and the owner's row counts it again
    # although the guest is looking at the chat.
    new = ".uc-main .uc-divider.uc-new"
    expect(theirs.locator(new)).to_have_count(0)
    bar_button(rows(theirs).nth(1), "Mark unread from here").click()
    expect(theirs.locator(".uc-say")).to_have_text("Marked as unread from here.")
    expect(theirs.locator(new)).to_have_text("New")
    expect(theirs.locator(f"{new} + .uc-row .uc-text > p")).to_have_text(
        "Yes, here. Just back. (edited)"
    )
    show_side_panel(guest)
    owners_row = world.user_row(guest, OWNER)
    expect(owners_row.locator(".user-unread")).to_have_text("1")

    # The guest closes the browser: the dot beside the guest's name goes
    # grey, in the chat's header and on the guest's row.
    green = colour(dot, "backgroundColor")
    expect(dot).to_have_attribute("title", "Online")
    profile = guest.context
    guest.close()
    expect(status).to_have_text("Offline")
    expect(dot).to_have_attribute("title", "Offline")
    assert colour(dot, "backgroundColor") != green
    show_side_panel(owner)
    guests_row = world.user_row(owner, GUEST)
    expect(guests_row.get_by_role("img", name="offline", exact=True)).to_be_visible()
    shots.take("presence-offline", owner)

    # The guest opens the browser again: the dots are green again.  The
    # message is still unread; opening the chat reads it, under "New".
    guest = profile.new_page()
    guest.goto(world.url)
    expect(status).to_have_text("Online")
    expect(dot).to_have_attribute("title", "Online")
    assert colour(dot, "backgroundColor") == green
    expect(guests_row.get_by_role("img", name="online", exact=True)).to_be_visible()
    owners_row = world.user_row(guest, OWNER)
    expect(owners_row.locator(".user-unread")).to_have_text("1")
    theirs = open_chat(world, guest, OWNER)
    expect(theirs.locator(f"{new} + .uc-row .uc-text > p")).to_have_text(
        "Yes, here. Just back. (edited)"
    )
    show_side_panel(guest)
    expect(owners_row.locator(".user-unread")).to_have_count(0)

    click_into(text_box(mine))
    click_into(text_box(theirs))
    shots.take("presence", owner, guest)


def test_files_a_picture_several_files_in_one_message_and_one_too_large(
    two_browsers: TwoBrowsers, shots: Shots, tmp_path: Path,
) -> None:
    """Files go through the tunnel server's store and come out of it as they went in."""
    world = two_browsers
    owner, guest = sign_in_both(world)
    mine = open_chat(world, owner, GUEST)
    theirs = open_chat(world, guest, OWNER)

    # A picture, chosen with the file chooser: the guest sees it in the
    # message, saves the bytes the owner sent, and sees it in full after
    # a click on it.
    Image.new("RGB", (320, 200), (30, 120, 160)).save(tmp_path / "shot.png")
    choose_files(mine, tmp_path / "shot.png")
    send_files(mine, "Here is the screenshot.")
    message = rows(theirs).nth(0)
    expect(message.locator(".uc-text")).to_have_text("Here is the screenshot.")
    picture = message.get_by_role("button", name="Image shot.png")
    expect(picture.locator("img")).to_be_visible()
    expect(picture.locator("img")).to_have_js_property("naturalWidth", 320)
    expect(picture.locator("img")).to_have_js_property("naturalHeight", 200)
    saved = downloaded(message.get_by_role("button", name="Download shot.png"))
    assert saved == ("shot.png", (tmp_path / "shot.png").read_bytes())
    picture.click()
    lightbox = guest.get_by_role("dialog", name="shot.png")
    expect(lightbox.locator("img")).to_be_visible()
    expect(lightbox.locator("img")).to_have_js_property("naturalWidth", 320)
    lightbox.get_by_role("button", name="Close").click()
    expect(lightbox).to_have_count(0)

    # Four files in one message, chosen together with a fifth that is
    # taken off again: a document, a JSON text, a web page and a file
    # of no known kind.  The daemon takes three files of a page at
    # once, so the page sends three and lets the two texts, whose first
    # lines it reads before, wait their turn.  The tunnel server gets
    # none of them yet: each is held as the daemon begins to send it on.
    data = os.urandom(300_000)
    (tmp_path / "report.pdf").write_bytes(PDF)
    (tmp_path / "config.json").write_text(CONFIG)
    (tmp_path / "page.html").write_text(HTML)
    (tmp_path / "build.bin").write_bytes(data)
    (tmp_path / "spare.bin").write_bytes(data)
    names = ["report.pdf", "config.json", "page.html", "build.bin"]
    chips = mine.locator(".uc-main .uc-chip")
    with StoresHeld() as stores:
        choose_files(mine, *(tmp_path / name for name in [*names, "spare.bin"]))
        expect(chips).to_have_class([UPLOADING, WAITING, WAITING, UPLOADING, UPLOADING])
        stores.wait_for(3)
        # A file taken off while the daemon sends it on counts there
        # until that has ended: the daemon refuses the text whose turn
        # it now is, and the page lets it wait again (it tries once a
        # second) instead of failing it.
        mine.locator(".uc-main").get_by_role("button", name="Remove spare.bin").click()
        expect(chips).to_have_class([UPLOADING, WAITING, WAITING, UPLOADING])
    # The tunnel server takes the files; each one it has lets the next
    # begin.  Each has a card with its name, its kind and its size on
    # both pages.
    expect(mine.locator(".uc-main .uc-chip-name")).to_have_text(names)
    send_files(mine, "The report and what it was made from.", count=4)
    for view in (mine, theirs):
        expect(rows(view).nth(1).locator(".uc-text")).to_have_text(
            "The report and what it was made from."
        )
        files = rows(view).nth(1).locator(".uc-file")
        expect(files.locator(".uc-file-name")).to_have_text(names)
        expect(files.locator(".uc-file-info")).to_have_text(
            [
                f"PDF · {len(PDF)} B", f"JSON · {len(CONFIG)} B", f"Text · {len(HTML)} B",
                "BIN · 293 KB",
            ]
        )
    files = rows(theirs).nth(1).locator(".uc-file")

    # The document and the unknown file are cards with a download
    # button: the guest saves the bytes the owner sent.
    for card, name, sent in ((files.nth(0), "report.pdf", PDF), (files.nth(3), "build.bin", data)):
        expect(card).to_have_class("uc-file uc-file-file")
        assert downloaded(card.get_by_role("button", name=f"Download {name}")) == (name, sent)

    # The JSON text shows its first lines, coloured, and all of it
    # after "Show all".
    code = files.nth(1).locator("pre.uc-snippet code.hljs")
    expect(code).to_contain_text('"ports": [')
    expect(code).not_to_contain_text("the end")
    expect(code.locator(".hljs-attr").first).to_have_text('"name"')
    expect(code.locator(".hljs-string").first).to_have_text('"kiss"')
    assert colour(code.locator(".hljs-string").first) != colour(code)
    files.nth(1).get_by_role("button", name="Show all").click()
    expect(code).to_have_text(CONFIG)

    # The web page is shown as the text it is and nothing of it is
    # rendered: no heading, no script that runs.  Its four lines are
    # all of it, so the card offers no "Show all".  The guest saves it
    # as it was sent.
    code = files.nth(2).locator("pre.uc-snippet code.hljs")
    expect(code).to_have_text(HTML)
    expect(code.locator("*")).to_have_count(0)
    expect(files.nth(2).get_by_role("button", name="Show all")).to_have_count(0)
    for page in (owner, guest):
        expect(page.locator("#shouted")).to_have_count(0)
        expect(page).not_to_have_title("taken over")
    saved = downloaded(files.nth(2).get_by_role("button", name="Download page.html"))
    assert saved == ("page.html", HTML.encode())

    # A file larger than the tunnel server stores is refused at once, in
    # a sentence that names the limit; nothing is attached.
    (tmp_path / "video.bin").write_bytes(bytes(3 << 19))
    choose_files(mine, tmp_path / "video.bin")
    expect(mine.locator(".uc-main .uc-notice")).to_have_text(
        "video.bin is 1.5 MB. The largest file a message can hold is 1.0 MB."
    )
    expect(mine.locator(".uc-main .uc-chip")).to_have_count(0)
    expect(rows(mine)).to_have_count(2)

    shots.take("files", owner, guest)


def test_a_snippet_a_pasted_picture_and_files_dragged_into_the_chat(
    two_browsers: TwoBrowsers, shots: Shots, tmp_path: Path,
) -> None:
    """Files not chosen from a disk: a snippet, a pasted picture, files dropped on the chat."""
    world = two_browsers
    owner, guest = sign_in_both(world, permissions=["clipboard-read", "clipboard-write"])
    mine = open_chat(world, owner, GUEST)
    theirs = open_chat(world, guest, OWNER)
    chips = mine.locator(".uc-main .uc-chip-name")

    # A snippet: the owner pastes a Python text into the snippet dialog.
    # The guest sees its first lines, coloured as Python, and all of it
    # after "Show all".
    mine.locator(".uc-main .uc-actions").get_by_role("button", name="Create a snippet").click()
    dialog = owner.get_by_role("dialog", name="Create a snippet")
    dialog.get_by_label("Title (optional)").fill("Fibonacci")
    dialog.get_by_label("Language").select_option(label="Python")
    copy(owner, "text/plain", SNIPPET.encode())
    dialog.get_by_role("textbox", name="Text").focus()
    owner.keyboard.press("Control+V")
    expect(dialog.get_by_role("textbox", name="Text")).to_have_value(SNIPPET)
    dialog.get_by_role("button", name="Add to the message").click()
    expect(chips).to_have_text("Fibonacci.py")
    send_files(mine)
    snippet = rows(theirs).nth(0).locator(".uc-file-text")
    expect(snippet.locator(".uc-file-name")).to_have_text("Fibonacci")
    expect(snippet.locator(".uc-file-info")).to_have_text(f"Python · {len(SNIPPET)} B")
    code = snippet.locator("pre.uc-snippet code.hljs")
    expect(code).to_contain_text("return a")
    expect(code).not_to_contain_text("done")
    expect(code.locator(".hljs-keyword").first).to_have_text("def")
    assert colour(code.locator(".hljs-keyword").first) != colour(code)
    snippet.get_by_role("button", name="Show all").click()
    expect(code).to_have_text(SNIPPET)
    expect(code.locator(".hljs-string").last).to_have_text('"done"')
    expect(snippet.get_by_role("button", name="Show less")).to_be_visible()

    # A picture copied elsewhere and pasted into the text box with
    # Ctrl+V is attached to the message: the guest sees it.
    Image.new("RGB", (64, 48), (200, 30, 30)).save(tmp_path / "red.png")
    copy(owner, "image/png", (tmp_path / "red.png").read_bytes())
    click_into(text_box(mine))
    owner.keyboard.press("Control+V")
    expect(chips).to_have_text("image.png")
    send_files(mine, "From the clipboard.")
    pasted = rows(theirs).nth(1).get_by_role("button", name="Image image.png")
    expect(pasted.locator("img")).to_have_js_property("naturalWidth", 64)
    expect(pasted.locator("img")).to_have_js_property("naturalHeight", 48)

    # Two files dragged from the desktop over the chat: the chat says
    # that they can be dropped.  Dragged on, off the chat, nothing is
    # attached; dropped on the chat, both are, and the guest gets them
    # in one message.
    (tmp_path / "notes.txt").write_text("Milk\nEggs\n")
    dragged = [tmp_path / "notes.txt", tmp_path / "red.png"]
    conversation = mine.locator(".uc-main")
    drag_files(conversation, dragged, "dragEnter", "dragOver")
    expect(mine.locator(".uc-drop")).to_be_visible()
    expect(mine.locator(".uc-drop")).to_have_text("Drop the files here to attach them")
    drag_files(owner.locator("#task-input"), dragged, "dragOver", "dragCancel")
    expect(mine.locator(".uc-drop")).to_be_hidden()
    expect(chips).to_have_count(0)
    drag_files(conversation, dragged, "dragEnter", "dragOver", "drop")
    expect(mine.locator(".uc-drop")).to_be_hidden()
    expect(chips).to_have_text(["notes.txt", "red.png"])
    expect(text_box(mine)).to_be_focused()
    send_files(mine, count=2)
    dropped = rows(theirs).nth(2).locator(".uc-file")
    expect(dropped.nth(0).locator(".uc-file-name")).to_have_text("notes.txt")
    expect(dropped.nth(0).locator("pre.uc-snippet code")).to_have_text("Milk\nEggs\n")
    expect(dropped.nth(0).get_by_role("button", name="Show all")).to_have_count(0)
    picture = dropped.nth(1).get_by_role("button", name="Image red.png").locator("img")
    expect(picture).to_have_js_property("naturalWidth", 64)

    shots.take("paste-drop", owner, guest)


def test_recorded_voice_and_video_clips_play_for_the_other_user(
    two_browsers: TwoBrowsers, shots: Shots,
) -> None:
    """Clips taken with Chromium's stand-in microphone and camera are played by the other user."""
    world = two_browsers
    owner, guest = sign_in_both(world)
    mine = open_chat(world, owner, GUEST)
    theirs = open_chat(world, guest, OWNER)

    # Both can record a sound, a film and the screen.
    for view in (mine, theirs):
        actions = view.locator(".uc-main .uc-actions")
        for name in ("Record an audio clip", "Record a video clip", "Record the screen"):
            expect(actions.get_by_role("button", name=name)).to_be_enabled()

    # The guest records a voice clip and sends it: the owner plays it to
    # its end, and the player knows how long it is.
    bar = record(theirs, "Record an audio clip", "Audio clip")
    bar.get_by_role("button", name="Done").click()
    expect(bar).to_be_hidden()
    expect(theirs.locator(".uc-main .uc-chip-name")).to_have_text("Audio clip.webm")
    send_files(theirs)
    sound = rows(mine).nth(0).locator(".uc-file-audio")
    expect(sound.locator(".uc-file-info")).to_have_text(re.compile(r"^0:0[1-9] · \d"))
    sound.get_by_role("button", name="Play Audio clip.webm").click()
    assert 0.5 < played_seconds(sound.locator("audio")) < 60

    # The owner records a video clip, looking at what the camera takes,
    # and sends it with a line of text: the guest plays it to its end.
    bar = record(mine, "Record a video clip", "Video clip")
    expect(bar.locator("video.uc-rec-preview")).to_be_visible()
    expect(bar.locator("video.uc-rec-preview")).to_have_js_property("readyState", 4)
    bar.get_by_role("button", name="Done").click()
    expect(bar).to_be_hidden()
    expect(mine.locator(".uc-main .uc-chip-name")).to_have_text("Video clip.webm")
    send_files(mine, "Look at this.")
    film = rows(theirs).nth(1).locator(".uc-file-video")
    expect(rows(theirs).nth(1).locator(".uc-text")).to_have_text("Look at this.")
    expect(film.locator(".uc-file-info")).to_have_text(re.compile(r"^0:0[1-9] · \d"))
    film.get_by_role("button", name="Play Video clip.webm").click()
    assert 0.5 < played_seconds(film.locator("video")) < 60
    assert film.locator("video").evaluate("node => node.videoWidth * node.videoHeight") > 0

    shots.take("recording", owner, guest)


def test_a_message_sent_while_the_tunnel_server_is_away_arrives_once(
    two_browsers: TwoBrowsers, shots: Shots,
) -> None:
    """A tunnel server that hangs, and one that is restarted: the message arrives once."""
    world = two_browsers
    owner, guest = sign_in_both(world)
    mine = open_chat(world, owner, GUEST)
    theirs = open_chat(world, guest, OWNER)
    texts = ["Before the trouble."]
    send(mine, texts[0])
    expect(rows(theirs).locator(".uc-text")).to_have_text(texts)

    # The tunnel server hangs for a moment while the owner sends: the
    # message says "Sending…" until the server goes on, then both have it.
    texts.append("Sent while the server hung.")
    world.real.hold(True)
    try:
        text_box(mine).fill(texts[1])
        text_box(mine).press("Enter")
        expect(rows(mine).nth(1).locator(".uc-sending")).to_have_text("Sending…")
        expect(rows(theirs)).to_have_count(1)
    finally:
        world.real.hold(False)
    expect(mine.locator(".uc-row.uc-unsent")).to_have_count(0)
    for view in (mine, theirs):
        expect(rows(view).locator(".uc-text")).to_have_text(texts)

    # The tunnel server is stopped while the owner sends: the message is
    # not sent, and says why.  The server is started again and the owner
    # presses "Try again": both have the message, once.
    world.real.stop()
    texts.append("Sent while the server was down.")
    text_box(mine).fill(texts[2])
    text_box(mine).press("Enter")
    unsent = rows(mine).nth(2)
    expect(unsent.locator(".uc-send-error")).to_have_text(
        "Not sent. The KISS tunnel server cannot be reached; try again later."
    )
    expect(rows(theirs)).to_have_count(2)
    shots.take("outage-down", owner, guest)
    world.real.start()
    unsent.get_by_role("button", name="Try again").click()
    expect(mine.locator(".uc-row.uc-unsent")).to_have_count(0)
    for view in (mine, theirs):
        expect(rows(view).locator(".uc-text")).to_have_text(texts)

    # What the guest answers reaches the owner: the daemon follows the
    # new server's events.  Opened again, the chat holds every message once.
    texts.append("All three are here.")
    send(theirs, texts[3])
    expect(rows(mine).locator(".uc-text")).to_have_text(texts)
    guest.locator("#content-tab-list .chat-tab-close").click()
    expect(guest.locator(".user-chat-tab-view")).to_have_count(0)
    theirs = open_chat(world, guest, OWNER)
    expect(rows(theirs).locator(".uc-text")).to_have_text(texts)

    shots.take("outage", owner, guest)


def test_a_guest_whose_network_was_away_finds_what_was_sent_meanwhile_once(
    two_browsers: TwoBrowsers, shots: Shots,
) -> None:
    """The guest's network goes away and comes back: both pages hold every message once."""
    world = two_browsers
    owner, guest = sign_in_both(world)
    mine = open_chat(world, owner, GUEST)
    theirs = open_chat(world, guest, OWNER)
    status = mine.locator(".uc-main .uc-status")
    texts = ["Before the trouble."]
    send(mine, texts[0])
    expect(rows(theirs).locator(".uc-text")).to_have_text(texts)

    # The guest's network goes away.  The guest, whose page has not
    # heard of the trouble, writes: the message waits.
    guest.context.set_offline(True)
    waiting = "Sent without a network."
    text_box(theirs).fill(waiting)
    text_box(theirs).press("Enter")
    expect(rows(theirs).nth(1).locator(".uc-sending")).to_have_text("Sending…")

    # The daemon gives up a browser that answers no more, which takes
    # it a while.  The owner then sees the guest offline and writes all
    # the same; neither page has the other's message.
    expect(status).to_have_text("Offline", timeout=GIVEN_UP_MS)
    texts.append("Sent while you were away.")
    send(mine, texts[1])
    expect(rows(mine).locator(".uc-text")).to_have_text(texts)
    expect(rows(theirs).locator(".uc-text")).to_have_text([texts[0], waiting])
    shots.take("offline-away", owner, guest)

    # The network is back: the page finds the daemon again, the waiting
    # message is sent, and both pages hold all three, once, in the
    # order the tunnel server got them.
    guest.context.set_offline(False)
    texts.append(waiting)
    expect(theirs.locator(".uc-row.uc-unsent")).to_have_count(0)
    for view in (mine, theirs):
        expect(rows(view).locator(".uc-text")).to_have_text(texts)
    expect(status).to_have_text("Online")

    # The two go on chatting, without a reload; nothing is left unread.
    texts += ["Back again.", "Good."]
    send(theirs, texts[3])
    send(mine, texts[4])
    for view in (mine, theirs):
        expect(rows(view).locator(".uc-text")).to_have_text(texts)
    for page in (owner, guest):
        expect(page.locator("#meta-users-unread")).to_be_hidden()

    shots.take("offline", owner, guest)


def test_a_reload_and_a_reopened_browser_keep_the_history_and_the_unread_counts(
    two_browsers: TwoBrowsers, shots: Shots,
) -> None:
    """The tunnel server keeps the chat: a page that starts over finds its messages and counts."""
    world = two_browsers
    owner, guest = sign_in_both(world)
    mine = open_chat(world, owner, GUEST)
    theirs = open_chat(world, guest, OWNER)
    texts = ["First.", "Second.", "Third."]
    send(mine, texts[0])
    send(theirs, texts[1])
    new = ".uc-main .uc-divider.uc-new + .uc-row .uc-text"

    # The guest closes the chat's tab; what the owner sends then is unread.
    guest.locator("#content-tab-list .chat-tab-close").click()
    send(mine, texts[2])
    expect(world.user_row(guest, OWNER).locator(".user-unread")).to_have_text("1")

    # The guest reloads the page: no tab comes back, the count is the
    # same, and the chat opened again holds the same messages.
    guest.reload()
    owners_row = world.user_row(guest, OWNER)
    expect(owners_row.locator(".user-unread")).to_have_text("1")
    expect(guest.locator("#content-tab-list .chat-tab-label")).to_have_count(0)
    theirs = open_chat(world, guest, OWNER)
    expect(rows(theirs).locator(".uc-text")).to_have_text(texts)
    expect(theirs.locator(new)).to_have_text(texts[2])
    show_side_panel(guest)
    expect(owners_row.locator(".user-unread")).to_have_count(0)

    # The guest closes the browser: the owner sees that, and writes on.
    profile = guest.context
    guest.close()
    expect(mine.locator(".uc-main .uc-status")).to_have_text("Offline")
    texts += ["Fourth.", "Fifth."]
    send(mine, texts[3])
    send(mine, texts[4])

    # The browser opened again remembers who signed in: the two messages
    # are counted as unread, and the chat shows them under "New".
    guest = profile.new_page()
    guest.goto(world.url)
    owners_row = world.user_row(guest, OWNER)
    expect(owners_row.locator(".user-unread")).to_have_text("2")
    expect(mine.locator(".uc-main .uc-status")).to_have_text("Online")
    theirs = open_chat(world, guest, OWNER)
    expect(rows(theirs).locator(".uc-text")).to_have_text(texts)
    expect(theirs.locator(new)).to_have_text(texts[3])
    show_side_panel(guest)
    expect(owners_row.locator(".user-unread")).to_have_count(0)

    shots.take("reload", owner, guest)


def test_the_own_row_opens_notes_that_nobody_else_reads(
    two_browsers: TwoBrowsers, shots: Shots,
) -> None:
    """A user's own row is a notepad: its notes are kept, and they are no message to anybody."""
    world = two_browsers
    owner, guest = sign_in_both(world)

    # The owner clicks their own row: a tab titled "Notes", which names
    # nobody as online or typing.
    world.user_row(owner, OWNER).click()
    expect(owner.locator("#content-tab-list .chat-tab-label")).to_have_text("Notes")
    notes = owner.locator(".user-chat-tab-view .uc-view")
    expect(notes.locator(".uc-main .uc-peer")).to_have_text("Notes")
    expect(notes.locator(".uc-main .uc-status")).to_have_text("Only you can read them")
    expect(notes.locator(".uc-main .uc-dot")).to_be_hidden()
    expect(notes.locator(".uc-blank")).to_be_hidden()
    expect(rows(notes)).to_have_count(0)

    # Notes are written as messages are, and can be taken back; nobody
    # answers, and nothing is unread for anybody.
    texts = ["buy milk", "call Kim"]
    send(notes, "buy *milk*")
    send(notes, texts[1])
    slip = send(notes, "a slip")
    bar_button(slip, "Delete").click()
    dialog = owner.get_by_role("dialog", name="Delete this message?")
    expect(dialog.locator(".uc-dialog-text")).to_have_text("It cannot be brought back.")
    dialog.get_by_role("button", name="Delete").click()
    expect(slip.locator(".uc-tombstone")).to_have_text("This message was deleted.")
    expect(rows(notes).locator(".uc-text")).to_have_text(texts)
    expect(rows(notes).nth(0).locator(".uc-text strong")).to_have_text("milk")
    for page in (owner, guest):
        expect(page.locator("#meta-users-unread")).to_be_hidden()

    # The guest's notes are the guest's own: the owner's are not in them.
    world.user_row(guest, GUEST).click()
    theirs = guest.locator(".user-chat-tab-view .uc-view")
    expect(theirs.locator(".uc-main .uc-peer")).to_have_text("Notes")
    expect(theirs.locator(".uc-blank")).to_be_hidden()
    expect(rows(theirs)).to_have_count(0)
    send(theirs, "water the plants")
    shots.take("notes", owner, guest)

    # Nor are anybody's notes in the chat of the two, which the owner
    # opens in place of the notes.
    owner.locator("#content-tab-list .chat-tab-close").click()
    expect(rows(open_chat(world, owner, GUEST))).to_have_count(0)

    # A page that starts over finds its notes again, and those alone.  The owner, who lets
    # a guest sign in by now, is first told what the sandbox of the guest's programs cannot
    # prevent: the notice lies over the Users subpanel until the owner closes it.
    owner.reload()
    notice = owner.locator(".kiss-notification", has_text="run in a sandbox")
    notice.get_by_role("button", name="Dismiss notification").click()
    expect(notice).to_have_count(0)
    world.user_row(owner, OWNER).click()
    notes = owner.locator(".user-chat-tab-view .uc-view")
    expect(rows(notes).locator(".uc-text")).to_have_text(texts)
    expect(rows(notes)).to_have_count(3)


def test_without_a_tunnel_server_the_tab_says_so_and_the_rest_of_the_page_works(
    two_browsers: TwoBrowsers, shots: Shots,
) -> None:
    """The tunnel server is gone after the two signed in: no chat, and the page goes on working."""
    world = two_browsers
    owner, guest = sign_in_both(world)
    world.real.stop()

    # Each clicks the other's row: the tab opens and says that there is
    # no chat now, and why; nothing can be sent.  "Try again" asks the
    # tunnel server once more, which is still away: the tab says the same.
    for page, peer in ((owner, GUEST), (guest, OWNER)):
        opens = world.real.asked(OPENS)
        world.user_row(page, peer).click()
        expect(page.locator("#content-tab-list .chat-tab-label")).to_have_text(peer)
        view = page.locator(".user-chat-tab-view .uc-view")
        said = expect_no_chat(view, UNREACHABLE)
        said.get_by_role("button", name="Try again").click()
        assert world.real.asked(OPENS, opens + 2) == opens + 2, "the row asks, and the button"
        expect_no_chat(view, UNREACHABLE)
        send_button = view.locator(".uc-main .uc-actions").get_by_role("button", name="Send")
        expect(send_button).to_be_disabled()
        expect(rows(view)).to_have_count(0)
    shots.take("gone", owner, guest)

    # The rest of the page works.  The owner closes the tab and types
    # into the task box; Settings still names who can sign in.
    owner.locator("#content-tab-list .chat-tab-close").click()
    expect(owner.locator(".user-chat-tab-view")).to_have_count(0)
    owner.locator("#task-input").fill("Still here.")
    expect(owner.locator("#task-input")).to_have_value("Still here.")
    world.internet_settings(owner)
    expect(owner.locator("#allowed-users-list")).to_contain_text(GUEST)
    owner.click("#settings-panel-close")
    expect(owner.locator("#settings-overlay.open")).to_have_count(0)

    # The Users subpanel goes on saying who is there: the guest closes
    # the browser, and the guest's dot goes grey.
    guests_row = world.user_row(owner, GUEST)
    expect(guests_row.get_by_role("img", name="online", exact=True)).to_be_visible()
    guest.close()
    expect(guests_row.get_by_role("img", name="offline", exact=True)).to_be_visible()
    shots.take("gone-page", owner)

    # The owner clicks the guest's row once more, still too early.  Then
    # the tunnel server is back and the owner presses "Try again": the
    # chat opens, and takes a message.
    guests_row.click()
    view = owner.locator(".user-chat-tab-view .uc-view")
    said = expect_no_chat(view, UNREACHABLE)
    just_looked(world)
    world.real.start()
    said.get_by_role("button", name="Try again").click()
    expect(said).to_be_hidden()
    send(view, "Here again.")
    expect(rows(view).locator(".uc-text")).to_have_text(["Here again."])
    shots.take("gone-back", owner)


def test_a_tunnel_server_without_a_chat_is_named_and_nothing_is_sent_into_nothing(
    two_browsers: TwoBrowsers, shots: Shots,
) -> None:
    """A tunnel server that has no chat: the tab says so, and keeps what was typed.

    The tunnel server of the version before the chat cannot be built from
    this tree.  The one of this tree plays it: its address passes no request
    on to a route of the chat (``RealRelay.serve_chat``), and the tunnel
    server answers such a request as it answers one for any route it does
    not have.  All else is the tunnel server as it is, the sign-ins too.
    """
    world = two_browsers
    world.real.serve_chat(False)
    owner, guest = sign_in_both(world)

    # The owner clicks the guest's row: the tab opens, and says why
    # there is no conversation in it.
    world.user_row(owner, GUEST).click()
    expect(owner.locator("#content-tab-list .chat-tab-label")).to_have_text(GUEST)
    view = owner.locator(".user-chat-tab-view .uc-view")
    said = expect_no_chat(view, NO_CHAT)
    expect(rows(view)).to_have_count(0)

    # Nothing can be attached, recorded or sent; what is typed stays in
    # the text box, and Enter says why it is not sent.
    actions = view.locator(".uc-main .uc-actions")
    for name in ("Attach files", "Create a snippet", "Record an audio clip", "Send"):
        expect(actions.get_by_role("button", name=name)).to_be_disabled()
    click_into(text_box(view))
    text_box(view).press_sequentially("Anyone there?")
    text_box(view).press("Enter")
    expect(view.locator(".uc-main .uc-notice")).to_have_text("The chat is not open yet.")
    expect(text_box(view)).to_have_value("Anyone there?")
    expect(rows(view)).to_have_count(0)
    said.get_by_role("button", name="Try again").click()
    assert world.real.asked(OPENS, 2) == 2, "the row asks, and the button"
    expect_no_chat(view, NO_CHAT)
    expect(guest.locator("#meta-users-unread")).to_be_hidden()
    assert not world.real.asked(SENDS)
    shots.take("nochat", owner, guest)

    # The tunnel server gets its chat: "Try again" opens the conversation,
    # and what was typed is sent with the next Enter.  The guest's page
    # counts the message once the daemon has found the chat as well.
    just_looked(world)
    world.real.serve_chat(True)
    said.get_by_role("button", name="Try again").click()
    expect(said).to_be_hidden()
    expect(text_box(view)).to_have_value("Anyone there?")
    text_box(view).press("Enter")
    expect(rows(view).locator(".uc-text")).to_have_text(["Anyone there?"])
    expect(view.locator(".uc-row.uc-unsent")).to_have_count(0)
    expect(guest.locator("#meta-users-unread")).to_have_text("1", timeout=FOUND_MS)
    shots.take("nochat-opened", owner, guest)


def test_on_a_phone_the_chat_is_opened_read_and_answered_and_a_thread_is_followed(
    two_browsers: TwoBrowsers, shots: Shots,
) -> None:
    """The guest is on a phone: the chat fills the screen, and a thread takes its place."""
    world = two_browsers
    owner = world.owner_page(viewport=DESKTOP)
    world.allow(owner, GUEST)
    guest = world.guest_page(viewport=PHONE, has_touch=True, is_mobile=True, user_agent=ANDROID)
    asked = "Can you look at the *build* when you have a minute?"
    question = asked.replace("*", "")
    mine = open_chat(world, owner, GUEST)
    send(mine, asked)

    # A phone shows one screen at a time, and the others are a swipe
    # away.  The guest puts the hint that says so away and swipes to the
    # last screen, the task info: its folded Users subpanel counts the
    # message, and the owner's row does once the guest unfolds it.
    guest.get_by_role("button", name="Dismiss notification").tap()
    expect(guest.locator(".kiss-notification")).to_have_count(0)
    swipe(guest, "left")
    expect(guest.locator("#meta-panel")).to_be_in_viewport(ratio=1)
    expect(guest.locator("#meta-users-unread")).to_be_visible()
    expect(guest.locator("#meta-users-unread")).to_have_text("1")
    guest.locator("#meta-users .meta-section-toggle").tap()
    owners_row = guest.locator(f'#meta-users-list li[data-email="{OWNER}"]')
    expect(owners_row.locator(".user-unread")).to_have_text("1")
    shots.take("phone-users", owner, guest)

    # A tap on the row: the task info goes away and the chat takes the
    # screen from edge to edge, with the message in it and the text box
    # and its Send button on the screen.
    owners_row.tap()
    theirs = guest.locator(".user-chat-tab-view .uc-view")
    expect(guest.locator("#tab-list .chat-tab-label")).to_have_text([OWNER])
    expect(theirs.locator(".uc-main .uc-peer")).to_have_text(OWNER)
    expect(guest.locator("#meta-panel")).not_to_be_in_viewport()
    expect(rows(theirs).locator(".uc-text")).to_have_text([question])
    expect(rows(theirs).nth(0).locator("strong")).to_have_text("build")
    send_button = theirs.locator(".uc-main .uc-actions").get_by_role("button", name="Send")
    for part in (theirs, text_box(theirs), send_button):
        expect(part).to_be_in_viewport(ratio=1)
    screen = theirs.bounding_box()
    assert screen is not None and (screen["x"], screen["width"]) == (0, PHONE["width"])
    assert guest.evaluate("document.documentElement.scrollWidth") == PHONE["width"]

    # The guest answers: a tap into the text box, the words, a tap on
    # Send.  Back on the task info, the owner's row counts nothing.
    text_box(theirs).tap()
    text_box(theirs).press_sequentially("Hello from the phone.")
    send_button.tap()
    expect(text_box(theirs)).to_have_value("")
    expect(theirs.locator(".uc-row.uc-unsent")).to_have_count(0)
    for view in (mine, theirs):
        expect(rows(view).locator(".uc-text")).to_have_text([question, "Hello from the phone."])
    swipe(guest, "left")
    expect(owners_row).to_be_in_viewport(ratio=1)
    expect(owners_row.locator(".user-unread")).to_have_count(0)
    swipe(guest, "right")
    expect(guest.locator("#meta-panel")).not_to_be_in_viewport()

    # A tap on the owner's message shows what a finger can do with it: a
    # reaction, a thread, and the rest under "More actions".  The thread
    # takes the conversation's place on the screen, and the guest
    # answers in it.
    first = rows(theirs).nth(0)
    first.tap()
    expect(first.locator(".uc-bar").get_by_role("button")).to_have_count(3)
    first.locator(".uc-bar").get_by_role("button", name="Reply in thread", exact=True).tap()
    thread = theirs.locator(".uc-thread")
    expect(thread.locator(".uc-peer")).to_have_text("Thread")
    assert thread.bounding_box() == screen
    expect(rows(theirs, "thread").locator(".uc-text")).to_have_text([question])
    text_box(theirs, "thread").tap()
    text_box(theirs, "thread").press_sequentially("On it.")
    thread.locator(".uc-actions").get_by_role("button", name="Send").tap()
    expect(rows(theirs, "thread").locator(".uc-text")).to_have_text([question, "On it."])

    # At the desk the owner sees "1 reply", opens the thread beside the
    # conversation and answers: the phone shows the answer in the thread.
    link = rows(mine).nth(0).locator(".uc-thread-link")
    expect(link).to_have_text(re.compile(r"^1 reply\s*Last reply \d"))
    link.click()
    send(mine, "Thank you!", "thread")
    expect(rows(theirs, "thread").locator(".uc-text")).to_have_text(
        [question, "On it.", "Thank you!"]
    )
    shots.take("phone-thread", owner, guest)

    # The guest closes the thread: the conversation is back, and counts
    # the two replies under the message.
    thread.get_by_role("button", name="Close the thread").tap()
    expect(thread).to_be_hidden()
    expect(first.locator(".uc-thread-link")).to_have_text(re.compile(r"^2 replies\s*Last reply \d"))
    expect(rows(theirs)).to_have_count(2)

    # "More actions" opens a menu of the rest.  The guest quotes the
    # owner's message into the text box and answers under the quote.
    first.tap()
    first.locator(".uc-bar").get_by_role("button", name="More actions", exact=True).tap()
    menu = guest.get_by_role("menu", name="More actions")
    expect(menu.get_by_role("menuitem")).to_have_text(
        ["Quote in a reply", "Copy the text", "Mark unread from here"]
    )
    expect(menu).to_be_in_viewport(ratio=1)
    menu.get_by_role("menuitem", name="Quote in a reply").tap()
    expect(menu).to_have_count(0)
    expect(text_box(theirs)).to_have_value(f"> {asked}\n")
    text_box(theirs).press_sequentially("It is green again.")
    send_button.tap()
    for view in (mine, theirs):
        answer = rows(view).nth(2).locator(".uc-text")
        expect(answer.locator("blockquote")).to_have_text(question)
        expect(answer.locator(":scope > p")).to_have_text("It is green again.")

    # A reaction from the phone: the emoji picker comes up from the
    # bottom of the screen, and the guest taps an emoji in it.
    first.tap()
    first.locator(".uc-bar").get_by_role("button", name="Add a reaction", exact=True).tap()
    picker = guest.locator(".uc-picker")
    expect(picker).to_be_in_viewport(ratio=1)
    picker.get_by_role("button", name="grinning", exact=True).tap()
    expect(picker).to_have_count(0)
    for view, pressed in ((theirs, "true"), (mine, "false")):
        pill = rows(view).nth(0).locator(".uc-reaction[data-emoji]")
        expect(pill.locator(".uc-reaction-emoji")).to_have_text("😀")
        expect(pill.locator(".uc-reaction-count")).to_have_text("1")
        expect(pill).to_have_attribute("aria-pressed", pressed)

    click_into(text_box(mine))
    shots.take("phone", owner, guest)

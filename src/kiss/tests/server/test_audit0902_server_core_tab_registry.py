# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-09-02 (server-core): tab registry sibling-path consistency.

Two places where :class:`TabRegistry`'s code paths had to agree but
did not:

* ``open_tab`` / ``has_tab`` / ``update_tab`` all pass the tab id
  through ``_clean_str`` (strip) before looking it up, but
  ``close_tab`` searched for the raw string — so a tab id a client
  sent with surrounding whitespace was registered under its stripped
  form and then could never be closed with the same string.
* ``_load`` (the on-disk registry) and ``merge_if_empty`` (a legacy
  client's ``restoredTabs``) each carried their own copy of the
  entry-sanitising loop, and the copies had drifted: every other
  creation path guarantees a non-empty title (``"new chat"``), while
  ``_load`` kept a blank one, so a hand-edited or older ``tabs.json``
  produced tabs whose ``tabs_state`` title was ``""``.
"""

from __future__ import annotations

import json
from pathlib import Path

from kiss.server.tab_registry import (
    _MAX_NOTED,
    _MAX_TAB_ID_CHARS,
    _MAX_TABS,
    OpenTabOutcome,
    TabRegistry,
)


def test_close_tab_strips_like_open_tab(tmp_path: Path) -> None:
    reg = TabRegistry(tmp_path / "tabs.json")
    assert reg.open_tab(" tab-a ", "title") is OpenTabOutcome.OPENED
    assert reg.has_tab(" tab-a ")
    assert reg.close_tab(" tab-a "), (
        "BUG: close_tab looked up the raw id while open_tab stored the "
        "stripped one, so the tab could not be closed"
    )
    assert reg.snapshot() == []
    assert not reg.close_tab("   "), "a blank id closes nothing"


def test_loaded_entries_sanitised_like_merged_entries(tmp_path: Path) -> None:
    raw = {
        "tabs": [
            {"tabId": " t1 ", "chatId": "c1", "title": "", "workDir": "/w"},
            {"tabId": "t2", "chatId": "c1", "title": "dup chat"},
            {"tabId": "t1", "chatId": "", "title": "dup id"},
            {"tabId": "t3", "chatId": "", "title": "  Third  ",
             "scopeWorkDir": "/scope", "taskId": " 42 "},
            {"tabId": "", "title": "no id"},
            "junk",
        ],
    }
    path = tmp_path / "tabs.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = TabRegistry(path).snapshot()

    fresh = TabRegistry(tmp_path / "other" / "tabs.json")
    assert fresh.merge_if_empty(
        [e for e in raw["tabs"] if isinstance(e, dict)],
    )
    merged = fresh.snapshot()

    # Same input, same tabs — whichever door it came through (only the
    # task pin differs by design: legacy clients never carried one).
    assert [e["tabId"] for e in loaded] == ["t1", "t3"]
    assert [{**e, "taskId": ""} for e in loaded] == merged, (loaded, merged)
    assert loaded[0]["title"] == "new chat", (
        "BUG: _load kept a blank title while every other creation path "
        "defaults it to 'new chat'"
    )
    assert loaded[1] == {
        "tabId": "t3", "chatId": "", "title": "Third", "workDir": "",
        "scopeWorkDir": "/scope", "taskId": "42",
    }


def test_load_tolerates_non_list_and_persists_task_id(tmp_path: Path) -> None:
    path = tmp_path / "tabs.json"
    path.write_text(json.dumps({"tabs": "nope"}), encoding="utf-8")
    assert TabRegistry(path).snapshot() == []
    path.write_text(json.dumps([1, 2]), encoding="utf-8")
    assert TabRegistry(path).snapshot() == []
    reg = TabRegistry(path)
    reg.open_tab("t9", "nine")
    reg.update_tab("t9", chat_id="c9", task_id="task-9")
    reloaded = TabRegistry(path).snapshot()
    assert reloaded == [{
        "tabId": "t9", "chatId": "c9", "title": "nine", "workDir": "",
        "scopeWorkDir": "", "taskId": "task-9",
    }]
    # A legacy restoredTabs entry never carries a task pin.
    fresh = TabRegistry(tmp_path / "fresh" / "tabs.json")
    assert fresh.merge_if_empty([{"tabId": "t9", "taskId": "task-9"}])
    assert fresh.snapshot()[0]["taskId"] == ""
    assert not fresh.merge_if_empty([{"tabId": "t10"}]), "registry non-empty"
    assert not TabRegistry(tmp_path / "e" / "tabs.json").merge_if_empty(
        [{"tabId": "  "}],
    ), "nothing adoptable"


def test_an_emptied_registry_is_not_reseeded_by_a_stale_client(tmp_path: Path) -> None:
    """A tab closed on one surface does not come back with another surface's ``restoredTabs``.

    A registry that never had a file is seeded by the first client's
    tabs (recovery of a lost ``tabs.json``); one emptied by closes, or
    loaded from an empty ``tabs.json``, is canonical and a client's
    list of what it showed before it disconnected is stale.
    """
    path = tmp_path / "tabs.json"
    reg = TabRegistry(path)
    reg.open_tab("tab-T", "chat T")
    reg.update_tab("tab-T", chat_id="chat-C")
    stale = [{"tabId": "tab-T", "chatId": "chat-C", "title": "chat T"}]  # surface B's ready
    reg.close_tab("tab-T")  # surface A closes the last tab while B is disconnected
    assert not reg.merge_if_empty(stale), "a closed tab came back with a stale ready"
    assert reg.snapshot() == []
    reloaded = TabRegistry(path)  # a restart from the persisted empty registry
    assert not reloaded.merge_if_empty(stale), "the persisted empty registry was re-seeded"
    assert reloaded.bindings() == {}
    # Recovery stays: with no ``tabs.json`` at all the first client's tabs seed the registry.
    assert TabRegistry(tmp_path / "lost" / "tabs.json").merge_if_empty(stale)


def test_a_replayed_open_is_still_replayed_after_a_restart(tmp_path: Path) -> None:
    """An open re-sent to the daemon that replaced the one that took it does not reopen the tab.

    A page re-sends an open whose confirmation its connection lost
    before it reloads for the new daemon; the tab may have been closed
    by another surface meanwhile.  The decided tokens survive with the
    tabs on disk.
    """
    path = tmp_path / "tabs.json"
    reg = TabRegistry(path)
    reg.open_tab("keeper", "keeps the registry non-empty")
    assert reg.open_tab("tab-x", "x", ack="page-7:123") is OpenTabOutcome.OPENED
    reg.close_tab("tab-x")  # another surface closes it
    assert reg.open_tab("tab-x", "x", ack="page-7:123") is OpenTabOutcome.REPLAYED
    restarted = TabRegistry(path)
    assert restarted.open_tab("tab-x", "x", ack="page-7:123") is OpenTabOutcome.REPLAYED
    assert [e["tabId"] for e in restarted.snapshot()] == ["keeper"]
    assert restarted.open_tab("tab-x", "x", ack="page-7:124") is OpenTabOutcome.OPENED


def test_an_ack_decided_without_opening_survives_a_restart(tmp_path: Path) -> None:
    """An open decided EXISTS or FULL is as decided as one decided OPENED: persisted.

    Only the OPENED outcome used to save the registry, so an ack decided
    on an already-open tab (or a full registry) was lost at a clean
    shutdown, and the page's re-send of that very open to the next daemon
    brought back the tab another surface had closed meanwhile.
    """
    path = tmp_path / "tabs.json"
    reg = TabRegistry(path)
    assert reg.open_tab("same-tab") is OpenTabOutcome.OPENED
    assert reg.open_tab("same-tab", ack="page-1:1") is OpenTabOutcome.EXISTS
    reg.flush()  # a clean daemon shutdown
    assert "page-1:1" in json.loads(path.read_text(encoding="utf-8"))["acks"], (
        "BUG: an ack decided EXISTS was not persisted"
    )
    restarted = TabRegistry(path)
    assert restarted.close_tab("same-tab")  # another surface's user closes it
    assert restarted.open_tab("same-tab", ack="page-1:1") is OpenTabOutcome.REPLAYED
    assert restarted.snapshot() == [], "the closed tab came back with the re-sent open"

    full_path = tmp_path / "full" / "tabs.json"
    full_path.parent.mkdir()
    full_path.write_text(
        json.dumps({"tabs": [{"tabId": f"t{i}", "title": "t"} for i in range(_MAX_TABS)]}),
        encoding="utf-8",
    )
    full = TabRegistry(full_path)
    assert full.open_tab("one-more", ack="page-2:1") is OpenTabOutcome.FULL
    assert "page-2:1" in json.loads(full_path.read_text(encoding="utf-8"))["acks"], (
        "BUG: an ack decided FULL was not persisted"
    )
    restarted_full = TabRegistry(full_path)
    assert restarted_full.close_tab("t0")  # room again
    assert restarted_full.open_tab("one-more", ack="page-2:1") is OpenTabOutcome.REPLAYED
    assert not restarted_full.has_tab("one-more")


def test_a_tab_without_an_entry_stays_the_user_s_who_named_it_first(tmp_path: Path) -> None:
    """An open tab stays its user's whatever anybody names or closes; closed ones make room.

    The owner's tab used to need no note (a tab nobody noted was the
    owner's), so a guest who named a view of the owner's that no entry
    lists, or a tab the owner had closed, took it.  Then every user's
    notes shared one table, and past its bound the oldest note of the
    user with the most went, open or not: an open view of the owner's,
    once the owner had closed enough tabs and a guest named enough.
    """
    reg = TabRegistry(tmp_path / "tabs.json")
    guest, other = "guest@example.org", "other@example.org"
    assert reg.claim("view", "")
    assert not reg.claim("view", guest), "BUG: a guest took the owner's view"
    assert not reg.claim("view__sub_7", guest), "BUG: and its sub-agent's tab"
    assert reg.claim("view", "") and reg.claim("view__sub_7", "")
    assert reg.user_of("view") == ""
    # A tab the owner closed stays the owner's: a task started in it may still run.
    reg.open_tab("closed")
    assert reg.close_tab("closed")
    assert not reg.claim("closed", guest), "BUG: a guest took the tab the owner closed"
    # The owner closes many tabs and a guest names many: the open view is not forgotten.
    for number in range(_MAX_NOTED // 2 + 1):
        reg.open_tab(f"shut-{number}")
        assert reg.close_tab(f"shut-{number}")
    for number in range(_MAX_NOTED // 2 - 1):
        assert reg.claim(f"mine-{number}", guest)
    assert not reg.claim("view", guest), "BUG: the owner's open view was forgotten"

    # A user has room for so many tabs without an entry.  The guest: three that had one
    # (two closed, one still listed) and open ones for the rest of the room.
    for tab in ("first", "second", "listed"):
        assert reg.claim(tab, guest)
        reg.open_tab(tab)
    assert reg.close_tab("first") and reg.close_tab("second")
    for number in range(_MAX_NOTED // 2 - 1, _MAX_NOTED - 2):
        assert reg.claim(f"mine-{number}", guest)
    # One more takes the place of the guest's own oldest closed tab, which is nobody's then ...
    assert reg.claim("more-1", guest) and reg.claim("first", other)
    assert reg.user_of("second") == guest
    assert reg.claim("more-2", guest) and reg.claim("second", other)
    # ... and is refused once every tab of theirs is open; a tab closed then is not kept.
    assert not reg.claim("more-3", guest), "BUG: an open tab made room"
    assert reg.close_tab("listed") and reg.claim("listed", other)
    # Nobody else's room is touched: the owner names a tab and keeps the old ones.
    assert reg.claim("one-more", "")
    assert not reg.claim("view", guest) and not reg.claim("closed", guest)
    # The server closes a view that has no entry: it makes room from then on ...
    assert reg.finalize_removal("mine-0", reg.clock())
    reg.retire_unregistered("mine-1")
    assert reg.user_of("mine-0") == guest
    assert reg.claim("more-3", guest) and reg.claim("mine-0", other)
    # ... unless its user names it again: it is open again.
    assert reg.claim("mine-1", guest)
    assert not reg.claim("more-4", guest)
    assert reg.user_of("mine-1") == reg.user_of(f"mine-{_MAX_NOTED - 3}") == guest
    # A close that was under way when its user named the tab goes through all the same (the
    # server then drops what the tab has): the claim is a closed one, and makes room.
    token = reg.clock()
    assert reg.claim("mine-2", guest) and reg.finalize_removal("mine-2", token)
    assert reg.claim("more-4", guest) and reg.claim("mine-2", other)
    # Only a tab that was published again since the close began makes it stand down: the
    # server keeps what the tab has, and its claim stays open.
    token = reg.clock()
    assert reg.stamp_unregistered("mine-3") > token
    assert not reg.finalize_removal("mine-3", token)
    assert not reg.claim("more-5", guest) and not reg.claim("mine-3", other)


def test_a_tab_without_an_entry_is_open_while_a_connection_shows_it(tmp_path: Path) -> None:
    """A tab is a closed one once the last connection that named it ended, and makes room then.

    A tab without an entry used to be open until the server closed it, whether or not the
    page that named it was still there.  A page names the tab it starts with before any
    entry lists it, so every page load left an open one for good, and a user with as many
    as the registry keeps for a user was refused the next tab they named.
    """
    reg = TabRegistry(tmp_path / "tabs.json")
    guest, other = "guest@example.org", "other@example.org"
    # Two pages of the guest show one view, each names a tab of its own, and a caller that
    # is no connection names one.
    assert reg.claim("shared", guest, "page-1") and reg.claim("shared", guest, "page-2")
    assert reg.claim("first", guest, "page-1") and reg.claim("second", guest, "page-2")
    assert reg.claim("kept", guest)
    # Another daemon's link, which shows no tab and stays, names a tab of its own and one
    # of the first page's: each is the guest's, and neither is open for the link.
    assert reg.claim("asked", guest, "link", shows=False) and not reg.claim("asked", other)
    assert reg.claim("first", guest, "link", shows=False)
    # The first page leaves (and a connection without an id, which is none, does not).
    reg.left("page-1")
    reg.left("")
    # A third page names tabs until the guest has no room: what the link named and what the
    # page that left alone showed make room, once each, and are nobody's then.
    for number in range(_MAX_NOTED - 5):
        assert reg.claim(f"gone-{number}", guest, "page-3")
    assert reg.claim("more-0", guest, "page-3") and reg.claim("asked", other)
    assert reg.claim("more-1", guest, "page-3") and reg.claim("first", other)
    # What a page that is still there shows makes none, the view two pages showed included.
    assert not reg.claim("more-2", guest, "page-3"), "BUG: an open tab made room"
    # The third page leaves: its tabs make room, the oldest first, for as many more ...
    reg.left("page-3")
    assert reg.claim("more-2", guest, "page-4") and reg.claim("gone-0", other)
    for number in range(_MAX_NOTED - 4):
        assert reg.claim(f"new-{number}", guest, "page-4")
    assert reg.claim("more-1", other), "BUG: the newest tab of the page that left was kept"
    # ... and no more: the rest is open, and the guest's.
    assert not reg.claim("more-3", guest, "page-4"), "BUG: an open tab made room"
    assert [reg.user_of(tab) for tab in ("shared", "second", "kept")] == [guest] * 3
    # The second page leaves.  The tab a caller that is no connection named stays open.
    reg.left("page-2")
    assert reg.claim("more-3", guest, "page-4") and reg.claim("shared", other)
    assert reg.user_of("second") == guest
    # A closed tab its user names again is open again, for the connection that named it.
    assert reg.claim("second", guest, "page-4")
    assert not reg.claim("more-4", guest, "page-4"), "BUG: a tab named again made room"
    # The server closes a tab a page still shows: it is closed whoever shows it.
    reg.retire_unregistered("new-0")
    assert reg.claim("more-4", guest, "page-4") and reg.claim("new-0", other)
    # The last page leaves: everything it showed makes room, "second" among it, which the
    # link names meanwhile.
    reg.left("page-4")
    assert reg.claim("second", guest, "link", shows=False)
    for number in range(_MAX_NOTED - 1):
        assert reg.claim(f"last-{number}", guest, "page-5")
    assert reg.claim("second", other) and reg.user_of("kept") == guest
    assert not reg.claim("more-5", guest, "page-5")


def test_a_tab_that_a_program_shows_takes_none_of_its_users_room(tmp_path: Path) -> None:
    """A program's tab is its user's whatever room that user has, and takes none of it.

    A program on this machine that acts for the owner names a tab of its own.  The tab
    was noted as a page's is: it took the place of a tab of the owner's pages, and it
    was nobody's, for a guest to name, once every tab the registry keeps for the owner
    was open, whether the program named it then or had lost its connection by then.
    """
    reg = TabRegistry(tmp_path / "tabs.json")
    guest = "guest@example.org"
    # A program shows a tab, leaves and comes back to it; the server closes the tab of
    # another.  Neither takes a place: the owner's page names as many tabs as a user has
    # room for, and no more.
    assert reg.claim("api-1", "", "program-1", spare=True)
    reg.left("program-1")
    assert reg.claim("api-1", "", "program-1b", spare=True)
    assert reg.claim("api-shut", "", "program-0", spare=True)
    reg.retire_unregistered("api-shut")
    for number in range(_MAX_NOTED):
        assert reg.claim(f"view-{number}", "", "page"), "BUG: a program's tab took a place"
    assert not reg.claim("one-more", "", "page")
    # The owner has no room left.  The next program's tab is the owner's all the same, and
    # stays it once the program left, as the other two: a task may still run there.
    assert reg.claim("api-2", "", "program-2", spare=True), "BUG: a program's tab is nobody's"
    reg.left("program-2")
    reg.left("program-1b")
    for tab in ("api-shut", "api-2", "api-1"):
        assert not reg.claim(tab, guest), "BUG: a guest took the tab of the owner's program"
    # The closed tabs of programs make room for those of programs alone, the oldest first,
    # once there are as many as a user has room for ...
    for number in range(_MAX_NOTED - 3):
        assert reg.claim(f"api-more-{number}", "", "program-3", spare=True)
    assert not reg.claim("api-shut", guest)
    assert reg.claim("api-next-0", "", "program-3", spare=True) and reg.claim("api-shut", guest)
    assert not reg.claim("api-2", guest) and not reg.claim("api-1", guest)
    # ... and an open one makes none: one more is noted all the same.
    for number in (1, 2):
        assert reg.claim(f"api-next-{number}", "", "program-3", spare=True)
    assert reg.claim("api-next-3", "", "program-4", spare=True)
    assert reg.claim("api-2", guest) and reg.claim("api-1", guest)
    assert not reg.claim("api-next-3", guest) and not reg.claim("api-more-0", guest)
    assert not reg.claim("one-more", "", "page")
    # A program leaves while the others show as many tabs as are kept: its tab is the
    # owner's all the same, the one closed tab that is, until the next one closes.
    reg.left("program-4")
    assert not reg.claim("api-next-3", guest), "BUG: a program's tab was nobody's at once"
    reg.left("program-3")
    assert reg.claim("api-next-3", guest), "BUG: more closed tabs of programs than are kept"
    assert not reg.claim("api-more-0", guest) and not reg.claim("api-next-2", guest)


def test_a_sub_agents_tab_is_its_own_users_then_the_users_of_the_tab_above(tmp_path: Path) -> None:
    """What a sub-agent's tab itself has, an entry or a note, says whose it is before its root.

    The root's entry used to say first, so whoever listed a root nobody
    had took the tabs under it that were somebody's.  An entry for a
    tab under a guest's tab was made for the owner: listed on the
    owner's pages, and not the owner's to close.  And the note of a
    closed tab was open again, for good, once its user named a tab
    under it.
    """
    reg = TabRegistry(tmp_path / "tabs.json")
    guest, other = "guest@example.org", "other@example.org"
    # A view of the owner's and a tab a program listed, both under a root nobody has: the
    # guest makes that root theirs and lists it, and the two stay the owner's.
    assert reg.claim("lone__sub_9", "")
    assert reg.open_tab("lone__sub_8") is OpenTabOutcome.OPENED
    assert reg.claim("lone", guest)
    assert reg.open_tab("lone") is OpenTabOutcome.OPENED
    for tab in ("lone__sub_9", "lone__sub_8"):
        assert reg.user_of(tab) == "", "BUG: whoever listed the root took the tab under it"
        assert not reg.claim(tab, guest) and reg.claim(tab, "")
        # ... and so do the tabs under them: the tab right above says before the root.
        assert reg.user_of(f"{tab}__sub_3") == "", "BUG: the root said before the tab above"
        assert not reg.claim(f"{tab}__sub_3", guest) and reg.claim(f"{tab}__sub_3", "")
    # The tab above is what stands before the last ``__sub_``, as the server and the pages
    # read an id: a tab whose own id ends in ``__sub`` used to be skipped for the tab that
    # its id only seems to hang under.
    assert reg.claim("sample", "") and reg.claim("sample__sub", guest)
    assert reg.user_of("sample__sub__sub_7") == guest, "BUG: the tab above was skipped"
    assert reg.claim("sample__sub__sub_7", guest) and not reg.claim("sample__sub__sub_7", "")
    # ``task`` is no tab: every surface names the tab of a sub-agent that hangs under none
    # ``task__sub_{task}``, and whoever named ``task`` first used to have all of those. So
    # nobody names it, nothing lists it, and a tab named under it is its own user's.
    assert not reg.claim("task", guest), "BUG: 'task' is somebody's, with every tab under it"
    assert not reg.claim("task", "") and not reg.claim("", guest)
    assert reg.open_tab("task") is OpenTabOutcome.FULL
    assert reg.update_tab("task", chat_id="chat", create=True) == (False, [], 0)
    # It is told before anything is read or kept for it, the token of its open included; the
    # empty id opens nothing either, and is answered as it always was.
    for _ in range(2):
        assert reg.open_tab("task", ack="page-1:1") is OpenTabOutcome.FULL, (
            "BUG: the token of an open that names no tab was kept"
        )
    assert reg.open_tab("") is OpenTabOutcome.EXISTS
    assert reg.user_of("task__sub_7") == ""
    assert reg.claim("task__sub_7", "") and not reg.claim("task__sub_7", guest)
    assert reg.claim("task__sub_7__sub_1", "") and not reg.claim("task__sub_7__sub_1", guest)
    assert reg.claim("__sub_7", guest) and not reg.claim("__sub_7", "")  # under nothing
    # A tab under the guest's tab that gets an entry, from a page or a run, is the guest's,
    # under a tab of theirs that is listed as under one that is only noted.
    assert reg.claim("noted", guest)
    for tab in ("lone__sub_1", "noted__sub_1"):
        assert reg.claim(tab, guest) and not reg.claim(tab, "")
        assert reg.open_tab(tab) is OpenTabOutcome.OPENED
    assert reg.update_tab("lone__sub_2", chat_id="chat", create=True)[0]
    assert [entry["tabId"] for entry in reg.snapshot("")] == ["lone__sub_8"], (
        "BUG: a tab under a guest's tab was listed as the owner's"
    )
    assert [entry["tabId"] for entry in reg.snapshot(guest)] == [
        "lone", "lone__sub_1", "noted__sub_1", "lone__sub_2",
    ]
    # A tab under a closed tab is its user's to name, and the closed tab stays closed: it
    # makes room once its user's room is full, and is nobody's then.
    assert reg.claim("shut", other)
    reg.open_tab("shut")
    assert reg.close_tab("shut")
    assert reg.claim("shut__sub_1", other) and not reg.claim("shut__sub_1", guest)
    for number in range(_MAX_NOTED - 1):
        assert reg.claim(f"open-{number}", other)
    assert reg.claim("one-more", other), "BUG: a tab named under a closed tab opened it for good"
    assert reg.claim("shut", guest)


def test_an_id_too_long_to_be_a_tab_s_is_nobody_s_to_name(tmp_path: Path) -> None:
    """What an id costs to keep and to look up does not grow with what a client sends.

    A tab is told by the tabs it hangs under, each of them asked in
    turn under the registry's lock, and a note keeps the id it is for.
    So an id longer than any page's is no tab's: nobody names it,
    nothing lists it, no page's list and no list on disk brings it in,
    and it hangs under nothing.
    """
    path = tmp_path / "tabs.json"
    reg = TabRegistry(path)
    guest, other = "guest@example.org", "other@example.org"
    longest = "t" * _MAX_TAB_ID_CHARS
    deep = "view" + "__sub_1" * (_MAX_TAB_ID_CHARS // 7)
    assert reg.claim(longest, guest) and reg.claim("view", guest)
    assert len(deep) > _MAX_TAB_ID_CHARS and reg.claim(deep[:-7], guest)
    for too_long in (longest + "t", deep):
        assert not reg.claim(too_long, guest) and not reg.claim(too_long, "")
        assert reg.user_of(too_long) == ""
        # Nothing lists it either, whoever asks: the entry would be the owner's, for a tab
        # the server itself names under a guest's (a sub-agent's, under a long id).
        assert reg.open_tab(too_long) is OpenTabOutcome.FULL
        assert reg.update_tab(too_long, chat_id="chat", create=True) == (False, [], 0)
    assert reg.snapshot(None) == []
    # Such a row of a page's list takes nothing from the rows after it: the chat it names
    # used to be kept from the tab that has it.
    rows = [{"tabId": deep, "chatId": "chat"}, {"tabId": "short", "chatId": "chat"}]
    assert reg.merge_if_empty(rows, other)
    assert [(entry["tabId"], entry["chatId"]) for entry in reg.snapshot(None)] == [
        ("short", "chat"),
    ]
    listed = json.loads(path.read_text())
    listed["tabs"].insert(0, {"tabId": deep, "chatId": "chat", "user": other})
    path.write_text(json.dumps(listed))
    assert [entry["tabId"] for entry in TabRegistry(path).snapshot(None)] == ["short"]


def test_restored_tabs_take_no_tab_that_is_another_user_s(tmp_path: Path) -> None:
    """A page's ``restoredTabs`` seed its user's tabs with ids that are nobody's or theirs.

    Only an entry used to keep an id from being adopted: a view of the
    owner's that no entry lists, and a tab the owner closed while its
    task ran, became the guest's who announced their ids.
    """
    reg = TabRegistry(tmp_path / "tabs.json")
    guest = "guest@example.org"
    assert reg.claim("view", "")
    reg.open_tab("ran")
    assert reg.close_tab("ran")
    reg.open_tab("listed")
    assert reg.claim("mine", guest)
    announced = ("view", "view__sub_3", "ran", "listed", "listed__sub_3", "task", "mine", "free")
    # A row that is not taken takes nothing from the rows after it: the chat it names used
    # to be kept from the page's own tab.
    rows = [{"tabId": tab, "chatId": "chat" if tab == "view" else ""} for tab in announced]
    assert reg.merge_if_empty([*rows, {"tabId": "own", "chatId": "chat"}], guest)
    assert [(entry["tabId"], entry["chatId"]) for entry in reg.snapshot(guest)] == [
        ("mine", ""), ("free", ""), ("own", "chat"),
    ]
    assert reg.user_of("view") == reg.user_of("ran") == reg.user_of("view__sub_3") == ""
    assert not reg.merge_if_empty([{"tabId": "view"}], "other@example.org")

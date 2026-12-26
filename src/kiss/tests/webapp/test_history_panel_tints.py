# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""The history panel's and tab strip's state cues are clearly visible.

Four cues must read at a glance in a real Chromium:

* the collapsible chat panel's header in the task-history panel: a
  plain row with no fill of its own and the quiet NEUTRAL hover fill
  (no hue) under the pointer, so a list of many chats does not become
  a stack of bands;
* the header of the chat whose page is on screen
  (``.history-chat-group.history-active-chat``): a wash of the brand
  gradient behind a 3px bar of it at the row's left edge, under the
  strongest text, hovered or not, folded or not;
* the task panel whose chat page is on screen
  (``.running-item.history-active-task``): the neutral selection fill
  under the same text, with no accent tint and no outline;
* a sub-agent's tab in the chat tab strip: purple tint, purple text
  and a purple spinner (a sub-agent has a tab only while it runs).

The header and the task panel of a chat on screen whose task still
runs (``history-active-running``) carry their cue behind the bar in
the spinner's colour at their left edge, their only shadow.

Every page but one is a daemon's own.  The daemon of ``daemon_window``
holds a stopped, a running and a finished chat; the chat that asks its
reader a question and the sub-agents' tabs belong to tasks the page
starts on a stand-in model.  The tests of the task row that follows
the task on view (clicked, shown in a sub-agent's tab, scrolled to)
write the history and the running tasks of their daemon (``harness``)
themselves.  The static page (``_open_history_page``)
shows the one state no daemon's page is in: a running chat on screen
in a tab that was not told that its task runs, selected without the
bar.  A daemon's page opens on the light palette: the
tests of the fills choose the dark one with the page's "Dark mode"
button and compare the colours with the page's own computed variables.
A selection must clearly outweigh the hover fill, and a purple tint
must keep an alpha well above the 8% at which the tints used to vanish.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator
from pathlib import Path
from threading import Event, current_thread
from typing import Any

import pytest
from playwright.sync_api import Browser, Page, expect

from kiss.agents.sorcar import persistence
from kiss.server import agent_state
from kiss.tests.server.parallel_agent_harness import (
    StandInModelServer,
    finish_response,
    tool_call_response,
)
from kiss.tests.webapp.test_codex_task_panel_style import (
    _alpha_of,
    _chroma_of,
)
from kiss.tests.webapp.test_content_tab_file_links import _open_page
from kiss.tests.webapp.test_history_failed_red_cross import (
    _MEDIA_DIR,
    PAGE_MS,
    _open_history_page,
    _post_history,
    _sample_sessions,
    await_frame,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_page,
    daemon_window,
    received_so_far,
    show_chats,
    start_subagents,
    start_task,
    subagent_model,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_history_filter_menu import (
    harness,  # noqa: F401  (a daemon and a history database of the test's own)
    pick_filter_option,
)
from kiss.tests.webapp.test_lazy_chat_loading_e2e import _CHAT, _open_task, _seed

_REMOTE_CSS = _MEDIA_DIR / "remote-codex.css"

# On the dark palette's sidebar a white fill below this alpha reads as
# a row under the pointer, not as the selected row.
_MIN_SELECTED_ALPHA = 0.1

# The selected row must stay the strongest fill of the list while the
# pointer rests on another row.
_MIN_SELECTED_OVER_HOVER = 1.5

# A sub-agent tab is a quiet cue: its purple text carries most of the
# signal, the fill only has to be visible.
_MIN_TAB_ALPHA = 0.15

_GROUP = "#history-list .history-chat-group"


def _chats() -> list[dict[str, Any]]:
    """A daemon's history: a stopped, a running and a finished chat of one task each."""
    return [
        {"chat_id": "chat-fail", "task": "failing task", "result": "Task stopped by user",
         "timestamp": 1700000000},
        {"chat_id": "chat-run", "task": "running task", "running": True, "timestamp": 1700000100},
        {"chat_id": "chat-ok", "task": "successful task", "result": "done",
         "timestamp": 1700000200},
    ]


def _use_dark_palette(page: Page) -> None:
    """Choose the dark palette of *page* with its "Dark mode" button.

    The button is in the side panel's strip: on view where the panel is
    docked, in a window at least 900 px wide, and in the drawer that
    the composer's side-panel button opens in a narrower one.
    """
    docked = page.evaluate("matchMedia('(min-width: 900px)').matches")
    if not docked:
        page.click("#meta-drawer-btn")
    page.click("#theme-btn")
    expect(page.locator("body")).not_to_have_class(re.compile(r"\blight-theme\b"))
    if not docked:
        page.click("#meta-close")
        page.wait_for_function(
            "() => document.getElementById('meta-panel').getAnimations().length === 0",
            timeout=PAGE_MS,
        )


@contextlib.contextmanager
def _chats_window(
    browser: Browser, home: Path, *, width: int = 480, dark: bool = False
) -> Iterator[tuple[Page, list[str]]]:
    """The page of a daemon that holds the three chats of ``_chats``, its CHATS list on view.

    The window is *width* x 900: a phone's drawer by default, the
    docked panel from 900 px on.  Every chat is unfolded
    (``show_chats``), on the dark palette when *dark* is set.

    Yields:
        The page and the frames its daemon has sent it (the list
        grows; ``await_frame`` reads it).
    """
    with daemon_window(browser, home, _chats(), width=width, height=900) as (
        page, _sent, received,
    ):
        if dark:
            _use_dark_palette(page)
        show_chats(page, 3)
        yield page, received


@contextlib.contextmanager
def _chats_page(
    browser: Browser, home: Path, *, width: int = 480, dark: bool = False
) -> Iterator[Page]:
    """Like ``_chats_window``, for a test that reads no frame of the daemon's."""
    with _chats_window(browser, home, width=width, dark=dark) as (page, _received):
        yield page


def _show_listed_chats(page: Page, received: list[str], rows: int) -> None:
    """Open the drawer of a phone's *page* on its CHATS list, drawn as the daemon lists it.

    The drawer that opens paints the rows the page knows and asks the
    daemon for its rows (``getHistory``); the page draws the list again
    from the answer.  The *rows* task rows are rows the daemon holds
    when this is called (``show_chats``).  The page is handed over
    once the daemon's answer has reached it: a test reads the colours
    and the places of rows that no answer on its way replaces.
    """
    seen = received_so_far(page, received)
    show_chats(page, rows)
    # The daemon's part (DAEMON_S): its ``history`` answer to the drawer that opened.
    await_frame(page, received, "history", seen)


def _var_color(page, name: str) -> str:
    """The computed ``rgb(...)`` value of the CSS variable *name*."""
    return str(
        page.evaluate(
            """(name) => {
              const probe = document.createElement('i');
              probe.style.color = 'var(' + name + ')';
              document.body.appendChild(probe);
              const c = getComputedStyle(probe).color;
              probe.remove();
              return c;
            }""",
            name,
        )
    )


def _style(page, selector: str, prop: str) -> str:
    return str(
        page.evaluate(
            "([sel, prop]) => getComputedStyle(document.querySelector(sel))[prop]",
            [selector, prop],
        )
    )


def _hue_of(rgba: str) -> float:
    """The HSL hue (degrees) of a computed ``rgb(...)`` / ``rgba(...)``
    color string."""
    r, g, b = (float(n) / 255 for n in re.findall(r"[\d.]+", rgba)[:3])
    hi, lo = max(r, g, b), min(r, g, b)
    if hi == lo:
        return 0.0
    d = hi - lo
    if hi == r:
        h = ((g - b) / d) % 6
    elif hi == g:
        h = (b - r) / d + 2
    else:
        h = (r - g) / d + 4
    return h * 60


def _assert_tint(color: str, hue_of: str, what: str, min_alpha: float) -> None:
    assert _hue_of(color) == pytest.approx(_hue_of(hue_of), abs=2), (
        f"{what} has the wrong hue: {color} vs {hue_of}"
    )
    assert _alpha_of(color) >= min_alpha, f"{what} is barely visible: {color}"


def test_chat_panel_header_is_a_quiet_neutral(daemon_browser: Browser, tmp_path: Path) -> None:  # noqa: F811
    """The header of a chat that is not on screen is a plain row (no
    fill of its own) and takes the faint neutral hover fill (--hover,
    no hue) under the pointer: weaker than the brand's wash that
    marks the chat on screen (checked by
    test_active_chat_header_carries_the_selection_fill)."""
    with _chats_page(daemon_browser, tmp_path / "daemon", dark=True) as page:
        idle = _style(page, ".history-chat-header", "backgroundColor")
        assert _alpha_of(idle) == 0, f"the idle header has a fill: {idle}"
        page.hover(".history-chat-header")
        _settle(page, ".history-chat-header:hover")
        hovered = _style(page, ".history-chat-header:hover", "backgroundColor")
        assert hovered == _var_color(page, "--hover"), hovered
        assert _chroma_of(hovered) <= 8, f"the hovered header has a hue: {hovered}"
        assert 0.03 <= _alpha_of(hovered) <= 0.1, f"the hover tint is off: {hovered}"


_HEADER_LINE_JS = r"""(expand) => {
  const list = document.getElementById('history-list');
  const g = list.querySelector('.history-chat-group');
  const h = g.querySelector('.history-chat-header');
  const menu = h.querySelector(':scope > .sidebar-item-actions');
  const chevron = h.querySelector(':scope > .history-chat-collapse');
  if (g.classList.contains('collapsed') === expand) chevron.click();
  const lr = list.getBoundingClientRect();
  const gr = g.getBoundingClientRect();
  const hr = h.getBoundingClientRect();
  const hcs = getComputedStyle(h);
  const tr = h.querySelector('.history-chat-title').getBoundingClientRect();
  const sub = h.querySelector(':scope > .sidebar-item-sub').getBoundingClientRect();
  const more = h.querySelector(':scope > .sidebar-item-more');
  const mr = more.getBoundingClientRect();
  const cr = chevron.getBoundingClientRect();
  const menuBox = menu.getBoundingClientRect();
  const row = g.querySelector('.history-chat-body > .sidebar-item');
  const rr = row ? row.getBoundingClientRect() : null;
  return {
    collapsed: g.classList.contains('collapsed'),
    top: hr.top - gr.top,
    bottom: gr.bottom - hr.bottom,
    left: hr.left - lr.left,
    right: lr.right - hr.right,
    paddingAroundLines: hr.height - tr.height - sub.height,
    subtitleAligned: sub.left === tr.left && sub.top >= tr.bottom && sub.height > 0,
    radii: [hcs.borderTopLeftRadius, hcs.borderTopRightRadius,
            hcs.borderBottomRightRadius, hcs.borderBottomLeftRadius],
    borders: [hcs.borderTopWidth, hcs.borderRightWidth,
              hcs.borderBottomWidth, hcs.borderLeftWidth],
    moreOnTitleLine: mr.top < tr.bottom && mr.bottom > tr.top,
    moreAfterTitle: mr.left >= tr.right,
    moreToFillEdge: hr.right - mr.right,
    chevronOnTitleLine: cr.top < tr.bottom && cr.bottom > tr.top,
    chevronAfterTitle: cr.left >= tr.right,
    chevronToMore: mr.left - cr.right,
    chevronBox: [cr.width, cr.height],
    moreBox: [mr.width, mr.height],
    moreOpensMenu: more.popoverTargetElement === menu,
    menuOpen: menu.matches(':popover-open'),
    menuBox: [menuBox.width, menuBox.height],
    chevronTooltip: chevron.dataset.tooltip,
    launchedText: menu.querySelector(':scope > .history-chat-launched').textContent,
    rowLeft: rr ? rr.left - gr.left : null,
    rowRightToFillEdge: rr ? hr.right - rr.right : null,
    rowGapBelowHeader: rr ? rr.top - hr.bottom : null,
  };
}"""


@pytest.mark.parametrize("expand", [False, True])
def test_chat_panel_header_has_two_inset_lines(
    daemon_browser: Browser, tmp_path: Path, expand: bool,  # noqa: F811
) -> None:
    """The header keeps its subtitle under the title even when folded.
    The "Show details" chevron and the "…" button at the right end of
    the title line are two boxes of one size.  The row's fill (pointer, chat on
    screen) keeps 8px from the list's left and right edges - the room
    the list keeps for its scrollbar counted in - and 1px from the rows
    above and below, under a 10px corner.  The row's actions and the
    chat's "... ago" label are in the "…" button's menu, closed until
    the button opens it; the task rows the chevron unfolds are indented
    behind the nesting guide and their fills end where the header's
    does."""
    with _chats_page(daemon_browser, tmp_path / "daemon") as page:
        probe = page.evaluate(_HEADER_LINE_JS, expand)
        assert probe["collapsed"] is not expand, probe
        assert probe["chevronTooltip"] == ("Hide details" if expand else "Show details"), probe
        assert probe["top"] == pytest.approx(1, abs=0.5), probe
        assert probe["left"] == pytest.approx(8, abs=0.5), probe
        assert probe["right"] == pytest.approx(8, abs=0.5), probe
        assert probe["radii"] == ["10px"] * 4, probe
        assert probe["borders"] == ["0px"] * 4, probe
        # The 24px buttons add no space to the two lines and their padding.
        assert probe["subtitleAligned"], probe
        assert probe["paddingAroundLines"] == pytest.approx(12, abs=0.5), probe
        assert probe["moreOnTitleLine"] is True, probe
        assert probe["moreAfterTitle"] is True, probe
        assert probe["moreToFillEdge"] == pytest.approx(4, abs=0.5), probe
        assert probe["chevronOnTitleLine"] is True, probe
        assert probe["chevronAfterTitle"] is True, probe
        assert probe["chevronToMore"] == pytest.approx(0, abs=0.5), probe
        assert probe["chevronBox"] == probe["moreBox"], probe
        assert probe["moreOpensMenu"] is True, probe
        assert probe["menuOpen"] is False and probe["menuBox"] == [0, 0], probe
        assert probe["launchedText"].endswith(" ago"), probe
        assert "last launched" not in probe["launchedText"], probe
        if expand:
            # .history-chat-body: a 20px margin, the 1px guide line and
            # a 4px padding (--space-4 + --space-1, 1px, --space-1).
            assert probe["rowLeft"] == pytest.approx(25, abs=0.5), probe
            assert probe["rowRightToFillEdge"] == pytest.approx(0, abs=0.5), probe
            assert probe["rowGapBelowHeader"] == pytest.approx(1, abs=0.5), probe
        else:
            assert probe["bottom"] == pytest.approx(1, abs=0.5), probe


# Per chat header: where the title starts and the centre of the status
# icon (a turning spinner keeps its centre) from the header's left
# edge, and how far the "…" button ends before its right edge.
_TITLE_EDGES_JS = r"""() => [...document.querySelectorAll(
    '#history-list .history-chat-header')].map(h => {
  const left = el => el.getBoundingClientRect().left - h.getBoundingClientRect().left;
  const icon = h.querySelector(':scope > .history-chat-status');
  return {
    title: left(h.querySelector('.history-chat-title')),
    more: h.getBoundingClientRect().right
      - h.querySelector(':scope > .sidebar-item-more').getBoundingClientRect().right,
    iconCentre: left(icon) + icon.getBoundingClientRect().width / 2,
  };
})"""


def _ask_then_finish(request: dict[str, Any]) -> dict[str, Any]:
    """The stand-in model of a task that asks: a question first, ``finish`` once it is answered."""
    if any(message.get("role") == "tool" for message in request.get("messages", [])):
        return finish_response("done")
    return tool_call_response("ask_user_question", {"question": "Which colour?"})


def test_chat_titles_share_one_edge_behind_any_status_icon(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """The header's first column is the status icon's slot: the titles
    of a failed, a running, an asking and a succeeded chat start on one
    edge (and their "…" buttons end on one), so a title stays put when
    its icon changes; each icon, the narrow "?" included, is centred in
    the 12px slot that ends 6px before the title.  The asking chat is
    that of a task the page starts, whose model asks the reader a
    question and waits for the answer."""
    server = StandInModelServer(_ask_then_finish)
    try:
        with daemon_window(
            daemon_browser, tmp_path / "daemon", _chats(), model_url=server.url,
            width=480, height=900,
        ) as (page, _sent, received):
            start_task(page, "ask the reader a question")
            # The daemon's part (DAEMON_S): it starts its first task, which calls the
            # stand-in model and asks.  The daemon records the question before it sends
            # this frame: it lists the chat as asking from here on.
            await_frame(page, received, "askUser", question="Which colour?")
            expect(page.get_by_text("Which colour?").first).to_be_visible(timeout=PAGE_MS)
            _show_listed_chats(page, received, 4)
            marks = f"{_GROUP} > .history-chat-header > .history-chat-status"
            for state in (".status-cross", ".status-spinner", ".sidebar-item-asking",
                          ".status-tick"):
                expect(page.locator(marks + state)).to_have_count(1, timeout=PAGE_MS)
            rows = page.evaluate(_TITLE_EDGES_JS)
            assert len(rows) == 4, rows
            for row in rows:
                assert row["title"] == pytest.approx(rows[0]["title"], abs=0.5), rows
                assert row["more"] == pytest.approx(rows[0]["more"], abs=0.5), rows
                assert row["title"] - row["iconCentre"] == pytest.approx(12, abs=0.5), rows
    finally:
        server.stop()


# The chat panels' edges against the history panel's boundaries: its
# inner left and right edges.
_PANEL_EDGES_JS = r"""() => {
  const sb = document.getElementById('sidebar');
  const sr = sb.getBoundingClientRect();
  const inner = sr.left + sb.clientLeft;
  const list = document.getElementById('history-list');
  const search = document.querySelector('.history-search-row')
    .getBoundingClientRect();
  const sep = document.querySelector('#history-list > .history-day-sep')
    .getBoundingClientRect();
  const groups = [...document.querySelectorAll(
    '#history-list > .history-chat-group')];
  const rects = groups.map(g => g.getBoundingClientRect());
  const headers = groups.map(g => g.querySelector('.history-chat-header'));
  const dayLabel = document.querySelector(
    '#history-list > .history-day-sep[data-day]:not([data-day="running"])');
  const leftBoundary = inner;
  const rightBoundary = inner + sb.clientWidth;
  // Rects alone miss clipping by an ancestor: probe what is painted
  // 1px inside each end of every header's fill, halfway down the
  // header.
  const painted = headers.map(h => {
    const hr = h.getBoundingClientRect();
    const y = (hr.top + hr.bottom) / 2;
    return [hr.left + 1, hr.right - 1].map(x => {
      const el = document.elementFromPoint(x, y);
      return !!el && el.closest('.history-chat-header') === h;
    });
  });
  return {
    painted,
    leftBoundary,
    rightBoundary,
    // The room the list keeps for its scrollbar.
    gutter: list.offsetWidth - list.clientWidth,
    lefts: rects.map(r => r.left),
    rights: rects.map(r => r.right),
    fills: headers.map(h => {
      const hr = h.getBoundingClientRect();
      return [hr.left - leftBoundary, rightBoundary - hr.right];
    }),
    gaps: rects.slice(1).map((r, i) => r.top - rects[i].bottom),
    // A day label and the room over it (a margin: the label that
    // stays at the list's top is as tall as its line).
    sectionHeight: dayLabel.getBoundingClientRect().height +
      parseFloat(getComputedStyle(dayLabel).marginTop),
    sections: [...document.querySelectorAll('#history-list > .history-day-sep')]
      .map(el => el.textContent),
    radii: groups.map(g => getComputedStyle(g).borderRadius),
    borderTops: groups.map(g => getComputedStyle(g).borderTopWidth),
    borderSides: groups.map(g => {
      const cs = getComputedStyle(g);
      return [cs.borderLeftWidth, cs.borderRightWidth];
    }),
    insetL: search.left,
    insetR: search.right,
    sepL: sep.left,
    sepR: sep.right,
  };
}"""


def _assert_seamless_panels(page: Page, what: str) -> None:
    """The three chat panels of *page*'s CHATS list, unfolded, span the list with no gap."""
    e = page.evaluate(_PANEL_EDGES_JS)
    assert e["leftBoundary"] < e["insetL"], (what, e)
    # The panels span the list: from the panel's left edge to the room
    # the list keeps for its scrollbar on a page driven by a mouse.
    assert e["gutter"] == 6, (what, e)
    for left, right in zip(e["lefts"], e["rights"], strict=True):
        assert left == pytest.approx(e["leftBoundary"], abs=0.5), (what, e)
        assert right == pytest.approx(e["rightBoundary"] - e["gutter"], abs=0.5), (what, e)
    # A header's fill keeps the same 8px from both of the panel's
    # edges, that room counted in, and none of it is clipped away.
    assert e["fills"] == [[pytest.approx(8, abs=0.5)] * 2] * 3, (what, e)
    assert e["painted"] == [[True, True]] * 3, (what, e)
    assert e["sections"][0] == "Running", (what, e)
    assert len(e["sections"]) == 2 and e["sectionHeight"] > 0, (what, e)
    assert e["gaps"] == [
        pytest.approx(e["sectionHeight"], abs=0.5), pytest.approx(0, abs=0.5),
    ], (what, e)
    assert e["radii"] == ["0px"] * 3, (what, e)
    # A flat list: no line between chat panels, within a section or after
    # a section's separator.
    assert e["borderTops"] == ["0px"] * 3, (what, e)
    assert e["borderSides"] == [["0px", "0px"]] * 3, (what, e)
    # The day separator keeps the panel's usual inset.
    assert e["sepL"] == pytest.approx(e["insetL"], abs=0.5), (what, e)
    assert e["sepR"] == pytest.approx(e["insetR"], abs=0.5), (what, e)


def test_legacy_list_rows_stay_inset(daemon_browser: Browser, tmp_path: Path) -> None:  # noqa: F811
    """The chat panels span the history drawer with no gap between
    them; the legacy flat list's rows (Group by None in the Filter and
    group menu) keep the chat headers' inset, their fills 8px from both
    of the panel's edges."""
    with _chats_page(daemon_browser, tmp_path / "daemon") as page:
        _assert_seamless_panels(page, "the history drawer")
        pick_filter_option(page, "group", "None")
        page.wait_for_selector("#history-list.legacy-view > .running-item")
        # The rows glide from their chat panels to their places in the flat list
        # (settleHistoryRows in main.js, 260 ms): they are measured where they stay.
        # (The spinners of running rows turn for ever.)
        page.evaluate(
            "() => Promise.all(document.getElementById('history-list')"
            ".getAnimations({subtree: true})"
            ".filter(a => a.effect.getComputedTiming().endTime !== Infinity)"
            ".map(a => a.finished.catch(() => null)))"
        )
        e = page.evaluate(
            "() => { const r = document.querySelector("
            "'#history-list > .running-item').getBoundingClientRect();"
            " const sb = document.getElementById('sidebar');"
            " const inner = sb.getBoundingClientRect().left + sb.clientLeft;"
            " return [r.left - inner, inner + sb.clientWidth - r.right]; }"
        )
        assert e == [pytest.approx(8, abs=0.5)] * 2, e


@pytest.mark.parametrize("desktop", [False, True])
def test_chat_panels_are_seamless_on_the_remote_page(
    daemon_browser: Browser, tmp_path: Path, desktop: bool,  # noqa: F811
) -> None:
    """The phone drawer and the docked desktop panel (collapsing
    padding): the page is the remote desktop page (``remote-desktop``)
    in a window at least 900 px wide."""
    with _chats_page(daemon_browser, tmp_path / "daemon", width=1200 if desktop else 480) as page:
        is_desktop = page.evaluate("() => document.body.classList.contains('remote-desktop')")
        assert is_desktop is desktop
        _assert_seamless_panels(page, f"the remote page (desktop={desktop})")


_ACTIVE_ROW = ".running-item.history-active-task"


@pytest.fixture
def _running_chat(_browser, harness):  # noqa: F811 (imported fixture)
    """Open a real daemon's running task with an earlier task and a live sub-agent."""
    earlier, _ = persistence._add_task("Earlier task", _CHAT, {"work_dir": str(harness.work_dir)})
    persistence._save_task_result("Done", earlier)
    with contextlib.ExitStack() as stack:
        parent = None
        for title in ("Running task", "Child task"):
            task, chat = persistence._add_task(title, _CHAT, {"parent_task_id": parent})
            state = agent_state.AgentState(
                task, chat_id=chat, tab_id=task, parent_task_id=parent,
                server_owned=True, task_thread=current_thread(), is_task_active=True,
            )
            state.last_user_prompt = title
            agent_state.register(state)
            stack.callback(agent_state.unregister, task, state)
            parent = task
        context, page, _ = _open_page(_browser, harness)
        stack.callback(context.close)
        page.set_viewport_size({"width": 1440, "height": 1120})
        page.locator(".history-chat-header .history-chat-title").click()
        expect(page.locator("#output > .task-panel")).to_contain_text("Running task")
        expect(page.locator(_ACTIVE_ROW)).to_contain_text("Running task")
        expect(page.locator(_ACTIVE_ROW + ".history-active-running")).to_have_count(1)
        yield page


def test_click_running_task_replaces_earlier_highlight(_running_chat) -> None:
    """Re-selecting the running task works even when neither click moves the transcript."""
    page = _running_chat
    rows = page.locator("#history-list .running-item")
    rows.filter(has_text="Earlier task").click()
    expect(page.locator("#output > .adjacent-task")).to_contain_text("Earlier task")
    expect(page.locator(_ACTIVE_ROW)).to_contain_text("Earlier task")
    assert page.locator("#output").evaluate("el => el.scrollHeight === el.clientHeight")
    rows.filter(has_text="Running task").click()
    expect(page.locator(_ACTIVE_ROW + ".history-active-running")).to_contain_text("Running task")


def test_subagent_tab_keeps_main_task_highlight(_running_chat) -> None:
    """The child gets the active tab, but the sidebar still shows its main task."""
    page = _running_chat
    page.locator(".chat-tab.subagent-tab").click()
    expect(page.locator("#output > .task-panel")).to_contain_text("Child task")
    expect(page.locator(_ACTIVE_ROW + ".history-active-running")).to_contain_text("Running task")


def test_scroll_to_end_highlights_short_last_task(_browser, harness) -> None:  # noqa: F811
    """The last task need not occupy most of the viewport to be selected at the end."""
    # These saved settings lack a task ID. The daemon always sends it with the neighbour,
    # so the fallback for a reply with no ID at all cannot occur on a real page here.
    _seed(harness, "Long task", "First result<br>" * 80)
    _seed(harness, "Last task")
    context, page, _ = _open_page(_browser, harness)
    with contextlib.closing(context):
        page.set_viewport_size({"width": 1440, "height": 1120})
        _open_task(page, "Long task", "First result")
        output = page.locator("#output")
        output.evaluate("el => el.scrollTop = el.scrollHeight")
        last = output.locator("> .adjacent-task")
        expect(last).to_contain_text("Last task")
        assert last.evaluate("el => el.offsetHeight < el.parentElement.clientHeight / 2")
        expect(page.locator(_ACTIVE_ROW)).to_contain_text("Long task")
        output.evaluate("el => el.scrollTop = el.scrollHeight")
        expect(page.locator(_ACTIVE_ROW)).to_contain_text("Last task")
        output.evaluate("el => el.scrollTop = 0")
        expect(page.locator(_ACTIVE_ROW)).to_contain_text("Long task")


def _settle(page, selector: str) -> None:
    """Wait for *selector*'s colour transition (a history row and a chat
    header fade their fill in) to end, so that the computed colours are
    the final ones rather than a blend on the way there."""
    page.wait_for_function(
        "(sel) => { const el = document.querySelector(sel);"
        " return !!el && !el.getAnimations().some(a => a instanceof CSSTransition); }",
        arg=selector,
        timeout=5000,
    )


def _assert_selected(page, selector: str, what: str, bar: bool) -> None:
    """*selector* carries the selection cue: the page's neutral
    ``--selected`` fill, clearly stronger than the hover fill, under the
    strongest text, with no accent tint, no outline and no accent bar.
    With *bar* set its one shadow is the bar in the spinner's colour at
    its left edge: the chat on screen runs a task in its tab."""
    _settle(page, selector)
    fill = _style(page, selector, "backgroundColor")
    assert fill == _var_color(page, "--selected"), f"{what} is not the selection fill: {fill}"
    assert _chroma_of(fill) <= 8, f"{what} has a hue: {fill}"
    assert _alpha_of(fill) >= _MIN_SELECTED_ALPHA, f"{what} is barely visible: {fill}"
    hover = _var_color(page, "--hover")
    assert _alpha_of(fill) >= _MIN_SELECTED_OVER_HOVER * _alpha_of(hover), (
        f"{what} does not outweigh a row under the pointer: {fill} vs {hover}"
    )
    assert _style(page, selector, "color") == _var_color(page, "--fg-strong"), (
        f"{what} must take the strongest text"
    )
    border = _style(page, selector, "borderTopColor")
    width = _style(page, selector, "borderTopWidth")
    assert width == "0px" or _alpha_of(border) == 0, f"{what} is outlined: {width} {border}"
    _assert_running_bar(page, selector, what, bar)


def _assert_running_bar(page, selector: str, what: str, bar: bool) -> None:
    """The one shadow of *selector* is the running bar when *bar* is set; it has none otherwise."""
    shadow = _style(page, selector, "boxShadow")
    if bar:
        running = f"{_var_color(page, '--brand-cyan')} 2px 0px 0px 0px inset"
        assert shadow == running, f"{what} must carry the running bar alone: {shadow}"
    else:
        assert shadow == "none", f"{what} carries a shadow: {shadow}"


def _assert_on_screen(page, selector: str, what: str, bar: bool) -> None:
    """*selector* carries the cue of the chat on screen: a wash of the
    brand gradient (``--grad-brand-soft``) behind a 3px bar of that
    gradient at its left edge, under the strongest text, with no
    outline and no shadow.  With *bar* set its one shadow is the bar in
    the spinner's colour at its left edge: the chat on screen runs a
    task in its tab."""
    _settle(page, selector)
    wash = str(
        page.evaluate(
            """() => {
              const probe = document.createElement('i');
              probe.style.backgroundImage = 'var(--grad-brand-soft)';
              document.body.appendChild(probe);
              const image = getComputedStyle(probe).backgroundImage;
              probe.remove();
              return image;
            }"""
        )
    )
    layers = _style(page, selector, "backgroundImage")
    assert wash.startswith("linear-gradient("), wash
    assert layers.startswith("linear-gradient(") and layers.endswith(", " + wash), (
        f"{what} is not the brand's wash behind its bar: {layers}"
    )
    sizes = _style(page, selector, "backgroundSize")
    assert sizes.startswith("3px "), f"{what} has no 3px bar: {sizes}"
    assert _alpha_of(_style(page, selector, "backgroundColor")) == 0, what
    assert _style(page, selector, "color") == _var_color(page, "--fg-strong"), (
        f"{what} must take the strongest text"
    )
    border = _style(page, selector, "borderTopColor")
    width = _style(page, selector, "borderTopWidth")
    assert width == "0px" or _alpha_of(border) == 0, f"{what} is outlined: {width} {border}"
    _assert_running_bar(page, selector, what, bar)


_ACTIVE_HEADER = ".history-chat-group.history-active-chat > .history-chat-header"
_OTHER_HEADER = ".history-chat-group:not(.history-active-chat) > .history-chat-header"


def _show_active_task(
    page: Page, received: list[str], chat: str, task: str, running: bool
) -> None:
    """Put the chat *chat* of *page*'s CHATS list on screen as a reader does; show the list again.

    A click on the chat's header has the daemon replay the chat's task
    (*task*, its text) into the tab on screen: a ``status`` that says
    whether the task still runs (*running*), then its ``task_events``.
    A tab told that its task runs marks the chat on screen
    ``history-active-running``.  The phone's drawer closes on the
    click: the reader opens it again once the chat is there, its chats
    unfolded as before.
    """
    seen = received_so_far(page, received)
    page.click(f'{_GROUP}[data-chat-id="{chat}"] > .history-chat-header')
    # The daemon's part (DAEMON_S a frame): its two frames for the tab.
    await_frame(page, received, "status", seen, running=running)
    await_frame(page, received, "task_events", seen, chat_id=chat)
    expect(page.locator("#output")).to_contain_text(task, timeout=PAGE_MS)
    expect(page.locator("#sidebar")).not_to_have_class(re.compile(r"\bopen\b"))
    _show_listed_chats(page, received, 3)
    page.wait_for_selector(_ACTIVE_ROW, state="visible")
    page.wait_for_selector(_ACTIVE_HEADER, state="visible")


def _fold_active_chat(page) -> None:
    """The user folds the chat on screen through the chevron left of
    its "…" button: the task row hides, the header stays."""
    page.click(_ACTIVE_HEADER + " > .history-chat-collapse")
    page.wait_for_selector(_ACTIVE_ROW, state="hidden")


def _use_remote_surface(page) -> None:
    """Restyle the page as the remote webapp: ``remote-codex.css`` on
    top of ``main.css`` (the harness body is already ``remote-chat``)."""
    page.evaluate(
        "(css) => { const st = document.createElement('style');"
        " st.textContent = css; document.head.appendChild(st); }",
        _REMOTE_CSS.read_text(encoding="utf-8"),
    )


def _assert_active_task_panel_selected(page: Page, bar: bool) -> None:
    """The task panel of the task on screen carries the selection cue
    (``_assert_selected``), hovered or not; the other panels have no
    fill."""
    _assert_selected(page, _ACTIVE_ROW, "the active task panel", bar)
    others = page.evaluate(
        "() => [...document.querySelectorAll('.running-item:not(.history-active-task)')]"
        ".map(el => getComputedStyle(el).backgroundColor)"
    )
    assert len(others) == 2, others
    for bg in others:
        assert _alpha_of(bg) == 0, f"an inactive panel is filled: {bg}"
    # The generic .sidebar-item:hover rule must not take the cue away.
    page.hover(_ACTIVE_ROW)
    _assert_selected(page, _ACTIVE_ROW + ":hover", "the hovered active task panel", bar)


def _assert_active_chat_header_selected(page: Page, bar: bool) -> None:
    """The header of the chat on screen carries the cue of the chat on
    screen (``_assert_on_screen``), hovered or not, and keeps it once
    the user has folded the chat; the other headers have no fill."""
    _assert_on_screen(page, _ACTIVE_HEADER, "the active chat header", bar)
    others = page.evaluate(
        "(sel) => [...document.querySelectorAll(sel)]"
        ".map(el => { const cs = getComputedStyle(el);"
        " return [cs.backgroundColor, cs.backgroundImage]; })",
        _OTHER_HEADER,
    )
    assert len(others) == 2, others
    for bg, image in others:
        assert _alpha_of(bg) == 0 and image == "none", (
            f"another chat's header is filled: {bg} {image}"
        )
    page.hover(_ACTIVE_HEADER)
    _assert_on_screen(page, _ACTIVE_HEADER + ":hover", "the hovered active chat header", bar)
    _fold_active_chat(page)
    _assert_on_screen(page, _ACTIVE_HEADER, "the folded active chat header", bar)


# The chat a reader puts on screen, the text of its task and whether the task still runs.
_ON_SCREEN = pytest.mark.parametrize(
    ("chat", "task", "running"),
    [("chat-ok", "successful task", False), ("chat-run", "running task", True)],
    ids=["finished", "running"],
)


@_ON_SCREEN
def test_active_task_panel_carries_the_selection_fill(
    daemon_browser: Browser, tmp_path: Path, chat: str, task: str, running: bool,  # noqa: F811
) -> None:
    """The task panel of the task the visible tab shows is painted in
    the clearly visible neutral selection fill under the strongest
    text, hovered or not; the other panels have no fill.  The panel of
    a task that still runs carries the running bar besides."""
    with _chats_window(daemon_browser, tmp_path / "daemon", dark=True) as (page, received):
        _show_active_task(page, received, chat, task, running)
        _assert_active_task_panel_selected(page, bar=running)


@_ON_SCREEN
def test_active_chat_header_carries_the_selection_fill(
    daemon_browser: Browser, tmp_path: Path, chat: str, task: str, running: bool,  # noqa: F811
) -> None:
    """The header of the chat the visible tab shows is painted in the
    brand's wash behind a bar of the brand gradient, under the
    strongest text, unfolded or folded by the user, hovered or not; the
    other headers keep no fill.  The header of a chat whose task still
    runs carries the running bar besides, folded too."""
    with _chats_window(daemon_browser, tmp_path / "daemon", dark=True) as (page, received):
        _show_active_task(page, received, chat, task, running)
        _assert_active_chat_header_selected(page, bar=running)


def test_running_chat_in_a_tab_not_told_it_runs_is_selected_without_a_bar(
    _browser: Browser,
) -> None:
    """On the static page: a running chat on screen in a tab that was not told its task runs.

    A daemon that replays a running task into a tab first tells the
    tab that the task runs (``status``), and its page draws the chat
    behind the running bar: no daemon's page shows a running chat's
    selection without it.  Handed the task's settings alone
    (``task_settings``), the page selects the running chat's task panel
    and header with the bare cue, hovered or not, folded or not.
    """
    context, page = _open_history_page(_browser)
    try:
        _post_history(page, _sample_sessions())
        page.evaluate(
            "() => window.__post({type: 'task_settings',"
            " tabId: window._testApi.getActiveTabId(), taskId: '1002',"
            " settings: {model: 'm', chat_id: 'chat-run', task_id: 1002,"
            " start_ts: 1700000100000}})"
        )
        page.wait_for_selector(_ACTIVE_ROW, state="visible")
        page.wait_for_selector(_ACTIVE_HEADER, state="visible")
        _use_remote_surface(page)
        _assert_active_task_panel_selected(page, bar=False)
        _assert_active_chat_header_selected(page, bar=False)
    finally:
        context.close()


def _subagent_tab(tab_id: str) -> str:
    """The selector of the sub-agent tab *tab_id* in the chat tab strip."""
    return f'.chat-tab.subagent-tab[data-tab-id="{tab_id}"]'


def _assert_purple_tabs(page: Page, idle: str, shown: str) -> None:
    """The sub-agent tabs *idle* and *shown* (two selectors) are tinted
    purple, the one the reader picks more strongly, with purple text
    and a purple spinner."""
    purple = _var_color(page, "--purple")
    page.click(shown)
    page.wait_for_selector(shown + ".active", state="attached")
    # A tab keeps its node when it becomes active, so its chip fades to
    # the active colours (``transition`` in remote-codex.css): the
    # colours are read once that has run.
    page.wait_for_function(
        "() => !document.getAnimations().some(a => a instanceof CSSTransition)"
    )
    for sel in (idle, shown):
        _assert_tint(_style(page, sel, "backgroundColor"), purple, f"tab {sel}", _MIN_TAB_ALPHA)
        spinner = sel + " .subagent-indicator.status-spinner"
        assert _style(page, spinner, "borderTopColor") == purple
        assert _style(page, spinner, "animationName") == "status-spin"
    assert _alpha_of(_style(page, shown, "backgroundColor")) > _alpha_of(
        _style(page, idle, "backgroundColor")
    ), "the active sub-agent tab is tinted more strongly"
    assert _style(page, shown, "color") == purple
    assert _hue_of(_style(page, idle, "color")) == pytest.approx(
        _hue_of(purple), abs=2
    )


def test_subagent_tab_is_purple(
    daemon_browser: Browser, tmp_path: Path, subagent_model: tuple[str, Event],  # noqa: F811
) -> None:
    """The tab strip is quiet neutral chips (``remote-codex.css`` under
    ``body.remote-chat``); a sub-agent's tab reads purple whether idle
    or active, and so does its spinner.  The two tabs are those of the
    sub-agents of a task the page starts, which run until the test ends."""
    model_url, _release = subagent_model
    with daemon_page(
        daemon_browser, tmp_path / "daemon", [], model_url=model_url, width=480, height=900,
    ) as (page, _sent):
        _use_dark_palette(page)
        idle, shown = map(_subagent_tab, start_subagents(page, 2))
        # An ordinary tab is a neutral chip on the remote page ...
        plain = page.evaluate(
            "() => getComputedStyle(document.querySelector("
            "'.chat-tab:not(.subagent-tab)')).backgroundColor"
        )
        assert _alpha_of(plain) == 0 or _chroma_of(plain) <= 8, plain
        # ... and a sub-agent's tab is still purple.
        _assert_purple_tabs(page, idle, shown)


@contextlib.contextmanager
def _open_remote_desktop_page(browser: Browser, home: Path) -> Iterator[Page]:
    """A daemon's own page in a 1200 x 500 window, its CHATS list long enough to scroll.

    A daemon's page is the remote desktop page in a window at least
    900 px wide: its body is ``remote-chat`` and ``remote-desktop``, the
    CHATS panel is docked and its resizer is live.  The daemon in
    *home* holds 40 chats of one finished task each, all unfolded.

    Args:
        browser: A Chromium that accepts the daemon's self-signed
            certificate (``--ignore-certificate-errors``).
        home: The daemon's home, a directory of the test's own.

    Yields:
        The page; it is closed and the daemon stopped when the block ends.
    """
    seed = [
        {"chat_id": f"chat-{i}", "task": f"task {i}", "result": "done",
         "timestamp": 1700000000 - i}
        for i in range(40)
    ]
    with daemon_page(browser, home, seed, width=1200, height=500) as (page, _sent):
        expect(page.locator("body.remote-desktop #sidebar.open")).to_be_attached()
        show_chats(page, 40)
        yield page


def test_remote_scrollbar_and_resize_handle_do_not_overlap(
    _browser: Browser, tmp_path: Path,
) -> None:
    """On the docked remote panel the flush history list's scrollbar
    runs along the panel's right edge; the resize handle sits just
    outside it.  Dragging the scrollbar thumb scrolls the list without
    resizing, and dragging the handle still resizes the panel."""
    # Real (non-overlay) scrollbars, as on a desktop browser.
    browser = _browser.browser_type.launch(
        args=["--ignore-certificate-errors"], ignore_default_args=["--hide-scrollbars"],
    )
    try:
        with _open_remote_desktop_page(browser, tmp_path / "daemon") as page:
            geo = page.evaluate(
                """() => {
                  const l = document.getElementById('history-list');
                  const lr = l.getBoundingClientRect();
                  const hr = document.getElementById('sidebar-resizer')
                    .getBoundingClientRect();
                  return {listRight: lr.right, top: lr.top,
                          bar: l.offsetWidth - l.clientWidth,
                          overflow: l.scrollHeight > l.clientHeight,
                          handleLeft: hr.left, handleW: hr.width,
                          width: document.getElementById('sidebar')
                            .getBoundingClientRect().width};
                }"""
            )
            assert geo["overflow"] and geo["bar"] > 0, geo
            assert geo["handleLeft"] >= geo["listRight"] - 1, geo
            # The thumb, at the top of the scrollbar.
            x, y = geo["listRight"] - geo["bar"] / 2, geo["top"] + 10
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x, y + 100, steps=8)
            page.mouse.up()
            assert page.evaluate(
                "() => document.getElementById('history-list').scrollTop"
            ) > 0
            assert page.evaluate(
                "() => document.getElementById('sidebar')"
                ".getBoundingClientRect().width"
            ) == geo["width"]
            # The handle outside the edge is painted and clickable.
            hx = geo["handleLeft"] + geo["handleW"] / 2
            assert page.evaluate(
                "([x, y]) => document.elementFromPoint(x, y).id", [hx, 250]
            ) == "sidebar-resizer"
            page.mouse.move(hx, 250)
            page.mouse.down()
            page.mouse.move(hx + 60, 250, steps=8)
            page.mouse.up()
            assert page.evaluate(
                "() => document.getElementById('sidebar')"
                ".getBoundingClientRect().width"
            ) == pytest.approx(geo["width"] + 60, abs=2)
            # Dragged down to its 10px minimum, the panel's content (the
            # search row, the history rows) stays clipped at the
            # panel's edge: nothing of it shows or takes clicks beside it.
            page.mouse.move(hx + 60, 250)
            page.mouse.down()
            page.mouse.move(0, 250, steps=8)
            page.mouse.up()
            leaks = page.evaluate(
                """() => {
                  const sb = document.getElementById('sidebar');
                  const right = sb.getBoundingClientRect().right;
                  const out = [];
                  for (const y of [60, 250]) {
                    for (let x = right + 0.5; x < right + 12; x += 1) {
                      const el = document.elementsFromPoint(x, y)
                        .find(e => e.id !== 'sidebar-resizer');
                      if (el && sb.contains(el)) out.push([x, y, el.id || el.tagName]);
                    }
                  }
                  return {right, out};
                }"""
            )
            assert leaks["right"] < 20 and leaks["out"] == [], leaks
    finally:
        browser.close()

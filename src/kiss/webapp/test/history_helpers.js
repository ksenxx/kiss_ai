// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Helpers shared by the Chats-panel (history list) suites: reading the
// rows main.js painted, the page's getHistory requests, and the fixture
// rows the daemon's `history` reply carries.

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  rowsByTitle,
  stubRaf,
  ofType,
} = require('./simplify2_harness');
const {installTokenisedCss} = require('./designTokens');

/** Every row of the history list, in list order. */
function historyRows(win) {
  return Array.from(
    win.document
      .getElementById('history-list')
      .querySelectorAll('.sidebar-item'),
  );
}

/** The titles of the `rows` (history rows) that are not hidden, in order. */
function shownTitles(rows) {
  return Array.from(rows)
    .filter(r => r.style.display !== 'none')
    .map(r => r.querySelector('.sidebar-item-text').textContent);
}

/** The titles of the history rows on screen, sorted. */
function visibleTitles(win) {
  return shownTitles(historyRows(win)).sort();
}

/** The history row titled `title`, or null. */
function rowByTitle(win, title) {
  return rowsByTitle(win)[title] || null;
}

/** The last getHistory the page posted, or undefined. */
function lastGetHistory(posted) {
  return posted.filter(m => m && m.type === 'getHistory').pop();
}

/**
 * Answer the page's last getHistory for the list's own rows (its
 * generation) with `sessions`; `extra` adds further reply fields
 * (`workDirs`, `machines`, ...).  A project page's request names its
 * project and is numbered apart: it is not the one answered.
 */
function sendHistory(win, posted, sessions, extra) {
  const req = posted
    .filter(m => m && m.type === 'getHistory' && !m.project)
    .pop();
  send(
    win,
    Object.assign(
      {
        type: 'history',
        offset: 0,
        generation: req ? req.generation : undefined,
        sessions,
      },
      extra || {},
    ),
  );
}

/** Deliver a first history page (generation 0) of `sessions`. */
function loadHistory(win, sessions) {
  sendHistory(win, [], sessions);
}

/**
 * Freeze `win.Date` at `nowMs`, so "ago" / "in 5m" labels and running
 * timers are deterministic.  `new Date(args)` and the static helpers
 * still work; `Date.now` can still be reassigned by a test.
 */
function freezeClock(win, nowMs) {
  const RealDate = win.Date;
  const FakeDate = function (...args) {
    if (args.length === 0) return new RealDate(nowMs);
    return new RealDate(...args);
  };
  FakeDate.prototype = RealDate.prototype;
  FakeDate.now = () => nowMs;
  FakeDate.parse = RealDate.parse;
  FakeDate.UTC = RealDate.UTC;
  win.Date = FakeDate;
}

/**
 * freezeClock plus main.css applied with its design tokens inlined, for
 * computed-style asserts.
 */
function freezeClockAndStyle(win, nowMs) {
  freezeClock(win, nowMs);
  installTokenisedCss(win, 'main.css');
}

/**
 * A history row carrying every field main.js reads, keyed on
 * `overrides.task_id` / `overrides.title`, with `overrides` on top.
 */
function makeRow(overrides) {
  return Object.assign(
    {
      id: 'chat-' + (overrides.task_id || 0),
      task_id: overrides.task_id || 0,
      title: overrides.title || 'untitled',
      timestamp: 1_700_000_000,
      preview: overrides.title || 'untitled',
      has_events: false,
      failed: false,
      is_running: false,
      tokens: 1,
      cost: 0,
      steps: 1,
      is_favorite: false,
      work_dir: '',
      startTs: 1_700_000_000_000,
      endTs: 1_700_000_010_000,
    },
    overrides,
  );
}

/** A finished "refactor the parser" row with metrics, `overrides` on top. */
function makeSession(overrides) {
  return Object.assign(
    {
      id: 'chat-1',
      task_id: 'task-1',
      title: 'refactor the parser',
      preview: 'refactor the parser',
      has_events: true,
      tokens: 1234,
      cost: 0.5678,
      steps: 7,
      timestamp: 1700000000,
      work_dir: '/home/user/proj',
      model: 'test-model',
      is_parallel: false,
      is_favorite: false,
    },
    overrides || {},
  );
}

/** A finished "payment gateway retries" row with every flag off. */
function gatewaySession(overrides) {
  return Object.assign(
    {
      id: 'chat-1',
      task_id: 1,
      title: 'Refactor the payment gateway retries',
      preview: 'Refactor the payment gateway retries',
      has_events: true,
      failed: false,
      is_running: false,
      tokens: 0,
      cost: 0,
      steps: 0,
      is_favorite: false,
      timestamp: 1_700_000_000,
      work_dir: '',
    },
    overrides || {},
  );
}

/** Pick `value` in the history filter <select id=`id`> (hf-tag, hf-workdir, ...). */
function selectFilter(win, id, value) {
  const sel = win.document.getElementById(id);
  sel.value = value;
  sel.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/** The submenu of the Filter and group menu for the setting `key` (status, tag, group, ...). */
function filterSubmenu(win, key) {
  return win.document.querySelector('.fg-submenu[data-fg="' + key + '"]');
}

/** The labels of the options the submenu `key` offers, in order. */
function filterOptions(win, key) {
  return Array.from(filterSubmenu(win, key).querySelectorAll('.fg-option'), o =>
    o.textContent.trim(),
  );
}

/** The labels of the ticked options of the submenu `key`. */
function tickedFilterOptions(win, key) {
  return Array.from(
    filterSubmenu(win, key).querySelectorAll('.fg-option[aria-checked="true"]'),
    o => o.textContent.trim(),
  );
}

/** Press the option `label` of the submenu `key`, as the user does. */
function pressFilterOption(win, key, label) {
  const option = Array.from(
    filterSubmenu(win, key).querySelectorAll('.fg-option'),
  ).find(o => o.textContent.trim() === label);
  assert.ok(option, key + ' offers ' + label + ': ' + filterOptions(win, key));
  option.click();
}

/** The menu row of the setting `key`: it names the setting and shows its value. */
function filterRow(win, key) {
  return win.document.querySelector(
    '#history-filter-menu > .fg-row[data-fg="' + key + '"]',
  );
}

/** The value the menu row of the setting `key` shows. */
function filterRowValue(win, key) {
  return filterRow(win, key).querySelector('.fg-row-value').textContent;
}

/** Open the Chats panel through the burger button, as the user does. */
function openChatsPanel(win) {
  const btn = win.document.getElementById('menu-btn');
  assert.ok(btn, 'burger menu button (#menu-btn) must exist');
  btn.dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
  assert.ok(
    win.document.getElementById('sidebar').classList.contains('open'),
    'burger click must open the Chats panel',
  );
}

/**
 * A remote-chat page with the Chats panel open and an empty `configData`
 * delivered, the starting point of the chat-panel header suites.
 *
 * @param {Function} [beforeScripts] Called with the window before
 *   main.js runs (a `freezeClock`, say).
 * @returns {{win: object, posted: Array<object>}}
 */
function openChatsPage(beforeScripts) {
  const {win, posted} = makePage({bodyClass: 'remote-chat', beforeScripts});
  win.document.getElementById('sidebar').classList.add('open');
  send(win, {type: 'configData', config: {work_dir: ''}, apiKeys: {}});
  return {win, posted};
}

/**
 * The time `openFrozenChatsPage` and `makeFrozenStyledPage` stop the
 * page's clock at, in ms.
 */
const FROZEN_NOW_MS = 1_700_500_000_000;

/**
 * A page with its clock stopped at FROZEN_NOW_MS and main.css applied
 * with its design tokens inlined (freezeClockAndStyle).
 *
 * @returns {{win: object, posted: Array<object>}}
 */
function makeFrozenStyledPage() {
  return makePage({
    beforeScripts: win => freezeClockAndStyle(win, FROZEN_NOW_MS),
  });
}

/**
 * openChatsPage with synchronous animation frames and the clock stopped
 * at FROZEN_NOW_MS.  A star or pin press is shielded from stale
 * refetches for 10 s of the page's clock, so a stalled run must not let
 * the host's clock end the shield between a press and the reply that
 * follows it (the bound scenarios move the clock themselves).
 *
 * @param {Function} [beforeScripts] Called with the window after the
 *   clock is stopped, before main.js runs (a `captureTimers`, say).
 * @returns {{win: object, posted: Array<object>}}
 */
function openFrozenChatsPage(beforeScripts) {
  return openChatsPage(win => {
    stubRaf(win);
    freezeClock(win, FROZEN_NOW_MS);
    if (beforeScripts) beforeScripts(win);
  });
}

/** Answer a `tasks_updated` nudge's refetch with `sessions`. */
function refreshHistory(win, posted, sessions) {
  send(win, {type: 'tasks_updated'});
  sendHistory(win, posted, sessions);
}

/** Run `fn` with the page's `Date.now` `ms` ahead, then put the clock back. */
function withClockAhead(win, ms, fn) {
  const realNow = win.Date.now;
  win.Date.now = () => realNow() + ms;
  try {
    return fn();
  } finally {
    win.Date.now = realNow;
  }
}

/**
 * Pass the 10 s bound of the one optimistic star or pin a press planned
 * among `timers` (captureTimers): with the clock past the bound its
 * timer asks for the list anew, with no page in between, and the reply
 * carries `sessions`.
 */
function passOptimisticBound(win, posted, timers, sessions) {
  const refetch = timers.filter(t => t.ms > 9500 && t.ms < 10500);
  assert.strictEqual(refetch.length, 1, 'the press planned the refetch');
  withClockAhead(win, 10200, () => {
    const asked = ofType(posted, 'getHistory').length;
    refetch[0].cb();
    assert.ok(
      ofType(posted, 'getHistory').length > asked,
      'the refetch went out with no page in between',
    );
    sendHistory(win, posted, sessions);
  });
}

/** The header of chat `chatId`'s panel in the Chats list; fails when there is no panel. */
function chatHeader(win, chatId) {
  const g = win.document.querySelector(
    '#history-list .history-chat-group[data-chat-id="' + chatId + '"]',
  );
  assert.ok(g, 'chat panel for ' + chatId);
  return g.querySelector(':scope > .history-chat-header');
}

/**
 * Answer the page's last getHistory (its generation) with `sessions`,
 * failing when nothing was requested: main.js drops a reply whose
 * generation is not the one it asked for, so answering an absent request
 * would render nothing and fail later, far from the cause.
 */
function answerHistory(win, posted, sessions) {
  assert.ok(lastGetHistory(posted), 'the page must have requested history');
  sendHistory(win, posted, sessions);
}

/** The local calendar day of the unix time `sec` as `YYYY-MM-DD`, the date-input form. */
function localIsoDate(sec) {
  const d = new Date(sec * 1000);
  const p = n => String(n).padStart(2, '0');
  return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate());
}

// ---- The grouped Chats panel (historyGroups, historyLegacyViewToggle) ----

/**
 * Noon today as unix seconds, so "yesterday" and "three days ago" stay
 * on their days whatever the local time zone offset does to the clock.
 */
function todayNoonSec() {
  const d = new Date();
  d.setHours(12, 0, 0, 0);
  return Math.floor(d.getTime() / 1000);
}

/**
 * The date-separator label of the day holding unix time `tsSec`, a day
 * that is neither today nor yesterday: the year is shown only for a day
 * outside the year of `todayNoon` (three days ago on January 2).
 */
function dayLabel(tsSec, todayNoon) {
  const d = new Date(tsSec * 1000);
  const opts = {weekday: 'short', month: 'short', day: 'numeric'};
  if (d.getFullYear() !== new Date(todayNoon * 1000).getFullYear()) {
    opts.year = 'numeric';
  }
  return d.toLocaleDateString(undefined, opts);
}

/** A row of chat `chat` for task `task` at unix time `ts`; `extra` on top. */
function groupedSession(chat, task, ts, extra) {
  return Object.assign(
    {
      id: chat,
      task_id: task,
      title: 'task ' + task,
      preview: 'task ' + task,
      has_events: true,
      timestamp: ts,
      tokens: 1,
      cost: 0.1,
      steps: 1,
    },
    extra || {},
  );
}

/**
 * Deliver a history page at `offset` stamped with the generation the
 * panel last asked for (0 when it never asked).
 */
function sendHistoryPage(win, posted, offset, sessions) {
  sendHistory(win, posted, sessions, {offset});
}

/**
 * Give the history list a layout: JSDOM has none, so clientHeight and
 * scrollHeight are 0.  The list is `height` tall and its content as
 * tall as its visible rows.
 */
function layOutHistoryList(win, height) {
  const list = win.document.getElementById('history-list');
  Object.defineProperty(list, 'clientHeight', {get: () => height});
  Object.defineProperty(list, 'scrollHeight', {
    get: () =>
      Array.from(list.querySelectorAll('.sidebar-item')).filter(
        r => r.style.display !== 'none',
      ).length * 40,
  });
}

/**
 * The visible top-level children of #history-list, described:
 * `sep:<label>` for a day separator, `chat:<id>[<visible row titles>]`
 * for a chat panel, `row:<title>` for a flat-list row, else the class.
 */
function listShape(win) {
  const rowTitle = r => r.querySelector('.sidebar-item-text').textContent;
  return Array.from(win.document.getElementById('history-list').children)
    .filter(el => el.style.display !== 'none')
    .map(el => {
      if (el.classList.contains('history-day-sep')) {
        return 'sep:' + el.textContent;
      }
      if (el.classList.contains('history-chat-group')) {
        const titles = Array.from(el.querySelectorAll('.sidebar-item'))
          .filter(r => r.style.display !== 'none')
          .map(rowTitle);
        return 'chat:' + el.dataset.chatId + '[' + titles.join(',') + ']';
      }
      if (el.classList.contains('sidebar-item')) return 'row:' + rowTitle(el);
      return el.className;
    });
}

/**
 * A finished row `chat-<id>` / `task-<id>` titled `title` whose task ran
 * at 1_700_000_000 + id * 100 s (so rows order by id); `extra` on top.
 */
function finishedSession(id, title, extra) {
  const ts = 1_700_000_000 + id * 100;
  return makeRow(
    Object.assign(
      {
        id: 'chat-' + id,
        task_id: 'task-' + id,
        title,
        timestamp: ts,
        startTs: ts * 1000,
        endTs: ts * 1000 + 10_000,
      },
      extra || {},
    ),
  );
}

/**
 * A remote-chat page whose daemon link is up (`daemonStatus` connected),
 * the starting point of the delete-button suites.
 *
 * @returns {{win: object, posted: Array<object>}}
 */
function makeConnectedRemotePage() {
  const {win, posted} = makePage({bodyClass: 'remote-chat'});
  send(win, {type: 'daemonStatus', connected: true});
  return {win, posted};
}

/** One history row per status chip: running, errored, succeeded. */
const STATUS_CHIP_SESSIONS = [
  makeRow({
    id: 'chatR',
    task_id: 1,
    title: 'running task',
    is_running: true,
    endTs: 0,
  }),
  makeRow({id: 'chatE', task_id: 2, title: 'errored task', failed: true}),
  makeRow({id: 'chatS', task_id: 3, title: 'succeeded task'}),
];

/** The running spinner or waiting-for-answer mark of a history row. */
function statusMark(row) {
  return row.querySelector('.sidebar-item-running');
}

/** A finished row, of the registered `machine` when one is given. */
function machineSession(id, title, machine) {
  return finishedSession(
    id,
    title,
    machine ? {machine, machine_url: 'https://' + machine + ':8787'} : {},
  );
}

/** All history row titles in DOM order, including filtered-out rows. */
function rowTitles(win) {
  return Array.from(
    win.document.querySelectorAll('#history-list .sidebar-item-text'),
  ).map(el => el.textContent);
}

/** Open chat tabs, excluding sub-agent and content tabs. */
function chatTabs(win) {
  return win._testApi
    .openTabs()
    .filter(t => !t.isSubagentTab && !t.isContentTab);
}

/** The first history row, or null when the list is empty. */
function historyRow(win) {
  return win.document.querySelector('#history-list .sidebar-item');
}

module.exports = {
  statusMark,
  machineSession,
  rowTitles,
  chatTabs,
  historyRow,
  historyRows,
  shownTitles,
  visibleTitles,
  rowByTitle,
  lastGetHistory,
  sendHistory,
  loadHistory,
  freezeClock,
  freezeClockAndStyle,
  makeRow,
  makeSession,
  gatewaySession,
  selectFilter,
  filterSubmenu,
  filterOptions,
  tickedFilterOptions,
  pressFilterOption,
  filterRow,
  filterRowValue,
  openChatsPanel,
  openChatsPage,
  FROZEN_NOW_MS,
  makeFrozenStyledPage,
  openFrozenChatsPage,
  refreshHistory,
  withClockAhead,
  passOptimisticBound,
  chatHeader,
  answerHistory,
  localIsoDate,
  todayNoonSec,
  dayLabel,
  groupedSession,
  sendHistoryPage,
  layOutHistoryList,
  listShape,
  finishedSession,
  makeConnectedRemotePage,
  STATUS_CHIP_SESSIONS,
};

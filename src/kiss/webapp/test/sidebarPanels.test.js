// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end tests for the Schedule, Connectors (legacy) and Spend
// apps, the Recommendations section and the machine registry shared
// by the Machines app and the chat's drop-down (the sidebarpanels
// block of media/main.js):
//
// * a daemon (re)connect requests getCronJobs + getMachines +
//   getAppsStatus + getSkills and a getPackages for the extensions
//   and one for the plugins (the Skills, Extensions and Plugins apps,
//   covered in skillsPanel.test.js) + getSpendReport +
//   getRecommendations; the poll timer starts on the first reply,
//   once, and skips hidden pages;
// * spendReport replies render the all-time line, the daily heatmap
//   (Monday-first week columns back to the oldest day, at least 98
//   days, more when the panel is wide; shaded by cost), the
//   cost-by-model bars, the hover tooltips and the pagers;
// * cronJobs replies render rows (running / paused badges, next / last
//   run, tooltip with the prompt or command and the last outcome) or
//   the empty-state hint;
// * appsStatus replies render a grid of logo tiles, connected apps
//   first: each a button with a brand's glyph on its colour or a
//   monogram, greyed out for an app that is not connected; the status
//   line is the "N of M connected" count or the failure hint, and
//   names the tile under the pointer or with the keyboard focus;
// * the refresh buttons re-request (apps with refresh: true, spinning
//   until the reply);
// * a click on a tile (a finger's first tap too) opens the window of
//   the app's accounts in the grid, under the tile's row: a row per
//   account with "Stop channel" or "Use for tasks" and the trash,
//   whose Delete / Cancel question disconnects that account
//   (appAction, on that account alone), each row keeping its question,
//   its buttons and the keyboard while what it shows stays the same;
//   what went wrong with an action is told of its account until the
//   account is acted on again or found changed;
// * "Add account" asks for the account's name and launches the
//   connect task: a new internal tab that submits the prompt (drawer
//   closed), which names an account other than `default` as JSON
//   text; while an account waits to be connected (at most 30 minutes)
//   polls re-probe.

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  stubRaf,
  fakeMatchMedia,
  loadMainCss,
  stubClipboard,
  fakeIntervals,
  pickMachine,
  stripButton,
  ofType,
  lastMsg,
  flushMicrotasks,
  assertPlainEqual: eq,
  byId: el,
} = require('./simplify2_harness');

const {makeRunner, showApp} = require('./ui_antipattern_harness');
const {freezeClock, chatTabs} = require('./history_helpers');
const {
  installFakeWebSocket,
  readShimJs,
  frames,
  authenticate,
  settle,
} = require('./transport_page_helpers');

// The page's clock, frozen so "in 5m" / "23m ago" labels and the day
// keys of the spend grid do not depend on when the suite runs.
const NOW = Date.UTC(2026, 0, 15, 20, 0, 0);

// Every page a test builds; the runner closes them once it has settled.
const windows = [];

/** What Safari on an iPhone says it is: the page is then a phone's. */
const UA_IPHONE =
  'Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) ' +
  'AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 ' +
  'Mobile/15E148 Safari/604.1';
const {test, report} = makeRunner({windows});

/**
 * Boot a chat page with the given body attributes, its clock frozen at
 * NOW.  setInterval is recorded (not run; `intervals` lists the live
 * ones as {cb, ms}) so a test can fire the poll by hand, or let time
 * pass with `tick(ms)`, which runs the ones that come due.  `desktop`
 * (default true) is the (min-width: 900px) media query: false boots
 * the phone layout, where the task-info panel is a drawer.  `sockets`:
 * an array that boots the page on the real transport
 * (media/transport.js) over a fake WebSocket and collects its sockets.
 * `logos` (default true): false leaves media/connectorLogos.js out, as
 * when the browser could not fetch it.  `lists`: the drop-downs of the
 * top strip have their lists (media/searchSelect.js), which a press
 * on a drop-down's button opens.  `userAgent`: what the browser says
 * it is (`navigator.userAgent`); a phone's (UA_IPHONE) boots the phone
 * page, whose composer starts folded.  `app` opens that tile on the
 * Apps grid.  `machines` loads the Machines list script as well as its
 * window.  `expand` loads media/panelExpand.js: the Recommendations
 * have the button that makes them fill the window.
 */
function makePage(opts) {
  const {
    app,
    desktop = true,
    sockets,
    logos = true,
    machines,
    lists,
    expand,
    userAgent,
  } = opts || {};
  let intervals;
  let tick;
  // jsdom has no ResizeObserver: record the observers so a test can
  // fire a resize by hand.
  const observers = [];
  const {win, posted} = makeChatPage({
    bodyClass: 'remote-chat',
    userAgent,
    extraScripts: (logos
      ? ['marked.min.js', 'connectorLogos.js']
      : ['marked.min.js']
    ).concat(
      machines ? ['machinesPane.js'] : [],
      lists ? ['searchSelect.js'] : [],
      expand ? ['panelExpand.js'] : [],
    ),
    sourceUrl: 'sidebarpanels-main.js',
    beforeScripts(win) {
      stubRaf(win);
      freezeClock(win, NOW);
      ({intervals, tick} = fakeIntervals(win));
      win.ResizeObserver = class {
        constructor(fn) {
          this.fn = fn;
          observers.push(this);
        }
        observe(target) {
          this.target = target;
        }
      };
      fakeMatchMedia(win, desktop);
      if (sockets) {
        installFakeWebSocket(win, sockets, {connecting: true});
        win.eval(readShimJs()); // in place of the recording transport
      }
    },
  });
  windows.push(win);
  if (app) showApp(win, app);
  return {win, posted, intervals, tick, observers};
}

/** WCAG 2's relative luminance of the colour *hex* (six hex digits). */
function relativeLuminance(hex) {
  const [r, g, b] = [0, 2, 4].map(i => {
    const v = parseInt(hex.slice(i, i + 2), 16) / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** The aria-labels of a subpanel row's buttons, in order. */
function rowButtonLabels(row) {
  return Array.from(
    row.querySelectorAll('.sidebar-panel-row-top > button'),
    b => b.getAttribute('aria-label'),
  );
}

/** The Connectors grid's tile of app *name*. */
function appTile(win, name) {
  return win.document.querySelector(`.app-tile[data-app="${name}"]`);
}

/** The button of Slack's tile. */
function slackButton(win) {
  return appTile(win, 'slack').querySelector('button');
}

/**
 * The window of an app's accounts: its box in the Connectors grid
 * (null when none is open).
 */
function appWindow(win) {
  return win.document.querySelector('#meta-apps-list > .app-accounts');
}

/** Click the tile of app *name*; the window that is open after it. */
function clickApp(win, name) {
  appTile(win, name).firstChild.click();
  return appWindow(win);
}

/** The open window's control of class *cls* (its close button, "Add account", a line of it). */
function inWindow(win, cls) {
  return appWindow(win).querySelector('.' + cls);
}

/**
 * What the open window lists: per row the account, the line under it
 * and the texts of its buttons that are on show (the trash, which has
 * none, as "trash").
 */
function accountRows(win) {
  return Array.from(appWindow(win).querySelectorAll('.app-account'), row => [
    row.dataset.rowKey,
    row.children.length > 1 ? row.lastChild.textContent : '',
    Array.from(row.querySelectorAll('button'))
      .filter(b => ![b, b.parentElement].some(e => e.style.display === 'none'))
      .map(b => b.textContent || 'trash'),
  ]);
}

/** The row of *account* in the open window (undefined when it has none). */
function accountRow(win, account) {
  return Array.from(appWindow(win).querySelectorAll('.app-account')).find(
    row => row.dataset.rowKey === account,
  );
}

/** The button with *text* ('' for the trash) in the row of *account*. */
function accountButton(win, account, text) {
  return Array.from(accountRow(win, account).querySelectorAll('button')).find(
    b => b.textContent === text,
  );
}

/**
 * "Add account" in the open window, then the form's Add, with *name*
 * typed first unless it is left as the form has it; the form.  An
 * app that holds one account has no form (null): the button itself
 * launched the sign-in.
 */
function addAccount(win, name) {
  inWindow(win, 'app-accounts-add').click();
  const form = appWindow(win).querySelector('form');
  if (!form) return null;
  if (name !== undefined) typeAccount(win, name);
  form.querySelector('.sidebar-inline-form-save').click();
  return form;
}

/** Type *text* as the name in the open window's form; the form's hint. */
function typeAccount(win, text) {
  const field = appWindow(win).querySelector('form').elements.account;
  field.value = text;
  field.dispatchEvent(new win.Event('input', {bubbles: true}));
  return inWindow(win, 'app-account-hint').textContent;
}

/** Press Escape where the keyboard is. */
function pressEscape(win) {
  win.document.activeElement.dispatchEvent(
    new win.KeyboardEvent('keydown', {key: 'Escape', bubbles: true}),
  );
}

/** The Connectors status line's text. */
function appsStatus(win) {
  return el(win, 'meta-apps-status').textContent;
}

/** The apps whose tiles are on show in the Connectors grid, in order. */
function shownApps(win) {
  return appTiles(win)
    .filter(tile => !tile.hidden)
    .map(tile => tile.dataset.app);
}

/**
 * Type *text* into the Connectors search box, in place of what it
 * holds; the apps then on show (shownApps).
 */
function searchApps(win, text) {
  const box = el(win, 'meta-apps-query');
  box.value = text;
  box.dispatchEvent(new win.Event('input', {bubbles: true}));
  return shownApps(win);
}

/** The names on the tiles of the Apps subpanel that are on show, in the grid's order. */
function shownTiles(win) {
  return Array.from(
    el(win, 'meta-launcher').querySelectorAll(
      '.launcher-tile:not([hidden]):not(.launcher-tile-out)',
    ),
    tile => tile.querySelector('.launcher-tile-name').textContent,
  );
}

/**
 * Type *text* into the search box of the Apps subpanel, in place of
 * what it holds; the tiles then on show (shownTiles).
 */
function searchTiles(win, text) {
  const box = el(win, 'meta-launcher-query');
  box.value = text;
  box.dispatchEvent(new win.Event('input', {bubbles: true}));
  return shownTiles(win);
}

/**
 * Press a key on *target*; whether a handler of the page took it for
 * its own (`preventDefault`).
 */
function pressKey(win, target, init) {
  const key = new win.KeyboardEvent('keydown', {
    bubbles: true,
    cancelable: true,
    ...init,
  });
  target.dispatchEvent(key);
  return key.defaultPrevented;
}

/**
 * Move a pointer of *pointerType* (a mouse by default) over *target*:
 * the pointer's event, then the mouse event a browser makes of it (of
 * a finger's too, with its tap), which jsdom's `:focus-visible` goes by.
 */
function pointAt(win, target, pointerType = 'mouse') {
  target.dispatchEvent(
    new win.PointerEvent('pointerover', {bubbles: true, pointerType}),
  );
  target.dispatchEvent(new win.MouseEvent('mouseover', {bubbles: true}));
}

/**
 * Move the keyboard focus to *target* as the Tab key does.  jsdom moves
 * no focus for a key, and its `:focus-visible` goes by the last key or
 * mouse event it saw: a Tab pressed outside the element that loses the
 * focus makes the focus that follows a keyboard's.
 */
function tabTo(win, target) {
  win.document.body.dispatchEvent(
    new win.KeyboardEvent('keydown', {key: 'Tab', bubbles: true}),
  );
  target.focus();
}

function types(posted) {
  return posted.map(m => m.type);
}

/** Epoch ms *offsetMinutes* from the page's NOW, like the daemon's rows. */
function iso(offsetMinutes) {
  return NOW + offsetMinutes * 60000;
}

// The Schedule app's rendering of a run time: the viewer's own zone.
function runTime(t) {
  return new Intl.DateTimeFormat('en-US', {
    weekday: 'short',
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
    timeZoneName: 'short',
  }).format(new Date(t));
}

function job(fields) {
  return Object.assign(
    {
      id: 'j',
      name: 'Job',
      schedule: 'every 5m',
      kind: 'prompt',
      what: 'do it',
      enabled: true,
      running: false,
      nextRunAt: 0,
      lastRunAt: 0,
      lastStatus: '',
      workDir: '',
    },
    fields,
  );
}

const APPS = [
  {name: 'slack', label: 'Slack', authenticated: false, error: ''},
  {name: 'gmail', label: 'Gmail', authenticated: true, error: ''},
  {name: 'matrix', label: 'Matrix', authenticated: null, error: 'TimeoutError'},
  {name: 'brave', label: 'Brave Search', authenticated: true, error: ''},
];

/**
 * APPS with Slack connected, as a daemon older than accounts reports
 * an app that has a gateway mode (`gateway`) with its task channel:
 * *channel* is the chats it takes tasks from and its last check's
 * error, or null.
 */
function appsWithSlack(channel) {
  return APPS.map(a =>
    a.name === 'slack'
      ? {...a, authenticated: true, gateway: true, channel: channel}
      : a,
  );
}

/**
 * APPS as a daemon reports them with their accounts: Slack, which has
 * a gateway mode, with *accounts* ([name, channel] each, the channel
 * as for appsWithSlack), connected when it has one; any other app
 * with `default` when it is connected.
 */
function appsWithAccounts(...accounts) {
  return APPS.map(a => {
    const slack = a.name === 'slack';
    const own = slack ? accounts : a.authenticated ? [['default', null]] : [];
    return {
      ...a,
      authenticated: slack ? own.length > 0 : a.authenticated,
      gateway: slack,
      oneAccount: '',
      accounts: own.map(([name, channel]) => ({name, channel})),
    };
  });
}

const MACHINES = [
  {
    name: 'laptop',
    address: 'https://10.0.0.5:8787',
    ip: '10.0.0.5',
    port: 8787,
    local: true,
    status: 'reachable',
    error: '',
  },
  {
    name: 'gpu-box',
    address: 'ssh me@gpu',
    ip: '10.0.0.9',
    port: 41234,
    local: false,
    status: 'reachable',
    error: '',
  },
  {
    // Registered by its address: the daemon labels it by its host name.
    name: 'office',
    label: 'office-pc',
    address: 'ssh me@office',
    ip: 'office',
    port: 0,
    local: false,
    status: 'unreachable',
    error: 'office: ssh exited',
  },
];

function appTiles(win) {
  return Array.from(win.document.querySelectorAll('#meta-apps-list .app-tile'));
}

// What a connection, a poll or a machine switch asks for, in order
// (getPackages once for the extensions and once for the plugins).
const PANEL_COMMANDS = [
  'getCronJobs',
  'getMachines',
  'getAppsStatus',
  'getSkills',
  'getPackages',
  'getPackages',
  'getSpendReport',
  'getRecommendations',
];

function recommendationRows(win) {
  return Array.from(
    win.document.querySelectorAll(
      '#meta-recommendations-list .recommendation-row',
    ),
  );
}

/** The indexes of the Recommendations rows on show (not inert): one, or none. */
function recommendationsShown(win) {
  return recommendationRows(win)
    .map((row, i) => (row.hasAttribute('inert') ? -1 : i))
    .filter(i => i >= 0);
}

/** The rows' slide classes, '' for a row that does not slide. */
function recommendationSlides(win) {
  return recommendationRows(win).map(r =>
    r.classList.contains('recommendation-in')
      ? 'in'
      : r.classList.contains('recommendation-out')
        ? 'out'
        : '',
  );
}

/**
 * The running timers of the Recommendations rotation among the page's
 * *intervals* (the panels' poll has the same 30 seconds).
 */
function recommendationCycles(intervals) {
  return intervals.filter(
    i => i.ms === 30000 && i.cb.name === 'onRecommendationsCycle',
  );
}

/**
 * The tasks of the Recommendations rows that the search over the list
 * of all of them leaves, in the list's order.
 */
function askedRecommendations(win) {
  return recommendationRows(win)
    .filter(row => !row.classList.contains('recommendation-unasked'))
    .map(row => row.dataset.task);
}

/**
 * Type *text* into the search box over the list of all the
 * recommendations, in place of what it holds; the tasks then left
 * (askedRecommendations).
 */
function searchRecommendations(win, text) {
  const box = el(win, 'meta-recommendations-query');
  box.value = text;
  box.dispatchEvent(new win.Event('input', {bubbles: true}));
  return askedRecommendations(win);
}

const FIVE_TASKS = [
  'Fix the failing parser test in parser.py',
  'Add a changelog entry for /recommendations',
  'Run the full test suite in /home/me/proj',
  'Review the open pull request on the cron scheduler',
  'Document the sidebar panels in README.md',
];

/** "YYYY-MM-DD" of the local day *daysAgo* days before the page's today. */
function dayKey(daysAgo) {
  const now = new Date(NOW);
  const d = new Date(
    now.getFullYear(),
    now.getMonth(),
    now.getDate() - daysAgo,
  );
  return (
    d.getFullYear() +
    '-' +
    String(d.getMonth() + 1).padStart(2, '0') +
    '-' +
    String(d.getDate()).padStart(2, '0')
  );
}

/** "Sep 27" for a "YYYY-MM-DD" key, as the tooltip shows it. */
function dayLabel(key) {
  const [y, m, d] = key.split('-').map(Number);
  return new Date(y, m - 1, d).toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
  });
}

function sum(fields) {
  return Object.assign({cost: 0, tokens: 0, tasks: 0}, fields);
}

/** A spendReport reply: today, yesterday and a day 200 days back. */
function spendReport() {
  const [today, yesterday, old] = [dayKey(0), dayKey(1), dayKey(200)];
  return {
    type: 'spendReport',
    total: sum({cost: 2037.92, tokens: 1234567, tasks: 6}),
    days: [
      sum({date: old, cost: 0, tokens: 12, tasks: 1}),
      sum({date: yesterday, cost: 2000, tokens: 1000000, tasks: 4}),
      sum({date: today, cost: 37.92, tokens: 234555, tasks: 1}),
    ],
    totalByModel: [
      sum({model: 'claude-fable-5', cost: 2000, tokens: 1000000, tasks: 4}),
      sum({model: 'gpt-6-astra', cost: 37.92, tokens: 234555, tasks: 1}),
      sum({model: 'unknown', cost: 0, tokens: 12, tasks: 1}),
    ],
    daysByModel: {
      [old]: [sum({model: 'unknown', cost: 0, tokens: 12, tasks: 1})],
      [yesterday]: [
        sum({model: 'claude-fable-5', cost: 1500, tokens: 900000, tasks: 3}),
        sum({model: 'gpt-6-astra', cost: 500, tokens: 100000, tasks: 1}),
      ],
    },
  };
}

function cells(win) {
  return Array.from(
    win.document.querySelectorAll('#meta-spend-graph .spend-cell'),
  );
}

function cellOf(win, key) {
  return win.document.querySelector(`.spend-cell[data-spend-date="${key}"]`);
}

function hover(win, target) {
  target.dispatchEvent(new win.MouseEvent('mouseover', {bubbles: true}));
}

function tipText(win) {
  const tip = win.document.querySelector('#meta-spend-graph .spend-tip');
  return tip.hidden ? null : tip.innerHTML.split('<br>');
}

async function main() {
  await test('the daemon coming up requests the apps, recommendations and machine registry once; the poll starts on the first reply', () => {
    const {win, posted, intervals} = makePage();
    // Audit 2026-10-18: the boot made its own request on top of the
    // one the `daemonStatus connected` handler makes (transport.js
    // announces it once the socket is authenticated), so every
    // subpanel was asked twice at page load.
    const panelPosts = () =>
      posted.filter(m => PANEL_COMMANDS.includes(m.type));
    eq(panelPosts(), [], 'nothing is asked before the daemon is up');
    send(win, {type: 'daemonStatus', connected: true});
    eq(panelPosts(), [
      {type: 'getCronJobs'},
      {type: 'getMachines'},
      {type: 'getAppsStatus'},
      {type: 'getSkills'},
      {type: 'getPackages', kind: 'extension'},
      {type: 'getPackages', kind: 'plugin'},
      {type: 'getSpendReport'},
      {type: 'getRecommendations'},
    ]);
    assert.strictEqual(
      el(win, 'meta-apps-status').textContent,
      'Checking\u2026',
    );
    assert.strictEqual(
      el(win, 'meta-skills-status').textContent,
      'Loading\u2026',
    );
    assert.strictEqual(
      el(win, 'meta-spend-status').textContent,
      'Loading\u2026',
    );
    // The registry loads before the user opens the Machines app.
    assert.strictEqual(win.document.getElementById('meta-machines'), null);
    assert.strictEqual(
      el(win, 'meta-machines-pane').closest('.kapp'),
      el(win, 'machines-app'),
    );
    assert.strictEqual(
      el(win, 'machines-app').parentElement,
      el(win, 'meta-app-host'),
    );
    assert.ok(el(win, 'machines-app').hidden, 'built, not open');
    const polls = () => intervals.filter(i => i.ms === 30000);
    assert.strictEqual(polls().length, 0, 'no poll before the daemon answers');
    send(win, {type: 'cronJobs', jobs: []});
    send(win, {type: 'cronJobs', jobs: []});
    assert.strictEqual(polls().length, 1, 'one poll timer, started once');
    posted.length = 0;
    polls()[0].cb();
    eq(types(posted), PANEL_COMMANDS);
    Object.defineProperty(win.document, 'hidden', {
      value: true,
      configurable: true,
    });
    posted.length = 0;
    polls()[0].cb();
    eq(posted, [], 'a hidden page does not poll');
  });

  await test('the empty Schedule shows a hint; a row shows its name, its badge, its fold and menu buttons and the last run', () => {
    const {win} = makePage();
    send(win, {type: 'cronJobs', jobs: []});
    // Each app has just its own refresh tool. A job is scheduled by
    // asking in the chat: the Schedule header has no add button.
    for (const [id, title, label] of [
      [
        'connectors',
        'Connectors (legacy)',
        "Check the connectors' sign-in state again",
      ],
      ['spend', 'Spend', 'Reload the spend figures'],
      ['schedule', 'Schedule', 'Reload the scheduled jobs'],
    ]) {
      const app = el(win, id + '-app');
      assert.strictEqual(app.parentElement, el(win, 'meta-app-host'));
      assert.ok(app.hidden, id + ' is closed until its icon is pressed');
      showApp(win, id);
      const bar = app.querySelector('.kapp-bar');
      assert.strictEqual(bar.querySelector('.kapp-title').textContent, title);
      eq(
        Array.from(bar.querySelectorAll('button:not([hidden])'), button => [
          button.getAttribute('aria-label'),
          button.dataset.tooltip,
        ]),
        [[label, label]],
      );
    }
    assert.strictEqual(
      el(win, 'meta-schedule-status').textContent,
      'No scheduled jobs. Ask Sorcar to schedule one, e.g. "every morning at 9 summarize my email".',
    );
    assert.strictEqual(el(win, 'meta-schedule-list').children.length, 0);
    send(win, {type: 'cronJobs', jobs: 'bogus'});
    assert.match(
      el(win, 'meta-schedule-status').textContent,
      /^No scheduled jobs/,
    );

    const times = {
      a: iso(5.2),
      b: iso(3 * 60 + 1),
      c: iso(3 * 1440 + 1),
      d: iso(0.2),
      f: iso(-125),
    };
    send(win, {
      type: 'cronJobs',
      jobs: [
        job({
          id: 'a',
          name: 'Digest',
          nextRunAt: times.a,
          lastStatus: 'ok',
          lastEndedAt: times.f,
        }),
        job({
          id: 'b',
          name: 'Backup',
          kind: 'command',
          what: 'rsync -a src dst',
          running: true,
          nextRunAt: times.b,
          lastStatus: 'error',
        }),
        job({id: 'c', name: 'Weekly', nextRunAt: times.c, lastStatus: 'silent'}),
        job({id: 'd', name: 'Soon', nextRunAt: times.d}),
        job({id: 'e', name: 'No next run', lastStatus: 'missed'}),
        job({
          id: 'f',
          name: 'Old',
          enabled: false,
          nextRunAt: times.a,
          lastStatus: 'skipped',
        }),
      ],
    });
    assert.strictEqual(el(win, 'meta-schedule-status').textContent, '');
    const rows = Array.from(el(win, 'meta-schedule-list').children);
    const badge = r => {
      const b = r.querySelector('.sidebar-panel-badge');
      return b ? b.textContent : '';
    };
    assert.strictEqual(rows.length, 6);
    assert.strictEqual(
      rows[0].querySelector('.sidebar-panel-name').textContent,
      'Digest',
    );
    // The name line: the name, a badge, the fold button and the "…"
    // button; the job's buttons are in the menu the "…" button opens.
    eq(rowButtonLabels(rows[0]), ['Details', 'Job actions']);
    assert.ok(
      rows[0].querySelector(
        '.sidebar-panel-row-top > .sidebar-item-more + .sidebar-item-actions',
      ),
      'the menu follows its button',
    );
    assert.strictEqual(badge(rows[0]), '');
    assert.strictEqual(badge(rows[1]), 'running');
    assert.ok(rows[5].classList.contains('paused'));
    assert.strictEqual(badge(rows[5]), 'paused');
    // A row is folded at first: its details are hidden and its tooltip
    // is the job's prompt, or its command after "$ ".
    for (const r of rows) {
      assert.ok(r.querySelector('.sched-details').hidden, 'folded at first');
      assert.strictEqual(
        r.querySelector('.sched-fold').getAttribute('aria-expanded'),
        'false',
      );
    }
    assert.strictEqual(rows[0].dataset.tooltip, 'do it');
    assert.strictEqual(rows[1].dataset.tooltip, '$ rsync -a src dst');
    assert.strictEqual(
      rows[0].title,
      '',
      'no native title: the custom tooltip shows the task',
    );
    // The details of a row: the prompt or command, the next run and,
    // for a job that ran, when its last run ended.
    const details = r =>
      Array.from(r.querySelector('.sched-details').children, c => c.textContent);
    eq(details(rows[0]), [
      'do it',
      `Next run: ${runTime(times.a)} (in 5m)`,
      `Last run: ${runTime(times.f)} (2h ago)`,
    ]);
    eq(details(rows[1]), [
      '$ rsync -a src dst',
      `Next run: ${runTime(times.b)} (in 3h)`,
    ]);
    assert.strictEqual(details(rows[2])[1], `Next run: ${runTime(times.c)} (in 3d)`);
    assert.strictEqual(details(rows[3])[1], `Next run: ${runTime(times.d)} (now)`);
    assert.strictEqual(details(rows[4])[1], 'Next run: none scheduled');
    assert.strictEqual(
      details(rows[5])[1],
      'Next run: none, the job is paused',
      'a paused job has no next run, whatever the daemon kept',
    );
    // The last line of a row, folded or not: how the last run went.
    // `ok` and `silent` (a run that had nothing to report) succeeded.
    const last = r => {
      const line = r.querySelector(':scope > .sched-last');
      const mark = line.querySelector('.sched-last-mark');
      return [line.textContent, mark ? mark.className : ''];
    };
    eq(last(rows[0]), ['Last run succeeded', 'sched-last-mark status-tick']);
    eq(last(rows[1]), ['Last run failed', 'sched-last-mark status-cross']);
    eq(last(rows[2]), ['Last run succeeded', 'sched-last-mark status-tick']);
    eq(last(rows[3]), ['No finished run yet', '']);
    // A run that was due and did not start is no success, and a status
    // this page does not know is shown as it is, unmarked.
    eq(last(rows[4]), ['Last run missed', 'sched-last-mark status-cross']);
    eq(last(rows[5]), ['Last run: skipped', '']);
    assert.ok(
      rows.every(r => !r.querySelector('.sched-last-chat')),
      'no link without a chat of the last run',
    );
  });

  await test('Schedule rows: the fold button shows and hides the details, and a rebuild keeps it', () => {
    const {win} = makePage({app: 'schedule'});
    const jobs = [
      job({id: 'a', name: 'Digest', what: 'summarize my email'}),
      job({id: 'b', name: 'Backup', kind: 'command', what: 'rsync'}),
    ];
    send(win, {type: 'cronJobs', jobs});
    const list = el(win, 'meta-schedule-list');
    const fold = i => list.children[i].querySelector('.sched-fold');
    const shown = i => !list.children[i].querySelector('.sched-details').hidden;
    const tip = win.document.getElementById('custom-tooltip');
    // The folded row's tooltip is open (the keyboard is on the row)
    // when the row unfolds: it says what the row now shows, and closes.
    list.children[0].focus();
    assert.ok(tip.classList.contains('visible'));
    fold(0).click();
    assert.ok(shown(0), 'the press unfolds the row');
    assert.ok(!shown(1), 'and no other');
    assert.strictEqual(fold(0).getAttribute('aria-expanded'), 'true');
    assert.ok(!tip.classList.contains('visible'), 'the tooltip closed');
    assert.strictEqual(
      list.children[0].dataset.tooltip,
      undefined,
      'an unfolded row shows its task: no tooltip repeats it',
    );
    // A poll's reply rebuilds the rows as the user left them.
    const before = list.children[0];
    send(win, {type: 'cronJobs', jobs});
    assert.notStrictEqual(list.children[0], before, 'the reply rebuilt the row');
    assert.ok(shown(0), 'still unfolded');
    assert.ok(!shown(1));
    // A second press folds it again, tooltip and all.
    fold(0).click();
    assert.ok(!shown(0));
    assert.strictEqual(fold(0).getAttribute('aria-expanded'), 'false');
    assert.strictEqual(list.children[0].dataset.tooltip, 'summarize my email');
    send(win, {type: 'cronJobs', jobs});
    assert.ok(!shown(0), 'still folded');
  });

  await test("Schedule rows: the last line links to the chat of the job's last run", () => {
    const {win, posted} = makePage({app: 'schedule', desktop: false});
    const jobs = [
      job({
        id: 'a',
        name: 'Digest',
        what: 'summarize my email',
        lastStatus: 'error',
        lastTaskId: 'task-7',
        lastChatId: 'chat-3',
      }),
      // A shell command has no chat, and a chat can be deleted.
      job({id: 'b', kind: 'command', what: 'rsync', lastStatus: 'ok'}),
      job({id: 'c', lastStatus: 'ok', lastTaskId: 'task-9', lastChatId: ''}),
    ];
    send(win, {type: 'cronJobs', jobs});
    const rows = Array.from(el(win, 'meta-schedule-list').children);
    const link = rows[0].querySelector('.sched-last > .sched-last-chat');
    assert.strictEqual(link.tagName, 'BUTTON');
    assert.strictEqual(link.textContent, 'Show chat');
    assert.strictEqual(link.dataset.tooltip, "Show the last run's chat");
    assert.strictEqual(
      rows[0].querySelector('.sched-last').textContent,
      'Last run failedShow chat',
    );
    assert.strictEqual(rows[1].querySelector('.sched-last-chat'), null);
    assert.strictEqual(rows[2].querySelector('.sched-last-chat'), null);
    // On a narrow page the Schedule app shows in the right sidebar's
    // drawer until the last-run link gives the screen to the chat,
    // at the run's task.
    assert.ok(el(win, 'meta-panel').classList.contains('open'));
    posted.length = 0;
    link.click();
    const resume = ofType(posted, 'resumeSession');
    assert.strictEqual(resume.length, 1, 'one chat is asked for');
    assert.strictEqual(resume[0].chatId, 'chat-3');
    assert.strictEqual(resume[0].taskId, 'task-7');
    assert.strictEqual(
      el(win, 'output').querySelector('.task-panel-text').textContent,
      'summarize my email',
      'the chat pane shows the task while the chat loads',
    );
    assert.ok(
      !el(win, 'meta-panel').classList.contains('open'),
      'the drawer closed',
    );
  });

  await test("Schedule run times are shown in the viewer's time zone, with its name", () => {
    // 2026-09-27 12:00 UTC is 5:00 AM PDT and 9:00 PM in Tokyo;
    // 2026-12-01 17:00 UTC is 9:00 AM PST and 2:00 AM the next day in Tokyo.
    const zones = [
      [
        'America/Los_Angeles',
        /^Next run: Sun, Sep 27, 5:00\s?AM PDT \(/,
        /^Next run: Tue, Dec 1, 9:00\s?AM PST \(/,
      ],
      [
        'Asia/Tokyo',
        /^Next run: Sun, Sep 27, 9:00\s?PM GMT\+9 \(/,
        /^Next run: Wed, Dec 2, 2:00\s?AM GMT\+9 \(/,
      ],
    ];
    const savedTz = process.env.TZ;
    try {
      for (const [zone, summer, winter] of zones) {
        process.env.TZ = zone; // a page reads its zone when its script loads
        const {win} = makePage({app: 'schedule'});
        send(win, {
          type: 'cronJobs',
          jobs: [
            job({id: 's', name: 'Summer', nextRunAt: Date.UTC(2026, 8, 27, 12, 0)}),
            job({id: 'w', name: 'Winter', nextRunAt: Date.UTC(2026, 11, 1, 17, 0)}),
          ],
        });
        const subs = Array.from(el(win, 'meta-schedule-list').children).map(
          r =>
            r.querySelector('.sched-details > .sidebar-panel-sub').textContent,
        );
        assert.match(subs[0], summer, zone);
        assert.match(subs[1], winter, zone);
      }
    } finally {
      if (savedTz === undefined) delete process.env.TZ;
      else process.env.TZ = savedTz;
    }
  });

  await test('Schedule rows: the menu has the edit, run now, pause / resume, copy and delete buttons', () => {
    const {win, posted} = makePage({app: 'schedule'});
    send(win, {
      type: 'cronJobs',
      jobs: [
        job({id: 'a', name: 'Digest'}),
        job({
          id: 'b',
          name: 'Backup',
          kind: 'command',
          what: 'rsync',
          running: true,
        }),
        job({id: 'c', name: 'Old', enabled: false}),
      ],
    });
    const rows = Array.from(el(win, 'meta-schedule-list').children);
    // The menu the row's "…" button opens: a popover, as a task row's.
    const menuOf = r =>
      r.querySelector('.sidebar-panel-row-top > .sidebar-item-actions');
    const menuLabels = r =>
      Array.from(menuOf(r).querySelectorAll(':scope > button'), b =>
        b.getAttribute('aria-label'),
      );
    assert.strictEqual(menuOf(rows[0]).getAttribute('popover'), 'auto');
    assert.strictEqual(menuOf(rows[0]).getAttribute('aria-label'), 'Job actions');
    assert.strictEqual(
      rows[0].querySelector('.sidebar-item-more').popoverTargetElement,
      menuOf(rows[0]),
    );
    eq(menuLabels(rows[0]), [
      'Edit the job',
      'Run the job now',
      'Disable the job',
      'Copy the scheduled task to clipboard',
      'Delete the job',
    ]);
    eq(menuLabels(rows[1]), [
      'Edit the job',
      'Run the job now',
      'Disable the job',
      'Copy the scheduled command to clipboard',
      'Delete the job',
    ]);
    assert.strictEqual(menuLabels(rows[2])[2], 'Enable the job');
    const button = (r, label) => r.querySelector(`[aria-label="${label}"]`);
    assert.ok(
      button(rows[1], 'Run the job now').disabled,
      'a running job cannot be run again',
    );
    assert.ok(!button(rows[0], 'Run the job now').disabled);
    posted.length = 0;
    button(rows[0], 'Run the job now').click();
    button(rows[0], 'Disable the job').click();
    button(rows[2], 'Enable the job').click();
    eq(posted, [
      {type: 'cronAction', action: 'run_now', jobId: 'a'},
      {type: 'cronAction', action: 'pause', jobId: 'a'},
      {type: 'cronAction', action: 'resume', jobId: 'c'},
    ]);
    // Delete is asked in the menu: the trash icon only reveals Delete /
    // Cancel; Cancel posts nothing, Delete posts the removal.
    posted.length = 0;
    const del = button(rows[0], 'Delete the job');
    del.click();
    const confirm = menuOf(rows[0]).querySelector('.sidebar-item-confirm');
    assert.strictEqual(confirm.style.display, '');
    assert.strictEqual(del.style.display, 'none');
    confirm.querySelector('.sidebar-confirm-no').click();
    eq(posted, []);
    assert.strictEqual(confirm.style.display, 'none');
    del.click();
    confirm.querySelector('.sidebar-confirm-yes').click();
    eq(posted, [{type: 'cronAction', action: 'remove', jobId: 'a'}]);
    // Answering Delete spends the button but keeps the question in
    // place until the reply rebuilds the row: a double click cannot
    // post the removal twice.
    assert.strictEqual(confirm.style.display, '');
    assert.ok(confirm.querySelector('.sidebar-confirm-yes').disabled);
    confirm.querySelector('.sidebar-confirm-yes').click();
    eq(posted, [{type: 'cronAction', action: 'remove', jobId: 'a'}]);
    // The reply to an action carries the action (a removal's names its
    // job), and an error when the daemon refused it: shown on the status
    // line, cleared by the next clean reply.  The row the reply rebuilt
    // has a menu that asks nothing.
    const list = el(win, 'meta-schedule-list');
    send(win, {
      type: 'cronJobs',
      jobs: [job({id: 'a'})],
      action: 'remove',
      jobId: 'a',
      error: 'job is already running',
    });
    const status = el(win, 'meta-schedule-status');
    assert.strictEqual(status.textContent, 'job is already running');
    assert.ok(status.classList.contains('is-error'));
    const row = list.querySelector('.sidebar-panel-row');
    assert.notStrictEqual(row, rows[0], 'the reply rebuilt the row');
    assert.strictEqual(
      row.querySelector('.sidebar-item-confirm').style.display,
      'none',
    );
    assert.strictEqual(
      row.querySelector('.sidebar-item-delete').style.display,
      '',
    );
    send(win, {type: 'cronJobs', jobs: [job({id: 'a'})]});
    assert.strictEqual(status.textContent, '');
    assert.ok(!status.classList.contains('is-error'));
    // A menu that closes (the browser's `toggle`) withdraws a question
    // left open in it and rebuilds nothing: no reply was held back.
    const fresh = list.querySelector('.sidebar-panel-row');
    button(fresh, 'Delete the job').click();
    assert.strictEqual(
      fresh.querySelector('.sidebar-item-confirm').style.display,
      '',
    );
    menuOf(fresh).dispatchEvent(new win.Event('toggle'));
    assert.strictEqual(
      fresh.querySelector('.sidebar-item-confirm').style.display,
      'none',
    );
    assert.strictEqual(list.querySelector('.sidebar-panel-row'), fresh);
  });

  await test('Schedule rows: a rebuild leaves the keyboard on the row, or on the button of it, that had it', () => {
    const {win} = makePage({app: 'schedule'});
    const jobs = [
      job({id: 'a', lastStatus: 'ok', lastTaskId: 't1', lastChatId: 'c1'}),
      job({id: 'b'}),
    ];
    const list = el(win, 'meta-schedule-list');
    const rowOf = id =>
      Array.from(list.children).find(r => r.dataset.rowKey === id);
    const active = () => win.document.activeElement;
    const poll = () => send(win, {type: 'cronJobs', jobs});
    poll();
    // The row itself.
    const before = rowOf('b');
    before.focus();
    poll();
    assert.notStrictEqual(rowOf('b'), before, 'the reply rebuilt the row');
    assert.strictEqual(active(), rowOf('b'));
    // Its fold button, its "…" button, the link of its last line.
    for (const cls of ['sched-fold', 'sidebar-item-more', 'sched-last-chat']) {
      rowOf('a').querySelector('.' + cls).focus();
      poll();
      assert.strictEqual(active(), rowOf('a').querySelector('.' + cls), cls);
    }
    // A button of its menu: the rebuilt row's menu is closed, and its
    // "…" button stands in.
    rowOf('a').querySelector('.sched-play').focus();
    poll();
    assert.strictEqual(active(), rowOf('a').querySelector('.sidebar-item-more'));
    // A button of its editor: the editor's own Cancel, not the Cancel
    // of the question in its menu, which has the same class name.  The
    // reply that closes the editor leaves the keyboard on the row.
    rowOf('a').querySelector('[aria-label="Edit the job"]').click();
    const cancel = () => rowOf('a').querySelector('form .sidebar-confirm-no');
    cancel().focus();
    poll();
    assert.strictEqual(active(), cancel());
    rowOf('a').querySelector('.sidebar-inline-form-save').click();
    send(win, {type: 'cronJobs', jobs, action: 'update', error: ''});
    assert.strictEqual(cancel(), null, 'the editor closed');
    assert.strictEqual(active(), rowOf('a'));
    // A button the rebuilt row no longer has (the chat was deleted
    // meanwhile): the row.
    rowOf('a').querySelector('.sched-last-chat').focus();
    send(win, {type: 'cronJobs', jobs: [job({id: 'a', lastStatus: 'ok'}), jobs[1]]});
    assert.strictEqual(active(), rowOf('a'));
    // A row that is gone hands the keyboard to nobody.
    send(win, {type: 'cronJobs', jobs: [jobs[1]]});
    assert.strictEqual(active(), win.document.body);
    // The keyboard elsewhere stays there: in the composer, or on a
    // row of another list.
    el(win, 'task-input').focus();
    poll();
    assert.strictEqual(active(), el(win, 'task-input'));
    send(win, {
      type: 'skills',
      skills: [
        {
          name: 'pdf',
          description: 'Read PDF files.',
          source: 'user',
          deletable: true,
        },
      ],
      error: '',
    });
    const skillButton = el(win, 'meta-skills-list').querySelector(
      '.sidebar-panel-row button',
    );
    skillButton.focus();
    poll();
    assert.strictEqual(active(), skillButton);
  });

  await test('Schedule rows: the edit button opens an in-place editor that saves or cancels', () => {
    const {win, posted} = makePage({app: 'schedule'});
    const jobs = [
      job({id: 'a', name: 'Digest', schedule: '0 9 * * *', what: 'summarize'}),
      job({id: 'b', name: 'Backup', kind: 'command', what: 'rsync'}),
    ];
    send(win, {type: 'cronJobs', jobs});
    const list = el(win, 'meta-schedule-list');
    const edit = r => r.querySelector('[aria-label="Edit the job"]');
    edit(list.children[0]).click();
    let form = list.children[0].querySelector('form.sidebar-inline-form');
    assert.ok(form, 'the editor sits under its row');
    eq(
      Array.from(form.querySelectorAll('.sidebar-inline-form-label')).map(
        l => l.textContent,
      ),
      ['Name', 'Schedule', 'Task'],
    );
    assert.strictEqual(form.elements.name.value, 'Digest');
    assert.strictEqual(form.elements.schedule.value, '0 9 * * *');
    assert.strictEqual(form.elements.what.value, 'summarize');
    assert.strictEqual(form.elements.what.tagName, 'TEXTAREA');
    assert.strictEqual(win.document.activeElement, form.elements.name);
    // A second edit click (or one on another row) opens one editor at a time.
    edit(list.children[1]).click();
    assert.strictEqual(list.querySelectorAll('form').length, 1);
    form = list.children[1].querySelector('form');
    assert.strictEqual(
      form.querySelectorAll('.sidebar-inline-form-label')[2].textContent,
      'Command',
    );
    // Cancel (the button, or Escape anywhere in the form) closes it.
    form.querySelector('.sidebar-confirm-no').click();
    assert.strictEqual(list.querySelectorAll('form').length, 0);
    assert.strictEqual(win.document.activeElement, list.children[1]);
    edit(list.children[0]).click();
    form = list.querySelector('form');
    // The Enter or Escape that picks or drops an IME candidate (a
    // keydown with `isComposing`, or keyCode 229 alone in Safari)
    // neither saves nor cancels; a plain Escape cancels.
    form.elements.name.value = 'よる';
    posted.length = 0;
    for (const ime of [{isComposing: true}, {keyCode: 229}]) {
      for (const key of ['Enter', 'Escape']) {
        form.elements.name.dispatchEvent(
          new win.KeyboardEvent('keydown', {
            key,
            bubbles: true,
            cancelable: true,
            ...ime,
          }),
        );
      }
    }
    eq(posted, []);
    assert.ok(form.isConnected, 'the editor is still open');
    form.elements.schedule.dispatchEvent(
      new win.KeyboardEvent('keydown', {key: 'Escape', bubbles: true}),
    );
    assert.strictEqual(list.querySelectorAll('form').length, 0);
    // Save posts the update; Enter in an input saves, Enter in the
    // textarea does not (Ctrl+Enter does).
    edit(list.children[0]).click();
    form = list.querySelector('form');
    form.elements.name.value = 'Morning digest';
    form.elements.schedule.value = 'every 2h';
    form.elements.what.value = 'summarize my email';
    posted.length = 0;
    form.elements.what.dispatchEvent(
      new win.KeyboardEvent('keydown', {key: 'Enter', bubbles: true}),
    );
    eq(posted, []);
    form.elements.what.dispatchEvent(
      new win.KeyboardEvent('keydown', {
        key: 'Enter',
        ctrlKey: true,
        bubbles: true,
      }),
    );
    const update = {
      type: 'cronAction',
      action: 'update',
      jobId: 'a',
      name: 'Morning digest',
      schedule: 'every 2h',
      what: 'summarize my email',
    };
    // Each save is stamped with a fresh generation the daemon echoes.
    eq(posted, [{...update, generation: 1}]);
    // The update is in flight: Save is disabled and a repeated Enter
    // or click sends nothing more until the reply re-renders the form.
    assert.ok(form.querySelector('.sidebar-inline-form-save').disabled);
    posted.length = 0;
    form.elements.schedule.dispatchEvent(
      new win.KeyboardEvent('keydown', {key: 'Enter', bubbles: true}),
    );
    form.querySelector('.sidebar-inline-form-save').click();
    eq(posted, []);
    // A refused update re-opens the editor with the typed values; the
    // periodic poll (no action) and another row's action keep it too,
    // with whatever was typed meanwhile; the reply acknowledging the
    // update closes it.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      error: "schedule 'every 2h' never fires",
    });
    form = list.children[0].querySelector('form');
    assert.ok(form, 'the editor is back under its row');
    assert.strictEqual(form.elements.name.value, 'Morning digest');
    assert.strictEqual(form.elements.what.value, 'summarize my email');
    // Enter in an input and the Save button each send the update.
    assert.ok(!form.querySelector('.sidebar-inline-form-save').disabled);
    form.elements.schedule.dispatchEvent(
      new win.KeyboardEvent('keydown', {key: 'Enter', bubbles: true}),
    );
    eq(posted, [{...update, generation: 2}]);
    send(win, {type: 'cronJobs', jobs, action: 'update', error: 'still no'});
    form = list.children[0].querySelector('form');
    posted.length = 0;
    form.querySelector('.sidebar-inline-form-save').click();
    eq(posted, [{...update, generation: 3}]);
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      error: "schedule 'every 2h' never fires",
    });
    form = list.children[0].querySelector('form');
    assert.strictEqual(
      el(win, 'meta-schedule-status').textContent,
      "schedule 'every 2h' never fires",
    );
    form.elements.schedule.value = 'every 3h';
    send(win, {type: 'cronJobs', jobs});
    form = list.children[0].querySelector('form');
    assert.ok(form, 'a poll keeps the editor open');
    assert.strictEqual(
      form.elements.schedule.value,
      'every 3h',
      'with the draft',
    );
    assert.ok(!form.querySelector('.sidebar-inline-form-save').disabled);
    // Sent again: a poll and another row's action arriving while the
    // update is in flight keep the editor AND keep its Save disabled
    // (the rebuilt form is still waiting for the same reply).
    posted.length = 0;
    form.querySelector('.sidebar-inline-form-save').click();
    eq(posted, [{...update, schedule: 'every 3h', generation: 4}]);
    send(win, {type: 'cronJobs', jobs});
    form = list.children[0].querySelector('form');
    assert.ok(
      form.querySelector('.sidebar-inline-form-save').disabled,
      'in flight across a poll',
    );
    send(win, {type: 'cronJobs', jobs, action: 'pause', error: ''});
    form = list.children[0].querySelector('form');
    assert.ok(form, "another row's action keeps it");
    assert.ok(form.querySelector('.sidebar-inline-form-save').disabled);
    posted.length = 0;
    form.querySelector('.sidebar-inline-form-save').click();
    eq(posted, [], 'no resend while in flight');
    // The daemon drops: no reply is coming, so Save is re-armed, and a
    // save while disconnected is refused with a note (the draft stays).
    send(win, {type: 'daemonStatus', connected: false});
    form = list.children[0].querySelector('form');
    assert.ok(!form.querySelector('.sidebar-inline-form-save').disabled);
    form.querySelector('.sidebar-inline-form-save').click();
    eq(posted, []);
    assert.strictEqual(
      el(win, 'meta-schedule-status').textContent,
      'Not connected: try again when reconnected',
    );
    assert.ok(el(win, 'meta-schedule-status').classList.contains('is-error'));
    assert.strictEqual(form.elements.schedule.value, 'every 3h');
    // The reconnect's reply rebuilds the editor: no longer in flight.
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'cronJobs', jobs});
    form = list.children[0].querySelector('form');
    assert.strictEqual(form.elements.schedule.value, 'every 3h');
    assert.ok(
      !form.querySelector('.sidebar-inline-form-save').disabled,
      'Save works after the reconnect',
    );
    posted.length = 0; // the reconnect re-requests the panels
    form.querySelector('.sidebar-inline-form-save').click();
    eq(posted, [{...update, schedule: 'every 3h', generation: 5}]);
    send(win, {type: 'cronJobs', jobs, action: 'update', error: ''});
    assert.strictEqual(list.querySelectorAll('form').length, 0);
    // A poll with no editor open changes nothing.
    send(win, {type: 'cronJobs', jobs});
    assert.strictEqual(list.querySelectorAll('form').length, 0);
  });

  await test('Schedule rows: an editor whose job is gone closes instead of reopening on a later job of the same id', () => {
    const {win} = makePage({app: 'schedule'});
    const jobs = [
      job({id: 'a', name: 'Digest', schedule: '0 9 * * *', what: 'summarize'}),
      job({id: 'b', name: 'Backup', kind: 'command', what: 'rsync'}),
    ];
    send(win, {type: 'cronJobs', jobs});
    const list = el(win, 'meta-schedule-list');
    list.children[0].querySelector('[aria-label="Edit the job"]').click();
    assert.ok(list.children[0].querySelector('form'), 'the editor is open');
    // An errored reply lists nothing and says nothing about the job:
    // the editor survives it and is back with the next poll.
    send(win, {type: 'cronJobs', jobs: [], action: 'delete', error: 'refused'});
    send(win, {type: 'cronJobs', jobs});
    assert.strictEqual(list.querySelectorAll('form').length, 1);
    // The job was deleted elsewhere: the next list drops the editor,
    // and a job scheduled later under the same id does not reopen it.
    send(win, {type: 'cronJobs', jobs: [jobs[1]]});
    assert.strictEqual(list.querySelectorAll('form').length, 0);
    send(win, {type: 'cronJobs', jobs});
    assert.strictEqual(list.querySelectorAll('form').length, 0);
  });

  await test('Schedule: a reply answers the form that sent the save it names, not the one open', () => {
    const {win, posted} = makePage({app: 'schedule'});
    send(win, {type: 'daemonStatus', connected: true});
    const list = el(win, 'meta-schedule-list');
    const jobs = [job({id: 'a', name: 'A'}), job({id: 'b', name: 'B'})];
    send(win, {type: 'cronJobs', jobs});
    const editorOf = i => list.children[i].querySelector('form');
    const save = form => form.querySelector('.sidebar-inline-form-save');
    // A's editor sends its update and is cancelled; B's editor sends
    // its update while A's reply is still on its way.
    list.children[0].querySelector('.sidebar-item-edit').click();
    editorOf(0).elements.what.value = 'a2';
    save(editorOf(0)).click();
    editorOf(0).querySelector('.sidebar-confirm-no').click();
    list.children[1].querySelector('.sidebar-item-edit').click();
    editorOf(1).elements.what.value = 'b2';
    save(editorOf(1)).click();
    eq(
      posted.filter(m => m.type === 'cronAction').map(m => m.jobId),
      ['a', 'b'],
    );
    // The daemon names the job each reply answers: A's success leaves
    // B's editor waiting, and a reply naming a job no save awaits (the
    // Delete of another row) says nothing about it either.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: '',
    });
    assert.ok(editorOf(1), "A's acknowledgment keeps B's editor");
    assert.ok(save(editorOf(1)).disabled, 'still waiting for its own');
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'remove',
      jobId: 'b',
      error: 'x',
    });
    assert.ok(save(editorOf(1)).disabled);
    // Nor does a second reply to A's update, which no save awaits any
    // more: it is not B's.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: '',
    });
    assert.ok(save(editorOf(1)).disabled);
    // B's refusal re-arms B's editor with its draft; its retry closes it.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'b',
      error: 'no',
    });
    assert.ok(!save(editorOf(1)).disabled, "B's refusal re-arms it");
    assert.strictEqual(editorOf(1).elements.what.value, 'b2');
    save(editorOf(1)).click();
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'b',
      error: '',
    });
    assert.strictEqual(list.querySelectorAll('form').length, 0);
  });

  await test('Schedule: reordered replies answer the save whose generation they echo', () => {
    // Two updates of the same job cannot be told apart by what they
    // name: each save is stamped with a generation the daemon echoes,
    // and the reply answers that save, however the replies are
    // ordered.  A daemon echoing none still answers the oldest (the
    // test above).
    const {win, posted} = makePage({app: 'schedule'});
    send(win, {type: 'daemonStatus', connected: true});
    const list = el(win, 'meta-schedule-list');
    const jobs = [job({id: 'a', name: 'A'})];
    send(win, {type: 'cronJobs', jobs});
    const save = form => form.querySelector('.sidebar-inline-form-save');
    const sent = () => posted.filter(m => m.type === 'cronAction');
    // Two updates of job a: the first editor is cancelled with its
    // update in flight, the second saved; its refusal arrives before
    // the first's success.
    const rowA = () => list.children[0];
    const editor = () => rowA().querySelector('form');
    for (const what of ['a-first', 'a-second']) {
      rowA().querySelector('.sidebar-item-edit').click();
      editor().elements.what.value = what;
      save(editor()).click();
      if (what === 'a-first') editor().querySelector('.sidebar-confirm-no').click();
    }
    const [firstUpdate, secondUpdate] = sent();
    eq([firstUpdate.jobId, secondUpdate.jobId], ['a', 'a']);
    assert.ok(
      firstUpdate.generation &&
        secondUpdate.generation &&
        secondUpdate.generation !== firstUpdate.generation,
      'each update carries its own generation',
    );
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: 'second refused',
      generation: secondUpdate.generation,
    });
    assert.ok(!save(editor()).disabled, "the second editor's own refusal re-arms it");
    assert.strictEqual(editor().elements.what.value, 'a-second');
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: '',
      generation: firstUpdate.generation,
    });
    assert.ok(editor(), "the first update's success leaves the second editor open");
    assert.strictEqual(editor().elements.what.value, 'a-second');
    // Its own success closes it.
    save(editor()).click();
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: '',
      generation: sent()[2].generation,
    });
    assert.strictEqual(list.querySelectorAll('form').length, 0);
  });

  await test('Schedule: an update saved as the connection goes is sent once it is back, its editor waiting again with no Save for a second one, and its reply closes the editor', async () => {
    const sockets = [];
    const {win} = makePage({app: 'schedule', sockets});
    authenticate(sockets[0]);
    // The transport hands main.js its events once the page has loaded.
    await settle();
    const listing = {type: 'cronJobs', jobs: [job({id: 'a', name: 'Digest'})]};
    const list = el(win, 'meta-schedule-list');
    // The updates the daemon was sent, over all sockets.
    const sent = () =>
      sockets.flatMap(frames).filter(f => f.type === 'cronAction');
    const form = () => list.querySelector('form.sidebar-inline-form');
    const save = () => form().querySelector('.sidebar-inline-form-save');
    sockets[0].fireMessage(listing);
    list.querySelector('[aria-label="Edit the job"]').click();
    form().elements.name.value = 'Nightly';
    // The update goes out, and its connection dies before the reply.
    save().click();
    assert.strictEqual(sent().length, 1);
    sockets[0].fireClose();
    assert.ok(!save().disabled);
    win.dispatchEvent(new win.Event('focus')); // the user is back
    sockets[1].fireOpen();
    sockets[1].fireMessage({type: 'auth_ok'});
    // It went with the connection that died: Save works.
    assert.ok(!save().disabled);
    sockets[1].fireMessage({type: 'pong'});
    // Saved again as the server begins the close handshake (onclose
    // has not fired, so the page has not heard of the drop), the update
    // waits in the transport.
    sockets[1].readyState = win.WebSocket.CLOSING;
    save().click();
    assert.strictEqual(sent().length, 1);
    sockets[1].fireClose();
    assert.ok(!save().disabled);
    win.dispatchEvent(new win.Event('focus'));
    sockets[2].fireOpen();
    sockets[2].fireMessage({type: 'auth_ok'});
    // The transport still owes the daemon this update, which will be
    // answered: its editor waits again, with no Save for another.
    assert.ok(save().disabled && form().elements.name.disabled);
    save().click();
    sockets[2].fireMessage({type: 'pong'});
    eq(
      sent().map(f => [f.action, f.name, f.generation]),
      [
        ['update', 'Nightly', 1],
        ['update', 'Nightly', 2],
      ],
      'sent once',
    );
    // A poll's reply rebuilds the editor: it is still waiting.
    sockets[2].fireMessage(listing);
    assert.ok(save().disabled);
    sockets[2].fireMessage({
      ...listing,
      action: 'update',
      jobId: 'a',
      error: '',
      generation: 2,
    });
    assert.strictEqual(form(), null, 'the reply closes the editor');
  });

  // W3 audit 2026-12-13: the fields of an editor are live while the
  // daemon is away.  An update saved as the connection went is sent
  // once it is back; its reply locked and then closed the editor,
  // with what the user had typed into it since.
  await test('Schedule: an editor changed while the daemon was away outlives the reply to the update saved before', async () => {
    const sockets = [];
    const {win} = makePage({app: 'schedule', sockets});
    authenticate(sockets[0]);
    await settle();
    const listing = name => ({
      type: 'cronJobs',
      jobs: [job({id: 'a', name})],
    });
    const reply = (name, generation) => ({
      ...listing(name),
      action: 'update',
      jobId: 'a',
      error: '',
      generation,
    });
    const list = el(win, 'meta-schedule-list');
    const sent = () =>
      sockets
        .flatMap(frames)
        .filter(f => f.type === 'cronAction')
        .map(f => [f.name, f.generation]);
    const form = () => list.querySelector('form.sidebar-inline-form');
    const save = () => form().querySelector('.sidebar-inline-form-save');
    sockets[0].fireMessage(listing('Digest'));
    list.querySelector('[aria-label="Edit the job"]').click();
    form().elements.name.value = 'Nightly';
    // Saved as the socket closes: the update waits in the transport.
    sockets[0].readyState = win.WebSocket.CLOSING;
    save().click();
    sockets[0].fireClose();
    form().elements.name.value = 'Evening';
    win.dispatchEvent(new win.Event('focus'));
    authenticate(sockets[1]);
    eq(sent(), [['Nightly', 1]], 'what was saved goes out, once');
    assert.ok(
      !save().disabled && !form().elements.name.disabled,
      'BUG - the newer draft is locked behind the older update',
    );
    // Neither a poll's reply nor the older update's closes the draft.
    sockets[1].fireMessage(listing('Digest'));
    sockets[1].fireMessage(reply('Nightly', 1));
    assert.ok(form(), 'BUG - the reply to the older update closed the draft');
    eq(form().elements.name.value, 'Evening');
    eq(list.querySelector('.sidebar-panel-name').textContent, 'Nightly');
    save().click();
    eq(
      sent(),
      [
        ['Nightly', 1],
        ['Evening', 2],
      ],
      'the draft is saved in its turn',
    );
    sockets[1].fireMessage(reply('Evening', 2));
    assert.strictEqual(form(), null, 'its own reply closes the editor');
    // Nor is the editor opened in place of one cancelled meanwhile the
    // update's: its reply leaves that one alone as well.
    list.querySelector('[aria-label="Edit the job"]').click();
    form().elements.name.value = 'Morning';
    sockets[1].readyState = win.WebSocket.CLOSING;
    save().click();
    sockets[1].fireClose();
    form().querySelector('[data-inline-cancel]').click();
    list.querySelector('[aria-label="Edit the job"]').click();
    win.dispatchEvent(new win.Event('focus'));
    authenticate(sockets[2]);
    eq(sent()[2], ['Morning', 3]);
    assert.ok(!save().disabled);
    sockets[2].fireMessage(reply('Morning', 3));
    assert.ok(form() && !save().disabled, 'the editor opened since stays');
    eq(list.querySelector('.sidebar-panel-name').textContent, 'Morning');
  });

  await test('each Schedule row copies its exact task and shows it in the tooltip while it is folded', async () => {
    const {win} = makePage({app: 'schedule'});
    const {writes} = stubClipboard(win);
    // A prompt with newlines, quotes and a shell-looking line: the
    // clipboard and the tooltip get it verbatim, never a summary.
    const prompt =
      'Call the run_agent tool IMMEDIATELY with:\n' +
      "  agent = 'src/kiss/agents/seas/sweep_sea.py'\n" +
      '  task  = "all. Work inside this checkout."\n\n' +
      "Use 'claude-fable-5-1' for all tasks.";
    send(win, {
      type: 'cronJobs',
      jobs: [
        job({id: 'p', name: 'Weekly sweep', what: prompt, lastStatus: 'ok'}),
        job({id: 'c', name: 'Sync', kind: 'command', what: 'rsync -a src dst'}),
        job({id: 'n', name: 'No text', what: null}),
      ],
    });
    const rows = Array.from(el(win, 'meta-schedule-list').children);
    const copies = rows.map(r =>
      r.querySelector('.sidebar-item-actions > .sidebar-item-copy'),
    );
    assert.ok(copies.every(Boolean), 'every row has a copy button in its menu');
    assert.strictEqual(
      copies[0].getAttribute('aria-label'),
      'Copy the scheduled task to clipboard',
    );
    assert.strictEqual(
      copies[1].getAttribute('aria-label'),
      'Copy the scheduled command to clipboard',
    );
    // The menu shows a button's label next to its icon (main.css), so
    // the button has no tooltip to repeat it.
    assert.ok(copies.every(c => !('tooltip' in c.dataset)));

    copies[0].click();
    copies[1].click();
    copies[2].click();
    await flushMicrotasks();
    eq(
      writes,
      [prompt, 'rsync -a src dst', ''],
      'the exact prompt or command, unchanged',
    );
    assert.ok(
      copies[0].classList.contains('copied'),
      'the button flashes a check mark',
    );

    // A folded row's tooltip is the same text (commands prefixed "$ "),
    // the text its unfolded details show; it opens on keyboard focus too.
    assert.strictEqual(rows[0].dataset.tooltip, prompt);
    assert.strictEqual(
      rows[0].querySelector('.sched-what').textContent,
      prompt,
      'the details show the prompt verbatim',
    );
    assert.strictEqual(rows[1].dataset.tooltip, '$ rsync -a src dst');
    assert.strictEqual(rows[2].dataset.tooltip, '');
    assert.strictEqual(rows[0].tabIndex, 0, 'rows take keyboard focus');
    const tip = win.document.getElementById('custom-tooltip');
    rows[0].dispatchEvent(new win.FocusEvent('focusin', {bubbles: true}));
    assert.ok(tip.classList.contains('visible'));
    assert.strictEqual(tip.textContent, prompt);
    rows[0].dispatchEvent(new win.FocusEvent('focusout', {bubbles: true}));
    assert.ok(!tip.classList.contains('visible'));
  });

  await test('a tooltip that would run off the bottom or right edge stays on screen', () => {
    const {win} = makePage({app: 'schedule'});
    loadMainCss(win);
    send(win, {
      type: 'cronJobs',
      jobs: [job({id: 'p', name: 'Tall', what: 'x'.repeat(2000)})],
    });
    const row = el(win, 'meta-schedule-list').firstElementChild;
    const tip = win.document.getElementById('custom-tooltip');
    // jsdom has no layout: give the row and the tooltip sizes by hand.
    // The tooltip is measured at the origin (a fixed box near the right
    // edge would shrink to the room left of it), so the stub reports
    // its natural size and records where the measurement happened.
    Object.defineProperty(win, 'innerHeight', {configurable: true, value: 600});
    Object.defineProperty(win, 'innerWidth', {configurable: true, value: 800});
    let measuredAt = null;
    let size = {width: 350, height: 300};
    tip.getBoundingClientRect = () => {
      measuredAt = tip.style.left + ' ' + tip.style.top;
      return {left: 0, top: 0, right: size.width, bottom: size.height, ...size};
    };
    // The row sits near the bottom right; the tooltip is tall and wide.
    row.getBoundingClientRect = () => ({
      left: 600,
      top: 500,
      bottom: 540,
      right: 800,
      width: 200,
      height: 40,
    });
    row.dispatchEvent(new win.FocusEvent('focusin', {bubbles: true}));
    assert.strictEqual(measuredAt, '0px 0px', 'measured at the origin');
    assert.ok(tip.classList.contains('visible'));
    assert.strictEqual(
      tip.style.top,
      500 - 4 - 300 + 'px',
      'flipped above the row',
    );
    assert.strictEqual(
      tip.style.left,
      800 - 350 - 8 + 'px',
      'slid left of the right edge',
    );
    row.dispatchEvent(new win.FocusEvent('focusout', {bubbles: true}));

    // Room below and to the right: left-aligned with the row, under it.
    row.getBoundingClientRect = () => ({
      left: 20,
      top: 100,
      bottom: 140,
      right: 220,
      width: 200,
      height: 40,
    });
    row.dispatchEvent(new win.FocusEvent('focusin', {bubbles: true}));
    assert.strictEqual(tip.style.top, '144px');
    assert.strictEqual(tip.style.left, '20px');
    row.dispatchEvent(new win.FocusEvent('focusout', {bubbles: true}));

    // Too tall for either side: it slides up to end at the bottom edge
    // (the CSS caps its height at the viewport, so this never goes
    // above the top edge).
    size = {width: 350, height: 500};
    row.dispatchEvent(new win.FocusEvent('focusin', {bubbles: true}));
    assert.strictEqual(tip.style.top, 600 - 500 - 8 + 'px');
    assert.strictEqual(tip.style.left, '20px');
    row.dispatchEvent(new win.FocusEvent('focusout', {bubbles: true}));
    size = {width: 350, height: 600};
    row.dispatchEvent(new win.FocusEvent('focusin', {bubbles: true}));
    assert.strictEqual(tip.style.top, '0px', 'never above the top edge');

    const tipStyle = win.getComputedStyle(tip);
    assert.strictEqual(
      tipStyle.maxHeight,
      'calc(100vh - 16px)',
      'capped at the viewport height',
    );
    assert.strictEqual(tipStyle.overflow, 'hidden');
  });

  // The drop-down's own behaviour is pinned by chatMachineSelect.test.js;
  // this case keeps its code (the refresh as its list opens and a chat's
  // own pick included) under the sidebarPanels.coverage.js gate, which
  // runs this file alone.  The page has the lists of the strip's
  // drop-downs (media/searchSelect.js): a press on the button opens one.
  await test('Machines: the drop-down of the top strip lists every registered one, marks a remote pick, and opening its list refreshes it', () => {
    const {win, posted} = makePage({lists: true});
    const select = el(win, 'chat-machine');
    send(win, {type: 'configData', config: {}, machine: 'laptop'});
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    eq(
      Array.from(select.options).map(o => o.value),
      ['', 'gpu-box', 'office'],
      'this machine, then every registered one',
    );
    pickMachine(win, 'gpu-box');
    assert.ok(select.classList.contains('remote'));
    // A machine's row names the brand installed there: its welcome
    // screen shows it (welcomeBrand.test.js has the rest).
    const greeting = () => el(win, 'welcome-logo').alt;
    const own = greeting();
    send(win, {
      type: 'machines',
      machines: MACHINES.map(m =>
        m.name === 'gpu-box'
          ? {...m, brand: {productName: 'Loop', tagline: 'Ask.', logos: 'loop'}}
          : m,
      ),
      checkedAt: 2,
    });
    assert.strictEqual(greeting(), 'Loop');
    pickMachine(win, '');
    assert.strictEqual(greeting(), own);
    assert.ok(!select.classList.contains('remote'));
    // On a chat that shows a task the pick opens a new chat, which
    // follows the global pick as every new chat does: it moves when
    // another surface moves the pick.
    send(win, {type: 'task_events', task: 'Old task', task_id: 7, events: []});
    const shown = win._testApi.getActiveTabId();
    pickMachine(win, 'gpu-box');
    assert.notStrictEqual(win._testApi.getActiveTabId(), shown, 'a new chat');
    assert.strictEqual(select.value, 'gpu-box');
    send(win, {type: 'machineChanged', machine: ''});
    assert.strictEqual(select.value, '');
    // A new chat the daemon has already bound to a machine (another
    // surface started a task in it there) is still the new chat: a
    // pick of another machine is its own until its task is sent.
    const fresh = win._testApi.getActiveTabId();
    send(win, {type: 'tabMachine', tabId: fresh, machine: 'gpu-box'});
    assert.strictEqual(select.value, 'gpu-box');
    pickMachine(win, '');
    assert.strictEqual(win._testApi.getActiveTabId(), fresh, 'kept');
    assert.strictEqual(select.value, '');
    send(win, {type: 'machineChanged', machine: 'gpu-box'});
    assert.strictEqual(select.value, '', 'its own pick stands');
    // The select is never shown: its button opens the list, which asks
    // for a fresh one as it opens.
    const button = stripButton(win, 'chat-machine');
    posted.length = 0;
    button.click();
    assert.strictEqual(button.getAttribute('aria-expanded'), 'true');
    eq(
      types(posted),
      ['getMachines'],
      'opening the list asks for a fresh one',
    );
    // A second press closes it, and asks nothing.
    posted.length = 0;
    button.click();
    assert.strictEqual(button.getAttribute('aria-expanded'), 'false');
    eq(types(posted), []);
  });

  await test('Machines: the drop-down marks a machine that does not answer or is gone, and says why once it is chosen', () => {
    const {win} = makePage();
    const select = el(win, 'chat-machine');
    // The tooltip is the button's: the select is never shown.
    const button = stripButton(win, 'chat-machine');
    const usual = button.title;
    assert.strictEqual(usual, "The machine this chat's next task runs on");
    const texts = () => Array.from(select.options).map(o => o.textContent);
    const office = fields =>
      MACHINES.map(m => (m.name === 'office' ? {...m, ...fields} : m));
    // The pick restored at load is not presumed dead before a reply.
    send(win, {
      type: 'configData',
      config: {last_machine: 'office'},
      machine: 'laptop',
    });
    eq(texts(), ['laptop', 'office']);
    assert.ok(!select.classList.contains('down'));
    assert.strictEqual(button.title, usual);
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    eq(texts(), ['laptop', 'gpu-box', 'office-pc (not reachable)']);
    assert.ok(select.classList.contains('down'));
    assert.strictEqual(
      button.title,
      'office-pc does not answer: office: ssh exited',
    );
    send(win, {type: 'machines', machines: office({error: ''}), checkedAt: 2});
    assert.strictEqual(button.title, 'office-pc does not answer');
    // Listed by the daemon before its ping: no verdict yet.
    send(win, {
      type: 'machines',
      machines: office({status: 'checking', error: ''}),
      checkedAt: 3,
    });
    eq(texts(), ['laptop', 'gpu-box', 'office-pc']);
    assert.ok(!select.classList.contains('down'));
    assert.strictEqual(button.title, usual);
    // Removed from the registry: gone from the list, but the pick of
    // the chat on screen is kept and says what happened.
    send(win, {
      type: 'machines',
      machines: MACHINES.filter(m => m.name !== 'office'),
      checkedAt: 4,
    });
    eq(texts(), ['laptop', 'gpu-box', 'office-pc (removed)']);
    assert.ok(select.classList.contains('down'));
    assert.strictEqual(
      button.title,
      'office-pc is not registered on this machine',
    );
    pickMachine(win, '');
    eq(texts(), ['laptop', 'gpu-box']);
    assert.strictEqual(button.title, usual);
  });

  await test('Machines: the pane is mounted where the page has a place for it, is fed every list and every load and told when the daemon is away', () => {
    // A place without the pane's script stays empty, and the page
    // works as it does without one.
    const bare = makePage({app: 'machines'});
    send(bare.win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    send(bare.win, {type: 'machineLoad', samples: [], error: ''});
    send(bare.win, {type: 'daemonStatus', connected: false});
    eq(el(bare.win, 'meta-machines-pane').childElementCount, 0);
    eq(el(bare.win, 'chat-machine').options.length, 3);

    const {win, posted} = makePage({app: 'machines', machines: true});
    const pane = el(win, 'meta-machines-pane');
    const names = () =>
      Array.from(pane.querySelectorAll('.machines-name'), n => n.textContent);
    const add = pane.querySelector('.machines-add');
    const gpu = () => pane.querySelector('[data-machine="gpu-box"]');
    assert.ok(add.hidden, 'nothing to change before the daemon lists');
    // The daemon lists its registry for the owner alone: a page it
    // refuses has no button that changes anything.
    send(win, {type: 'machines', error: 'Owner only.'});
    assert.ok(add.hidden);
    eq(pane.querySelector('.machines-list-error').textContent, 'Owner only.');
    // A guest is listed the machines that let the guest sign in: a
    // list without the row of this machine.  The pane shows it to
    // read, and the drop-down, which offers where a task can be sent
    // from this page, offers none of its machines.
    send(win, {type: 'configData', config: {}, machine: 'laptop'});
    send(win, {
      type: 'machines',
      machines: [
        {
          name: 'gpu-box',
          label: 'gpu-box',
          address: 'https://gpu.example',
          fingerprint: '',
          local: false,
          status: 'reachable',
          error: '',
        },
      ],
    });
    eq(names(), ['gpu-box']);
    eq(pane.querySelector('.machines-list-error').textContent, '');
    eq(gpu().querySelector('.machines-address').textContent, 'https://gpu.example');
    assert.ok(add.hidden);
    assert.ok(gpu().querySelector('.machines-actions').hidden);
    assert.ok(gpu().querySelector('.machines-key').hidden);
    eq(
      Array.from(el(win, 'chat-machine').options, o => o.textContent),
      ['laptop'],
    );
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    eq(names(), ['laptop', 'gpu-box', 'office (office-pc)']);
    assert.ok(!add.hidden);
    assert.ok(!gpu().querySelector('.machines-actions').hidden);
    // An unfolded row asks for the load of its machine as the page's
    // command (jsdom lays nothing out: the pane is given a box), and
    // the daemon's answer is drawn in that row.
    pane.getClientRects = () => [{}];
    gpu().querySelector('[data-act="more"]').click();
    eq(ofType(posted, 'getMachineLoad'), [
      {type: 'getMachineLoad', machine: 'gpu-box'},
    ]);
    send(win, {
      type: 'machineLoad',
      machine: 'gpu-box',
      window: 300,
      error: '',
      samples: [[1, 10, 20, 30]],
    });
    eq(
      gpu().querySelector('.machines-load-legend').textContent,
      'CPU 10%Memory 20%I/O 30%last 5 min',
    );
    // The registry of a registered machine is not this pane's list.
    send(win, {
      type: 'machines',
      machines: [],
      forwarded: true,
      machine: 'gpu-box',
    });
    eq(names().length, 3);
    // What a row asks for goes to the daemon as the page's command,
    // with the number the pane tells its answers by.
    gpu().querySelector('[data-act="reboot"]').click();
    gpu().querySelector('[data-act="yes"]').click();
    eq(ofType(posted, 'machineAction'), [
      {
        type: 'machineAction',
        action: 'reboot',
        name: 'gpu-box',
        address: 'ssh me@gpu',
        generation: 1,
      },
    ]);
    // An example goes into the chat's text box, which takes the keyboard.
    pane.querySelector('.machines-example button').click();
    eq(el(win, 'task-input').value, '/machine add user@host');
    // On a phone the app shows in the right sidebar's drawer.  Over a
    // file that stands in the place of the chat, the example closes
    // the drawer and brings back the chat the user came from (not
    // the one that owns the file), and the text put in its box, on
    // screen.
    const phone = makePage({
      machines: true,
      desktop: false,
      userAgent: UA_IPHONE,
    }).win;
    send(phone, {type: 'configData', config: {}, machine: 'laptop'});
    send(phone, {type: 'machines', machines: MACHINES, checkedAt: 1});
    const api = phone._testApi;
    send(phone, {
      type: 'fileContent',
      tabId: api.getActiveTabId(),
      path: '/ws/notes.txt',
      name: 'notes.txt',
      content: 'hi\n',
      version: 'v1',
    });
    const file = api.openTabs().find(t => t.isContentTab);
    api.createNewTab();
    const second = api.getActiveTabId();
    api.switchToTab(file.id);
    showApp(phone, 'machines');
    const drawer = el(phone, 'meta-panel');
    assert.ok(drawer.classList.contains('open'), 'the Machines app is on screen');
    eq(api.getActiveTabId(), file.id, 'over the file');
    el(phone, 'meta-machines-pane')
      .querySelector('.machines-example button').click();
    eq(el(phone, 'task-input').value, '/machine add user@host');
    assert.ok(!drawer.classList.contains('open'), 'the drawer closed');
    eq(api.getActiveTabId(), second, 'the chat the user came from is back');
    // The daemon away: the row stops waiting for its answer.
    send(win, {type: 'daemonStatus', connected: false});
    eq(
      gpu().querySelector('.machines-error').textContent,
      'The daemon of this machine went away before it answered.',
    );
  });

  await test('Connectors: a grid of logo tiles, connected first; the count; the failure hint', () => {
    const {win} = makePage({app: 'connectors'});
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1790000000000});
    assert.strictEqual(appsStatus(win), '2 of 4 connected');
    const tiles = appTiles(win);
    eq(
      tiles.map(t => [t.dataset.app, t.className]),
      [
        ['brave', 'app-tile connected'],
        ['gmail', 'app-tile connected'],
        ['matrix', 'app-tile unknown'],
        ['slack', 'app-tile disconnected'],
      ],
    );
    // Every tile is a button: its click opens the window of the
    // app's accounts, which is closed so far.
    const brave = tiles[0].firstChild;
    assert.strictEqual(tiles[0].children.length, 1);
    assert.strictEqual(brave.tagName, 'BUTTON');
    assert.strictEqual(brave.type, 'button');
    assert.strictEqual(brave.className, 'app-tile-main');
    assert.strictEqual(
      brave.title,
      'Brave Search: connected. Click to manage its accounts',
    );
    assert.strictEqual(brave.getAttribute('aria-label'), brave.title);
    assert.strictEqual(brave.getAttribute('aria-expanded'), 'false');
    assert.strictEqual(brave.querySelector('.app-channel-badge'), null);
    // The tile shows the brand's glyph on the brand's colour, no name.
    const brand = win.ConnectorLogos.get('brave');
    const logo = brave.querySelector('.app-logo');
    assert.strictEqual(
      logo.style.getPropertyValue('--app-brand'),
      '#' + brand.hex,
    );
    const svg = logo.querySelector('svg');
    assert.strictEqual(svg.getAttribute('viewBox'), '0 0 24 24');
    assert.strictEqual(svg.getAttribute('aria-hidden'), 'true');
    assert.strictEqual(svg.querySelector('path').getAttribute('d'), brand.path);
    assert.strictEqual(brave.textContent, '');
    // An app without an account says so.
    const matrix = tiles[2].firstChild;
    assert.strictEqual(matrix.tagName, 'BUTTON');
    assert.strictEqual(matrix.type, 'button');
    assert.strictEqual(
      matrix.title,
      'Matrix: status unknown (TimeoutError). Click to add an account',
    );
    assert.strictEqual(matrix.getAttribute('aria-label'), matrix.title);
    const slack = tiles[3].firstChild;
    assert.strictEqual(slack.tagName, 'BUTTON');
    assert.ok(!slack.hasAttribute('role'));
    assert.strictEqual(
      slack.title,
      'Slack: not connected. Click to add an account',
    );
    assert.strictEqual(slack.getAttribute('aria-label'), slack.title);

    send(win, {type: 'appsStatus', apps: 'bogus', checkedAt: 0});
    assert.strictEqual(appTiles(win).length, 0);
    assert.strictEqual(
      appsStatus(win),
      'Could not check the connectors. Press refresh to try again.',
    );
  });

  await test('Connectors: an app without a brand logo is a monogram of its label', () => {
    const {win} = makePage({app: 'connectors'});
    const labels = ['Email', 'IRC', 'Phone Control', 'WeCom', 'A2A', 'X', '?!'];
    send(win, {
      type: 'appsStatus',
      apps: labels.map((label, i) => ({
        name: 'app' + i,
        label,
        authenticated: i % 2 === 0,
        error: '',
      })),
      checkedAt: 1,
    });
    const logos = labels.map((_, i) =>
      appTile(win, 'app' + i).querySelector('.app-logo'),
    );
    eq(
      logos.map(logo => logo.textContent),
      ['Em', 'IR', 'PC', 'WC', 'A2', 'X', '?!'],
    );
    for (const logo of logos) {
      assert.strictEqual(logo.className, 'app-logo app-monogram');
      assert.strictEqual(logo.children.length, 0, 'text, not a drawing');
      assert.strictEqual(logo.style.getPropertyValue('--app-brand'), '');
    }
    // The tile still says the whole name.
    assert.strictEqual(
      appTile(win, 'app2').firstChild.title,
      'Phone Control: connected. Click to manage its accounts',
    );
    // A page that could not load the logos shows every app that way.
    const bare = makePage({app: 'connectors', logos: false}).win;
    send(bare, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    eq(
      appTiles(bare).map(t => t.textContent),
      ['BS', 'Gm', 'Ma', 'Sl'],
    );
  });

  await test('Connectors: a glyph is white on its brand colour, dark on a colour too light for white', () => {
    const {win} = makePage({app: 'connectors'});
    const every = Array.from(win.ConnectorLogos.keys());
    const names = every.filter(name => win.ConnectorLogos.get(name).hex);
    send(win, {
      type: 'appsStatus',
      apps: every.map(name => ({
        name,
        label: name,
        authenticated: true,
        error: '',
      })),
      checkedAt: 1,
    });
    const darkGlyph = name =>
      appTile(win, name)
        .querySelector('.app-logo')
        .classList.contains('light-brand');
    // Whatever the choice, the glyph has WCAG 2's 3:1 for a graphic
    // against the fill: white is 1.05 / (L + 0.05), black (L + 0.05) / 0.05.
    for (const name of names) {
      const fill = relativeLuminance(win.ConnectorLogos.get(name).hex) + 0.05;
      const contrast = darkGlyph(name) ? fill / 0.05 : 1.05 / fill;
      assert.ok(contrast >= 3, `${name}: the glyph has ${contrast} to 1`);
    }
    // White wherever it reads (Google Chat's green: 3.06 to 1) ...
    const white = ['github', 'notion', 'slack', 'discord', 'googlechat'];
    eq(white.filter(darkGlyph), []);
    // ... dark from there on (Telegram's blue: white would have 2.77).
    const dark = ['telegram', 'line', 'whatsapp', 'imessage', 'synology'];
    eq(dark.filter(darkGlyph), dark);
    // A service that is no brand's has a pictogram and no colour: its
    // tile is drawn like a monogram's.
    const plain = every.filter(name => !names.includes(name));
    eq(plain, ['email', 'irc', 'phone', 'sms', 'webhook']);
    for (const name of plain) {
      const logo = appTile(win, name).querySelector('.app-logo');
      assert.strictEqual(logo.className, 'app-logo app-pictogram');
      assert.strictEqual(logo.style.getPropertyValue('--app-brand'), '');
      assert.strictEqual(
        logo.querySelector('svg path').getAttribute('d'),
        win.ConnectorLogos.get(name).path,
      );
    }
  });

  await test('Connectors: the status line names the tile under the pointer or with the focus, then counts again', () => {
    const {win, posted} = makePage({app: 'connectors'});
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    const line = el(win, 'meta-apps-status');
    const list = el(win, 'meta-apps-list');
    const leave = () =>
      list.dispatchEvent(
        new win.PointerEvent('pointerleave', {pointerType: 'mouse'}),
      );
    const SLACK = 'Slack: not connected. Click to add an account';
    const GMAIL = 'Gmail: connected. Click to manage its accounts';
    // The pointer on a tile, on its glyph too, names the tile ...
    pointAt(win, appTile(win, 'gmail').querySelector('path'));
    assert.strictEqual(line.textContent, GMAIL);
    assert.ok(line.classList.contains('names-tile'));
    // A screen reader reads the tile's label, not the line's copy of it.
    assert.strictEqual(line.getAttribute('aria-live'), 'off');
    pointAt(win, appTile(win, 'gmail'));
    assert.strictEqual(line.textContent, GMAIL);
    pointAt(win, slackButton(win));
    assert.strictEqual(line.textContent, SLACK);
    pointAt(win, appTile(win, 'matrix'));
    assert.strictEqual(
      line.textContent,
      'Matrix: status unknown (TimeoutError). Click to add an account',
    );
    // ... and beside the tiles, or off the grid, the line counts.  A
    // finger cannot hover: its pointer names nothing.
    pointAt(win, list);
    pointAt(win, slackButton(win), 'touch');
    pointAt(win, list);
    assert.strictEqual(line.textContent, '2 of 4 connected');
    assert.ok(!line.classList.contains('names-tile'));
    assert.strictEqual(line.getAttribute('aria-live'), 'polite');
    pointAt(win, slackButton(win));
    leave();
    assert.strictEqual(line.textContent, '2 of 4 connected');
    leave();
    assert.strictEqual(line.textContent, '2 of 4 connected');
    // A tile that a click gave the focus is not named for it: the
    // pointer that clicked names it, until it leaves.
    pointAt(win, slackButton(win));
    slackButton(win).focus();
    leave();
    assert.strictEqual(line.textContent, '2 of 4 connected');
    // The keyboard's focus names its tile, for as long as it is there ...
    tabTo(win, appTile(win, 'matrix').querySelector('button'));
    assert.ok(line.textContent.startsWith('Matrix: status unknown'));
    assert.ok(line.classList.contains('names-tile'));
    assert.strictEqual(line.getAttribute('aria-live'), 'off');
    tabTo(win, slackButton(win));
    assert.strictEqual(line.textContent, SLACK);
    // ... a connected app's too: its logo is all the tile shows of it,
    // so the Tab key stops there.  Its click connects nothing: it
    // opens the window of the app's accounts, where the focus and the
    // pointer are on no tile, and closing it hands the focus back.
    const gmail = appTile(win, 'gmail').firstChild;
    assert.strictEqual(gmail.tabIndex, 0);
    tabTo(win, gmail);
    assert.strictEqual(line.textContent, GMAIL);
    gmail.click();
    assert.strictEqual(ofType(posted, 'submit').length, 0);
    assert.strictEqual(line.textContent, '2 of 4 connected');
    pointAt(win, slackButton(win));
    pointAt(win, inWindow(win, 'app-accounts-title'));
    assert.strictEqual(line.textContent, '2 of 4 connected');
    inWindow(win, 'app-accounts-close').click();
    assert.strictEqual(win.document.activeElement, gmail);
    assert.strictEqual(line.textContent, GMAIL);
    win.document.activeElement.blur();
    assert.strictEqual(line.textContent, '2 of 4 connected');
    // ... and the pointer's tile comes before it.
    tabTo(win, slackButton(win));
    pointAt(win, appTile(win, 'gmail'));
    assert.strictEqual(line.textContent, GMAIL);
    win.document.activeElement.blur();
    // A mouse points with its position: a finger leaving the grid
    // changes nothing.
    pointAt(win, slackButton(win));
    list.dispatchEvent(
      new win.PointerEvent('pointerleave', {pointerType: 'touch'}),
    );
    assert.strictEqual(line.textContent, SLACK);
    // A poll's reply that changes no tile builds none: the tile under
    // the pointer stays, and stays named.
    const slack = appTile(win, 'slack');
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 2});
    assert.strictEqual(appTile(win, 'slack'), slack);
    assert.strictEqual(line.textContent, SLACK);
    // A reply that went wrong is the line's summary, in the error
    // colour: the line says it once it names no tile.
    send(win, {
      type: 'appsStatus',
      apps: APPS,
      checkedAt: 3,
      error: 'no answer',
    });
    assert.strictEqual(appTile(win, 'slack'), slack);
    assert.strictEqual(line.textContent, SLACK);
    assert.ok(!line.classList.contains('is-error'));
    leave();
    assert.strictEqual(line.textContent, 'no answer');
    assert.ok(line.classList.contains('is-error'));
    assert.ok(!line.classList.contains('names-tile'));
    // A reply that changes a tile builds the grid: none is pointed at.
    pointAt(win, slackButton(win));
    send(win, {type: 'appsStatus', apps: APPS.slice(0, 3), checkedAt: 4});
    assert.ok(appTile(win, 'slack'));
    assert.notStrictEqual(appTile(win, 'slack'), slack);
    assert.strictEqual(line.textContent, '1 of 3 connected');
    assert.ok(!line.classList.contains('is-error'));
  });

  await test("Connectors: a click on a tile opens the window of the app's accounts under it; Escape, its close button or a second click closes it", () => {
    const {win, posted} = makePage({app: 'connectors'});
    const general = {chats: ['#general'], error: ''};
    send(win, {
      type: 'appsStatus',
      apps: appsWithAccounts(['default', general], ['work', null]),
      checkedAt: 1,
    });
    assert.strictEqual(appWindow(win), null);
    assert.strictEqual(
      slackButton(win).title,
      'Slack: takes tasks from #general. Click to manage its accounts',
    );
    // The window is in the grid, right after the app's tile: a group
    // named by its title.  The tile is drawn open and says so, and
    // the close button has the keyboard.  No notification asks.
    tabTo(win, slackButton(win));
    const box = clickApp(win, 'slack');
    assert.strictEqual(box.previousElementSibling, appTile(win, 'slack'));
    assert.strictEqual(win.document.querySelector('.kiss-notification'), null);
    const group = box.querySelector('[role="group"]');
    assert.strictEqual(
      el(win, group.getAttribute('aria-labelledby')).textContent,
      'Slack accounts',
    );
    assert.ok(appTile(win, 'slack').classList.contains('is-open'));
    assert.strictEqual(slackButton(win).getAttribute('aria-expanded'), 'true');
    const close = inWindow(win, 'app-accounts-close');
    assert.strictEqual(
      close.getAttribute('aria-label'),
      'Close Slack accounts',
    );
    assert.strictEqual(win.document.activeElement, close);
    // A row per account: its name, what it does and its buttons, each
    // named for the account and the app.
    eq(accountRows(win), [
      ['default', 'takes tasks from #general', ['Stop channel', 'trash']],
      ['work', '', ['Use for tasks', 'trash']],
    ]);
    eq(
      Array.from(box.querySelectorAll('.app-account button'), b =>
        b.getAttribute('aria-label'),
      ),
      [
        'Stop the task channel of the account default of Slack',
        'Delete the account default of Slack',
        'Delete the account default of Slack',
        'Keep the account default of Slack',
        'Use the account work of Slack for tasks',
        'Delete the account work of Slack',
        'Delete the account work of Slack',
        'Keep the account work of Slack',
      ],
    );
    assert.ok(inWindow(win, 'app-accounts-empty').hidden);
    assert.ok(inWindow(win, 'app-accounts-reason').hidden);
    const add = inWindow(win, 'app-accounts-add');
    assert.strictEqual(add.textContent, 'Add account');
    assert.strictEqual(add.getAttribute('aria-label'), 'Add a Slack account');
    // Escape closes the window: its tile has the focus again and is
    // drawn as any other.
    pressEscape(win);
    assert.strictEqual(appWindow(win), null);
    assert.strictEqual(win.document.activeElement, slackButton(win));
    assert.strictEqual(slackButton(win).getAttribute('aria-expanded'), 'false');
    assert.strictEqual(appTile(win, 'slack').className, 'app-tile connected');
    // So does Escape on a tile, where the focus stays; with no window
    // open the key is not the grid's.
    clickApp(win, 'slack');
    appTile(win, 'gmail').firstChild.focus();
    pressEscape(win);
    assert.strictEqual(appWindow(win), null);
    assert.strictEqual(
      win.document.activeElement,
      appTile(win, 'gmail').firstChild,
    );
    const unused = new win.KeyboardEvent('keydown', {
      key: 'Escape',
      bubbles: true,
      cancelable: true,
    });
    assert.ok(slackButton(win).dispatchEvent(unused));
    // A second click on the tile closes it too, and a click on
    // another tile moves it there.  An app without a gateway mode has
    // no task channel to offer.
    clickApp(win, 'slack');
    assert.strictEqual(clickApp(win, 'slack'), null);
    clickApp(win, 'slack');
    const gmail = clickApp(win, 'gmail');
    assert.strictEqual(
      win.document.querySelectorAll('.app-accounts').length,
      1,
    );
    assert.strictEqual(gmail.previousElementSibling, appTile(win, 'gmail'));
    assert.ok(!appTile(win, 'slack').classList.contains('is-open'));
    assert.strictEqual(
      inWindow(win, 'app-accounts-title').textContent,
      'Gmail accounts',
    );
    eq(accountRows(win), [['default', '', ['trash']]]);
    // Of an app that could not be checked the window says why, and of
    // one that is not connected that it has no account.
    clickApp(win, 'matrix');
    eq(accountRows(win), []);
    const empty = inWindow(win, 'app-accounts-empty');
    assert.ok(!empty.hidden);
    assert.strictEqual(
      empty.textContent,
      'The accounts could not be checked (TimeoutError).',
    );
    send(win, {type: 'appsStatus', apps: appsWithAccounts(), checkedAt: 2});
    clickApp(win, 'slack');
    assert.strictEqual(
      inWindow(win, 'app-accounts-empty').textContent,
      'No account is connected yet.',
    );
    // A click in the window or beside the tiles is no tile's, and the
    // close button leaves the focus where the user has moved it.
    inWindow(win, 'app-accounts-title').click();
    el(win, 'meta-apps-list').click();
    assert.ok(appWindow(win));
    el(win, 'task-input').focus();
    inWindow(win, 'app-accounts-close').click();
    assert.strictEqual(appWindow(win), null);
    assert.strictEqual(win.document.activeElement, el(win, 'task-input'));
    eq(
      posted.filter(m => m.type === 'appAction' || m.type === 'submit'),
      [],
    );
  });

  await test('Apps: the search box over the grid leaves the tiles whose name has its text; a line says when none is left', async () => {
    const {win, posted} = makePage();
    const box = el(win, 'meta-launcher-query');
    const line = el(win, 'meta-launcher-status');
    const grid = el(win, 'meta-launcher');
    const row = box.parentElement;
    const top = row.parentElement;
    const section = el(win, 'meta-launcher-section');
    // The section has no title row and no button to fold it by: the
    // search row, in the style of the Connectors row and with its own
    // screen-reader label, is the first thing on show in the panel's
    // first section (the back button of an open app, before it, is
    // hidden over the grid); the line that says when no tile is left
    // is between it and the grid.
    assert.strictEqual(
      section.querySelector('.sidebar-hdr, .meta-section-toggle'),
      null,
    );
    assert.strictEqual(
      el(win, 'meta-panel').querySelector('.meta-section'),
      section,
    );
    assert.strictEqual(section.firstElementChild, top);
    assert.strictEqual(top.className, 'meta-section-top');
    assert.strictEqual(top.firstElementChild, el(win, 'meta-app-back'));
    assert.ok(el(win, 'meta-app-back').hidden);
    assert.strictEqual(el(win, 'meta-app-back').nextElementSibling, row);
    assert.strictEqual(row.className, 'skills-search');
    assert.strictEqual(row.getAttribute('role'), 'search');
    assert.strictEqual(box.getAttribute('aria-label'), 'Search apps by name');
    assert.strictEqual(top.nextElementSibling, line);
    assert.strictEqual(line.nextElementSibling, grid);
    assert.strictEqual(line.className, 'meta-info-status skills-status');
    assert.strictEqual(line.getAttribute('aria-live'), 'polite');
    // The free apps by name, then those of the enterprise version by
    // name (which ones those are differs between the page of a
    // release and the whole product:
    // sidebarFooterStripViewButtons.test.js).
    const all = shownTiles(win);
    const free = [
      'Browser',
      'Connectors',
      'Explorer',
      'Extensions',
      'Machines',
      'Plugins',
      'Schedule',
      'Skills',
      'Source Control',
      'Spend',
      'Terminal',
    ];
    const others = all.slice(free.length);
    eq(all.slice(0, free.length), free);
    assert.ok(others.includes('Calendar') && others.includes('Documents'));
    eq(
      others,
      others
        .slice()
        .sort((a, b) => a.localeCompare(b, 'en', {sensitivity: 'base'})),
    );
    const sent = posted.length;
    // The text, whatever its case and the blanks around it, in the
    // name a tile shows ...
    eq(searchTiles(win, '  SOURCE '), ['Source Control']);
    assert.strictEqual(line.textContent, '');
    // ... or in the name it has for assistive technology, less the
    // verb of the button: "Open" is in no app's name.
    eq(searchTiles(win, 'kiss doc'), ['Documents']);
    eq(searchTiles(win, 'open'), []);
    assert.strictEqual(line.textContent, 'No apps found');
    eq(searchTiles(win, 'pe'), ['Spend']);
    assert.strictEqual(line.textContent, '');
    // Blanks ask for nothing.
    eq(searchTiles(win, '   '), all);
    // The apps of KISS Office are tiles of the grid like the others,
    // each where its name puts it, and the name of the suite, which
    // each says in data-suite, asks for all seven: in no name that
    // they show is "office".
    eq(searchTiles(win, 'Office'), [
      'Calendar',
      'Chat',
      'Documents',
      'Drive',
      'Meetings',
      'Presentations',
      'Spreadsheets',
    ]);
    assert.strictEqual(line.textContent, '');
    eq(searchTiles(win, 'kiss off'), searchTiles(win, 'Office'));
    eq(searchTiles(win, 'calen'), ['Calendar']);
    eq(searchTiles(win, ''), all);
    // A tile that comes late is asked the same question (one without
    // a name for assistive technology by the name it shows) ...
    eq(searchTiles(win, 'zzz'), []);
    const late = win.document.createElement('button');
    late.className = 'launcher-tile';
    late.innerHTML = '<span class="launcher-tile-name">Zzz later</span>';
    grid.appendChild(late);
    await settle();
    eq(shownTiles(win), ['Zzz later']);
    assert.strictEqual(line.textContent, '');
    late.remove();
    await settle();
    assert.strictEqual(line.textContent, 'No apps found');
    // ... and one that is hidden for a reason of its own stays
    // hidden: the search marks tiles with a class of its own and
    // leaves `hidden` alone.
    const browser = el(win, 'browser-btn');
    browser.hidden = true;
    eq(searchTiles(win, 'brows'), []);
    assert.strictEqual(line.textContent, 'No apps found');
    eq(
      searchTiles(win, ''),
      all.filter(name => name !== 'Browser'),
    );
    assert.ok(browser.hidden);
    // Hidden while it is the only tile asked for, the line says so.
    browser.hidden = false;
    eq(searchTiles(win, 'brows'), ['Browser']);
    browser.hidden = true;
    await settle();
    assert.strictEqual(line.textContent, 'No apps found');
    // The daemon hears nothing of the search.
    assert.strictEqual(posted.length, sent);
  });

  await test('Apps: Enter in the search box opens the first tile left; the ×, and Escape, empty the box and close nothing else', () => {
    const {win} = makePage();
    const box = el(win, 'meta-launcher-query');
    const clear = el(win, 'meta-launcher-query-clear');
    const all = shownTiles(win);
    const opened = () =>
      Array.from(
        win.document.querySelectorAll('#meta-app-host .kapp:not([hidden])'),
        app => app.id,
      );
    box.focus();
    eq(searchTiles(win, 'spen'), ['Spend']);
    // The Enter that takes an IME candidate opens nothing, another
    // key neither, and on the row's × the key is that button's own.
    pressKey(win, box, {key: 'Enter', isComposing: true});
    pressKey(win, box, {key: 'Enter', keyCode: 229});
    pressKey(win, box, {key: 'ArrowDown'});
    pressKey(win, clear, {key: 'Enter'});
    eq(opened(), []);
    // The Enter that opens the app is spent on it: the app's back
    // button has the keyboard by then, and would be pressed by it.
    assert.ok(pressKey(win, box, {key: 'Enter'}));
    eq(opened(), ['spend-app']);
    assert.strictEqual(win.document.activeElement, el(win, 'meta-app-back'));
    // With no tile left the key opens nothing, and is not spent.
    eq(searchTiles(win, 'zzz'), []);
    assert.ok(!pressKey(win, box, {key: 'Enter'}));
    eq(opened(), ['spend-app']);
    // The × is there while the box has a text; it empties the box
    // and leaves the keyboard in it.
    assert.strictEqual(clear.getAttribute('aria-label'), 'Clear search');
    assert.strictEqual(clear.style.display, '');
    clear.click();
    assert.strictEqual(box.value, '');
    assert.strictEqual(clear.style.display, 'none');
    eq(shownTiles(win), all);
    assert.strictEqual(win.document.activeElement, box);
    // The Escape that drops an IME candidate clears nothing.
    searchTiles(win, 'zzz');
    for (const ime of [{isComposing: true}, {keyCode: 229}])
      pressKey(win, box, {key: 'Escape', ...ime});
    assert.strictEqual(box.value, 'zzz');
    // A plain one is the box's: the text goes, every tile is back and
    // the keyboard stays; what closes on the key hears nothing of it.
    const bubbled = [];
    win.document.addEventListener('keydown', e => bubbled.push(e.key));
    assert.ok(pressKey(win, box, {key: 'Escape'}));
    eq(bubbled, []);
    assert.strictEqual(box.value, '');
    eq(shownTiles(win), all);
    assert.strictEqual(win.document.activeElement, box);
    // With nothing to clear the box lets the key reach the page.
    assert.ok(!pressKey(win, box, {key: 'Escape'}));
    eq(bubbled, ['Escape']);
  });

  await test('Connectors: the search box narrows the grid to the apps whose name has its text', () => {
    const {win} = makePage({app: 'connectors'});
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    // Like the Skills app, Connectors has a search row above the pane,
    // with its own screen-reader label. It travels with the window.
    const box = el(win, 'meta-apps-query');
    const row = box.parentElement;
    const skills = el(win, 'meta-skills-query');
    assert.strictEqual(row.className, skills.parentElement.className);
    assert.strictEqual(row.getAttribute('role'), 'search');
    for (const name of ['type', 'autocomplete', 'spellcheck', 'enterkeyhint'])
      assert.strictEqual(box.getAttribute(name), skills.getAttribute(name));
    assert.strictEqual(box.getAttribute('aria-label'), 'Search connectors');
    assert.strictEqual(box.placeholder, 'Search connectors');
    const main = el(win, 'connectors-app').querySelector('.kapp-main');
    assert.strictEqual(row, main.firstElementChild);
    assert.strictEqual(row.nextElementSibling, el(win, 'meta-apps-pane'));
    const view = row.closest('.kapp');
    showApp(win, 'schedule');
    assert.ok(view.hidden);
    showApp(win, 'connectors');
    assert.ok(!view.hidden);
    assert.ok(!row.hidden);
    // What is typed narrows the grid at once to the apps with it in
    // their name, whatever the case, the blanks around it left out.
    eq(shownApps(win), ['brave', 'gmail', 'matrix', 'slack']);
    eq(searchApps(win, 'a'), ['brave', 'gmail', 'matrix', 'slack']);
    eq(searchApps(win, 'ma'), ['gmail', 'matrix']);
    eq(searchApps(win, 'MAT'), ['matrix']);
    eq(searchApps(win, '  Search '), ['brave']);
    eq(searchApps(win, 'brave search'), ['brave']);
    eq(searchApps(win, 'bravesearch'), []);
    // The line goes on counting every app of the machine.
    eq(searchApps(win, 'sl'), ['slack']);
    assert.strictEqual(appsStatus(win), '2 of 4 connected');
  });

  await test('Connectors: a search that no app answers says so on the status line', () => {
    const {win} = makePage({app: 'connectors'});
    const line = el(win, 'meta-apps-status');
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    // A summary, read out by a screen reader, not a failure.
    eq(searchApps(win, 'slx'), []);
    assert.strictEqual(line.textContent, 'No connectors found');
    assert.strictEqual(line.getAttribute('aria-live'), 'polite');
    assert.strictEqual(line.className, 'meta-info-status skills-status');
    // A letter less finds an app: the line counts again.
    eq(searchApps(win, 'sl'), ['slack']);
    assert.strictEqual(line.textContent, '2 of 4 connected');
    // What went wrong with a reply stays on the line, before it.
    searchApps(win, 'slx');
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 2, error: 'boom'});
    assert.strictEqual(line.textContent, 'boom \u00b7 No connectors found');
    assert.ok(line.classList.contains('is-error'));
    // A grid without a tile has nothing to search: the line says why.
    send(win, {type: 'appsStatus', apps: 'bogus', checkedAt: 3});
    assert.strictEqual(
      line.textContent,
      'Could not check the connectors. Press refresh to try again.',
    );
  });

  await test('Connectors: an emptied search box, by hand or with its ×, shows every tile again', () => {
    const {win} = makePage({app: 'connectors'});
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    const box = el(win, 'meta-apps-query');
    const clear = el(win, 'meta-apps-query-clear');
    const all = ['brave', 'gmail', 'matrix', 'slack'];
    // The × is there while the box has a text to clear.
    assert.strictEqual(clear.getAttribute('aria-label'), 'Clear search');
    assert.strictEqual(clear.style.display, 'none');
    eq(searchApps(win, 'sl'), ['slack']);
    assert.strictEqual(clear.style.display, '');
    eq(searchApps(win, ''), all);
    assert.strictEqual(clear.style.display, 'none');
    // Blanks ask for nothing.
    eq(searchApps(win, '   '), all);
    // The × empties the box and leaves the keyboard in it.
    searchApps(win, 'slx');
    assert.strictEqual(appsStatus(win), 'No connectors found');
    clear.click();
    assert.strictEqual(box.value, '');
    eq(shownApps(win), all);
    assert.strictEqual(appsStatus(win), '2 of 4 connected');
    assert.strictEqual(clear.style.display, 'none');
    assert.strictEqual(win.document.activeElement, box);
  });

  await test("Connectors: Escape empties the search box and closes nothing else; in an empty box the key is not the box's", () => {
    // A narrow page: the app shows in the right sidebar's drawer,
    // which Escape closes.
    const {win} = makePage({app: 'connectors', desktop: false});
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    const box = el(win, 'meta-apps-query');
    const panel = el(win, 'meta-panel');
    assert.ok(panel.classList.contains('open'));
    clickApp(win, 'slack');
    const accounts = appWindow(win);
    assert.ok(accounts);
    const escape = more => {
      const key = new win.KeyboardEvent('keydown', {
        key: 'Escape',
        bubbles: true,
        cancelable: true,
        ...more,
      });
      box.dispatchEvent(key);
      return key.defaultPrevented;
    };
    box.focus();
    searchApps(win, 'sl');
    // The Escape that drops an IME candidate clears nothing.
    for (const ime of [{isComposing: true}, {keyCode: 229}]) escape(ime);
    assert.strictEqual(box.value, 'sl');
    // A plain one is the box's: the text goes, every tile is back,
    // and the keyboard, the window of accounts and the drawer stay.
    const bubbled = [];
    win.document.addEventListener('keydown', e => bubbled.push(e.key));
    assert.ok(escape());
    eq(bubbled, []);
    assert.strictEqual(box.value, '');
    eq(shownApps(win), ['brave', 'gmail', 'matrix', 'slack']);
    assert.strictEqual(win.document.activeElement, box);
    assert.strictEqual(appWindow(win), accounts);
    assert.ok(panel.classList.contains('open'));
    // With nothing to clear the box lets the key reach the page.
    escape();
    eq(bubbled, ['Escape']);
  });

  await test('Connectors: a reply painted while a search is on keeps to the search', () => {
    const {win} = makePage({app: 'connectors'});
    const line = el(win, 'meta-apps-status');
    // What is typed before the first reply narrows its tiles; until
    // then the line waits as it did.
    eq(searchApps(win, 'ma'), []);
    assert.strictEqual(line.textContent, 'Checking\u2026');
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    eq(shownApps(win), ['gmail', 'matrix']);
    // A poll's reply that changes no tile builds none ...
    const gmail = appTile(win, 'gmail');
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 2});
    assert.strictEqual(appTile(win, 'gmail'), gmail);
    eq(shownApps(win), ['gmail', 'matrix']);
    // ... and one that builds the grid anew builds it narrowed.
    const mastodon = {name: 'mastodon', label: 'Mastodon', error: ''};
    send(win, {type: 'appsStatus', apps: [...APPS.slice(1), mastodon]});
    assert.notStrictEqual(appTile(win, 'gmail'), gmail);
    eq(
      appTiles(win).map(tile => tile.dataset.app),
      ['brave', 'gmail', 'mastodon', 'matrix'],
    );
    eq(shownApps(win), ['gmail', 'mastodon', 'matrix']);
    // A reply none of whose apps has the text leaves no tile.
    send(win, {type: 'appsStatus', apps: [APPS[0], APPS[3]]});
    eq(shownApps(win), []);
    assert.strictEqual(line.textContent, 'No connectors found');
  });

  await test('Connectors: a tile the search still asks for keeps its window of accounts and the keyboard; the window of a tile it hides is closed', () => {
    const {win} = makePage({app: 'connectors'});
    send(win, {type: 'appsStatus', apps: appsWithAccounts(['default', null])});
    const slack = appTile(win, 'slack');
    const box = clickApp(win, 'slack');
    const close = inWindow(win, 'app-accounts-close');
    assert.strictEqual(win.document.activeElement, close);
    // The tiles are hidden, not built anew: the window is the one
    // that was open, under its tile, and the keyboard is where it was.
    eq(searchApps(win, 's'), ['brave', 'slack']);
    assert.strictEqual(appTile(win, 'slack'), slack);
    assert.strictEqual(appWindow(win), box);
    assert.strictEqual(box.previousElementSibling, slack);
    assert.ok(slack.classList.contains('is-open'));
    assert.strictEqual(win.document.activeElement, close);
    // A reply that builds the tiles anew: the window stays, and the
    // new tile of the app whose tile had the keyboard takes it over.
    tabTo(win, slackButton(win));
    send(win, {
      type: 'appsStatus',
      apps: appsWithAccounts(['default', null], ['work', null]),
    });
    assert.notStrictEqual(appTile(win, 'slack'), slack);
    assert.strictEqual(win.document.activeElement, slackButton(win));
    assert.strictEqual(appWindow(win), box);
    assert.strictEqual(box.previousElementSibling, appTile(win, 'slack'));
    eq(shownApps(win), ['brave', 'slack']);
    // A text its app has not: the tile goes, and its window with it.
    // Emptied, the box brings the tile back as any other.
    eq(searchApps(win, 'gm'), ['gmail']);
    assert.strictEqual(appWindow(win), null);
    eq(searchApps(win, ''), ['brave', 'gmail', 'slack', 'matrix']);
    assert.strictEqual(appTile(win, 'slack').className, 'app-tile connected');
    assert.strictEqual(slackButton(win).getAttribute('aria-expanded'), 'false');
  });

  await test('Connectors: a tile the search hides has no box, for the grid or the Tab key, and the line names it no more', () => {
    const {win} = makePage({app: 'connectors'});
    loadMainCss(win);
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    const line = el(win, 'meta-apps-status');
    const boxes = () =>
      appTiles(win).map(tile => win.getComputedStyle(tile).display);
    // The mouse rests on a tile the search keeps: the line names it.
    pointAt(win, slackButton(win));
    searchApps(win, 'sl');
    assert.strictEqual(
      line.textContent,
      'Slack: not connected. Click to add an account',
    );
    // A hidden tile has no box: the ones left close ranks, and the
    // Tab key, which walks the tiles' buttons (the grid has no keys of
    // its own), finds no button to stop at in it.
    eq(boxes(), ['none', 'none', 'none', 'list-item']);
    // The tile under the mouse hidden, the line names none.
    eq(searchApps(win, 'gm'), ['gmail']);
    eq(boxes(), ['none', 'list-item', 'none', 'none']);
    assert.strictEqual(line.textContent, '2 of 4 connected');
    assert.strictEqual(line.className, 'meta-info-status skills-status');
    searchApps(win, '');
    eq(boxes(), ['list-item', 'list-item', 'list-item', 'list-item']);
  });

  await test('Connectors: the trash of an account asks Delete or Cancel; Delete disconnects that account, beside an action on another', () => {
    const {win, posted} = makePage({app: 'connectors'});
    const general = {chats: ['#general'], error: ''};
    const both = appsWithAccounts(['default', general], ['work', null]);
    const idle = appsWithAccounts(['default', null], ['work', null]);
    send(win, {type: 'appsStatus', apps: idle});
    const line = el(win, 'meta-apps-status');
    const refresh = el(win, 'meta-apps-refresh');
    const work = text => accountButton(win, 'work', text);
    assert.strictEqual(
      slackButton(win).title,
      'Slack: 2 accounts connected. Click to manage its accounts',
    );
    clickApp(win, 'slack');
    // The trash asks in its place, Cancel focused.  Escape there
    // folds the question back, not the window: the trash has the focus.
    work('').click();
    eq(accountRows(win)[1], [
      'work',
      '',
      ['Use for tasks', 'Delete', 'Cancel'],
    ]);
    assert.strictEqual(win.document.activeElement, work('Cancel'));
    pressEscape(win);
    assert.ok(appWindow(win));
    eq(accountRows(win)[1], ['work', '', ['Use for tasks', 'trash']]);
    assert.strictEqual(win.document.activeElement, work(''));
    // Each account asks its own question.  A reply that paints a row
    // more, or one less, leaves the rows of both as they are: the
    // questions stay, and so does the keyboard (review D: a repaint
    // asked the first question again and no other, and gave the
    // keyboard to the close button).
    const ASKS = ['Use for tasks', 'Delete', 'Cancel'];
    accountButton(win, 'default', '').click();
    work('').click();
    const asking = ['default', 'work'].map(name => accountRow(win, name));
    send(win, {
      type: 'appsStatus',
      apps: appsWithAccounts(['default', null], ['team', null], ['work', null]),
    });
    eq(accountRows(win), [
      ['default', '', ASKS],
      ['team', '', ['Use for tasks', 'trash']],
      ['work', '', ASKS],
    ]);
    eq(
      ['default', 'work'].map(name => accountRow(win, name) === asking.shift()),
      [true, true],
    );
    assert.strictEqual(win.document.activeElement, work('Cancel'));
    send(win, {type: 'appsStatus', apps: idle});
    eq(accountRows(win), [
      ['default', '', ASKS],
      ['work', '', ASKS],
    ]);
    assert.strictEqual(win.document.activeElement, work('Cancel'));
    accountButton(win, 'default', 'Cancel').click();
    // Delete sends the action on that account.  Until its reply the
    // row's buttons are disabled, the Delete spent, the line says so
    // and the refresh button spins.
    posted.length = 0;
    work('Delete').click();
    eq(posted, [
      {type: 'appAction', action: 'disconnect', app: 'slack', account: 'work'},
    ]);
    assert.strictEqual(line.textContent, 'Disconnecting Slack (work)\u2026');
    assert.strictEqual(line.getAttribute('aria-live'), 'polite');
    assert.ok(refresh.disabled && refresh.classList.contains('spinning'));
    assert.ok(work('Delete').disabled && work('Use for tasks').disabled);
    assert.ok(!accountButton(win, 'default', '').disabled);
    assert.strictEqual(win.document.activeElement, work('Cancel'));
    // A poll's reply meanwhile, also one that paints the rows anew,
    // leaves the question, the line and the spin to the action.
    send(win, {type: 'appsStatus', apps: both});
    eq(accountRows(win), [
      ['default', 'takes tasks from #general', ['Stop channel', 'trash']],
      ['work', '', ['Use for tasks', 'Delete', 'Cancel']],
    ]);
    assert.ok(work('Delete').disabled);
    assert.strictEqual(win.document.activeElement, work('Cancel'));
    assert.strictEqual(line.textContent, 'Disconnecting Slack (work)\u2026');
    assert.ok(refresh.classList.contains('spinning'));
    // An action on another account runs beside it: the line tells of
    // the one sent last.
    accountButton(win, 'default', 'Stop channel').click();
    eq(posted.slice(-1), [
      {
        type: 'appAction',
        action: 'stopChannel',
        app: 'slack',
        account: 'default',
      },
    ]);
    assert.strictEqual(
      line.textContent,
      'Stopping the task channel of Slack\u2026',
    );
    // The reply to the first: its row is gone, the close button takes
    // the focus the row held, and the Schedule app, which listed
    // the account's channel job, is asked again.  The other action is
    // still under way.
    posted.length = 0;
    const one = appsWithAccounts(['default', general]);
    send(win, {
      type: 'appsStatus',
      apps: one,
      action: 'disconnect',
      app: 'slack',
      account: 'work',
    });
    eq(accountRows(win), [
      ['default', 'takes tasks from #general', ['Stop channel', 'trash']],
    ]);
    assert.strictEqual(
      win.document.activeElement,
      inWindow(win, 'app-accounts-close'),
    );
    assert.ok(accountButton(win, 'default', 'Stop channel').disabled);
    assert.strictEqual(
      line.textContent,
      'Stopping the task channel of Slack\u2026',
    );
    assert.ok(refresh.classList.contains('spinning'));
    eq(posted, [{type: 'getCronJobs'}]);
    // The reply to the second says what went wrong, in the error
    // colour, and the row has its buttons back.
    const refused = 'PermissionError: the schedule is read-only';
    send(win, {
      type: 'appsStatus',
      apps: one,
      action: 'stopChannel',
      app: 'slack',
      account: 'default',
      error: refused,
    });
    assert.strictEqual(line.textContent, refused);
    assert.ok(line.classList.contains('is-error'));
    assert.ok(!refresh.disabled && !refresh.classList.contains('spinning'));
    assert.ok(!accountButton(win, 'default', 'Stop channel').disabled);
    // A disconnect that did not go through leaves the question open,
    // its Delete armed again.
    accountButton(win, 'default', '').click();
    accountButton(win, 'default', 'Delete').click();
    assert.strictEqual(line.textContent, 'Disconnecting Slack\u2026');
    assert.ok(!line.classList.contains('is-error'));
    const kept = 'Slack still shows as connected after the disconnect.';
    send(win, {
      type: 'appsStatus',
      apps: one,
      action: 'disconnect',
      app: 'slack',
      account: 'default',
      error: kept,
    });
    assert.strictEqual(line.textContent, kept);
    assert.ok(line.classList.contains('is-error'));
    assert.ok(!accountButton(win, 'default', 'Delete').disabled);
    accountButton(win, 'default', 'Cancel').click();
    eq(accountRows(win)[0][2], ['Stop channel', 'trash']);
    // The row of an account that is deleted goes, and the rows under
    // it come up to where its Delete was pressed.  A question that
    // one of them asks is withdrawn at that press: the second click
    // of a double click would answer it, and delete its account too.
    // The question of a row over it stays, and a row without buttons
    // has none.
    send(win, {
      type: 'appsStatus',
      apps: appsWithAccounts(['default', general], ['team', null], ['work', null]),
    });
    addAccount(win, 'zed');
    for (const name of ['default', 'team', 'work'])
      accountButton(win, name, '').click();
    accountButton(win, 'team', 'Delete').click();
    const CONNECTING = ['zed', 'A task is connecting this account\u2026', []];
    const ASKED = ['Stop channel', 'Delete', 'Cancel'];
    eq(accountRows(win), [
      ['default', 'takes tasks from #general', ASKED],
      ['team', '', ASKS],
      ['work', '', ['Use for tasks', 'trash']],
      CONNECTING,
    ]);
    assert.ok(!accountButton(win, 'default', 'Delete').disabled);
    assert.ok(accountButton(win, 'team', 'Delete').disabled);
    assert.strictEqual(
      win.document.activeElement,
      accountButton(win, 'team', 'Cancel'),
    );
    send(win, {
      type: 'appsStatus',
      apps: appsWithAccounts(['default', general], ['work', null]),
      action: 'disconnect',
      app: 'slack',
      account: 'team',
    });
    eq(accountRows(win), [
      ['default', 'takes tasks from #general', ASKED],
      ['work', '', ['Use for tasks', 'trash']],
      CONNECTING,
    ]);
    assert.strictEqual(
      win.document.activeElement,
      inWindow(win, 'app-accounts-close'),
    );
  });

  await test('Connectors: the line tells of an app action and of its failure whatever tile the mouse rests on, until a tile is pointed at or focused', () => {
    const {win, posted} = makePage({app: 'connectors'});
    const apps = appsWithAccounts(['default', null]);
    send(win, {type: 'appsStatus', apps});
    const line = el(win, 'meta-apps-status');
    const GMAIL = 'Gmail: connected. Click to manage its accounts';
    const disconnect = () => {
      accountButton(win, 'default', '').click();
      accountButton(win, 'default', 'Delete').click();
    };
    const reply = {
      type: 'appsStatus',
      apps,
      action: 'disconnect',
      app: 'slack',
      account: 'default',
    };
    const failed = {
      ...reply,
      error: 'PermissionError: cannot remove the sign-in',
    };
    // The mouse rests on a tile, which the line names, while the
    // keyboard is in the window: the line tells of the action all the
    // same, then what went wrong with it.
    clickApp(win, 'slack');
    pointAt(win, appTile(win, 'gmail'));
    assert.strictEqual(line.textContent, GMAIL);
    disconnect();
    assert.strictEqual(line.textContent, 'Disconnecting Slack\u2026');
    send(win, failed);
    assert.strictEqual(line.textContent, failed.error);
    assert.ok(line.classList.contains('is-error'));
    assert.strictEqual(line.getAttribute('aria-live'), 'polite');
    // A poll that was in flight during the action is read right after
    // it and brings no news: the failure stays on the line.
    send(win, {type: 'appsStatus', apps});
    assert.strictEqual(line.textContent, failed.error);
    assert.ok(line.classList.contains('is-error'));
    // The focus on a tile names a tile again; the failure is back
    // when the focus and the pointer have left the tiles.
    tabTo(win, appTile(win, 'gmail').firstChild);
    assert.strictEqual(line.textContent, GMAIL);
    assert.ok(!line.classList.contains('is-error'));
    win.document.activeElement.blur();
    el(win, 'meta-apps-list').dispatchEvent(
      new win.PointerEvent('pointerleave', {pointerType: 'mouse'}),
    );
    assert.strictEqual(line.textContent, failed.error);
    // So does the mouse over a tile.
    disconnect();
    send(win, failed);
    pointAt(win, appTile(win, 'gmail'));
    assert.strictEqual(line.textContent, GMAIL);
    // The reply of an action that went through leaves the line to the
    // tiles again: here to the one the mouse rests on (the reply
    // changes no tile, so none is built anew).
    disconnect();
    assert.strictEqual(line.textContent, 'Disconnecting Slack\u2026');
    send(win, reply);
    assert.strictEqual(line.textContent, GMAIL);
    // The count is back with a reply that finds a tile changed.
    send(win, {type: 'appsStatus', apps: appsWithAccounts()});
    assert.strictEqual(line.textContent, '2 of 4 connected');
    assert.ok(!line.classList.contains('is-error'));

    // What went wrong with an action is its account's.  The line
    // tells it as soon as it is known, whatever tile the mouse rests
    // on and also while an action on another account is under way,
    // and that one's success leaves it there (review D: the action
    // under way hid the failure, and its success put the count in
    // its place).
    const refresh = el(win, 'meta-apps-refresh');
    const general = {chats: ['#general'], error: ''};
    const ops = {chats: ['#ops'], error: ''};
    const on = appsWithAccounts(['default', general], ['work', ops]);
    const workOff = appsWithAccounts(['default', general], ['work', null]);
    const stop = account => accountButton(win, account, 'Stop channel');
    const answer = (action, account, apps, error) => ({
      type: 'appsStatus',
      apps,
      action,
      app: 'slack',
      account,
      error: error || '',
    });
    const leaveTiles = () =>
      el(win, 'meta-apps-list').dispatchEvent(
        new win.PointerEvent('pointerleave', {pointerType: 'mouse'}),
      );
    const REFUSED = 'PermissionError: the schedule is read-only';
    const STOPPING = 'Stopping the task channel of Slack (work)\u2026';
    send(win, {type: 'appsStatus', apps: on});
    // The button pressed with the keyboard is disabled while its
    // action is under way: the close button takes the keyboard.
    stop('default').focus();
    stop('default').click();
    assert.strictEqual(
      win.document.activeElement,
      inWindow(win, 'app-accounts-close'),
    );
    stop('work').click();
    assert.strictEqual(line.textContent, STOPPING);
    pointAt(win, appTile(win, 'brave'));
    send(win, answer('stopChannel', 'default', on, REFUSED));
    assert.strictEqual(line.textContent, REFUSED + ' \u00b7 ' + STOPPING);
    assert.ok(line.classList.contains('is-error'));
    assert.ok(refresh.classList.contains('spinning'));
    assert.ok(!stop('default').disabled && stop('work').disabled);
    send(win, answer('stopChannel', 'work', workOff));
    assert.strictEqual(line.textContent, REFUSED);
    assert.ok(line.classList.contains('is-error'));
    assert.ok(!refresh.classList.contains('spinning'));
    // Nor does the news of another app take it off the line, which
    // names a tile pointed at as ever.
    const gmailOut = workOff.map(a =>
      a.name === 'gmail' ? {...a, authenticated: false, accounts: []} : a,
    );
    send(win, {type: 'appsStatus', apps: gmailOut});
    assert.strictEqual(line.textContent, REFUSED);
    pointAt(win, appTile(win, 'gmail'));
    assert.strictEqual(
      line.textContent,
      'Gmail: not connected. Click to add an account',
    );
    leaveTiles();
    assert.strictEqual(line.textContent, REFUSED);
    // A button of another account pressed while the daemon is away
    // sends nothing.  The line says so next to the failure, which is
    // the account's still when the daemon is back (review D2: the
    // press took it off the line for good).
    const AWAY = 'Not connected. Try again when the connection is back.';
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    posted.length = 0;
    accountButton(win, 'work', '').click();
    accountButton(win, 'work', 'Delete').click();
    eq(ofType(posted, 'appAction'), []);
    assert.strictEqual(line.textContent, REFUSED + ' \u00b7 ' + AWAY);
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'appsStatus', apps: gmailOut});
    assert.strictEqual(line.textContent, REFUSED);
    assert.ok(line.classList.contains('is-error'));
    // An action sent after it is told of next to it while it is under
    // way (review D2: it took the failure's place meanwhile).  When
    // that one fails too the line tells both, and once what the two
    // say alike.
    const KEPT =
      'The account "work" of Slack still shows as connected after the disconnect.';
    accountButton(win, 'work', '').click();
    accountButton(win, 'work', 'Delete').click();
    assert.strictEqual(
      line.textContent,
      REFUSED + ' \u00b7 Disconnecting Slack (work)\u2026',
    );
    assert.ok(line.classList.contains('is-error'));
    send(win, answer('disconnect', 'work', gmailOut, KEPT));
    assert.strictEqual(line.textContent, REFUSED + ' \u00b7 ' + KEPT);
    assert.ok(line.classList.contains('is-error'));
    accountButton(win, 'work', 'Delete').click();
    send(win, answer('disconnect', 'work', gmailOut, REFUSED));
    assert.strictEqual(line.textContent, REFUSED);
    // The failure of an account is told until the account is acted
    // on again: here the other's is left, with the action that went
    // through ...
    const alone = gmailOut.map(a =>
      a.name === 'slack' ? {...a, accounts: a.accounts.slice(0, 1)} : a,
    );
    accountButton(win, 'work', 'Delete').click();
    send(win, answer('disconnect', 'work', alone));
    assert.strictEqual(line.textContent, REFUSED);
    assert.ok(line.classList.contains('is-error'));
    // ... or until a reply finds the account changed.  What an action
    // raised comes without apps, which the daemon did not read: it is
    // said of the account as the first reply painted after it lists
    // it.  That one shows what the action did before it raised (it
    // had stopped the channel) and leaves it on the line; the next
    // one that finds the account changed (it takes tasks again) has
    // the count back.
    const RAISED = 'OSError: the sign-in could not be cleared';
    const idle = alone.map(a =>
      a.name === 'slack' ? {...a, accounts: [{name: 'default', channel: null}]} : a,
    );
    accountButton(win, 'default', '').click();
    accountButton(win, 'default', 'Delete').click();
    send(win, {
      type: 'appsStatus',
      action: 'disconnect',
      app: 'slack',
      account: 'default',
      error: RAISED,
    });
    assert.strictEqual(line.textContent, RAISED);
    send(win, {type: 'appsStatus', apps: idle});
    assert.strictEqual(line.textContent, RAISED);
    assert.ok(line.classList.contains('is-error'));
    send(win, {type: 'appsStatus', apps: alone});
    assert.strictEqual(line.textContent, '2 of 4 connected');
    assert.ok(!line.classList.contains('is-error'));
    // ... or gone: here with every app, which the machine could not
    // read.  What its reply says of that is then on the line.
    accountButton(win, 'default', 'Delete').click();
    send(win, answer('disconnect', 'default', idle, KEPT));
    assert.strictEqual(line.textContent, KEPT);
    const UNREAD = 'OSError: the connectors could not be read';
    send(win, {type: 'appsStatus', apps: [], error: UNREAD});
    assert.strictEqual(appWindow(win), null);
    assert.strictEqual(line.textContent, UNREAD);
    assert.ok(line.classList.contains('is-error'));
  });

  await test('Connectors: Use for tasks launches the set-up task of that account; its channel shows in its row and on the tile; Stop channel stops it', () => {
    const {win, posted, intervals} = makePage({app: 'connectors'});
    const general = {chats: ['#general'], error: ''};
    const idle = appsWithAccounts(['default', null], ['work', null]);
    send(win, {type: 'appsStatus', apps: idle, checkedAt: 1});
    const line = el(win, 'meta-apps-status');
    const badge = () => appTile(win, 'slack').querySelector('.app-channel-badge');
    const firstTab = win._testApi.getActiveTabId();
    assert.strictEqual(badge(), null);
    clickApp(win, 'slack');
    accountButton(win, 'default', 'Use for tasks').click();
    // The set-up runs as a task in a new chat: it asks for the chat
    // and the senders and hands the gateway to the cron agent.
    const submit = ofType(posted, 'submit')[0];
    const setupTab = win._testApi.getActiveTabId();
    assert.notStrictEqual(setupTab, firstTab);
    assert.strictEqual(submit.tabId, setupTab);
    assert.match(submit.prompt, /^Set up my Slack app as a task channel for /);
    assert.match(submit.prompt, /Which Slack chat takes the tasks/);
    assert.match(submit.prompt, /Who may send tasks there\? By default only me/);
    assert.match(
      submit.prompt,
      /Use the "slack" agent \(run_agent with agent "slack"\) to list my chats/,
    );
    assert.match(submit.prompt, /run_agent with agent "cron"/);
    assert.match(submit.prompt, /an always-on slack gateway on that chat id/);
    assert.doesNotMatch(submit.prompt, /workspace/);
    assert.match(
      submit.prompt,
      /a click on it lists the accounts of Slack, where "Stop channel" stops the channel\.$/,
    );
    // Meanwhile the tile is drawn working, and the account's row says
    // what the task is doing and offers no second set-up.
    assert.ok(appTile(win, 'slack').classList.contains('connecting'));
    assert.strictEqual(
      slackButton(win).title,
      'A task is setting up Slack as a task channel. Click to manage its accounts',
    );
    const SETTING_UP = 'A task is setting this account up for tasks\u2026';
    eq(accountRows(win), [
      ['default', SETTING_UP, ['trash']],
      ['work', '', ['Use for tasks', 'trash']],
    ]);
    // The task of an account other than `default` names the account
    // to every run of the app's agent, and to the cron agent.
    accountButton(win, 'work', 'Use for tasks').click();
    const named = ofType(posted, 'submit')[1].prompt;
    assert.match(
      named,
      /^Set up the account "work" of my Slack app as a task channel for /,
    );
    assert.match(
      named,
      /\n\nThis is about the account "work", one of the accounts KISS Sorcar keeps of Slack on this machine: pass options \{"workspace": "work"\} to every run_agent of the "slack" agent \(a run without them works on the account "default"\)\. The gateway belongs to that account too: have the cron agent schedule it with the workspace "work"\.\n\n/,
    );
    assert.match(
      named,
      /\(run_agent with agent "slack" and options \{"workspace": "work"\}\) to list my chats/,
    );
    assert.match(
      named,
      /an always-on slack gateway of the workspace "work" on that chat id/,
    );
    // A reply without the channels leaves both waiting; the poll asks
    // for no new probe (a channel is read from the schedule).
    send(win, {type: 'appsStatus', apps: idle, checkedAt: 2});
    eq(accountRows(win), [
      ['default', SETTING_UP, ['trash']],
      ['work', SETTING_UP, ['trash']],
    ]);
    posted.length = 0;
    intervals.find(i => i.ms === 30000).cb();
    eq(ofType(posted, 'getAppsStatus'), [{type: 'getAppsStatus'}]);
    // The reply that reports the channel of an account ends that
    // account's wait: its row says which chat takes the tasks, and
    // the logo carries the badge.  The row is built anew, and its
    // trash takes over the keyboard that the old row's had; the row
    // of the other account is the one it was.
    const waiting = accountRow(win, 'work');
    accountButton(win, 'default', '').focus();
    send(win, {
      type: 'appsStatus',
      apps: appsWithAccounts(['default', general], ['work', null]),
      checkedAt: 3,
    });
    eq(accountRows(win), [
      ['default', 'takes tasks from #general', ['Stop channel', 'trash']],
      ['work', SETTING_UP, ['trash']],
    ]);
    assert.strictEqual(
      win.document.activeElement,
      accountButton(win, 'default', ''),
    );
    assert.strictEqual(accountRow(win, 'work'), waiting);
    assert.ok(appTile(win, 'slack').classList.contains('connecting'));
    assert.strictEqual(badge().className, 'app-channel-badge');
    assert.strictEqual(badge().parentElement.className, 'app-logo');
    assert.ok(badge().querySelector('svg[aria-hidden="true"]'));
    // A channel whose last check failed has the badge in the error
    // colour, and the tile and the account's row say so.
    const failing = {chats: ['#ops', 'D42'], error: 'not_in_channel'};
    const two = appsWithAccounts(['default', general], ['work', failing]);
    send(win, {type: 'appsStatus', apps: two, checkedAt: 4});
    assert.ok(!appTile(win, 'slack').classList.contains('connecting'));
    assert.strictEqual(badge().className, 'app-channel-badge is-failing');
    assert.strictEqual(
      slackButton(win).title,
      'Slack: its task channel is failing. Click to manage its accounts',
    );
    eq(accountRows(win)[1], [
      'work',
      'takes tasks from #ops, D42. Its last check failed: not_in_channel',
      ['Stop channel', 'trash'],
    ]);
    eq(
      Array.from(
        appWindow(win).querySelectorAll('.is-failing'),
        e => e.closest('.app-account').dataset.rowKey,
      ),
      ['work'],
    );
    // Stop channel stops the channel of its account, and no other.
    posted.length = 0;
    accountButton(win, 'work', 'Stop channel').click();
    eq(posted, [
      {type: 'appAction', action: 'stopChannel', app: 'slack', account: 'work'},
    ]);
    assert.strictEqual(
      line.textContent,
      'Stopping the task channel of Slack (work)\u2026',
    );
    send(win, {
      type: 'appsStatus',
      apps: appsWithAccounts(['default', general], ['work', null]),
      action: 'stopChannel',
      app: 'slack',
      account: 'work',
    });
    assert.strictEqual(badge().className, 'app-channel-badge');
    assert.strictEqual(
      slackButton(win).title,
      'Slack: takes tasks from #general. Click to manage its accounts',
    );
    eq(accountRows(win)[1], ['work', '', ['Use for tasks', 'trash']]);
    assert.strictEqual(line.textContent, '3 of 4 connected');
    // A name from before the names had a rule (a Slack workspace's)
    // may hold a quote or a backslash.  The prompt names the account
    // as JSON text, so the options it tells Sorcar to pass parse to
    // that name (review D: the name went in as it was, and the
    // options were no JSON).
    const legacy = 'Team "North" \\ West';
    const asJson = JSON.stringify(legacy);
    const listed = appsWithAccounts(['default', general], [legacy, null]);
    send(win, {type: 'appsStatus', apps: listed, checkedAt: 5});
    accountButton(win, legacy, 'Use for tasks').click();
    const quoted = lastMsg(posted, 'submit').prompt;
    eq(
      quoted.match(/\{"workspace": .*?\}/g).map(options => JSON.parse(options)),
      [{workspace: legacy}, {workspace: legacy}],
    );
    assert.ok(
      quoted.startsWith(
        `Set up the account ${asJson} of my Slack app as a task channel for `,
      ),
      quoted,
    );
    assert.ok(
      quoted.includes(
        `\n\nThis is about the account ${asJson}, one of the accounts KISS Sorcar keeps of Slack on this machine: pass options {"workspace": ${asJson}} to every run_agent of the "slack" agent (a run without them works on the account "default"). The gateway belongs to that account too: have the cron agent schedule it with the workspace ${asJson}.\n\n`,
      ),
      quoted,
    );
    assert.ok(
      quoted.includes(
        `(run_agent with agent "slack" and options {"workspace": ${asJson}}) to list my chats`,
      ),
      quoted,
    );
    assert.ok(
      quoted.includes(
        `an always-on slack gateway of the workspace ${asJson} on that chat id`,
      ),
      quoted,
    );
    // What a reply lists without a name is no account: it has no row.
    const nameless = [null, {name: 42, channel: null}, {name: '', channel: null}];
    send(win, {
      type: 'appsStatus',
      apps: listed.map(a =>
        a.name === 'slack' ? {...a, accounts: [...a.accounts, ...nameless]} : a,
      ),
      checkedAt: 6,
    });
    eq(
      accountRows(win).map(row => row[0]),
      ['default', legacy],
    );
    assert.strictEqual(
      slackButton(win).title,
      'A task is setting up Slack as a task channel. Click to manage its accounts',
    );
    // The daemon refuses the set-up's prompt: no task started, so the
    // account waits no more and offers the set-up again (P258-1).  A
    // refused follow-up typed into the running set-up leaves the wait.
    const legacyTab = win._testApi.getActiveTabId();
    const refuse = (promptIds, tabId = legacyTab) =>
      send(win, {
        type: 'error',
        code: 'prompt_refused',
        tabId,
        text: 'busy',
        promptIds,
      });
    const launchId = lastMsg(posted, 'submit').promptId;
    send(win, {type: 'clear', tabId: legacyTab, promptIds: [launchId]});
    send(win, {type: 'status', running: true, tabId: legacyTab});
    const inp = el(win, 'task-input');
    inp.value = 'one more thing';
    inp.dispatchEvent(new win.KeyboardEvent('keydown', {key: 'Enter', bubbles: true}));
    const followUp = lastMsg(posted, 'appendUserMessage');
    assert.strictEqual(followUp.prompt, 'one more thing');
    refuse([followUp.promptId]);
    assert.strictEqual(inp.value, 'one more thing', 'the follow-up came back');
    send(win, {type: 'appsStatus', apps: listed, checkedAt: 7});
    eq(accountRows(win)[1], [legacy, SETTING_UP, ['trash']]);
    send(win, {type: 'task_done', tabId: legacyTab, startTs: 1, endTs: 2});
    send(win, {type: 'appsStatus', apps: listed, checkedAt: 8});
    eq(accountRows(win)[1], [legacy, '', ['Use for tasks', 'trash']]);
    // A second set-up, in a chat of its own, refused before it ran
    // waits no more either.
    accountButton(win, legacy, 'Use for tasks').click();
    const relaunch = lastMsg(posted, 'submit');
    assert.notStrictEqual(relaunch.promptId, launchId);
    send(win, {type: 'appsStatus', apps: listed, checkedAt: 9});
    eq(accountRows(win)[1], [legacy, SETTING_UP, ['trash']]);
    refuse([relaunch.promptId], win._testApi.getActiveTabId());
    send(win, {type: 'appsStatus', apps: listed, checkedAt: 10});
    eq(accountRows(win)[1], [legacy, '', ['Use for tasks', 'trash']]);
  });

  await test('Connectors: Add account asks for a name, made as it is typed into one a machine accepts, and launches the sign-in of that account', () => {
    const {win, posted} = makePage({app: 'connectors'});
    send(win, {type: 'appsStatus', apps: appsWithAccounts(), checkedAt: 1});
    clickApp(win, 'slack');
    const form = () => appWindow(win).querySelector('form');
    const save = () => form().querySelector('.sidebar-inline-form-save');
    const enter = () =>
      form().elements.account.dispatchEvent(
        new win.KeyboardEvent('keydown', {key: 'Enter', bubbles: true}),
      );
    // The form opens in the button's place, with `default` while that
    // account is not connected, selected so that typing replaces it.
    const add = inWindow(win, 'app-accounts-add');
    add.click();
    const field = form().elements.account;
    assert.ok(add.hidden);
    assert.strictEqual(form().nextElementSibling, add);
    assert.strictEqual(field.value, 'default');
    assert.strictEqual(win.document.activeElement, field);
    eq([field.selectionStart, field.selectionEnd], [0, 7]);
    assert.strictEqual(
      field.getAttribute('aria-label'),
      'Name of the new Slack account',
    );
    const hint = inWindow(win, 'app-account-hint');
    assert.strictEqual(hint.getAttribute('role'), 'status');
    assert.strictEqual(hint.textContent, 'It will be called "default".');
    assert.strictEqual(save().textContent, 'Add');
    const adds = () => save().getAttribute('aria-label');
    assert.strictEqual(adds(), 'Add the account default of Slack');
    assert.strictEqual(
      form().querySelector('[data-inline-cancel]').getAttribute('aria-label'),
      'Cancel adding a Slack account',
    );
    // The name: lower case, every run of other characters one "_", a
    // letter or a digit first, 32 characters at most.
    for (const [typed, name] of [
      ['  My Work-Space! ', 'my_work_space'],
      ['__2nd', '2nd'],
      ['a'.repeat(40), 'a'.repeat(32)],
      ['team_a', 'team_a'],
    ])
      assert.strictEqual(
        typeAccount(win, typed),
        `It will be called "${name}".`,
      );
    assert.ok(!save().disabled);
    assert.strictEqual(adds(), 'Add the account team_a of Slack');
    // A text with no name in it cannot be added: Add is disabled and
    // Enter does nothing.
    assert.strictEqual(
      typeAccount(win, ' !? '),
      'Give the account a name of letters, digits and "_".',
    );
    assert.ok(save().disabled);
    assert.strictEqual(adds(), 'Add an account of Slack');
    enter();
    assert.strictEqual(ofType(posted, 'submit').length, 0);
    // Escape in the form closes the form, not the window: "Add
    // account" is back, with the focus.  Cancel, clicked with the
    // focus elsewhere on the page, leaves it there.
    pressEscape(win);
    assert.strictEqual(form(), null);
    assert.ok(appWindow(win) && !add.hidden);
    assert.strictEqual(win.document.activeElement, add);
    add.click();
    el(win, 'task-input').focus();
    form().querySelector('[data-inline-cancel]').click();
    assert.strictEqual(form(), null);
    assert.strictEqual(win.document.activeElement, el(win, 'task-input'));
    // Enter, or Add, launches the sign-in of the account in a new
    // chat.  The task of an account other than `default` names it to
    // every run of the app's agent.
    add.click();
    typeAccount(win, 'Work');
    enter();
    const prompt = ofType(posted, 'submit')[0].prompt;
    assert.ok(
      prompt.startsWith(
        'Connect the account "work" of my Slack app: authenticate the "slack" third-party agent (run_agent with agent "slack" and options {"workspace": "work"}).\n\n' +
          'This is about the account "work", one of the accounts KISS Sorcar keeps of Slack on this machine: pass options {"workspace": "work"} to every run_agent of the "slack" agent (a run without them works on the account "default"). ' +
          'Other accounts of Slack may be connected already: do not reuse the sign-in of one of them, and ask me which Slack account (which user, workspace or bot) this one is when you cannot tell.\n\n' +
          'Do everything you can yourself;',
      ),
      prompt,
    );
    // The form is closed, the account has a row that says so, and the
    // tile is drawn working.
    const CONNECTING = 'A task is connecting this account\u2026';
    assert.strictEqual(form(), null);
    eq(accountRows(win), [['work', CONNECTING, []]]);
    assert.ok(inWindow(win, 'app-accounts-empty').hidden);
    assert.ok(appTile(win, 'slack').classList.contains('connecting'));
    assert.strictEqual(
      slackButton(win).title,
      'A task is connecting Slack. Click to add an account',
    );
    // The account is offered no second task meanwhile, also after a
    // probe's reply.
    add.click();
    assert.strictEqual(
      typeAccount(win, 'work'),
      'A task is connecting the account "work".',
    );
    assert.ok(save().disabled);
    send(win, {type: 'appsStatus', apps: appsWithAccounts(), checkedAt: 2});
    eq(accountRows(win), [['work', CONNECTING, []]]);
    assert.ok(save().disabled);
    // The reply that finds it connected ends its wait: the row has
    // its buttons, and the open form, which keeps the keyboard and
    // what is typed, says of the name what holds now.
    form().elements.account.focus();
    send(win, {
      type: 'appsStatus',
      apps: appsWithAccounts(['work', null]),
      checkedAt: 3,
    });
    eq(accountRows(win), [['work', '', ['Use for tasks', 'trash']]]);
    assert.ok(!appTile(win, 'slack').classList.contains('connecting'));
    assert.strictEqual(win.document.activeElement, form().elements.account);
    assert.strictEqual(
      inWindow(win, 'app-account-hint').textContent,
      'The account "work" is connected already.',
    );
    assert.ok(save().disabled);
    // The task of `default` names no account, as before accounts.
    typeAccount(win, 'default');
    save().click();
    assert.ok(
      ofType(posted, 'submit')[1].prompt.startsWith(
        'Connect my Slack app: authenticate the "slack" third-party agent (run_agent with agent "slack").\n\nDo everything you can yourself;',
      ),
    );
    // With `default` connected the form opens empty.
    send(win, {
      type: 'appsStatus',
      apps: appsWithAccounts(['default', null], ['work', null]),
      checkedAt: 4,
    });
    add.click();
    assert.strictEqual(form().elements.account.value, '');
    assert.ok(save().disabled);
  });

  await test('Connectors: an app that holds one account on its machine, and every app of a daemon older than accounts, is offered that account alone', () => {
    const {win, posted} = makePage({app: 'connectors'});
    const reason = 'WhatsApp links one phone number to this machine.';
    const whatsapp = accounts => [
      {
        name: 'whatsapp',
        label: 'WhatsApp',
        authenticated: accounts.length > 0,
        error: '',
        gateway: true,
        oneAccount: reason,
        accounts,
      },
    ];
    send(win, {type: 'appsStatus', apps: whatsapp([]), checkedAt: 1});
    clickApp(win, 'whatsapp');
    const add = inWindow(win, 'app-accounts-add');
    const why = inWindow(win, 'app-accounts-reason');
    assert.ok(!add.hidden && !why.hidden);
    assert.strictEqual(why.textContent, reason);
    // "Add account" is away once the account is connected (here from
    // another page): the close button takes the focus it had.
    add.focus();
    send(win, {
      type: 'appsStatus',
      apps: whatsapp([{name: 'default', channel: null}]),
      checkedAt: 2,
    });
    eq(accountRows(win), [['default', '', ['Use for tasks', 'trash']]]);
    assert.ok(add.hidden && !why.hidden);
    assert.strictEqual(
      win.document.activeElement,
      inWindow(win, 'app-accounts-close'),
    );
    // There is no name to ask for: "Add account" launches the sign-in
    // of `default` at once, and is away while that task runs.
    send(win, {type: 'appsStatus', apps: whatsapp([]), checkedAt: 3});
    add.click();
    assert.strictEqual(appWindow(win).querySelector('form'), null);
    assert.ok(
      ofType(posted, 'submit')[0].prompt.startsWith('Connect my WhatsApp app:'),
    );
    eq(accountRows(win), [
      ['default', 'A task is connecting this account\u2026', []],
    ]);
    assert.ok(add.hidden && !why.hidden);

    // A daemon older than accounts names none: its connected app has
    // `default`, with the app's task channel, and can hold no other.
    const old = makePage({app: 'connectors'});
    const general = {chats: ['#general'], error: ''};
    send(old.win, {type: 'appsStatus', apps: appsWithSlack(general)});
    clickApp(old.win, 'slack');
    eq(accountRows(old.win), [
      ['default', 'takes tasks from #general', ['Stop channel', 'trash']],
    ]);
    assert.ok(inWindow(old.win, 'app-accounts-add').hidden);
    assert.strictEqual(
      inWindow(old.win, 'app-accounts-reason').textContent,
      'This machine runs an older version of KISS Sorcar, which keeps one account per connector.',
    );
    // Its reply to an action names no account: it acted on `default`.
    accountButton(old.win, 'default', 'Stop channel').click();
    eq(ofType(old.posted, 'appAction'), [
      {
        type: 'appAction',
        action: 'stopChannel',
        app: 'slack',
        account: 'default',
      },
    ]);
    send(old.win, {
      type: 'appsStatus',
      apps: appsWithSlack(null),
      action: 'stopChannel',
      app: 'slack',
    });
    assert.ok(!el(old.win, 'meta-apps-refresh').classList.contains('spinning'));
    eq(accountRows(old.win), [['default', '', ['Use for tasks', 'trash']]]);
    // Its app that is not connected is offered `default`, at once.
    send(old.win, {type: 'appsStatus', apps: APPS});
    eq(accountRows(old.win), []);
    inWindow(old.win, 'app-accounts-add').click();
    assert.ok(
      ofType(old.posted, 'submit')[0].prompt.startsWith(
        'Connect my Slack app:',
      ),
    );
    eq(accountRows(old.win), [
      ['default', 'A task is connecting this account\u2026', []],
    ]);
  });

  await test('Connectors: while the daemon is away the window launches and sends nothing and the line says so; all of it works after the reconnect', () => {
    // Review 2026-10-18: a click marked an app as connecting although
    // sendMessage holds prompts back while the daemon is away, so no
    // task existed and the app stayed "Connecting…" until the 30 min
    // wait lapsed; it also left the prompt in a new chat's composer.
    const {win, posted} = makePage({app: 'connectors'});
    const apps = appsWithAccounts([
      'default',
      {chats: ['#general'], error: ''},
    ]);
    send(win, {type: 'appsStatus', apps, checkedAt: 1});
    const line = el(win, 'meta-apps-status');
    const refresh = el(win, 'meta-apps-refresh');
    const stop = () => accountButton(win, 'default', 'Stop channel');
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    const activeTab = win._testApi.getActiveTabId();
    posted.length = 0;
    // The window opens all the same: it shows what the page knows.
    clickApp(win, 'slack');
    const AWAY = 'Not connected. Try again when the connection is back.';
    stop().click();
    assert.strictEqual(line.textContent, AWAY);
    assert.ok(line.classList.contains('is-error'));
    assert.ok(!refresh.classList.contains('spinning') && !stop().disabled);
    // A Delete that sent nothing folds its question back.
    accountButton(win, 'default', '').click();
    accountButton(win, 'default', 'Delete').click();
    eq(accountRows(win)[0][2], ['Stop channel', 'trash']);
    assert.strictEqual(
      win.document.activeElement,
      accountButton(win, 'default', ''),
    );
    // An Add that launched nothing leaves its form as it is.
    const form = addAccount(win, 'work');
    assert.strictEqual(appWindow(win).querySelector('form'), form);
    assert.strictEqual(form.elements.account.value, 'work');
    assert.ok(!form.querySelector('.sidebar-inline-form-save').disabled);
    assert.strictEqual(accountRows(win).length, 1);
    assert.ok(!appTile(win, 'slack').classList.contains('connecting'));
    eq(posted, []);
    assert.strictEqual(
      win._testApi.getActiveTabId(),
      activeTab,
      'no chat is opened',
    );
    assert.strictEqual(
      el(win, 'task-input').value,
      '',
      'the composer is untouched',
    );
    // The reconnect's reply rewrites the line, also when it finds no
    // tile changed, and Add works.
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'appsStatus', apps, checkedAt: 2});
    assert.strictEqual(line.textContent, '3 of 4 connected');
    assert.ok(!line.classList.contains('is-error'));
    form.querySelector('.sidebar-inline-form-save').click();
    assert.strictEqual(ofType(posted, 'submit').length, 1);
    eq(accountRows(win)[1], [
      'work',
      'A task is connecting this account\u2026',
      [],
    ]);
    // An action under way when the daemon goes away is over for the
    // page: its reply will not come.  The buttons rest, and the line
    // keeps saying what was under way until the reconnect's reply.
    stop().click();
    assert.ok(refresh.classList.contains('spinning') && stop().disabled);
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    assert.ok(!refresh.classList.contains('spinning') && !stop().disabled);
    assert.strictEqual(
      line.textContent,
      'Stopping the task channel of Slack\u2026',
    );
    assert.ok(!line.classList.contains('is-error'));
    // An action the transport still owes another machine holds no row
    // here.
    const owed = {type: 'appAction', action: 'stopChannel', account: 'default'};
    send(win, {
      type: 'daemonStatus',
      connected: true,
      unconfirmed: [{...owed, app: 'slack', machine: 'gpu-box'}],
    });
    assert.ok(!refresh.classList.contains('spinning') && !stop().disabled);
    send(win, {type: 'appsStatus', apps, checkedAt: 3});
    assert.strictEqual(line.textContent, '3 of 4 connected');
    // A failed probe empties the grid; a Slack action the transport
    // still owes it goes out after the next reconnect all the same: the
    // button spins, and Slack's account offers no second one once the
    // grid lists it again, until the action's answer (P258-2).
    send(win, {type: 'appsStatus', apps: [], error: 'probe failed', checkedAt: 4});
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    send(win, {
      type: 'daemonStatus',
      connected: true,
      unconfirmed: [{...owed, app: 'slack'}],
    });
    assert.ok(refresh.classList.contains('spinning'));
    send(win, {type: 'appsStatus', apps, checkedAt: 5});
    clickApp(win, 'slack');
    assert.ok(stop().disabled, 'no second Stop on top of the owed one');
    send(win, {
      type: 'appsStatus',
      apps,
      action: 'stopChannel',
      app: 'slack',
      account: 'default',
    });
    assert.ok(!stop().disabled && !refresh.classList.contains('spinning'));
    send(win, {type: 'appsStatus', apps, checkedAt: 6});
    assert.strictEqual(line.textContent, '3 of 4 connected');
    // What went wrong with an action is its account's still when the
    // connection has dropped and is back.
    const refused = 'PermissionError: the schedule is read-only';
    stop().click();
    send(win, {
      type: 'appsStatus',
      apps,
      action: 'stopChannel',
      app: 'slack',
      account: 'default',
      error: refused,
    });
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'appsStatus', apps, checkedAt: 7});
    assert.strictEqual(line.textContent, refused);
    assert.ok(line.classList.contains('is-error'));
  });

  // W3 audit 2026-12-13: an app action pressed as the socket closes
  // waits in the transport and goes out on the next connection.  The
  // drop freed its row all the same, so a second press sent it twice.
  await test('Connectors: an app action pressed as the connection goes is sent once it is back, its row waiting again until the answer', async () => {
    const sockets = [];
    const {win} = makePage({app: 'connectors', sockets});
    authenticate(sockets[0]);
    await settle();
    const apps = appsWithAccounts([
      'default',
      {chats: ['#general'], error: ''},
    ]);
    const line = el(win, 'meta-apps-status');
    const refresh = el(win, 'meta-apps-refresh');
    const stop = () => accountButton(win, 'default', 'Stop channel');
    const sent = () =>
      sockets
        .flatMap(frames)
        .filter(f => f.type === 'appAction')
        .map(f => [f.action, f.app, f.account]);
    sockets[0].fireMessage({type: 'appsStatus', apps, checkedAt: 1});
    clickApp(win, 'slack');
    sockets[0].readyState = win.WebSocket.CLOSING;
    stop().click();
    eq(sent(), [], 'the action waits in the transport');
    sockets[0].fireClose();
    assert.ok(!stop().disabled, 'the row rests while the daemon is away');
    win.dispatchEvent(new win.Event('focus'));
    sockets[1].fireOpen();
    sockets[1].fireMessage({type: 'auth_ok'});
    assert.ok(
      stop().disabled && refresh.classList.contains('spinning'),
      'BUG - the row offers the action that is on its way again',
    );
    assert.strictEqual(
      line.textContent,
      'Stopping the task channel of Slack\u2026',
    );
    stop().click();
    sockets[1].fireMessage({type: 'pong'});
    eq(sent(), [['stopChannel', 'slack', 'default']], 'sent once');
    // A poll's reply leaves it under way; its own reply ends it.
    sockets[1].fireMessage({type: 'appsStatus', apps, checkedAt: 2});
    assert.ok(stop().disabled);
    sockets[1].fireMessage({
      type: 'appsStatus',
      apps: appsWithAccounts(['default', null]),
      checkedAt: 3,
      action: 'stopChannel',
      app: 'slack',
      account: 'default',
    });
    eq(accountRows(win), [['default', '', ['Use for tasks', 'trash']]]);
    assert.ok(!accountButton(win, 'default', 'Use for tasks').disabled);
    assert.ok(!refresh.classList.contains('spinning'));
  });

  await test("Connectors: the end of an account's task ends its wait and asks for the outcome", () => {
    const {win, posted, intervals} = makePage({app: 'connectors'});
    const apps = appsWithAccounts(['default', null]);
    send(win, {type: 'appsStatus', apps, checkedAt: 1});
    const connecting = name =>
      appTile(win, name).classList.contains('connecting');
    const IDLE = [['default', '', ['Use for tasks', 'trash']]];
    // A set-up that was abandoned: its task ends without a channel.
    clickApp(win, 'slack');
    accountButton(win, 'default', 'Use for tasks').click();
    const setupTab = win._testApi.getActiveTabId();
    clickApp(win, 'matrix');
    addAccount(win);
    const connectTab = win._testApi.getActiveTabId();
    assert.ok(connecting('slack') && connecting('matrix'));
    // Another task's end is not theirs.
    posted.length = 0;
    send(win, {type: 'task_done', tabId: 'another-tab', startTs: 1, endTs: 2});
    eq(ofType(posted, 'getAppsStatus'), []);
    // The set-up task's end asks the daemon at once (the channel is
    // read from the schedule, so the cached probe will do), and the
    // reply offers the set-up again.
    send(win, {type: 'task_stopped', tabId: setupTab, startTs: 1, endTs: 2});
    eq(ofType(posted, 'getAppsStatus'), [{type: 'getAppsStatus'}]);
    send(win, {type: 'appsStatus', apps, checkedAt: 2});
    assert.ok(!connecting('slack'));
    assert.ok(connecting('matrix'), 'the other task is still running');
    clickApp(win, 'slack');
    eq(accountRows(win), IDLE);
    // A connect task's end asks for a new probe: the sign-in changed.
    // The news is Matrix's.  The window of Slack's accounts keeps its
    // rows, and the keyboard in them (review D: every app's wait was
    // part of what the rows were painted from, so they were built
    // anew and the close button took the keyboard).
    const use = accountButton(win, 'default', 'Use for tasks');
    use.focus();
    posted.length = 0;
    send(win, {type: 'task_done', tabId: connectTab, startTs: 1, endTs: 2});
    eq(ofType(posted, 'getAppsStatus'), [{type: 'getAppsStatus', refresh: true}]);
    send(win, {type: 'appsStatus', apps, checkedAt: 3});
    assert.ok(!connecting('matrix'));
    assert.strictEqual(accountButton(win, 'default', 'Use for tasks'), use);
    assert.strictEqual(win.document.activeElement, use);
    // A set-up that never ends stops holding the account after 30 minutes.
    accountButton(win, 'default', 'Use for tasks').click();
    assert.ok(connecting('slack'));
    const realNow = win.Date.now;
    win.Date.now = () => realNow() + 31 * 60000;
    intervals.find(i => i.ms === 30000).cb();
    win.Date.now = realNow;
    send(win, {type: 'appsStatus', apps, checkedAt: 4});
    assert.ok(!connecting('slack'));
    eq(accountRows(win), IDLE);
  });

  await test('Connectors and Schedule show the same jobs: an action in one asks the other again', () => {
    const {win, posted} = makePage({app: 'connectors'});
    send(win, {type: 'appsStatus', apps: appsWithSlack(null), checkedAt: 1});
    const jobs = [job({id: 'gw', name: 'slack gateway'})];
    // A job paused, resumed or removed in Schedule may be an app's
    // channel: Connectors is asked again ...
    posted.length = 0;
    send(win, {type: 'cronJobs', jobs: [], action: 'remove', jobId: 'gw'});
    eq(posted, [{type: 'getAppsStatus'}]);
    // ... not after an action the daemon refused, nor after a poll.
    posted.length = 0;
    send(win, {type: 'cronJobs', jobs, action: 'pause', error: 'no such job'});
    send(win, {type: 'cronJobs', jobs});
    send(win, {type: 'appsStatus', apps: appsWithSlack(null), checkedAt: 2});
    eq(posted, []);
  });

  await test('Connectors: a reply read before the one shown is dropped; the window outlives a reply and goes with its app', () => {
    const {win, posted} = makePage({app: 'connectors'});
    const channel = {chats: ['#general'], error: ''};
    const on = appsWithAccounts(['default', channel]);
    const off = appsWithAccounts(['default', null]);
    const badge = () => appTile(win, 'slack').querySelector('.app-channel-badge');
    const status = (apps, serial, more) =>
      Object.assign({type: 'appsStatus', apps, run: 'run-a', serial}, more);
    const stopped = {action: 'stopChannel', app: 'slack', account: 'default'};
    const disconnected = {
      action: 'disconnect',
      app: 'slack',
      account: 'default',
    };
    const stop = () => accountButton(win, 'default', 'Stop channel').click();
    const disconnect = account => {
      accountButton(win, account, '').click();
      accountButton(win, account, 'Delete').click();
    };
    send(win, status(on, 7));
    clickApp(win, 'slack');
    stop();
    // The daemon numbers its replies in the order it read the apps in.
    // A poll read before the action and delivered after the action's
    // own reply (another lane to a remote machine) is dropped whole:
    // the badge of the stopped channel stays away.
    send(win, status(off, 9, stopped));
    assert.strictEqual(badge(), null);
    posted.length = 0;
    send(win, status(on, 8));
    assert.strictEqual(badge(), null);
    assert.strictEqual(appsStatus(win), '3 of 4 connected');
    // A later reading is shown, and so are the first one of a daemon
    // that started anew, whatever its number, and one without a
    // number (an older daemon's).
    send(win, status(on, 10));
    assert.ok(badge());
    send(win, {type: 'appsStatus', apps: off, run: 'run-b', serial: 1});
    assert.strictEqual(badge(), null);
    send(win, {type: 'appsStatus', apps: on});
    assert.ok(badge());
    send(win, {type: 'appsStatus', apps: off, run: 'run-b', serial: 1});
    assert.strictEqual(badge(), null);

    // The other order: a poll read after the action arrives before the
    // action's own reply.  None of the older reply's apps are painted
    // (the badge the poll found stays), but it still is the action's
    // outcome: the action is over, its error is on the line, the row
    // has its buttons back and Schedule is asked again,
    // once.
    const line = el(win, 'meta-apps-status');
    const refresh = el(win, 'meta-apps-refresh');
    const runB = (apps, serial, more) =>
      Object.assign({type: 'appsStatus', apps, run: 'run-b', serial}, more);
    disconnect('default');
    send(win, runB(on, 3));
    assert.ok(badge());
    assert.strictEqual(line.textContent, 'Disconnecting Slack\u2026');
    posted.length = 0;
    send(
      win,
      runB(appsWithAccounts(), 2, {...disconnected, error: 'no such sign-in'}),
    );
    assert.ok(badge());
    assert.strictEqual(line.textContent, 'no such sign-in');
    assert.ok(line.classList.contains('is-error'));
    assert.ok(!refresh.classList.contains('spinning'));
    assert.ok(!accountButton(win, 'default', 'Delete').disabled);
    eq(posted, [{type: 'getCronJobs'}]);
    // Without an error the line is back at the count of the apps shown:
    // the failure of the action before is told no more once another
    // is sent, also when the poll in between brought no news.
    stop();
    send(win, runB(on, 5));
    posted.length = 0;
    send(win, runB(off, 4, stopped));
    assert.ok(badge());
    assert.strictEqual(line.textContent, '3 of 4 connected');
    assert.ok(!line.classList.contains('is-error'));
    assert.ok(!refresh.classList.contains('spinning'));
    eq(posted, [{type: 'getCronJobs'}]);
    // A daemon whose action raised answers without apps: none are
    // painted, and what was raised is told all the same.
    disconnect('default');
    posted.length = 0;
    const raised = 'PermissionError: the schedule is read-only';
    send(win, {type: 'appsStatus', ...disconnected, error: raised});
    assert.strictEqual(appTiles(win).length, 4);
    assert.strictEqual(line.textContent, raised);
    assert.ok(!refresh.classList.contains('spinning'));
    eq(posted, [{type: 'getCronJobs'}]);
    accountButton(win, 'default', 'Cancel').click();
    // An action that is over while another is under way leaves the
    // line and the spin to that one.
    send(win, runB(appsWithAccounts(['default', channel], ['work', null]), 6));
    stop();
    disconnect('work');
    send(win, runB(off, 5, stopped));
    assert.strictEqual(line.textContent, 'Disconnecting Slack (work)\u2026');
    assert.ok(refresh.classList.contains('spinning'));
    assert.ok(!accountButton(win, 'default', 'Stop channel').disabled);
    assert.ok(accountButton(win, 'work', 'Delete').disabled);
    send(win, runB(on, 7, {...disconnected, account: 'work'}));
    assert.ok(!refresh.classList.contains('spinning'));
    posted.length = 0;

    // The window outlives a reply.  One that leaves its app as it was
    // leaves its rows alone, with the question a row asks ...
    accountButton(win, 'default', '').click();
    const row = appWindow(win).querySelector('.app-account');
    send(win, runB(on, 8));
    assert.strictEqual(appWindow(win).querySelector('.app-account'), row);
    eq(accountRows(win)[0][2], ['Stop channel', 'Delete', 'Cancel']);
    // ... one that changes its app paints them anew, the question
    // asked again where the keyboard was ...
    send(win, runB(off, 9));
    assert.notStrictEqual(appWindow(win).querySelector('.app-account'), row);
    eq(accountRows(win)[0][2], ['Use for tasks', 'Delete', 'Cancel']);
    assert.strictEqual(
      win.document.activeElement,
      accountButton(win, 'default', 'Cancel'),
    );
    // ... and one that changes another app builds the tiles anew
    // around the window, which keeps its place after its app's tile
    // and the focus it holds.
    const signedOut = off.map(a =>
      a.name === 'gmail' ? {...a, authenticated: false, accounts: []} : a,
    );
    send(win, runB(signedOut, 10));
    eq(
      Array.from(
        el(win, 'meta-apps-list').children,
        li => li.dataset.app || li.className,
      ),
      ['brave', 'slack', 'app-accounts', 'gmail', 'matrix'],
    );
    assert.ok(appTile(win, 'slack').classList.contains('is-open'));
    assert.strictEqual(
      win.document.activeElement,
      accountButton(win, 'default', 'Cancel'),
    );
    // A tile built in place of the one with the focus takes it over.
    tabTo(win, appTile(win, 'gmail').firstChild);
    send(win, runB(off, 11));
    assert.strictEqual(
      win.document.activeElement,
      appTile(win, 'gmail').firstChild,
    );
    // The window of an app the reply does not name goes with its tile.
    send(
      win,
      runB(
        off.filter(a => a.name !== 'slack'),
        12,
      ),
    );
    assert.strictEqual(appWindow(win), null);
    assert.strictEqual(el(win, 'meta-apps-list').style.minHeight, '');
    eq(posted, []);
  });

  await test("Connectors: an older daemon's refusal of an app action ends it and says what to do", () => {
    const {win} = makePage({app: 'connectors'});
    send(win, {type: 'appsStatus', apps: appsWithSlack(null)});
    const line = el(win, 'meta-apps-status');
    const refresh = el(win, 'meta-apps-refresh');
    // The refusal answers an action under way: with none (the action
    // is over for the page, another machine being shown by now) it
    // tells nothing.
    send(win, {type: 'error', text: 'Unknown command: appAction'});
    assert.strictEqual(line.textContent, '3 of 4 connected');
    assert.ok(!line.classList.contains('is-error'));
    clickApp(win, 'slack');
    accountButton(win, 'default', '').click();
    accountButton(win, 'default', 'Delete').click();
    // A daemon updated on disk and not yet restarted serves this page
    // and does not know the command: it sends an error and no
    // `appsStatus`.  Another error is not the action's answer.
    send(win, {type: 'error', text: 'Unknown command: saveProject'});
    assert.strictEqual(line.textContent, 'Disconnecting Slack\u2026');
    assert.ok(refresh.classList.contains('spinning'));
    send(win, {type: 'error', text: 'Unknown command: appAction'});
    assert.strictEqual(
      line.textContent,
      'This server runs an older version, without connector actions. Restart it to finish the update.',
    );
    assert.ok(line.classList.contains('is-error'));
    assert.ok(!refresh.classList.contains('spinning'));
    assert.ok(!accountButton(win, 'default', 'Delete').disabled);
  });

  await test('refresh buttons re-request; the connectors one spins until the reply', () => {
    const {win, posted} = makePage({app: 'schedule'});
    posted.length = 0;
    el(win, 'meta-schedule-refresh').click();
    eq(posted, [{type: 'getCronJobs'}]);
    showApp(win, 'connectors');
    posted.length = 0;
    const btn = el(win, 'meta-apps-refresh');
    btn.click();
    eq(posted, [
      {type: 'getCronJobs'},
      {type: 'getMachines'},
      {type: 'getAppsStatus', refresh: true},
      {type: 'getSkills'},
      {type: 'getPackages', kind: 'extension'},
      {type: 'getPackages', kind: 'plugin'},
      {type: 'getSpendReport'},
      {type: 'getRecommendations'},
    ]);
    assert.ok(btn.disabled && btn.classList.contains('spinning'));
    showApp(win, 'spend');
    posted.length = 0;
    el(win, 'meta-spend-refresh').click();
    eq(posted, [{type: 'getSpendReport'}]);
    showApp(win, 'connectors');
    assert.ok(btn.disabled && btn.classList.contains('spinning'));
    send(win, {type: 'daemonStatus', connected: false});
    // While disconnected a click neither sends (nothing would answer)
    // nor spins.
    posted.length = 0;
    btn.click();
    eq(posted, []);
    assert.ok(!btn.disabled);
    send(win, {type: 'daemonStatus', connected: true});
    btn.click();
    assert.ok(btn.disabled && btn.classList.contains('spinning'));
    // The registry of the header's drop-down is no answer to the probe.
    send(win, {type: 'machines', machines: [], checkedAt: 1});
    assert.ok(btn.disabled, 'a machines reply does not stop the spin');
    // Nor does the cached reply of the reconnect's poll (P258-3): the
    // reply that repeats `refresh` does.
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1, refresh: false});
    assert.ok(btn.disabled && btn.classList.contains('spinning'));
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 2, refresh: true});
    assert.ok(!btn.disabled && !btn.classList.contains('spinning'));
    // An older daemon repeats no `refresh`: its reply ends the wait.
    btn.click();
    assert.ok(btn.disabled);
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 3});
    assert.ok(!btn.disabled && !btn.classList.contains('spinning'));
    // A dropped connection never answers: the button recovers.
    btn.click();
    send(win, {type: 'daemonStatus', connected: false});
    assert.ok(!btn.disabled && !btn.classList.contains('spinning'));
    // One re-probe is in flight at a time (P258-3): the poll of an
    // Add account wait asks for one while the button's is unanswered,
    // and it is sent at that reply, whose answer does not end the wait.
    const page = makePage();
    const apps = appsWithAccounts(['default', null]);
    send(page.win, {type: 'appsStatus', apps, checkedAt: 1});
    clickApp(page.win, 'matrix');
    addAccount(page.win);
    const pageBtn = el(page.win, 'meta-apps-refresh');
    pageBtn.click();
    page.posted.length = 0;
    page.intervals.find(i => i.ms === 30000).cb();
    eq(ofType(page.posted, 'getAppsStatus'), [{type: 'getAppsStatus'}]);
    page.posted.length = 0;
    send(page.win, {type: 'appsStatus', apps, checkedAt: 2, refresh: true});
    eq(ofType(page.posted, 'getAppsStatus'), [{type: 'getAppsStatus', refresh: true}]);
    assert.ok(pageBtn.disabled && pageBtn.classList.contains('spinning'));
    send(page.win, {type: 'appsStatus', apps, checkedAt: 3, refresh: false});
    assert.ok(pageBtn.disabled, 'the cached poll answers neither');
    page.posted.length = 0;
    send(page.win, {type: 'appsStatus', apps, checkedAt: 4, refresh: true});
    eq(ofType(page.posted, 'getAppsStatus'), []);
    assert.ok(!pageBtn.disabled && !pageBtn.classList.contains('spinning'));
  });

  await test('Machines: a relabel refetches the CHATS rows once page one has landed, not while it is in flight', () => {
    const {win, posted} = makePage();
    const requests = () => posted.filter(m => m.type === 'getHistory');
    // The page's own page-one request is in flight: the `machines`
    // reply of the `ready` fan-out relabels without a new request
    // (one would throw the reply in flight away); the reply renders
    // the rows with the labels known by then.
    const first = requests();
    assert.strictEqual(first.length, 1, 'page one requested at boot');
    posted.length = 0;
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    eq(requests(), [], 'no refetch while page one is in flight');
    send(win, {
      type: 'history',
      sessions: [],
      offset: 0,
      generation: first[0].generation,
      machineLabels: {},
    });
    // Page one landed: a label the page did not know refetches the
    // rows, whose machine chips carry the labels.  The registry has
    // the row of this machine, as every list the daemon sends its
    // owner has.
    posted.length = 0;
    send(win, {
      type: 'machines',
      machines: [
        MACHINES[0],
        Object.assign({}, MACHINES[2], {label: 'office-mac'}),
      ],
      checkedAt: 2,
    });
    assert.strictEqual(requests().length, 1, 'one refetch');
    assert.strictEqual(requests()[0].offset, 0);
  });

  await test('the apps and Recommendations are requested once per connection: a repeated connected status asks nothing more', () => {
    // Review 2026-10-18: a password-protected transport announces
    // `daemonStatus connected` on `auth_required` (to reveal the page)
    // and again on `auth_ok`; each announcement requested every
    // subpanel, so a password-required startup asked twice.
    const {win, posted} = makePage();
    const panelPosts = () =>
      posted.filter(m => PANEL_COMMANDS.includes(m.type));
    send(win, {type: 'daemonStatus', connected: true});
    assert.strictEqual(
      panelPosts().length,
      PANEL_COMMANDS.length,
      'one request each on the first announcement',
    );
    send(win, {type: 'daemonStatus', connected: true});
    assert.strictEqual(
      panelPosts().length,
      PANEL_COMMANDS.length,
      'REGRESSION: the auth_ok announcement asked for every subpanel again',
    );
    // An outage and the reconnect still refresh them.
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    send(win, {type: 'daemonStatus', connected: true});
    assert.strictEqual(
      panelPosts().length,
      2 * PANEL_COMMANDS.length,
      'the reconnect asks once',
    );
    eq(types(panelPosts()), PANEL_COMMANDS.concat(PANEL_COMMANDS));
  });

  await test('Spend: an empty history draws the all-time line and a blank 98-day grid', () => {
    const {win, intervals} = makePage({app: 'spend'});
    send(win, {
      type: 'spendReport',
      total: 'bogus',
      days: 'bogus',
      totalByModel: 'bogus',
    });
    assert.strictEqual(
      intervals.filter(i => i.ms === 30000).length,
      1,
      'poll started',
    );
    assert.strictEqual(
      el(win, 'meta-spend-status').textContent,
      'No spend recorded yet. Run a task and its cost shows here.',
    );
    assert.strictEqual(
      win.document.querySelector('.spend-total').textContent,
      'All time \u00b7 $0.00 \u00b7 0 tok \u00b7 0 tasks',
    );
    const dated = cells(win).filter(c => c.dataset.spendDate);
    assert.strictEqual(dated.length, 98);
    assert.strictEqual(dated[97].dataset.spendDate, dayKey(0));
    assert.strictEqual(dated[0].dataset.spendDate, dayKey(97));
    assert.ok(
      !dated.some(c => /\bl[1-4]\b/.test(c.className)),
      'no shaded cell',
    );
    assert.strictEqual(
      win.document.querySelector('.spend-models'),
      null,
      'no model bars',
    );
    // Every column is a Monday-first week: the first one is padded
    // with blanks up to the first day's weekday.
    const cols = Array.from(win.document.querySelectorAll('.spend-col'));
    const [y, m, d] = dayKey(97).split('-').map(Number);
    const offset = (new Date(y, m - 1, d).getDay() + 6) % 7;
    assert.strictEqual(
      cols[0].querySelectorAll('.spend-cell.blank').length,
      offset,
    );
    for (const col of cols.slice(0, -1))
      assert.strictEqual(col.children.length, 7);
    assert.strictEqual(cols.length, Math.ceil((offset + 98) / 7));
    // Hovering a blank cell or the grid itself shows nothing.
    hover(win, win.document.querySelector('.spend-grid'));
    assert.strictEqual(tipText(win), null);
    hover(win, dated[0]);
    eq(tipText(win), [dayLabel(dayKey(97)) + ' \u00b7 no usage']);
    // The first day, 97 days before the frozen NOW, is a Friday or a
    // Saturday in every time zone: the first column starts with a blank.
    hover(win, cols[0].firstElementChild);
    assert.strictEqual(tipText(win), null);
  });

  await test('Spend: the tooltip sits above the cell, below it near the top, and never over it when it can help', () => {
    const {win} = makePage({app: 'spend'});
    send(win, spendReport());
    const graph = el(win, 'meta-spend-graph');
    const tip = graph.querySelector('.spend-tip');
    const cell = cellOf(win, dayKey(0));
    // jsdom has no layout: the graph is 200 x 180, the tooltip 120 x 90.
    graph.getBoundingClientRect = () => ({
      left: 0,
      top: 0,
      right: 200,
      bottom: 180,
      width: 200,
      height: 180,
    });
    Object.defineProperty(tip, 'offsetWidth', {configurable: true, value: 120});
    Object.defineProperty(tip, 'offsetHeight', {configurable: true, value: 90});
    const cellAt = top => {
      cell.getBoundingClientRect = () => ({
        left: 100,
        top,
        right: 111,
        bottom: top + 11,
        width: 11,
        height: 11,
      });
      hover(win, cell);
      return tip.style.top;
    };
    // Room above: 6px over the cell, centered on it.
    assert.strictEqual(cellAt(120), 120 - 90 - 6 + 'px');
    assert.strictEqual(tip.style.left, 100 + 11 / 2 - 60 + 'px');
    // A cell in the top rows: below it instead.
    assert.strictEqual(cellAt(10), 10 + 11 + 6 + 'px');
    // Neither side has room inside the graph: above (clamped to the
    // graph's top) ends 2px short of the cell, below (clamped to the
    // bottom) would cover it, so above wins.
    assert.strictEqual(cellAt(92), '0px');
    // ...and below wins when it is the side that leaves the cell visible.
    assert.strictEqual(cellAt(78), 180 - 90 + 'px');
    // Both sides cover the cell: the one covering less of it wins.
    assert.strictEqual(cellAt(88), '0px', 'above covers 2px, below covers 9px');
    assert.strictEqual(
      cellAt(82),
      180 - 90 + 'px',
      'above covers 8px, below covers 3px',
    );
  });

  await test('Spend: the heatmap reaches back to the oldest day, shaded by cost, with model bars', () => {
    const {win} = makePage({app: 'spend'});
    const report = spendReport();
    send(win, report);
    assert.strictEqual(el(win, 'meta-spend-status').textContent, '');
    assert.strictEqual(
      win.document.querySelector('.spend-total').textContent,
      'All time \u00b7 $2.04K \u00b7 1.23M tok \u00b7 6 tasks',
    );
    const dated = cells(win).filter(c => c.dataset.spendDate);
    assert.strictEqual(
      dated.length,
      201,
      '200 days back to the oldest day, plus today',
    );
    assert.strictEqual(dated[0].dataset.spendDate, dayKey(200));
    // Levels: the dearest day is l4, a day with a task but no cost l1,
    // today's $37.92 of a $2000 max is l1 too, and days without tasks
    // have no level.
    assert.ok(cellOf(win, dayKey(1)).classList.contains('l4'));
    assert.ok(cellOf(win, dayKey(200)).classList.contains('l1'));
    assert.ok(cellOf(win, dayKey(0)).classList.contains('l1'));
    assert.strictEqual(cellOf(win, dayKey(2)).className, 'spend-cell');
    // Model bars: dearest first, width = share of the total (2% floor
    // for a model with any cost, none for a free one), shaded against
    // the dearest model, value abbreviated.
    const rows = Array.from(win.document.querySelectorAll('.spend-model-row'));
    eq(
      rows.map(r => r.dataset.spendModel),
      ['claude-fable-5', 'gpt-6-astra', 'unknown'],
    );
    eq(
      rows.map(r => r.querySelector('.spend-model-value').textContent),
      ['$2.00K', '$37.92', '$0.00'],
    );
    const bars = rows.map(r => r.querySelector('.spend-model-bar'));
    assert.ok(bars[0].classList.contains('l4'));
    assert.ok(bars[1].classList.contains('l1'));
    assert.ok(bars[2].classList.contains('l1'));
    assert.strictEqual(bars[0].style.width, (2000 / 2037.92) * 100 + '%');
    assert.strictEqual(bars[1].style.width, '2%');
    assert.strictEqual(bars[2].style.width, '0%');

    // Tooltips: a day lists its totals then its models with their
    // share of the day; a free day's models have no share; a model bar
    // shows its all-time sum and share of the total.
    hover(win, cellOf(win, dayKey(1)));
    eq(tipText(win), [
      dayLabel(dayKey(1)) + ' \u00b7 $2.00K \u00b7 1.00M tok \u00b7 4 tasks',
      'claude-fable-5 \u00b7 $1.50K \u00b7 900K tok \u00b7 3 tasks \u00b7 75%',
      'gpt-6-astra \u00b7 $500.00 \u00b7 100K tok \u00b7 1 task \u00b7 25%',
    ]);
    hover(win, cellOf(win, dayKey(200)));
    eq(tipText(win), [
      dayLabel(dayKey(200)) + ' \u00b7 $0.00 \u00b7 12 tok \u00b7 1 task',
      'unknown \u00b7 $0.00 \u00b7 12 tok \u00b7 1 task',
    ]);
    // A day the reply has no model breakdown for lists only its totals.
    hover(win, cellOf(win, dayKey(0)));
    eq(tipText(win), [
      dayLabel(dayKey(0)) + ' \u00b7 $37.92 \u00b7 235K tok \u00b7 1 task',
    ]);
    hover(win, rows[1].querySelector('.spend-model-name'));
    eq(tipText(win), [
      'gpt-6-astra \u00b7 $37.92 \u00b7 235K tok \u00b7 1 task \u00b7 2%',
    ]);
    hover(win, rows[2].querySelector('.spend-model-name'));
    eq(tipText(win), [
      'unknown \u00b7 $0.00 \u00b7 12 tok \u00b7 1 task \u00b7 0%',
    ]);
    el(win, 'meta-spend-graph').dispatchEvent(new win.MouseEvent('mouseleave'));
    assert.strictEqual(tipText(win), null);

    // Pagers scroll the viewport (56px steps at jsdom's zero width);
    // the scroll offset from the right edge survives a redraw.
    const viewport = win.document.querySelector('.spend-viewport');
    assert.strictEqual(viewport.scrollLeft, 0);
    win.document.querySelector('.spend-nav.right').click();
    assert.strictEqual(viewport.scrollLeft, 56);
    win.document.querySelector('.spend-nav.left').click();
    assert.strictEqual(viewport.scrollLeft, 0);
    win.document.querySelector('.spend-grid').click();
    assert.strictEqual(viewport.scrollLeft, 0);
    // Scrolled off the left end, the left pager shows; the right one
    // hides at the right end (which is everywhere at jsdom's zero width).
    viewport.scrollLeft = 30;
    viewport.dispatchEvent(new win.Event('scroll'));
    const hidden = dir =>
      win.document
        .querySelector('.spend-nav.' + dir)
        .classList.contains('nav-hidden');
    assert.ok(!hidden('left') && hidden('right'));
    viewport.scrollLeft = 0;
    viewport.dispatchEvent(new win.Event('scroll'));
    assert.ok(hidden('left') && hidden('right'));
    send(win, report);
    assert.strictEqual(
      win.document.querySelectorAll('.spend-total').length,
      1,
      'redrawn, not appended',
    );
  });

  await test('Spend: a wider panel redraws with more week columns; a narrower one keeps the view', () => {
    const {win, observers} = makePage({app: 'spend'});
    const graph = el(win, 'meta-spend-graph');
    const resize = observers.find(o => o.target === graph);
    assert.ok(resize, 'the graph is observed');
    resize.fn();
    assert.strictEqual(
      win.document.querySelector('.spend-grid'),
      null,
      'nothing drawn yet',
    );
    send(win, spendReport());
    const columns = () => win.document.querySelectorAll('.spend-col').length;
    const before = columns();
    resize.fn();
    assert.strictEqual(columns(), before, 'zero width: same grid');
    // jsdom lays nothing out: the heatmap's viewport (a redraw makes a
    // new one) reports the width set here.  The columns follow THAT
    // width, not the graph's, which is wider by its padding (review
    // 2026-11-08, W2): a graph 4px wider than its viewport fits no
    // more columns than the viewport does.
    let viewportWidth = 0;
    Object.defineProperty(win.HTMLElement.prototype, 'clientWidth', {
      configurable: true,
      get() {
        if (this.classList.contains('spend-viewport')) return viewportWidth;
        return this === graph ? viewportWidth + 4 : 0;
      },
    });
    // 1000px fits 71 columns of 11px cells with 3px gaps: the grid
    // grows to fill them (the oldest day is only 29 weeks back).
    viewportWidth = 1000;
    resize.fn();
    assert.strictEqual(columns(), 71);
    const dated = cells(win).filter(c => c.dataset.spendDate);
    assert.strictEqual(dated[dated.length - 1].dataset.spendDate, dayKey(0));
    assert.ok(dated.length >= 71 * 7 - 6 && dated.length <= 71 * 7);
    viewportWidth = 0;
    resize.fn();
    assert.strictEqual(columns(), 71, 'narrower: no redraw');
    // A 1003px viewport fits 71 columns (72 need 1005px); the graph
    // around it, 1007px, would fit 72.
    viewportWidth = 1003;
    resize.fn();
    assert.strictEqual(columns(), 71, 'BUG - a column the viewport cannot fit was drawn');
  });

  await test('Spend: a daemon day ahead of the viewer (another time zone) ends the grid', () => {
    const {win} = makePage({app: 'spend'});
    const report = spendReport();
    report.days.push(sum({date: dayKey(-1), cost: 1, tokens: 1, tasks: 1}));
    send(win, report);
    const dated = cells(win).filter(c => c.dataset.spendDate);
    assert.strictEqual(dated[dated.length - 1].dataset.spendDate, dayKey(-1));
    assert.strictEqual(dated[0].dataset.spendDate, dayKey(200));
    assert.strictEqual(dated.length, 202);
    assert.ok(cellOf(win, dayKey(-1)).classList.contains('l1'));
    // The last column still ends on that day: Monday-first columns of
    // seven, the last one cut after it.
    const cols = Array.from(win.document.querySelectorAll('.spend-col'));
    const [y, m, d] = dayKey(-1).split('-').map(Number);
    const weekday = (new Date(y, m - 1, d).getDay() + 6) % 7;
    assert.strictEqual(cols[cols.length - 1].children.length, weekday + 1);
  });

  await test('Spend: the grid reaches back at most three years, however old the history', () => {
    const {win} = makePage({app: 'spend'});
    const report = spendReport();
    report.days.unshift(
      sum({date: '2009-02-13', cost: 0, tokens: 0, tasks: 2}),
    );
    send(win, report);
    const dated = cells(win).filter(c => c.dataset.spendDate);
    assert.strictEqual(dated.length, 3 * 366);
    assert.strictEqual(dated[0].dataset.spendDate, dayKey(3 * 366 - 1));
    assert.strictEqual(dated[dated.length - 1].dataset.spendDate, dayKey(0));
  });

  await test('Spend: a history that cost nothing still shows its day and its model', () => {
    const {win} = makePage({app: 'spend'});
    send(win, {
      type: 'spendReport',
      total: sum({cost: 0, tokens: 5, tasks: 1}),
      days: [sum({date: dayKey(0), cost: 0, tokens: 5, tasks: 1})],
      totalByModel: [sum({model: 'unknown', cost: 0, tokens: 5, tasks: 1})],
      daysByModel: {},
    });
    assert.strictEqual(el(win, 'meta-spend-status').textContent, '');
    // Nothing cost anything: the recorded day and the model still show.
    assert.ok(cellOf(win, dayKey(0)).classList.contains('l1'));
    const bar = win.document.querySelector('.spend-model-bar');
    assert.ok(bar.classList.contains('l1'));
    assert.strictEqual(bar.style.width, '0%');
    hover(win, win.document.querySelector('.spend-model-row'));
    eq(tipText(win), ['unknown \u00b7 $0.00 \u00b7 5 tok \u00b7 1 task']);
  });

  await test('adding an account to an app submits a connect task in a new tab', () => {
    const {win, posted, intervals} = makePage({desktop: false});
    const inp = el(win, 'task-input');
    inp.value = 'my draft';
    inp.dispatchEvent(new win.Event('input', {bubbles: true}));
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    const firstTab = win._testApi.getActiveTabId();
    eq(
      chatTabs(win).map(t => t.id),
      [firstTab],
    );
    showApp(win, 'connectors');
    assert.ok(el(win, 'meta-panel').classList.contains('open'));
    posted.length = 0;
    clickApp(win, 'slack');
    addAccount(win);
    const submit = posted.find(m => m.type === 'submit');
    assert.ok(submit, 'a submit must be posted');
    assert.ok(
      submit.prompt.startsWith(
        'Connect my Slack app: authenticate the "slack" third-party agent (run_agent with agent "slack").',
      ),
      submit.prompt,
    );
    assert.match(submit.prompt, /OAuth consent or device-code flow/);
    // The page opens in the user's own browser; in their Chrome the
    // agent completes it, so the user enters only a password or code.
    assert.match(submit.prompt, /open the sign-in page in my own browser/);
    assert.match(submit.prompt, /complete it yourself with use_my_chrome/);
    assert.match(submit.prompt, /never ask me to click what you can click/);
    // The codes not to type are the user's; the device code a tool
    // hands out is the agent's to enter (review 2026-11-29: "never
    // type a code" contradicted the tool's "enter the code").
    assert.match(
      submit.prompt,
      /Never type my password or a code that only I receive \(by SMS, by email, from an authenticator\)/,
    );
    assert.match(
      submit.prompt,
      /A device code that an authentication tool gives you for the sign-in page is not mine: enter it yourself/,
    );
    assert.doesNotMatch(submit.prompt, /Browser tab/);
    assert.match(submit.prompt, /Never ask for my password in chat/);
    assert.match(submit.prompt, /Never retry a failed sign-in in a loop/);
    assert.match(submit.prompt, /solve or bypass a CAPTCHA/);
    // The task runs in a fresh chat.  The connect prompt replaces the
    // composer text, so the draft stays with the chat left behind,
    // which therefore stays open (an idle chat without a draft would
    // be retired); switching back shows the draft again.
    const connectTab = win._testApi.getActiveTabId();
    assert.notStrictEqual(connectTab, firstTab, 'a new chat is on screen');
    assert.ok(
      !el(win, 'meta-panel').classList.contains('open'),
      'the drawer closed over it',
    );
    assert.strictEqual(
      submit.tabId,
      connectTab,
      'the submit names the new chat',
    );
    eq(
      chatTabs(win).map(t => t.id),
      [firstTab, connectTab],
    );
    assert.ok(
      !posted.some(m => m.type === 'closeTab' && m.tabId === firstTab),
      'the chat holding the draft is kept',
    );
    assert.ok(
      !el(win, 'meta-panel').classList.contains('open'),
      'drawer closed',
    );
    win._testApi.switchToTab(firstTab);
    assert.strictEqual(inp.value, 'my draft', 'the draft survives');
    win._testApi.switchToTab(connectTab);

    // While Slack waits for its connect task, every poll re-probes;
    // once a reply shows it connected, polls use the cache again.
    send(win, {type: 'cronJobs', jobs: []});
    const poll = intervals.find(i => i.ms === 30000);
    posted.length = 0;
    poll.cb();
    eq(
      posted.filter(m => m.type === 'getAppsStatus'),
      [{type: 'getAppsStatus', refresh: true}],
    );
    const connected = APPS.map(a =>
      a.name === 'slack' ? Object.assign({}, a, {authenticated: true}) : a,
    );
    send(win, {type: 'appsStatus', apps: connected, checkedAt: 1});
    posted.length = 0;
    poll.cb();
    eq(
      posted.filter(m => m.type === 'getAppsStatus'),
      [{type: 'getAppsStatus'}],
    );

    // A connect task that never completes stops forcing re-probes
    // after 30 minutes.
    showApp(win, 'connectors');
    clickApp(win, 'matrix');
    addAccount(win);
    const realNow = win.Date.now;
    win.Date.now = () => realNow() + 31 * 60000;
    posted.length = 0;
    poll.cb();
    win.Date.now = realNow;
    eq(
      posted.filter(m => m.type === 'getAppsStatus'),
      [{type: 'getAppsStatus'}],
    );
  });

  await test('Recommendations: visible from the start; without a task the section says that there is none yet; with tasks it shows their rows and nothing else', () => {
    const {win} = makePage();
    const section = el(win, 'meta-recommendations');
    const empty = el(win, 'meta-recommendations-empty');
    // What the body shows between its two step buttons: the list of
    // the cards or a line in its place.  (The two buttons of the card
    // on show, which follow the list, are shown with it by the
    // stylesheet.)
    const shown = () =>
      Array.from(el(win, 'meta-recommendations-body').children)
        .filter(child => child.id && !child.hidden)
        .filter(child => child.textContent)
        .map(child => child.id);
    assert.ok(!section.hidden, 'visible before the first reply');
    assert.ok(!section.classList.contains('collapsed'));
    eq(shown(), []);
    send(win, {type: 'recommendations', generatedAt: 0, tasks: []});
    assert.ok(!section.hidden, 'the section stays on show without a task');
    eq(shown(), ['meta-recommendations-empty']);
    assert.strictEqual(recommendationRows(win).length, 0);
    // The line names the command that suggests tasks now: activating
    // it puts the command in the message box.
    const cmd = empty.querySelector('.meta-example-cmd');
    cmd.click();
    assert.strictEqual(el(win, 'task-input').value, '/recommendations now');
    for (const btn of section.querySelectorAll('.recommendation-step'))
      assert.ok(btn.disabled, 'nothing to step to');
    // A malformed reply (no list, blank entries) has no task either.
    send(win, {type: 'recommendations', tasks: 'bogus'});
    eq(shown(), ['meta-recommendations-empty']);
    send(win, {
      type: 'recommendations',
      generatedAt: 1,
      tasks: ['', '  ', null],
    });
    eq(shown(), ['meta-recommendations-empty']);
    // A reply that failed says why, in place of that line.
    send(win, {type: 'recommendations', tasks: FIVE_TASKS, error: 'offline'});
    eq(shown(), ['meta-recommendations-status']);
    assert.strictEqual(
      el(win, 'meta-recommendations-status').textContent,
      'offline',
    );
    assert.strictEqual(recommendationRows(win).length, 0);

    // A sentence the reply lists twice, the blanks around it aside, is
    // one task.
    send(win, {
      type: 'recommendations',
      generatedAt: iso(-23),
      tasks: [' ' + FIVE_TASKS[0] + ' ', ...FIVE_TASKS.slice(1), FIVE_TASKS[0]],
    });
    eq(shown(), ['meta-recommendations-list']);
    eq(
      recommendationRows(win).map(r => r.dataset.task),
      FIVE_TASKS,
    );
    // A reply with other tasks changes the card's rows and folds
    // nothing.
    send(win, {type: 'recommendations', tasks: FIVE_TASKS.slice(1)});
    assert.ok(!section.hidden && !section.classList.contains('collapsed'));
    eq(
      recommendationRows(win).map(r => r.dataset.task),
      FIVE_TASKS.slice(1),
    );
    send(win, {type: 'recommendations', tasks: FIVE_TASKS});
    assert.ok(!section.hidden && !section.classList.contains('collapsed'));
    // The section has no title row: it holds its body, the cards
    // between the two step buttons, after the two lines that stand in
    // their place while there is none: no position counter, no refresh
    // button.  The search row of the list of all the tasks and the
    // line under it come first, the row hidden and the line empty
    // while the section is the card.  The button that folds the card
    // is in the body, in the group that follows the list.
    const body = el(win, 'meta-recommendations-body');
    assert.strictEqual(
      section.querySelector('.meta-section-hdr, .sidebar-hdr'),
      null,
    );
    eq(
      Array.from(section.children, child => child.id || child.className),
      [
        'meta-section-top',
        'meta-recommendations-none',
        'meta-recommendations-body',
      ],
    );
    const searchRow = section.firstElementChild;
    assert.ok(searchRow.hidden);
    eq(
      Array.from(searchRow.children, child => child.id),
      ['meta-recommendations-search'],
    );
    assert.strictEqual(el(win, 'meta-recommendations-none').textContent, '');
    eq(
      Array.from(
        body.children,
        child => child.id || child.dataset.step || child.className,
      ),
      [
        '-1',
        'meta-recommendations-status',
        'meta-recommendations-empty',
        'meta-recommendations-list',
        'recommendation-tools',
        '1',
      ],
    );
    eq(
      Array.from(section.querySelectorAll('button'), btn =>
        btn.getAttribute('aria-label'),
      ),
      [
        'Clear search',
        'Previous recommendation',
        'Collapse the recommendation',
        'Next recommendation',
      ],
    );
    eq(
      Array.from(
        body.querySelector('.recommendation-tools').children,
        child => child.className,
      ),
      ['meta-section-toggle'],
    );
    // A row is a card: the icon and the name of its task's kind, the
    // arrow that says what a press does, and the sentence.  The two
    // drawings say nothing to a screen reader.
    const rows = recommendationRows(win);
    eq(
      rows.map(r => r.dataset.task),
      FIVE_TASKS,
    );
    eq(
      rows.map(r => r.textContent),
      ['Bug fix', 'Build', 'Operations', 'Review', 'Writing'].map(
        (kind, at) => kind + FIVE_TASKS[at],
      ),
    );
    for (const row of rows) {
      assert.strictEqual(row.tabIndex, 0);
      assert.strictEqual(row.dataset.tooltip, 'Open a new chat with this task');
      eq(
        Array.from(row.children, part => [
          part.getAttribute('class'),
          part.getAttribute('aria-hidden'),
        ]),
        [
          ['recommendation-icon', 'true'],
          ['recommendation-kind', null],
          ['recommendation-go', 'true'],
          ['sidebar-panel-name', null],
        ],
      );
      assert.ok(row.querySelector('.recommendation-icon > svg'));
    }
    // A reply without a time shows the rows too.
    send(win, {type: 'recommendations', tasks: FIVE_TASKS.slice(0, 2)});
    assert.strictEqual(recommendationRows(win).length, 2);
    eq(shown(), ['meta-recommendations-list']);
    // A later empty reply clears the rows again: the section stays
    // open and says that there is no task.
    send(win, {type: 'recommendations', generatedAt: 0, tasks: []});
    assert.strictEqual(recommendationRows(win).length, 0);
    assert.ok(!section.hidden);
    eq(shown(), ['meta-recommendations-empty']);
    assert.ok(!section.classList.contains('collapsed'));
  });

  await test('Recommendations: a card names the kind of its task, told by the verb the sentence opens with', () => {
    const {win} = makePage();
    // The sentence, its kind and the name the card shows for it.
    const kinds = [
      ['Fix the flaky upload test', 'fix', 'Bug fix'],
      ['Verify that the backup ran last night', 'check', 'Review'],
      ['Find out why the daemon restarts at noon', 'research', 'Research'],
      ['Compare the cost of the two models', 'analysis', 'Analysis'],
      ['Draft the release notes of version 2', 'write', 'Writing'],
      ['Reply to the review of the parser change', 'message', 'Message'],
      ['Block an hour for the design review', 'plan', 'Planning'],
      ['Archive the logs of last month', 'housekeeping', 'Housekeeping'],
      ['Rerun the nightly benchmark', 'ops', 'Operations'],
      ['Turn the weekly report into a dashboard', 'build', 'Build'],
      // The verb counts whatever its case, and as a whole word only.
      ['FIX the build of the docs', 'fix', 'Bug fix'],
      ['Fixtures of the parser tests are out of date', 'idea', 'Idea'],
      // A sentence that names a calendar is a plan, unless it opens
      // with the verb of a kind that comes before.
      ['Put the design review on my calendar', 'plan', 'Planning'],
      ['Check my calendar for clashes on Friday', 'check', 'Review'],
      // Any other sentence is an idea.
      ['Three chats this week asked the same question', 'idea', 'Idea'],
    ];
    send(win, {type: 'recommendations', tasks: kinds.map(([task]) => task)});
    const rows = recommendationRows(win);
    eq(
      rows.map(row => [
        row.dataset.task,
        row.dataset.kind,
        row.querySelector('.recommendation-kind').textContent,
      ]),
      kinds,
    );
    // Each kind has a drawing of its own.
    const drawings = new Map(
      rows.map(row => [
        row.querySelector('.recommendation-icon svg').innerHTML,
        row.dataset.kind,
      ]),
    );
    eq(
      [...drawings.values()].sort(),
      [...new Set(kinds.map(([, kind]) => kind))].sort(),
    );
  });

  await test('activating a recommendation opens a new chat with the task in the composer, unsent', () => {
    const {win, posted, tick} = makePage();
    const inp = el(win, 'task-input');
    inp.value = 'my draft';
    inp.dispatchEvent(new win.Event('input', {bubbles: true}));
    el(win, 'meta-panel').classList.add('open');
    send(win, {
      type: 'recommendations',
      generatedAt: NOW,
      tasks: FIVE_TASKS,
    });
    const firstTab = win._testApi.getActiveTabId();
    const list = el(win, 'meta-recommendations-list');
    /** The row on show after *turns* of the 30-second rotation. */
    const shownRow = turns => {
      tick(turns * 30000);
      return recommendationRows(win)[recommendationsShown(win)[0]];
    };
    posted.length = 0;
    // Other keys, and a click on the list outside a row, do nothing.
    shownRow(1).dispatchEvent(
      new win.KeyboardEvent('keydown', {key: 'a', bubbles: true}),
    );
    list.dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
    assert.strictEqual(win._testApi.getActiveTabId(), firstTab);
    eq(
      chatTabs(win).map(t => t.id),
      [firstTab],
    );

    shownRow(0).click();
    const newTab = win._testApi.getActiveTabId();
    assert.notStrictEqual(newTab, firstTab, 'a new chat is on screen');
    assert.strictEqual(inp.value, FIVE_TASKS[1], 'the task is in the composer');
    assert.ok(!posted.some(m => m.type === 'submit'), 'nothing is submitted');
    eq(
      posted.filter(m => m.type === 'recommendationClicked'),
      [
        {
          type: 'recommendationClicked',
          task: FIVE_TASKS[1],
          position: 2,
          shown: 5,
        },
      ],
      'the daemon is told which row was opened, and where it stood',
    );
    eq(
      chatTabs(win).map(t => t.id),
      [firstTab, newTab],
    );
    assert.ok(
      !el(win, 'meta-panel').classList.contains('open'),
      'drawer closed',
    );
    win._testApi.switchToTab(firstTab);
    assert.strictEqual(inp.value, 'my draft', 'the draft survives');
    win._testApi.switchToTab(newTab);

    // Enter and Space on a focused row do the same.
    posted.length = 0;
    shownRow(1).dispatchEvent(
      new win.KeyboardEvent('keydown', {key: 'Enter', bubbles: true}),
    );
    assert.strictEqual(inp.value, FIVE_TASKS[2]);
    assert.notStrictEqual(win._testApi.getActiveTabId(), newTab);
    shownRow(1).dispatchEvent(
      new win.KeyboardEvent('keydown', {key: ' ', bubbles: true}),
    );
    assert.strictEqual(inp.value, FIVE_TASKS[3]);
    assert.ok(
      !posted.some(m => m.type === 'submit'),
      'still nothing submitted',
    );
    // Each turn took away the task the turn before took off show, so
    // the list is shorter at every press.
    eq(
      posted
        .filter(m => m.type === 'recommendationClicked')
        .map(m => [m.task, m.position, m.shown]),
      [
        [FIVE_TASKS[2], 2, 4],
        [FIVE_TASKS[3], 2, 3],
      ],
    );
    eq(
      posted.filter(m => m.type === 'recommendationSeen').map(m => m.task),
      [FIVE_TASKS[0], FIVE_TASKS[1]],
    );
  });

  await test('on a phone, activating a recommendation unfolds the composer of the new chat on the task, unsent', () => {
    const {win, posted} = makePage({desktop: false, userAgent: UA_IPHONE});
    loadMainCss(win);
    const inp = el(win, 'task-input');
    const area = el(win, 'input-area');
    const fold = el(win, 'input-drawer-btn');
    /** Whether the composer's text box is on show: a fold closes its
     * row and hides it, without taking it out of the page (main.css
     * #input-wrap). */
    const textBoxShown = () =>
      win.getComputedStyle(el(win, 'input-wrap')).visibility !== 'hidden';
    // A phone keeps the composer folded to its button until the user
    // asks for it, and never gives it the keyboard by itself.
    assert.ok(win.document.body.classList.contains('remote-mobile'));
    assert.ok(area.classList.contains('drawer-collapsed'), 'folded at first');
    assert.strictEqual(fold.getAttribute('aria-expanded'), 'false');
    assert.ok(!textBoxShown(), 'the phone starts with the composer folded');
    send(win, {
      type: 'recommendations',
      generatedAt: NOW,
      tasks: FIVE_TASKS,
    });
    const firstTab = win._testApi.getActiveTabId();
    el(win, 'meta-drawer-btn').click();
    assert.ok(el(win, 'meta-panel').classList.contains('open'));
    posted.length = 0;

    recommendationRows(win)[recommendationsShown(win)[0]].click();
    assert.notStrictEqual(
      win._testApi.getActiveTabId(),
      firstTab,
      'a new chat is on screen',
    );
    assert.ok(
      !el(win, 'meta-panel').classList.contains('open'),
      'drawer closed',
    );
    // The tap asked for a task to edit: the composer opens on it, with
    // the keyboard, and sends nothing.
    assert.ok(
      !area.classList.contains('drawer-collapsed'),
      'the composer is open',
    );
    assert.strictEqual(fold.getAttribute('aria-expanded'), 'true');
    assert.ok(textBoxShown(), 'the composer is unfolded');
    assert.strictEqual(inp.value, FIVE_TASKS[0], 'the task is in the composer');
    assert.strictEqual(win.document.activeElement, inp, 'and has the focus');
    assert.ok(!posted.some(m => m.type === 'submit'), 'nothing is submitted');
  });

  await test('Recommendations: task news asks for the list again at once, as the poll would', () => {
    const {win, posted} = makePage();
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'recommendations', tasks: FIVE_TASKS});
    const asked = () => posted.filter(m => m.type === 'getRecommendations');
    // The user sent the first suggestion: the daemon's news of the new
    // task brings the list without it, not the poll up to 30 s later.
    posted.length = 0;
    send(win, {type: 'tasks_updated'});
    eq(asked(), [{type: 'getRecommendations'}]);
    send(win, {type: 'recommendations', tasks: FIVE_TASKS.slice(1)});
    eq(
      recommendationRows(win).map(r => r.dataset.task),
      FIVE_TASKS.slice(1),
    );
    // Like the poll, nothing is asked while the daemon is away or the
    // page is hidden.
    send(win, {type: 'daemonStatus', connected: false});
    posted.length = 0;
    send(win, {type: 'tasks_updated'});
    eq(asked(), [], 'the daemon is away');
    send(win, {type: 'daemonStatus', connected: true});
    Object.defineProperty(win.document, 'hidden', {
      value: true,
      configurable: true,
    });
    posted.length = 0;
    send(win, {type: 'tasks_updated'});
    eq(asked(), [], 'the page is hidden');
  });

  await test('Recommendations: one task is on show; the next slides in every 30 seconds, and a task taken off show is kept one turn, then dropped', () => {
    const {win, posted, intervals, tick} = makePage();
    const body = el(win, 'meta-recommendations-body');
    const steps = body.querySelectorAll('.recommendation-step');
    const cycles = () => recommendationCycles(intervals);
    const slides = () => recommendationSlides(win);
    const listed = () => recommendationRows(win).map(row => row.dataset.task);
    const onShow = () => listed()[recommendationsShown(win)[0]];
    const dropped = () =>
      posted.filter(m => m.type === 'recommendationSeen').map(m => m.task);
    const reply = tasks =>
      send(win, {type: 'recommendations', generatedAt: NOW, tasks});
    const [A, B, C, D, E] = FIVE_TASKS;
    // One task has no next: no timer.
    reply(FIVE_TASKS.slice(0, 1));
    eq(recommendationsShown(win), [0]);
    assert.strictEqual(cycles().length, 0);

    reply(FIVE_TASKS);
    eq(recommendationsShown(win), [0]);
    eq(slides(), ['', '', '', '', ''], 'the first card does not slide in');
    tick(29999);
    eq(recommendationsShown(win), [0]);
    tick(1);
    eq(recommendationsShown(win), [1]);
    eq(slides(), ['out', 'in', '', '', ''], 'the next slides in, the last out');
    eq(listed(), FIVE_TASKS, 'the task taken off show is kept one turn');
    eq(dropped(), []);
    // At the next turn it is gone, and the daemon drops it too.
    tick(30000);
    eq(listed(), [B, C, D, E]);
    assert.strictEqual(onShow(), C);
    eq(slides(), ['out', 'in', '', '']);
    eq(dropped(), [A]);
    // The poll's reply, which no longer has it, keeps the rows, the
    // one on show and the time it has left.
    const rows = recommendationRows(win);
    tick(20000);
    reply([B, C, D, E]);
    assert.strictEqual(onShow(), C);
    assert.ok(recommendationRows(win).every((row, i) => row === rows[i]));
    tick(10000);
    eq(listed(), [C, D, E]);
    assert.strictEqual(onShow(), D);
    eq(dropped(), [A, B]);
    // The pointer over the body (the task on show, a step button), or
    // the keyboard focus in it, keeps the task there, and so does a
    // hidden page: nobody has read the task on show.
    body.dispatchEvent(new win.Event('pointerenter'));
    tick(30000);
    body.dispatchEvent(new win.Event('pointerleave'));
    rows[2].focus();
    assert.strictEqual(win.document.activeElement, rows[2]);
    tick(30000);
    rows[2].blur();
    Object.defineProperty(win.document, 'hidden', {
      value: true,
      configurable: true,
    });
    tick(30000);
    Object.defineProperty(win.document, 'hidden', {
      value: false,
      configurable: true,
    });
    assert.strictEqual(onShow(), D);
    eq(listed(), [C, D, E]);
    eq(dropped(), [A, B]);
    tick(30000);
    eq(listed(), [D, E]);
    assert.strictEqual(onShow(), E);
    assert.strictEqual(cycles().length, 1, 'one timer at a time');
    // The last task left stays on show, and the rotation stops.
    tick(30000);
    eq(listed(), [E]);
    eq(recommendationsShown(win), [0]);
    eq(dropped(), [A, B, C, D]);
    assert.strictEqual(cycles().length, 0);
    // No task comes after it; the ones that were on show before it
    // are behind the < button still.
    eq(
      [...steps].map(btn => btn.disabled),
      [false, true],
    );
    // Other tasks start at their first; none ends the rotation.
    reply(FIVE_TASKS.slice(0, 3));
    eq(recommendationsShown(win), [0]);
    eq(slides(), ['', '', ''], 'new tasks start without a slide');
    assert.ok([...steps].every(btn => !btn.disabled));
    tick(30000);
    eq(recommendationsShown(win), [1]);
    eq(dropped(), [A, B, C, D], 'a task no longer listed is not dropped');
    reply([]);
    assert.strictEqual(cycles().length, 0);
  });

  await test('Recommendations: the > button steps to the next task and the < button back to the one shown before, which then has its 30 seconds', () => {
    const {win, intervals, tick} = makePage();
    const body = el(win, 'meta-recommendations-body');
    const list = el(win, 'meta-recommendations-list');
    const [prev, next] = body.querySelectorAll('.recommendation-step');
    const slides = () => recommendationSlides(win);
    const back = () => list.classList.contains('recommendation-back');
    const reply = tasks =>
      send(win, {type: 'recommendations', generatedAt: NOW, tasks});
    // The buttons stand left and right of the cards and say what they
    // do.  Between the cards and the > button is the group of the
    // card's own two buttons, which lies over the card's corner.
    const tools = list.nextElementSibling;
    assert.strictEqual(body.firstElementChild, prev);
    assert.strictEqual(prev.nextElementSibling.id, 'meta-recommendations-status');
    assert.strictEqual(tools.className, 'recommendation-tools');
    assert.strictEqual(tools.nextElementSibling, next);
    assert.strictEqual(body.lastElementChild, next);
    for (const [btn, name] of [
      [prev, 'Previous recommendation'],
      [next, 'Next recommendation'],
    ]) {
      assert.strictEqual(btn.getAttribute('aria-label'), name);
      assert.strictEqual(btn.dataset.tooltip, name);
      assert.ok(btn.querySelector('svg'), name + ' shows an icon');
    }
    // A lone task has none before or after it.
    reply(FIVE_TASKS.slice(0, 1));
    assert.ok(prev.disabled && next.disabled);
    // More tasks come after it; none was on show before it.
    reply(FIVE_TASKS);
    assert.ok(prev.disabled && !next.disabled);
    // > shows the next task, which slides in as the rotation's does.
    next.click();
    eq(recommendationsShown(win), [1]);
    eq(slides(), ['out', 'in', '', '', '']);
    assert.ok(!back() && !prev.disabled);
    // < shows the one that was on show before it, sliding the other
    // way.  None was on show before that one: the button goes, and
    // the keyboard it has is the card's.
    prev.focus();
    prev.click();
    eq(recommendationsShown(win), [0]);
    eq(slides(), ['in', 'out', '', '', '']);
    assert.ok(back() && prev.disabled);
    assert.strictEqual(win.document.activeElement, recommendationRows(win)[0]);
    // (The keyboard leaves the card: the rotation waits while it is
    // there.)
    win.document.activeElement.blur();
    // > goes forth again and on through the list, from its last task
    // to its first ...
    for (const at of [1, 2, 3, 4, 0]) {
      next.click();
      eq(recommendationsShown(win), [at]);
      assert.ok(!back());
    }
    eq(slides(), ['in', '', '', '', 'out']);
    // ... and < goes back the way the card came, which is not the
    // list's order: the last task was on show before the first.
    prev.click();
    eq(recommendationsShown(win), [4]);
    eq(slides(), ['out', '', '', '', 'in']);
    // The task a step shows has its 30 seconds: the rotation's time
    // starts over, and its next step goes forward, to the task that
    // was on show after this one.
    tick(20000);
    prev.click();
    eq(recommendationsShown(win), [3]);
    tick(29999);
    eq(recommendationsShown(win), [3]);
    tick(1);
    eq(recommendationsShown(win), [4]);
    assert.ok(!back());
    assert.strictEqual(recommendationCycles(intervals).length, 1);
    // A press with the mouse leaves no focus on the button, so the
    // rotation goes on once the pointer is gone; a press from the
    // keyboard keeps the focus, and the task, where they are.
    next.focus();
    next.dispatchEvent(
      new win.MouseEvent('click', {bubbles: true, cancelable: true, detail: 1}),
    );
    eq(recommendationsShown(win), [0]);
    assert.notStrictEqual(win.document.activeElement, next);
    // (The turn drops the task the turn before took off show, the
    // fourth: the fifth is the list's fourth row from here on.)
    tick(30000);
    eq(recommendationsShown(win), [1]);
    next.focus();
    next.click();
    assert.strictEqual(win.document.activeElement, next);
    tick(60000);
    eq(recommendationsShown(win), [2]);
  });

  await test('Recommendations: the < button brings back a task that was on show and is listed no more, as a card that opens it', () => {
    const {win, posted, tick} = makePage();
    const body = el(win, 'meta-recommendations-body');
    const [prev, next] = body.querySelectorAll('.recommendation-step');
    const [A, B, C, D, E] = FIVE_TASKS;
    const reply = tasks =>
      send(win, {type: 'recommendations', generatedAt: NOW, tasks});
    const sent = type => posted.filter(m => m.type === type);
    /** The rows by their task's letter: the one on show in brackets,
     * one of a task that is listed no more with a star. */
    const cards = () =>
      recommendationRows(win)
        .map(row => {
          const name =
            'ABCDE'[FIVE_TASKS.indexOf(row.dataset.task)] +
            (row.classList.contains('recommendation-past') ? '*' : '');
          return row.hasAttribute('inert') ? name : '[' + name + ']';
        })
        .join(' ');
    // Two turns: A was on show, then B, and C is; A is listed no more.
    reply(FIVE_TASKS);
    tick(60000);
    assert.strictEqual(cards(), 'B [C] D E');
    eq(
      sent('recommendationSeen').map(m => m.task),
      [A],
    );
    // < shows B, then A, which has a row again, the list's last: a
    // card like the others.  None was on show before it.
    prev.click();
    assert.strictEqual(cards(), '[B] C D E');
    prev.click();
    assert.strictEqual(cards(), 'B C D E [A*]');
    assert.ok(prev.disabled && !next.disabled);
    const past = recommendationRows(win)[4];
    eq(
      [past.dataset.kind, past.querySelector('.sidebar-panel-name').textContent],
      ['fix', A],
    );
    // Opening it tells the daemon so, as the last of the listed tasks.
    past.click();
    assert.strictEqual(el(win, 'task-input').value, A);
    eq(sent('recommendationClicked'), [
      {type: 'recommendationClicked', task: A, position: 4, shown: 4},
    ]);
    // > goes forth the way the card came.  The row slides out, and is
    // gone at the step after.
    next.click();
    assert.strictEqual(cards(), '[B] C D E A*');
    eq(recommendationSlides(win), ['in', '', '', '', 'out']);
    next.click();
    assert.strictEqual(cards(), 'B [C] D E');
    // The rotation goes forth that way too, and brings back the same
    // a task it has dropped since: B, which C's turn took off show.
    prev.click();
    prev.click();
    tick(30000);
    assert.strictEqual(cards(), 'C D E A* [B*]');
    eq(
      sent('recommendationSeen').map(m => m.task),
      [A, B],
    );
    tick(60000);
    assert.strictEqual(cards(), 'C [D] E');
    eq(
      sent('recommendationSeen').map(m => m.task),
      [A, B],
      'a task that is listed no more is not dropped again',
    );
    // A reply with the list as it is leaves a card that was brought
    // back on show; one that lists its task again has it as a row of
    // the list, on show still.
    prev.click();
    prev.click();
    assert.strictEqual(cards(), 'C D E [B*]');
    reply([C, D, E]);
    assert.strictEqual(cards(), 'C D E [B*]');
    reply([B, C, D, E]);
    assert.strictEqual(cards(), '[B] C D E');
    // Another list starts at its first task, which comes after the
    // one that was on show: < leads back to that one, and what had
    // been shown after it (C, then D) is not on the way forth.
    reply([E, D]);
    assert.strictEqual(cards(), '[E] D');
    prev.click();
    assert.strictEqual(cards(), 'E D [B*]');
    next.click();
    next.click();
    assert.strictEqual(cards(), 'E [D]');
    // A list of one task has no next: the > button that led to it
    // goes, and the keyboard it has is the card's.
    reply([A, B]);
    tick(60000);
    assert.strictEqual(cards(), '[B]');
    assert.ok(!prev.disabled && next.disabled);
    prev.click();
    assert.strictEqual(cards(), 'B [A*]');
    assert.ok(!prev.disabled, 'D was on show before A');
    next.focus();
    next.click();
    assert.strictEqual(cards(), '[B] A*');
    assert.ok(next.disabled);
    assert.strictEqual(win.document.activeElement, recommendationRows(win)[0]);
    // A list without a task ends the way back.
    reply([]);
    reply(FIVE_TASKS);
    assert.ok(prev.disabled && !next.disabled);
  });

  await test('Recommendations: the < button goes back through the last 50 tasks that were on show', () => {
    const {win} = makePage();
    const [prev, next] = el(win, 'meta-recommendations-body').querySelectorAll(
      '.recommendation-step',
    );
    const tasks = Array.from({length: 52}, (_, at) => 'Check item ' + at);
    send(win, {type: 'recommendations', generatedAt: NOW, tasks});
    for (let at = 1; at < tasks.length; at++) next.click();
    eq(recommendationsShown(win), [51]);
    // 52 tasks came on show: 49 steps lead back to the third of them,
    // the oldest the way back still holds.
    for (let step = 0; step < 49; step++) {
      assert.ok(!prev.disabled, 'step ' + step);
      prev.click();
    }
    assert.ok(prev.disabled);
    eq(recommendationsShown(win), [2]);
  });

  await test('Recommendations: the fold button in the card folds it to one line, where the rotation rests until the card is whole again', () => {
    const {win, posted, intervals, tick} = makePage();
    const section = el(win, 'meta-recommendations');
    const toggle = section.querySelector('.meta-section-toggle');
    const inp = el(win, 'task-input');
    const cycles = () => recommendationCycles(intervals);
    const reply = tasks =>
      send(win, {type: 'recommendations', generatedAt: NOW, tasks});
    const opened = () =>
      posted.filter(m => m.type === 'recommendationClicked').map(m => m.task);
    /** What the fold button says: its state, its name and its tooltip. */
    const says = () => [
      toggle.getAttribute('aria-expanded'),
      toggle.getAttribute('aria-label'),
      toggle.dataset.tooltip,
    ];
    const folds = 'Collapse the recommendation';
    const unfolds = 'Show the whole recommendation';
    reply(FIVE_TASKS);
    tick(30000);
    eq(recommendationsShown(win), [1]);
    eq(says(), ['true', folds, folds]);
    // The button is named for what a press on it does next.  A press
    // on it is none on the card under it: no chat opens.
    toggle.click();
    assert.ok(section.classList.contains('collapsed'));
    eq(says(), ['false', unfolds, unfolds]);
    assert.strictEqual(inp.value, '');
    eq(opened(), []);
    // The card stays on show, on its task, which waits.
    eq(recommendationsShown(win), [1]);
    tick(90000);
    eq(recommendationsShown(win), [1], 'the task on show waits');
    // Other tasks arriving meanwhile wait at their first as well.
    reply(FIVE_TASKS.slice(1));
    tick(110000);
    eq(recommendationsShown(win), [0]);
    // Unfolded, the task on show has its 30 seconds, also when the
    // keyboard unfolded it and is on the button still: the button is
    // the section's, and who is on it is not at the task.
    toggle.focus();
    toggle.click();
    assert.ok(!section.classList.contains('collapsed'));
    eq(says(), ['true', folds, folds]);
    assert.strictEqual(win.document.activeElement, toggle);
    assert.strictEqual(cycles().length, 1, 'one timer at a time');
    tick(29999);
    eq(recommendationsShown(win), [0]);
    tick(1);
    eq(recommendationsShown(win), [1]);
    // The first load of a new version opens the section its user had
    // folded (the metasections block), and the rotation goes on: the
    // task taken off show at the last turn is gone with this one.
    toggle.click();
    send(win, {type: 'tipsData', tips: [], show: false, version: '2026.11.23'});
    assert.ok(!section.classList.contains('collapsed'));
    eq(says(), ['true', folds, folds]);
    tick(30000);
    eq(
      recommendationRows(win).map(row => row.dataset.task),
      FIVE_TASKS.slice(2),
    );
    eq(recommendationsShown(win), [1]);
    // A press on the folded card opens its task, as on the whole one.
    toggle.click();
    recommendationRows(win)[1].click();
    assert.strictEqual(inp.value, FIVE_TASKS[3]);
    eq(opened(), [FIVE_TASKS[3]]);
  });

  await test('Recommendations: the two buttons over the card have a ground of their own while the text of a tall card is scrolled under them', () => {
    const {win} = makePage();
    const list = el(win, 'meta-recommendations-list');
    const tools = list.nextElementSibling;
    const scrollTo = top => {
      list.scrollTop = top;
      list.dispatchEvent(new win.Event('scroll'));
    };
    send(win, {type: 'recommendations', generatedAt: NOW, tasks: FIVE_TASKS});
    assert.strictEqual(tools.className, 'recommendation-tools');
    scrollTo(12);
    assert.strictEqual(tools.className, 'recommendation-tools over-text');
    scrollTo(0);
    assert.strictEqual(tools.className, 'recommendation-tools');
  });

  await test('Recommendations: filling the window, the section lists every task under a search box and the rotation rests; back at its size it is the card, on the task it was on', () => {
    const {win, intervals, tick} = makePage({expand: true});
    const section = el(win, 'meta-recommendations');
    const search = el(win, 'meta-recommendations-search');
    const searchRow = search.parentElement;
    const box = el(win, 'meta-recommendations-query');
    const clear = el(win, 'meta-recommendations-query-clear');
    const none = el(win, 'meta-recommendations-none');
    const tools = section.querySelector('.recommendation-tools');
    const toggle = section.querySelector('.meta-section-toggle');
    const button = section.querySelector('.kiss-expand-btn');
    const cycles = () => recommendationCycles(intervals);
    /** What *row* holds, in order: each part's id, else its class. */
    const held = row => Array.from(row.children, part => part.id || part.className);
    const cardButtons = ['meta-section-toggle', 'kiss-expand-btn'];
    const still = ['', '', '', '', ''];
    // The page is on show (the daemon answers): a panel of a page
    // that is not cannot fill the window.
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'recommendations', generatedAt: NOW, tasks: FIVE_TASKS});
    tick(30000);
    eq(recommendationsShown(win), [1]);
    // The search row is in the style of the page's other search rows
    // and has its own screen-reader label; the card has none.
    assert.strictEqual(search.className, 'skills-search');
    assert.strictEqual(search.getAttribute('role'), 'search');
    assert.strictEqual(box.getAttribute('aria-label'), 'Search recommendations');
    assert.strictEqual(none.getAttribute('aria-live'), 'polite');
    // The row of the search box, which heads the section while it
    // fills the window, is away while the section is the card.  The
    // button that makes it fill the window is in the card then, right
    // of the button that folds it.
    assert.strictEqual(searchRow.className, 'meta-section-top');
    assert.ok(searchRow.hidden);
    eq(held(tools), cardButtons);

    // Filling the window, the section has every task in reach, none
    // sliding, and the search row over them, which the button ends;
    // the rotation rests.
    button.click();
    assert.strictEqual(win.PanelExpand.expanded(), section);
    assert.ok(!searchRow.hidden);
    eq(held(searchRow), ['meta-recommendations-search', 'kiss-expand-btn']);
    eq(held(tools), ['meta-section-toggle']);
    eq(recommendationsShown(win), [0, 1, 2, 3, 4]);
    eq(recommendationSlides(win), still);
    assert.strictEqual(cycles().length, 0);
    tick(90000);
    eq(recommendationsShown(win), [0, 1, 2, 3, 4]);
    eq(recommendationSlides(win), still);
    // The search leaves the tasks with every word typed, whatever
    // the case and the order of the words and the blanks about them.
    eq(searchRecommendations(win, 'the'), [
      FIVE_TASKS[0],
      FIVE_TASKS[2],
      FIVE_TASKS[3],
      FIVE_TASKS[4],
    ]);
    eq(searchRecommendations(win, '  TEST   the '), [
      FIVE_TASKS[0],
      FIVE_TASKS[2],
    ]);
    eq(searchRecommendations(win, 'suite run'), [FIVE_TASKS[2]]);
    assert.strictEqual(none.textContent, '');
    // One word that no task has leaves none, and the line says so.
    eq(searchRecommendations(win, 'run zebra'), []);
    assert.strictEqual(none.textContent, 'No recommendations found');
    // The × empties the box and leaves the keyboard in it.
    clear.click();
    assert.strictEqual(box.value, '');
    assert.strictEqual(none.textContent, '');
    eq(askedRecommendations(win), FIVE_TASKS);
    assert.strictEqual(win.document.activeElement, box);
    // Escape in a box with a text does the same, and the list stays;
    // the Escape that drops an IME candidate clears nothing.
    searchRecommendations(win, 'zebra');
    pressKey(win, box, {key: 'Escape', isComposing: true});
    assert.strictEqual(box.value, 'zebra');
    pressKey(win, box, {key: 'Escape'});
    assert.strictEqual(box.value, '');
    eq(askedRecommendations(win), FIVE_TASKS);
    assert.strictEqual(win.PanelExpand.expanded(), section);

    // Back at its size the section is the card, on the task it was
    // on, which has its 30 seconds; what was typed is gone with the
    // list, so the card shows its task whatever that was.
    searchRecommendations(win, 'zebra');
    button.click();
    assert.strictEqual(win.PanelExpand.expanded(), null);
    assert.ok(searchRow.hidden);
    eq(held(tools), cardButtons);
    assert.strictEqual(box.value, '');
    assert.strictEqual(none.textContent, '');
    eq(askedRecommendations(win), FIVE_TASKS);
    eq(recommendationsShown(win), [1]);
    assert.strictEqual(cycles().length, 1);
    tick(29999);
    eq(recommendationsShown(win), [1]);
    // The turn takes away the first task, off show since the turn
    // before the list, and shows the third.
    tick(1);
    eq(
      recommendationRows(win).map(row => row.dataset.task),
      FIVE_TASKS.slice(1),
    );
    eq(recommendationsShown(win), [1]);
    eq(recommendationSlides(win), ['out', 'in', '', '']);
    // A card that slid stands still in the list.  The settings, open
    // beside the list, have the key last: in a box with a text
    // Escape is the box's, in an empty one the panel's, which gives
    // the window back.
    const settings = el(win, 'settings-panel');
    el(win, 'settings-row').click();
    assert.ok(settings.classList.contains('open'));
    button.click();
    eq(recommendationSlides(win), still.slice(1));
    box.focus();
    searchRecommendations(win, 'zebra');
    pressKey(win, box, {key: 'Escape'});
    assert.strictEqual(box.value, '');
    assert.strictEqual(win.PanelExpand.expanded(), section);
    pressKey(win, box, {key: 'Escape'});
    assert.strictEqual(win.PanelExpand.expanded(), null);
    assert.ok(settings.classList.contains('open'));
    eq(recommendationsShown(win), [1]);
    // A folded section fills the window as a whole one does, with
    // every task in reach, and is folded still when it is back at its
    // size: the fold is the card's.
    toggle.click();
    button.click();
    assert.strictEqual(win.PanelExpand.expanded(), section);
    eq(recommendationsShown(win), [0, 1, 2, 3]);
    assert.ok(!searchRow.hidden);
    button.click();
    assert.strictEqual(win.PanelExpand.expanded(), null);
    assert.ok(section.classList.contains('collapsed'));
    assert.strictEqual(toggle.getAttribute('aria-expanded'), 'false');
    eq(recommendationsShown(win), [1]);
    eq(held(tools), cardButtons);
  });

  await test('Recommendations: a reply changes the list of all the tasks in place and keeps the search, the keyboard and the card\'s task; a row is opened from its place in the whole list', () => {
    const {win, posted, intervals} = makePage({expand: true});
    const section = el(win, 'meta-recommendations');
    const searchRow = el(win, 'meta-recommendations-search').parentElement;
    const box = el(win, 'meta-recommendations-query');
    const none = el(win, 'meta-recommendations-none');
    const list = el(win, 'meta-recommendations-list');
    const inp = el(win, 'task-input');
    const reply = (tasks, error) =>
      send(win, {type: 'recommendations', generatedAt: NOW, tasks, error});
    send(win, {type: 'daemonStatus', connected: true});
    reply(FIVE_TASKS);
    // The card is on its second task when the section takes the window.
    section.querySelector('.recommendation-step[data-step="1"]').click();
    win.PanelExpand.expand(section);
    assert.strictEqual(win.PanelExpand.expanded(), section);
    searchRecommendations(win, 'the');
    // The keyboard is on a row.  A reply that has the row's task at
    // another place keeps the row, the keyboard on it and the search.
    const rows = recommendationRows(win);
    tabTo(win, rows[3]);
    reply([FIVE_TASKS[3], FIVE_TASKS[1], FIVE_TASKS[0]]);
    assert.strictEqual(recommendationRows(win)[0], rows[3]);
    assert.strictEqual(win.document.activeElement, rows[3]);
    assert.strictEqual(box.value, 'the');
    eq(askedRecommendations(win), [FIVE_TASKS[3], FIVE_TASKS[0]]);
    eq(recommendationsShown(win), [0, 1, 2], 'every task is in reach');
    assert.strictEqual(recommendationCycles(intervals).length, 0);
    // A reply without that task: the keyboard is in the search box.
    reply([FIVE_TASKS[1], FIVE_TASKS[0]]);
    assert.strictEqual(win.document.activeElement, box);
    assert.strictEqual(box.value, 'the');
    eq(askedRecommendations(win), [FIVE_TASKS[0]]);
    // A keyboard that is elsewhere on the page stays there.
    inp.focus();
    reply(FIVE_TASKS);
    assert.strictEqual(win.document.activeElement, inp);
    // The three replies had the card's task at three places: back at
    // its size the section is the card on that task.
    win.PanelExpand.close();
    eq(recommendationsShown(win), [1]);
    win.PanelExpand.expand(section);
    // A reply none of whose tasks the search asks for says so.
    searchRecommendations(win, 'changelog');
    reply(FIVE_TASKS.slice(2));
    eq(askedRecommendations(win), []);
    assert.strictEqual(none.textContent, 'No recommendations found');
    // Without a task the body says what the card says.  The search
    // row stays: the keyboard keeps its place in the box, and the box
    // its text.  A browser has nothing left to scroll then.
    box.focus();
    list.scrollTop = 120;
    reply([]);
    list.scrollTop = 0;
    assert.ok(!searchRow.hidden);
    assert.strictEqual(win.document.activeElement, box);
    assert.strictEqual(box.value, 'changelog');
    assert.strictEqual(none.textContent, '');
    assert.ok(!el(win, 'meta-recommendations-empty').hidden);
    // The tasks that come next are listed from where the reader was.
    // The machine's error takes the row that has the keyboard: the
    // box has it then.
    reply(FIVE_TASKS);
    assert.strictEqual(list.scrollTop, 120);
    tabTo(win, recommendationRows(win)[1]);
    reply(FIVE_TASKS, 'offline');
    list.scrollTop = 0;
    assert.ok(!searchRow.hidden);
    assert.strictEqual(win.document.activeElement, box);
    assert.strictEqual(none.textContent, '');
    assert.strictEqual(
      el(win, 'meta-recommendations-status').textContent,
      'offline',
    );
    assert.strictEqual(win.PanelExpand.expanded(), section);
    // The tasks that come next are searched for what the box holds,
    // from the start of the list when that was typed meanwhile; the
    // card, whose task went with the others, is on the first.
    searchRecommendations(win, 'changelog');
    reply(FIVE_TASKS);
    assert.strictEqual(list.scrollTop, 0);
    eq(askedRecommendations(win), [FIVE_TASKS[1]]);
    reply([FIVE_TASKS[4], FIVE_TASKS[0], FIVE_TASKS[1]]);
    // A row is opened as the card's is: the daemon hears its place in
    // the whole list and the whole list's length, whatever the search
    // left, and the window is given back to the new chat.  The card
    // is on its task, which the last reply had second.
    posted.length = 0;
    recommendationRows(win)[2].click();
    eq(
      posted.filter(m => m.type === 'recommendationClicked'),
      [
        {
          type: 'recommendationClicked',
          task: FIVE_TASKS[1],
          position: 3,
          shown: 3,
        },
      ],
    );
    assert.strictEqual(inp.value, FIVE_TASKS[1]);
    assert.strictEqual(win.PanelExpand.expanded(), null);
    assert.ok(searchRow.hidden);
    assert.strictEqual(box.value, '');
    eq(recommendationsShown(win), [1]);
    assert.strictEqual(recommendationRows(win)[1].dataset.task, FIVE_TASKS[0]);
  });

  await test('Schedule: the example over the list inserts its command into the message box', () => {
    const {win} = makePage({desktop: false, userAgent: UA_IPHONE});
    loadMainCss(win);
    const inp = el(win, 'task-input');
    const panel = el(win, 'meta-panel');
    const command = '/cron every weekday at 9am summarize my unread email';
    send(win, {type: 'cronJobs', jobs: [job({id: 'a'})]});
    showApp(win, 'schedule');
    assert.ok(panel.classList.contains('open'), 'the app shows in the drawer');
    const body = el(win, 'meta-schedule-body');
    const list = el(win, 'meta-schedule-list');
    const line = body.firstElementChild;
    // The example scrolls with the jobs, below the status line.
    assert.ok(body.classList.contains('kapp-scroll'));
    assert.strictEqual(body.previousElementSibling.id, 'meta-schedule-status');
    assert.strictEqual(line.nextElementSibling, list);
    assert.ok(list.children.length > 0, 'the rows are under the line');
    assert.strictEqual(line.textContent, 'Example: ' + command);
    const cmd = line.querySelector('.meta-example-cmd');
    eq(
      [
        cmd.textContent,
        cmd.getAttribute('role'),
        cmd.tabIndex,
        cmd.dataset.tooltip,
        cmd.getAttribute('aria-label'),
      ],
      [
        command,
        'button',
        0,
        'Insert into the message box',
        command + ': insert into the message box',
      ],
    );
    // A tap, Enter or Space closes the drawer and hands the screen
    // and focus to the composer.
    const hidden = [];
    const area = el(win, 'input-area');
    for (const action of ['click', 'Enter', ' ']) {
      if (action === 'click') cmd.click();
      else {
        inp.value = '';
        inp.dispatchEvent(new win.Event('input', {bubbles: true}));
        showApp(win, 'schedule');
        cmd.focus();
        cmd.dispatchEvent(
          new win.KeyboardEvent('keydown', {key: action, bubbles: true}),
        );
      }
      assert.strictEqual(inp.value, command);
      assert.strictEqual(win.document.activeElement, inp);
      assert.ok(!panel.classList.contains('open'), 'the drawer closes');
      if (win.getComputedStyle(area).display === 'none') hidden.push(action);
    }
    eq(hidden, [], 'the composer containing the command is visible');
  });

  await test('Machines: a transcript file link is checked on the machine the daemon bound the tab to', () => {
    const {win, posted} = makePage();
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {
      type: 'tabs_state',
      tabs: [
        {tabId: 'gpu1', chatId: 'chat-gpu1', title: 'gpu', workDir: '/local/gpu'},
        {tabId: 'home1', chatId: 'chat-home1', title: 'home', workDir: '/ws'},
      ],
    });
    send(win, {type: 'tabMachine', tabId: 'gpu1', machine: 'gpu-box'});
    // The check is forwarded to the machine, so it names the MACHINE's
    // working directory, never the tab's directory on this daemon.
    send(win, {
      type: 'machineWorkDirs',
      machine: 'gpu-box',
      workDir: '/gpu/ws',
      recentWorkDirs: [],
      error: '',
    });
    posted.length = 0;
    send(win, {type: 'prompt', text: 'see src/train.py please', tabId: 'gpu1'});
    send(win, {type: 'text_end', tabId: 'gpu1'});
    const checks = posted.filter(m => m.type === 'checkPaths');
    eq(checks, [
      {
        type: 'checkPaths',
        paths: ['src/train.py'],
        workDir: '/gpu/ws',
        tabId: 'gpu1',
        machine: 'gpu-box',
      },
    ]);
    const span = win.document.querySelector(
      '#output [data-path-candidate="src/train.py"]',
    );
    assert.strictEqual(span.getAttribute('data-path-machine'), 'gpu-box');

    // A tab the daemon never bound checks on this daemon: no machine.
    posted.length = 0;
    send(win, {
      type: 'prompt',
      text: 'see src/local.py please',
      tabId: 'home1',
    });
    send(win, {type: 'text_end', tabId: 'home1'});
    const home = posted.filter(m => m.type === 'checkPaths');
    assert.strictEqual(home.length, 1);
    assert.strictEqual(home[0].machine, undefined, 'no machine stamped');
    assert.strictEqual(home[0].tabId, 'home1');
  });

  // ---- The apps and Recommendations show the machine picked in the chat ----

  const SKILLS = [
    {name: 'docx', description: 'Write Word documents.', source: 'bundled'},
    {name: 'pdf', description: 'Read and fill PDF files.', source: 'user'},
  ];

  const skillRows = win =>
    Array.from(
      win.document.querySelectorAll('#meta-skills-list .skill-row'),
    );

  /** The subpanel commands posted since *from*, as {type, machine}. */
  function panelRequests(posted, from) {
    return posted
      .slice(from)
      .filter(m => PANEL_COMMANDS.includes(m.type))
      .map(m => ({type: m.type, machine: m.machine}));
  }

  /** A page whose drop-down lists gpu-box, with every subpanel loaded for this daemon. */
  function pageShowingThisMachine(opts) {
    const {win, posted, intervals, tick} = makePage(opts);
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'configData', config: {}, machine: 'laptop'});
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    send(win, {
      type: 'cronJobs',
      jobs: [job({id: 'home-job', name: 'Home job'})],
    });
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    send(win, {type: 'skills', skills: SKILLS, error: ''});
    send(win, {type: 'spendReport', ...spendReport()});
    send(win, {
      type: 'recommendations',
      generatedAt: NOW,
      tasks: FIVE_TASKS,
    });
    return {win, posted, intervals, tick};
  }

  const jobNames = win =>
    Array.from(
      win.document.querySelectorAll(
        '#meta-schedule-list .sched-row .sidebar-panel-name',
      ),
    ).map(n => n.textContent);

  // The five views here that show a machine's data: each one's part
  // that is held (its list, the graph of Spend, the body of
  // Recommendations with its step buttons) and, for all but
  // Recommendations, the line under its header.
  const PANELS = [
    'schedule',
    'apps',
    'skills',
    'spend',
    'recommendations',
  ];
  const HELD_VIEWS = {
    spend: 'meta-spend-graph',
    recommendations: 'meta-recommendations-body',
  };
  const panelBody = (win, name) =>
    el(win, HELD_VIEWS[name] || `meta-${name}-list`);

  /**
   * Whether subpanel *name* keeps the rows of the machine the chat
   * left, out of reach, while the machine it shows now answers.
   */
  const held = (win, name) => {
    const body = panelBody(win, name);
    return body.hasAttribute('inert') && body.classList.contains('is-held');
  };

  /** The subpanels whose status line says they are waiting. */
  const waitingPanels = win =>
    PANELS.filter(name => name !== 'recommendations').filter(name =>
      /Loading|Checking/.test(el(win, `meta-${name}-status`).textContent),
    );

  await test('Machines: picking a machine keeps the previous rows out of reach and asks for its data', () => {
    const {win, posted} = pageShowingThisMachine();
    eq(jobNames(win), ['Home job']);
    assert.strictEqual(appTiles(win).length, APPS.length);
    assert.strictEqual(skillRows(win).length, SKILLS.length);
    assert.strictEqual(recommendationRows(win).length, FIVE_TASKS.length);
    const from = posted.length;
    pickMachine(win, 'gpu-box');
    // The previous machine's rows stay on screen while gpu-box
    // answers -- no subpanel blinks to "Loading…" -- but none of them
    // can be clicked or focused: they are not gpu-box's.
    eq(jobNames(win), ['Home job']);
    assert.strictEqual(appTiles(win).length, APPS.length);
    assert.strictEqual(skillRows(win).length, SKILLS.length);
    assert.strictEqual(recommendationRows(win).length, FIVE_TASKS.length);
    assert.ok(el(win, 'meta-spend-graph').querySelector('.spend-total'));
    eq(PANELS.filter(name => held(win, name)), PANELS);
    eq(waitingPanels(win), []);
    // Every subpanel's command stamped with the machine; the registry
    // asked is this daemon's, never gpu-box's: it is the drop-down's
    // list.
    eq(panelRequests(posted, from), [
      {type: 'getCronJobs', machine: 'gpu-box'},
      {type: 'getMachines'},
      {type: 'getAppsStatus', machine: 'gpu-box'},
      {type: 'getSkills', machine: 'gpu-box'},
      {type: 'getPackages', machine: 'gpu-box'},
      {type: 'getPackages', machine: 'gpu-box'},
      {type: 'getSpendReport', machine: 'gpu-box'},
      {type: 'getRecommendations', machine: 'gpu-box'},
    ]);
    // Picking the same machine again asks nothing more.
    const again = posted.length;
    pickMachine(win, 'gpu-box');
    eq(panelRequests(posted, again), []);
    // A subpanel that shows nothing has nothing to keep: it says it
    // is waiting.  (gpu-box schedules no job; this machine has yet to
    // answer.)
    send(win, {type: 'cronJobs', forwarded: true, machine: 'gpu-box', jobs: []});
    assert.ok(!held(win, 'schedule'), "gpu-box's answer is in");
    // gpu-box suggests no task either: the card goes, and the line that
    // says so stays, in reach, while the next machine answers.
    send(win, {
      type: 'recommendations',
      forwarded: true,
      machine: 'gpu-box',
      generatedAt: 0,
      tasks: [],
    });
    pickMachine(win, '');
    assert.ok(!held(win, 'schedule'));
    eq(waitingPanels(win), ['schedule']);
    assert.ok(!held(win, 'recommendations'));
    assert.strictEqual(recommendationRows(win).length, 0);
    assert.ok(!el(win, 'meta-recommendations-empty').hidden);
  });

  await test("Machines: only the shown machine's replies are painted", () => {
    const {win} = pageShowingThisMachine();
    pickMachine(win, 'gpu-box');
    // This daemon's own reply (a poll answered late, a push) is dropped:
    // the rows stay the kept ones.
    send(win, {
      type: 'cronJobs',
      jobs: [job({id: 'late', name: 'Late home job'})],
    });
    eq(jobNames(win), ['Home job']);
    assert.ok(held(win, 'schedule'));
    // Another machine's forwarded reply is dropped too.
    send(win, {
      type: 'cronJobs',
      forwarded: true,
      machine: 'office',
      jobs: [job({name: 'Office job'})],
    });
    eq(jobNames(win), ['Home job']);
    assert.ok(held(win, 'schedule'));
    // gpu-box's reply is the one shown, and puts the rows back in reach.
    send(win, {
      type: 'cronJobs',
      forwarded: true,
      machine: 'gpu-box',
      jobs: [job({id: 'g1', name: 'GPU job'})],
    });
    eq(jobNames(win), ['GPU job']);
    assert.ok(!held(win, 'schedule'));
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 2});
    assert.ok(held(win, 'apps'), "this daemon's apps are not gpu-box's");
    send(win, {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: APPS.slice(0, 2),
      checkedAt: 2,
    });
    assert.strictEqual(appTiles(win).length, 2);
    assert.ok(!held(win, 'apps'));
    send(win, {type: 'skills', skills: SKILLS, error: ''});
    assert.ok(held(win, 'skills'), "this daemon's skills are not gpu-box's");
    send(win, {
      type: 'skills',
      forwarded: true,
      machine: 'gpu-box',
      skills: SKILLS.slice(0, 1),
      error: '',
    });
    assert.strictEqual(skillRows(win).length, 1);
    assert.ok(!held(win, 'skills'));
    send(win, {
      type: 'recommendations',
      generatedAt: NOW,
      tasks: FIVE_TASKS,
    });
    assert.ok(held(win, 'recommendations'));
    send(win, {
      type: 'recommendations',
      forwarded: true,
      machine: 'gpu-box',
      generatedAt: NOW,
      tasks: FIVE_TASKS.slice(0, 1),
    });
    assert.strictEqual(recommendationRows(win).length, 1);
    assert.ok(!held(win, 'recommendations'));
    send(win, {type: 'spendReport', ...spendReport()});
    assert.ok(held(win, 'spend'));
    send(win, {
      type: 'spendReport',
      forwarded: true,
      machine: 'gpu-box',
      ...spendReport(),
    });
    assert.ok(
      el(win, 'meta-spend-graph').querySelector('.spend-total'),
      "gpu-box's spend is drawn",
    );
    assert.ok(!held(win, 'spend'));
    // Back on this machine: the forwarded replies are the ones dropped.
    pickMachine(win, '');
    assert.ok(held(win, 'schedule'));
    send(win, {
      type: 'cronJobs',
      forwarded: true,
      machine: 'gpu-box',
      jobs: [job({id: 'g2', name: 'Late GPU job'})],
    });
    eq(jobNames(win), ['GPU job']);
    assert.ok(held(win, 'schedule'));
    send(win, {
      type: 'cronJobs',
      jobs: [job({id: 'home-job', name: 'Home job'})],
    });
    eq(jobNames(win), ['Home job']);
  });

  // P258-3: the wait of a re-probe of a machine's apps outlived no
  // visit to another machine, and none was restored for a re-probe the
  // transport still owed after a reconnect.
  await test("Machines: a machine's apps re-probe waits through a visit elsewhere and a reconnect that still owes it", () => {
    const {win, posted, intervals} = pageShowingThisMachine();
    const btn = el(win, 'meta-apps-refresh');
    const spins = () => btn.disabled && btn.classList.contains('spinning');
    const probes = from => ofType(posted.slice(from), 'getAppsStatus');
    // Left and shown again, this machine still waits for its re-probe:
    // only that reply ends it.
    btn.click();
    pickMachine(win, 'gpu-box');
    assert.ok(!spins(), "gpu-box's re-probe is not asked for");
    pickMachine(win, 'laptop');
    assert.ok(spins());
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 2, refresh: false});
    assert.ok(spins(), 'the cached poll on the way back answers nothing');
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 3, refresh: true});
    assert.ok(!spins());
    // A re-probe asked for meanwhile goes out at the reply of the one in
    // flight also when that machine is not shown any more.
    pickMachine(win, 'gpu-box');
    const gpuApps = appsWithAccounts(['default', null]);
    send(win, {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: gpuApps,
      checkedAt: 1,
    });
    clickApp(win, 'matrix');
    addAccount(win);
    btn.click();
    intervals.find(i => i.ms === 30000).cb();
    pickMachine(win, 'laptop');
    assert.ok(!spins());
    const gpuReply = refresh => ({
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: gpuApps,
      checkedAt: 2,
      refresh: refresh,
    });
    let from = posted.length;
    send(win, gpuReply(true));
    eq(probes(from), [{type: 'getAppsStatus', refresh: true, machine: 'gpu-box'}]);
    send(win, gpuReply(true));
    pickMachine(win, 'gpu-box');
    assert.ok(!spins(), "the second reply ended gpu-box's wait");
    pickMachine(win, 'laptop');
    // A re-probe the transport still owes after a reconnect waits again,
    // for its own reply, not that of the reconnect's poll.
    btn.click();
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    assert.ok(!spins());
    send(win, {
      type: 'daemonStatus',
      connected: true,
      unconfirmed: [{type: 'getAppsStatus', refresh: true}],
    });
    assert.ok(spins());
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 4, refresh: false});
    assert.ok(spins());
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 5, refresh: true});
    assert.ok(!spins());
  });

  await test('Machines: the refresh buttons, the poll and the Schedule actions go to the shown machine', () => {
    const {win, posted, intervals} = pageShowingThisMachine();
    pickMachine(win, 'gpu-box');
    send(win, {
      type: 'cronJobs',
      forwarded: true,
      machine: 'gpu-box',
      jobs: [job({id: 'g1', name: 'GPU job'})],
    });
    let from = posted.length;
    showApp(win, 'schedule');
    el(win, 'meta-schedule-refresh').click();
    showApp(win, 'connectors');
    el(win, 'meta-apps-refresh').click();
    showApp(win, 'spend');
    el(win, 'meta-spend-refresh').click();
    eq(panelRequests(posted, from), [
      {type: 'getCronJobs', machine: 'gpu-box'},
      {type: 'getCronJobs', machine: 'gpu-box'},
      {type: 'getMachines'},
      {type: 'getAppsStatus', machine: 'gpu-box'},
      {type: 'getSkills', machine: 'gpu-box'},
      {type: 'getPackages', machine: 'gpu-box'},
      {type: 'getPackages', machine: 'gpu-box'},
      {type: 'getSpendReport', machine: 'gpu-box'},
      {type: 'getRecommendations', machine: 'gpu-box'},
      {type: 'getSpendReport', machine: 'gpu-box'},
    ]);
    from = posted.length;
    intervals.find(i => i.ms === 30000).cb();
    eq(
      panelRequests(posted, from),
      [
        {type: 'getCronJobs', machine: 'gpu-box'},
        {type: 'getMachines'},
        {type: 'getAppsStatus', machine: 'gpu-box'},
        {type: 'getSkills', machine: 'gpu-box'},
        {type: 'getPackages', machine: 'gpu-box'},
        {type: 'getPackages', machine: 'gpu-box'},
        {type: 'getSpendReport', machine: 'gpu-box'},
        {type: 'getRecommendations', machine: 'gpu-box'},
      ],
      'the poll asks gpu-box',
    );
    showApp(win, 'schedule');
    from = posted.length;
    win.document.querySelector('#meta-schedule-list .sched-play').click();
    win.document.querySelector('#meta-schedule-list .sched-toggle').click();
    eq(
      posted.slice(from).filter(m => m.type === 'cronAction'),
      [
        {
          type: 'cronAction',
          action: 'run_now',
          jobId: 'g1',
          machine: 'gpu-box',
        },
        {type: 'cronAction', action: 'pause', jobId: 'g1', machine: 'gpu-box'},
      ],
    );
    // The row's editor updates the job on the machine.
    from = posted.length;
    win.document
      .querySelector('#meta-schedule-list [aria-label="Edit the job"]')
      .click();
    const form = win.document.querySelector(
      '#meta-schedule-list .sidebar-inline-form',
    );
    form.elements.name.value = 'Nightly';
    form.dispatchEvent(
      new win.Event('submit', {bubbles: true, cancelable: true}),
    );
    const update = posted.slice(from).find(m => m.type === 'cronAction');
    assert.strictEqual(update.action, 'update');
    assert.strictEqual(update.jobId, 'g1');
    assert.strictEqual(update.machine, 'gpu-box');
    assert.strictEqual(update.name, 'Nightly');
    // A suggestion of the machine's list is opened: the click is for
    // the machine to record.
    send(win, {
      type: 'recommendations',
      forwarded: true,
      machine: 'gpu-box',
      tasks: FIVE_TASKS.slice(0, 2),
    });
    from = posted.length;
    // Task news asks the machine for its list again.
    send(win, {type: 'tasks_updated'});
    eq(
      posted.slice(from).filter(m => m.type === 'getRecommendations'),
      [{type: 'getRecommendations', machine: 'gpu-box'}],
    );
    recommendationRows(win)[0].click();
    eq(
      posted.slice(from).filter(m => m.type === 'recommendationClicked'),
      [
        {
          type: 'recommendationClicked',
          task: FIVE_TASKS[0],
          position: 1,
          shown: 2,
          machine: 'gpu-box',
        },
      ],
    );
  });

  await test('Machines: a machine that did not answer is reported on each status line, in the place of the Recommendations card too', () => {
    const {win} = pageShowingThisMachine();
    pickMachine(win, 'gpu-box');
    const error = 'gpu-box did not answer';
    send(win, {
      type: 'cronJobs',
      forwarded: true,
      machine: 'gpu-box',
      jobs: [],
      error,
    });
    send(win, {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: [],
      checkedAt: 0,
      error,
    });
    send(win, {
      type: 'spendReport',
      forwarded: true,
      machine: 'gpu-box',
      error,
    });
    send(win, {
      type: 'recommendations',
      forwarded: true,
      machine: 'gpu-box',
      generatedAt: 0,
      tasks: [],
      error,
    });
    for (const id of [
      'meta-schedule-status',
      'meta-apps-status',
      'meta-spend-status',
    ]) {
      assert.strictEqual(el(win, id).textContent, error, id);
      assert.ok(el(win, id).classList.contains('is-error'), id + ' is red');
    }
    // Recommendations reports it in the place of this daemon's card,
    // which goes; the line that no task is suggested yet stays away.
    assert.strictEqual(recommendationRows(win).length, 0);
    assert.strictEqual(
      el(win, 'meta-recommendations-status').textContent,
      error,
    );
    assert.ok(el(win, 'meta-recommendations-empty').hidden);
    // Once the machine answers, the lines are plain again.
    send(win, {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: APPS,
      checkedAt: 2,
    });
    assert.ok(!el(win, 'meta-apps-status').classList.contains('is-error'));
    send(win, {
      type: 'spendReport',
      forwarded: true,
      machine: 'gpu-box',
      ...spendReport(),
    });
    assert.ok(!el(win, 'meta-spend-status').classList.contains('is-error'));
    send(win, {
      type: 'recommendations',
      forwarded: true,
      machine: 'gpu-box',
      generatedAt: NOW,
      tasks: FIVE_TASKS,
    });
    assert.strictEqual(recommendationRows(win).length, FIVE_TASKS.length);
    assert.strictEqual(el(win, 'meta-recommendations-status').textContent, '');
  });

  await test('Machines: a recommendation is dropped only from the machine whose card showed it', () => {
    const [A, , , D, E] = FIVE_TASKS;
    const dropped = posted => posted.filter(m => m.type === 'recommendationSeen');
    // The card of this machine took A off show; the strip shows
    // gpu-box before the turn that drops A, while the card still holds
    // this machine's rows: A leaves this machine's list.
    const held = pageShowingThisMachine();
    held.tick(30000);
    pickMachine(held.win, 'gpu-box');
    held.tick(30000);
    eq(dropped(held.posted), [{type: 'recommendationSeen', task: A}]);
    // gpu-box's list, which has A too, comes before that turn: its
    // card has not shown A for a turn, so nothing is dropped there
    // until a task of its own list has been kept its turn.
    const {win, posted, tick} = pageShowingThisMachine();
    const prev = win.document.querySelector('.recommendation-step');
    tick(30000);
    assert.ok(!prev.disabled, 'a task of this machine was on show before');
    pickMachine(win, 'gpu-box');
    send(win, {
      type: 'recommendations',
      forwarded: true,
      machine: 'gpu-box',
      generatedAt: NOW,
      tasks: [D, A, E],
    });
    // The tasks that were on show from this machine's list lead
    // nowhere in that one's: the < button is away.
    assert.ok(prev.disabled);
    tick(30000);
    eq(dropped(posted), []);
    tick(30000);
    eq(dropped(posted), [
      {type: 'recommendationSeen', task: D, machine: 'gpu-box'},
    ]);
  });

  await test('Machines: connecting an account or taking a recommendation opens a chat on that machine', () => {
    const {win, posted} = pageShowingThisMachine();
    showApp(win, 'connectors');
    pickMachine(win, 'gpu-box');
    send(win, {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: APPS,
      checkedAt: 2,
    });
    send(win, {
      type: 'recommendations',
      forwarded: true,
      machine: 'gpu-box',
      generatedAt: NOW,
      tasks: FIVE_TASKS,
    });
    const firstTab = win._testApi.getActiveTabId();
    let from = posted.length;
    clickApp(win, 'slack');
    addAccount(win);
    const submit = posted.slice(from).find(m => m.type === 'submit');
    assert.strictEqual(
      submit.machine,
      'gpu-box',
      'the connect task runs on gpu-box',
    );
    assert.notStrictEqual(win._testApi.getActiveTabId(), firstTab);
    assert.strictEqual(
      el(win, 'chat-machine').value,
      'gpu-box',
      'the new chat shows gpu-box picked',
    );
    // The subpanels still show gpu-box: nothing was asked again.
    eq(panelRequests(posted, from), []);
    from = posted.length;
    recommendationRows(win)[0].click();
    assert.strictEqual(
      posted.slice(from).find(m => m.type === 'submit'),
      undefined,
      'a recommendation is not sent',
    );
    assert.strictEqual(el(win, 'chat-machine').value, 'gpu-box');
    assert.strictEqual(el(win, 'task-input').value, FIVE_TASKS[0]);
    eq(panelRequests(posted, from), []);
  });

  await test("Machines: an account's buttons act on the shown machine; a machine change closes the window of accounts", () => {
    const {win, posted} = pageShowingThisMachine();
    showApp(win, 'connectors');
    pickMachine(win, 'gpu-box');
    const channel = {chats: ['#gpu'], error: ''};
    send(win, {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: appsWithSlack(channel),
      checkedAt: 2,
    });
    clickApp(win, 'slack');
    let from = posted.length;
    accountButton(win, 'default', 'Stop channel').click();
    eq(posted.slice(from), [
      {
        type: 'appAction',
        action: 'stopChannel',
        app: 'slack',
        account: 'default',
        machine: 'gpu-box',
      },
    ]);
    // The machine's reply repaints its tiles and asks it for its jobs.
    from = posted.length;
    send(win, {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: appsWithSlack(null),
      action: 'stopChannel',
      app: 'slack',
    });
    eq(posted.slice(from), [{type: 'getCronJobs', machine: 'gpu-box'}]);
    assert.strictEqual(
      appTile(win, 'slack').querySelector('.app-channel-badge'),
      null,
    );
    // The set-up task runs on that machine.
    from = posted.length;
    accountButton(win, 'default', 'Use for tasks').click();
    assert.strictEqual(
      posted.slice(from).find(m => m.type === 'submit').machine,
      'gpu-box',
    );
    // The window of an app of the machine left behind is void.
    assert.ok(clickApp(win, 'gmail'));
    pickMachine(win, '');
    assert.strictEqual(appWindow(win), null);
    // So is an action under way there: this daemon's reply has the
    // count and a resting refresh button, and the action's late reply,
    // the left machine's, is dropped whole.
    pickMachine(win, 'gpu-box');
    send(win, {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: appsWithSlack(null),
      checkedAt: 3,
    });
    clickApp(win, 'gmail');
    accountButton(win, 'default', '').click();
    accountButton(win, 'default', 'Delete').click();
    assert.strictEqual(appsStatus(win), 'Disconnecting Gmail\u2026');
    pickMachine(win, '');
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 4});
    assert.strictEqual(appsStatus(win), '2 of 4 connected');
    assert.ok(!el(win, 'meta-apps-refresh').classList.contains('spinning'));
    // Back on gpu-box before that reply (P258-2), the delete is still
    // under way there: its account offers no second one and the
    // refresh button spins.
    const gpuApps = {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: appsWithSlack(null),
      checkedAt: 5,
    };
    pickMachine(win, 'gpu-box');
    send(win, gpuApps);
    clickApp(win, 'gmail');
    assert.ok(accountButton(win, 'default', '').disabled);
    assert.ok(el(win, 'meta-apps-refresh').classList.contains('spinning'));
    pickMachine(win, '');
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 6});
    from = posted.length;
    send(win, {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: [],
      action: 'disconnect',
      app: 'gmail',
      error: 'gpu-box did not answer',
    });
    assert.strictEqual(appsStatus(win), '2 of 4 connected');
    eq(posted.slice(from), []);
    // That late reply ended the delete: gpu-box offers it again.
    pickMachine(win, 'gpu-box');
    send(win, {...gpuApps, checkedAt: 7});
    clickApp(win, 'gmail');
    assert.ok(!accountButton(win, 'default', '').disabled);
    assert.ok(!el(win, 'meta-apps-refresh').classList.contains('spinning'));
    // A delete the transport still owes gpu-box when the connection is
    // back, this daemon shown, goes out then: back on gpu-box before
    // its reply, the account offers no second one.
    pickMachine(win, '');
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    send(win, {
      type: 'daemonStatus',
      connected: true,
      unconfirmed: [
        {
          type: 'appAction',
          action: 'disconnect',
          app: 'gmail',
          account: 'default',
          machine: 'gpu-box',
        },
      ],
    });
    pickMachine(win, 'gpu-box');
    send(win, {...gpuApps, checkedAt: 8});
    clickApp(win, 'gmail');
    assert.ok(accountButton(win, 'default', '').disabled);
    // What went wrong with it is told while gpu-box stays shown; a
    // visit to another machine forgets it, and the line counts again.
    const refused = 'PermissionError: cannot remove the sign-in';
    send(win, {...gpuApps, action: 'disconnect', app: 'gmail', error: refused});
    assert.strictEqual(appsStatus(win), refused);
    pickMachine(win, '');
    pickMachine(win, 'gpu-box');
    send(win, {...gpuApps, checkedAt: 9});
    assert.strictEqual(appsStatus(win), '3 of 4 connected');
  });

  await test('Machines: a machine change while the daemon is away holds the app views; the reconnect asks once', () => {
    const {win, posted} = pageShowingThisMachine();
    pickMachine(win, 'gpu-box');
    send(win, {
      type: 'cronJobs',
      forwarded: true,
      machine: 'gpu-box',
      jobs: [job({id: 'g1', name: 'GPU job'})],
    });
    send(win, {
      type: 'recommendations',
      forwarded: true,
      machine: 'gpu-box',
      generatedAt: NOW,
      tasks: FIVE_TASKS.slice(0, 1),
    });
    assert.ok(!held(win, 'recommendations'));
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    // Back to this machine during the outage (a new chat follows the
    // global pick, so the user picks it): gpu-box's rows are held, but
    // no panel request is posted (the shim would queue it and send it
    // on top of the reconnect's own request).
    let from = posted.length;
    win._testApi.createNewTab();
    assert.strictEqual(
      el(win, 'chat-machine').value,
      'gpu-box',
      'a new chat follows the global pick',
    );
    eq(jobNames(win), ['GPU job']);
    assert.ok(!held(win, 'schedule'));
    pickMachine(win, '');
    assert.ok(held(win, 'schedule'));
    assert.ok(held(win, 'recommendations'), "gpu-box's card is held too");
    eq(panelRequests(posted, from), []);
    from = posted.length;
    send(win, {type: 'daemonStatus', connected: true});
    eq(panelRequests(posted, from), [
      {type: 'getCronJobs'},
      {type: 'getMachines'},
      {type: 'getAppsStatus'},
      {type: 'getSkills'},
      {type: 'getPackages'},
      {type: 'getPackages'},
      {type: 'getSpendReport'},
      {type: 'getRecommendations'},
    ]);
    // gpu-box's late reply is not this machine's.
    send(win, {
      type: 'cronJobs',
      forwarded: true,
      machine: 'gpu-box',
      jobs: [job({id: 'g1', name: 'GPU job'})],
    });
    assert.ok(held(win, 'schedule'));
    send(win, {
      type: 'cronJobs',
      jobs: [job({id: 'home-job', name: 'Home job'})],
    });
    eq(jobNames(win), ['Home job']);
    assert.ok(!held(win, 'schedule'));
    // This machine suggests nothing: gpu-box's card goes with the reply.
    send(win, {type: 'recommendations', generatedAt: 0, tasks: []});
    assert.ok(!held(win, 'recommendations'));
    assert.strictEqual(recommendationRows(win).length, 0);
    assert.ok(!el(win, 'meta-recommendations-empty').hidden);
    // A machine change in a second outage, with no card on show, finds
    // nothing of Recommendations to hold.
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    pickMachine(win, 'gpu-box');
    assert.ok(held(win, 'schedule'));
    assert.ok(!held(win, 'recommendations'));
    assert.strictEqual(recommendationRows(win).length, 0);
  });

  await test("Machines: a tab switch and the daemon's binding move the app views too", () => {
    const {win, posted} = pageShowingThisMachine();
    const home = win._testApi.getActiveTabId();
    // The chat ran a task on gpu-box (the daemon's binding): the
    // subpanels show gpu-box.
    send(win, {type: 'tabMachine', tabId: home, machine: 'gpu-box'});
    send(win, {
      type: 'cronJobs',
      forwarded: true,
      machine: 'gpu-box',
      jobs: [job({id: 'g1', name: 'GPU job'})],
    });
    // A new chat (the global pick: this machine) brings the panels home ...
    let from = posted.length;
    win._testApi.createNewTab();
    assert.ok(held(win, 'schedule'));
    assert.ok(
      panelRequests(posted, from).some(
        m => m.type === 'getCronJobs' && m.machine === undefined,
      ),
    );
    send(win, {
      type: 'cronJobs',
      jobs: [job({id: 'home-job', name: 'Home job'})],
    });
    eq(jobNames(win), ['Home job']);
    // ... and switching back to the gpu-box chat asks gpu-box again.
    from = posted.length;
    win._testApi.switchToTab(home);
    assert.ok(held(win, 'schedule'));
    assert.ok(
      panelRequests(posted, from).some(
        m => m.type === 'getCronJobs' && m.machine === 'gpu-box',
      ),
    );
    // The global pick changing on another surface moves a new chat's
    // panels (a chat that shows a task keeps its own machine).
    const blank = win._testApi.openTabs().find(t => t.id !== home).id;
    from = posted.length;
    send(win, {type: 'machineChanged', machine: 'gpu-box'});
    eq(panelRequests(posted, from), [], 'the gpu-box chat is unmoved');
    win._testApi.switchToTab(blank);
    assert.strictEqual(el(win, 'chat-machine').value, 'gpu-box');
    send(win, {type: 'machineChanged', machine: ''});
    assert.strictEqual(el(win, 'chat-machine').value, '');
    assert.ok(
      panelRequests(posted, from).some(
        m => m.type === 'getCronJobs' && m.machine === undefined,
      ),
    );
    // The daemon binding the active tab elsewhere (another surface's
    // submit of a chat with no pick of its own here) moves them as well.
    const fresh = win._testApi.openTabs().find(t => t.id !== home).id;
    win._testApi.switchToTab(fresh);
    from = posted.length;
    send(win, {type: 'tabMachine', tabId: fresh, machine: 'office'});
    assert.ok(
      panelRequests(posted, from).some(
        m => m.type === 'getCronJobs' && m.machine === 'office',
      ),
    );
    assert.strictEqual(el(win, 'chat-machine').value, 'office');
  });

  await test('Machines: a machine change closes a Schedule row editor', () => {
    // A row's editor edits a job of the machine left behind: it closes,
    // its draft dropped, whoever changed the machine, and the next
    // machine's rows open none, not even on a job of the same id.
    const {win} = pageShowingThisMachine();
    showApp(win, 'schedule');
    const list = el(win, 'meta-schedule-list');
    const editor = () => list.querySelector('form.sidebar-inline-form');
    const edit = () =>
      list.querySelector('[aria-label="Edit the job"]').click();
    const active = win._testApi.getActiveTabId();
    edit();
    editor().elements.name.value = 'Typed at home';
    // The daemon binds the tab to office (a submit on another surface).
    send(win, {type: 'tabMachine', tabId: active, machine: 'office'});
    assert.ok(held(win, 'schedule'), 'the subpanel is out of reach');
    send(win, {
      type: 'cronJobs',
      forwarded: true,
      machine: 'office',
      jobs: [job({id: 'home-job', name: 'Office job'})],
    });
    assert.strictEqual(editor(), null, 'no editor on office');
    eq(jobNames(win), ['Office job']);
    // A new chat (this machine): the editor opened on office closes,
    // and one opened at home shows the job as stored.
    edit();
    assert.ok(editor(), 'the editor is open');
    win._testApi.createNewTab();
    assert.ok(
      held(win, 'schedule'),
      'nothing can be typed or saved while the machine answers',
    );
    send(win, {
      type: 'cronJobs',
      jobs: [job({id: 'home-job', name: 'Home job'})],
    });
    assert.strictEqual(editor(), null, 'no editor at home');
    edit();
    assert.strictEqual(editor().elements.name.value, 'Home job');
    // The user's pick closes it too.
    pickMachine(win, 'gpu-box');
    send(win, {
      type: 'cronJobs',
      forwarded: true,
      machine: 'gpu-box',
      jobs: [job({id: 'g1', name: 'GPU job'})],
    });
    assert.strictEqual(editor(), null, 'no editor on gpu-box');
    eq(jobNames(win), ['GPU job']);
  });

  await test('Machines: a connect waiting on one machine does not re-probe another, and only its machine ends the wait', () => {
    const {win, posted, intervals} = pageShowingThisMachine();
    showApp(win, 'connectors');
    const home = win._testApi.getActiveTabId();
    const poll = intervals.find(i => i.ms === 30000);
    pickMachine(win, 'gpu-box');
    send(win, {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: APPS,
      checkedAt: 2,
    });
    // A draft keeps the home chat open when the connect chat opens.
    el(win, 'task-input').value = 'my draft';
    el(win, 'task-input').dispatchEvent(
      new win.Event('input', {bubbles: true}),
    );
    clickApp(win, 'slack');
    addAccount(win);
    // The connect chat (on gpu-box) is shown: its polls re-probe gpu-box.
    const connectTab = win._testApi.getActiveTabId();
    let from = posted.length;
    poll.cb();
    eq(
      posted.slice(from).filter(m => m.type === 'getAppsStatus'),
      [{type: 'getAppsStatus', refresh: true, machine: 'gpu-box'}],
    );
    // Back on the home chat, brought home: this daemon is not
    // re-probed for gpu-box's wait, and this daemon's connected Slack
    // does not end it.
    win._testApi.switchToTab(home);
    pickMachine(win, '');
    const connected = APPS.map(a =>
      a.name === 'slack' ? Object.assign({}, a, {authenticated: true}) : a,
    );
    send(win, {type: 'appsStatus', apps: connected, checkedAt: 3});
    from = posted.length;
    poll.cb();
    eq(
      posted.slice(from).filter(m => m.type === 'getAppsStatus'),
      [{type: 'getAppsStatus'}],
    );
    // Back on gpu-box, whose first re-probe is still unanswered: the poll
    // asks for the cached answer, and the next re-probe waits for that
    // one's reply (P258-3).
    win._testApi.switchToTab(connectTab);
    from = posted.length;
    poll.cb();
    eq(
      posted.slice(from).filter(m => m.type === 'getAppsStatus'),
      [{type: 'getAppsStatus', machine: 'gpu-box'}],
    );
    // gpu-box reporting Slack connected ends the wait.
    send(win, {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: connected,
      checkedAt: 4,
    });
    from = posted.length;
    poll.cb();
    eq(
      posted.slice(from).filter(m => m.type === 'getAppsStatus'),
      [{type: 'getAppsStatus', machine: 'gpu-box'}],
    );
  });

  await test('Machines: a poll that finds the header on another machine holds the app views first', () => {
    // The owner chat of the shown report closed on another surface:
    // the side views fall back to the report's own machine with no
    // refresh of the panels; the next poll must not leave this
    // daemon's rows actionable against that machine.  (The stacked
    // layout: there a content tab outlives its owner chat.)
    const {win, posted, intervals} = pageShowingThisMachine({
      desktop: false,
    });
    el(win, 'meta-panel').classList.add('open');
    const poll = intervals.find(i => i.ms === 30000);
    const home = win._testApi.getActiveTabId();
    pickMachine(win, 'gpu-box');
    send(win, {
      type: 'machineWorkDirs',
      machine: 'gpu-box',
      workDir: '/srv/proj',
      recentWorkDirs: [],
      error: '',
    });
    send(win, {
      type: 'tabs_state',
      tabs: [{tabId: home, chatId: 'c-home', title: 'home', workDir: '/ws'}],
    });
    // A file of the gpu-box chat opens as a content tab owned by it.
    send(win, {
      type: 'fileContent',
      tabId: home,
      machine: 'gpu-box',
      path: '/srv/proj/notes.txt',
      name: 'notes.txt',
      content: 'hi\n',
      version: 'v1',
    });
    const report = win._testApi.openTabs().find(t => t.isContentTab);
    assert.ok(report, 'the file opened as a content tab');
    // Its owner is brought home while the report is shown ...
    win._testApi.switchToTab(home);
    pickMachine(win, '');
    send(win, {
      type: 'cronJobs',
      jobs: [job({id: 'local-only', name: 'Home job'})],
    });
    eq(jobNames(win), ['Home job']);
    win._testApi.switchToTab(report.id);
    eq(
      jobNames(win),
      ['Home job'],
      "a content tab keeps its owner chat's machine",
    );
    // ... then closed elsewhere: the report keeps the machine it was
    // opened on, and the next poll targets gpu-box.
    send(win, {type: 'tabs_state', tabs: []});
    assert.strictEqual(
      win._testApi.getActiveTabId(),
      report.id,
      'the report survives',
    );
    const from = posted.length;
    poll.cb();
    const asked = panelRequests(posted, from).find(
      m => m.type === 'getCronJobs',
    );
    assert.strictEqual(
      asked.machine,
      'gpu-box',
      "the poll asks the file's machine",
    );
    assert.ok(
      held(win, 'schedule'),
      "this daemon's rows are out of reach before gpu-box answers",
    );
    send(win, {
      type: 'cronJobs',
      forwarded: true,
      machine: 'gpu-box',
      jobs: [job({id: 'g1', name: 'GPU job'})],
    });
    eq(jobNames(win), ['GPU job']);
  });

  await test('Machines: a file tab shown in place of its chat has no machine of its own: the header stays on its chat\u2019s', () => {
    // The stacked layout, where a content tab replaces the chat under
    // the header, which stays.  The drop-down goes on reading the
    // machine of the chat behind the file, as the file's Task Info
    // does; once that chat is closed elsewhere, both describe where a
    // new chat would run: the global pick.
    const {win} = pageShowingThisMachine({desktop: false});
    const home = win._testApi.getActiveTabId();
    // The chat is still new: the pick keeps it, on gpu-box.
    pickMachine(win, 'gpu-box');
    assert.strictEqual(win._testApi.getActiveTabId(), home);
    send(win, {
      type: 'tabs_state',
      tabs: [{tabId: home, chatId: 'c-home', title: 'home', workDir: '/ws'}],
    });
    send(win, {
      type: 'fileContent',
      tabId: home,
      path: '/ws/notes.txt',
      name: 'notes.txt',
      content: 'hi\n',
      version: 'v1',
    });
    const file = win._testApi.openTabs().find(t => t.isContentTab);
    win._testApi.switchToTab(file.id);
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 2});
    assert.strictEqual(el(win, 'chat-machine').value, 'gpu-box');
    assert.strictEqual(el(win, 'meta-machine').textContent, 'gpu-box');
    send(win, {type: 'tabs_state', tabs: []});
    assert.strictEqual(win._testApi.getActiveTabId(), file.id);
    send(win, {
      type: 'configData',
      config: {last_machine: 'office'},
      machine: 'laptop',
    });
    // The new global pick, by its label.
    assert.strictEqual(el(win, 'meta-machine').textContent, 'office-pc');
    assert.strictEqual(el(win, 'chat-machine').value, 'office');
  });

  // ---- The machine drop-down lists this daemon's registry, whatever machine is picked ----

  // gpu-box's registry: gpu-box itself (its daemon's host name) and the
  // machine it registered, labelled by its host name.
  const GPU_REGISTRY = [
    {
      name: 'gpu-host',
      address: 'https://10.0.0.9:8787',
      ip: '10.0.0.9',
      port: 8787,
      local: true,
      status: 'reachable',
      error: '',
    },
    {
      name: 'lab',
      label: 'lab-pc',
      address: 'ssh me@lab',
      ip: 'lab',
      port: 0,
      local: false,
      status: 'reachable',
      error: '',
    },
  ];

  const dropDownOptions = win =>
    Array.from(el(win, 'chat-machine').options).map(o => o.textContent);

  /** gpu-box's forwarded `machines` reply. */
  function gpuMachines(fields) {
    return Object.assign(
      {
        type: 'machines',
        forwarded: true,
        machine: 'gpu-box',
        machines: GPU_REGISTRY,
        checkedAt: 2,
        action: '',
        error: '',
      },
      fields,
    );
  }

  await test("Machines: the drop-down lists this daemon's registry, never a picked machine's own", () => {
    const {win, posted} = pageShowingThisMachine();
    const options = dropDownOptions(win);
    eq(options, ['laptop', 'gpu-box', 'office-pc (not reachable)']);
    const from = posted.length;
    pickMachine(win, 'gpu-box');
    // gpu-box's registry (a reply an older page asked for, or a push it
    // forwards) names gpu-box's own machines: none of them is one this
    // page can pick.
    send(win, gpuMachines());
    eq(dropDownOptions(win), options, "the drop-down is this daemon's list");
    // This daemon's own push while gpu-box is shown feeds the drop-down.
    const newBox = {
      name: 'new-box',
      address: 'ssh me@new',
      ip: 'new',
      port: 1,
      local: false,
      status: 'reachable',
      error: '',
    };
    send(win, {
      type: 'machines',
      machines: MACHINES.concat([newBox]),
      checkedAt: 3,
      action: '',
      error: '',
    });
    const listed = options.concat(['new-box']);
    eq(dropDownOptions(win), listed);
    send(win, gpuMachines({machine: 'office', machines: MACHINES}));
    eq(dropDownOptions(win), listed);
    // Back on this machine.  The registry was asked of this daemon each
    // time, never of gpu-box.
    pickMachine(win, '');
    eq(
      posted.slice(from).filter(m => m.type === 'getMachines'),
      [{type: 'getMachines'}, {type: 'getMachines'}],
    );
    send(win, gpuMachines());
    eq(dropDownOptions(win), listed);
  });

  report('sidebarPanels');
}

main();

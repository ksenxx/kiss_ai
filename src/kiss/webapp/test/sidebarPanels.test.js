// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end tests for the right sidebar's Schedule, Apps (headed
// "Connectors" on the page), Spend and Recommendations subpanels and
// for the machine registry of the chat header's drop-down, which is
// asked with them (the sidebarpanels block of media/main.js; the Users
// subpanel has its own suite, usersPanel.test.js):
//
// * a daemon (re)connect requests getCronJobs + getMachines +
//   getAppsStatus + getSkills and a getPackages for the extensions
//   and one for the plugins (the Skills · Extensions · Plugins subpanel,
//   whose own suite is skillsPanel.test.js) + getSpendReport +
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
//   first: a brand's glyph on its colour or a monogram, greyed out and
//   a button for an app that is not connected; the status line is the
//   "N of M connected" count or the failure hint, and names the tile
//   under the pointer or with the keyboard focus;
// * the refresh buttons re-request (apps with refresh: true, spinning
//   until the reply);
// * clicking an app that is not connected launches the connect task:
//   a new internal tab that submits the prompt (drawer closed); while
//   the app waits to be connected (at most 30 minutes) polls re-probe.
//   A finger cannot hover: its first tap names the app and its second
//   connects it, also on a page whose mouse can.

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
  ofType,
  withTeardown,
} = require('./simplify2_harness');

const {makeRunner} = require('./ui_antipattern_harness');
const {freezeClock, chatTabs} = require('./history_helpers');
const {trackWindow, closeWindows} = require('./workdir_helpers');
const {
  installFakeWebSocket,
  readShimJs,
  frames,
  settle,
} = require('./transport_page_helpers');

// The page's clock, frozen so "in 5m" / "23m ago" labels and the day
// keys of the spend grid do not depend on when the suite runs.
const NOW = Date.UTC(2026, 0, 15, 20, 0, 0);

const {test: runTest, report} = makeRunner();
// Each test's windows are closed once it has settled.
const test = withTeardown(runTest, closeWindows);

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
 * when the browser could not fetch it.
 */
function makePage(opts) {
  const {desktop = true, sockets, logos = true} = opts || {};
  let intervals;
  let tick;
  // jsdom has no ResizeObserver: record the observers so a test can
  // fire a resize by hand.
  const observers = [];
  const {win, posted} = makeChatPage({
    bodyClass: 'remote-chat',
    extraScripts: logos
      ? ['marked.min.js', 'connectorLogos.js']
      : ['marked.min.js'],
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
  trackWindow(win);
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

/** deepStrictEqual across realms: jsdom objects have foreign prototypes. */
function eq(actual, expected, message) {
  assert.deepStrictEqual(JSON.parse(JSON.stringify(actual)), expected, message);
}

function el(win, id) {
  return win.document.getElementById(id);
}

/** The aria-labels of a subpanel row's buttons, in order. */
function rowButtonLabels(row) {
  return Array.from(
    row.querySelectorAll('.sidebar-panel-row-top > button'),
    b => b.getAttribute('aria-label'),
  );
}

/**
 * The buttons of subpanel *id*'s header, in order: the fold toggle by
 * its text, the others by their aria-label.
 */
function headerButtons(win, id) {
  return Array.from(
    el(win, id).querySelectorAll('.meta-section-hdr button'),
    b => b.getAttribute('aria-label') || b.textContent.trim(),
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
 * The question the Connectors grid asks about a connected app: its box
 * in the grid (null when nothing is asked).
 */
function appQuestion(win) {
  return win.document.querySelector('#meta-apps-list > .app-ask');
}

/** The question's buttons, in order. */
function questionButtons(win) {
  return Array.from(appQuestion(win).querySelectorAll('button'));
}

/** The labels of the question's buttons, in order. */
function questionLabels(win) {
  return questionButtons(win).map(b => b.textContent);
}

/** Press the question's button labelled *label*. */
function pressQuestion(win, label) {
  questionButtons(win)
    .find(b => b.textContent === label)
    .click();
}

/** The Connectors status line's text. */
function appsStatus(win) {
  return el(win, 'meta-apps-status').textContent;
}

/**
 * Click *target* with a pointer of *pointerType* ('mouse', 'touch' for
 * a finger, 'pen'): the pointer goes down, then the click a browser
 * makes of it (its first, so `detail` is 1; a key's click has 0).
 */
function pointerClick(win, target, pointerType) {
  target.dispatchEvent(
    new win.PointerEvent('pointerdown', {bubbles: true, pointerType}),
  );
  target.dispatchEvent(new win.MouseEvent('click', {bubbles: true, detail: 1}));
}

/** Tap *target* as a finger does. */
function tap(win, target) {
  pointerClick(win, target, 'touch');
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

// The Schedule subpanel's Pacific-time rendering of a run time.
function pt(t) {
  return new Intl.DateTimeFormat('en-US', {
    timeZone: 'America/Los_Angeles',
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
 * APPS with Slack connected, as the daemon reports an app that has a
 * gateway mode (`gateway`) with its task channel: *channel* is the
 * chats it takes tasks from and its last check's error, or null.
 */
function appsWithSlack(channel) {
  return APPS.map(a =>
    a.name === 'slack'
      ? {...a, authenticated: true, gateway: true, channel: channel}
      : a,
  );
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
  await test('the daemon coming up requests the five subpanels and the machine registry once; the poll starts on the first reply', () => {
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
    // The Machines subpanel is gone: the registry feeds the chat
    // header's drop-down alone.
    assert.strictEqual(el(win, 'meta-machines'), null);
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

  await test('the empty Schedule shows a hint; rows show badges, runs and tooltips', () => {
    const {win} = makePage();
    send(win, {type: 'cronJobs', jobs: []});
    // A job is scheduled by asking for it in the chat: the header has
    // no add button for the hint to point at.
    assert.strictEqual(
      el(win, 'meta-schedule-status').textContent,
      'No scheduled jobs. Ask Sorcar to schedule one, e.g. "every morning at 9 summarize my email".',
    );
    eq(headerButtons(win, 'meta-schedule'), ['Schedule', 'Refresh schedule']);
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
        job({id: 'a', name: 'Digest', nextRunAt: times.a, lastStatus: 'ok'}),
        job({
          id: 'b',
          name: 'Backup',
          kind: 'command',
          what: 'rsync -a src dst',
          running: true,
          nextRunAt: times.b,
        }),
        job({id: 'c', name: 'Weekly', nextRunAt: times.c}),
        job({id: 'd', name: 'Soon', nextRunAt: times.d}),
        job({id: 'e', name: 'No next run'}),
        job({id: 'f', name: 'Old', enabled: false, lastRunAt: times.f}),
        job({id: 'g', name: 'Never ran', enabled: false}),
      ],
    });
    assert.strictEqual(el(win, 'meta-schedule-status').textContent, '');
    const rows = Array.from(el(win, 'meta-schedule-list').children);
    // A row's second line: its next (or, paused, last) run alone, never
    // the job's schedule; null for a row that has no such line.
    const sub = r => {
      const line = r.querySelector('.sidebar-panel-sub');
      return line ? line.textContent : null;
    };
    const badge = r => {
      const b = r.querySelector('.sidebar-panel-badge');
      return b ? b.textContent : '';
    };
    assert.strictEqual(rows.length, 7);
    assert.strictEqual(
      rows[0].querySelector('.sidebar-panel-name').textContent,
      'Digest',
    );
    assert.strictEqual(sub(rows[0]), `next ${pt(times.a)} (in 5m)`);
    assert.strictEqual(rows[0].dataset.tooltip, 'do it\n\nLast run: ok');
    assert.strictEqual(
      rows[0].title,
      '',
      'no native title: the custom tooltip shows the task',
    );
    assert.strictEqual(badge(rows[0]), '');
    assert.strictEqual(badge(rows[1]), 'running');
    assert.strictEqual(sub(rows[1]), `next ${pt(times.b)} (in 3h)`);
    assert.strictEqual(rows[1].dataset.tooltip, '$ rsync -a src dst');
    assert.strictEqual(sub(rows[2]), `next ${pt(times.c)} (in 3d)`);
    assert.strictEqual(sub(rows[3]), `next ${pt(times.d)} (now)`);
    assert.strictEqual(sub(rows[4]), null, 'no next run: no second line');
    assert.ok(rows[5].classList.contains('paused'));
    assert.strictEqual(badge(rows[5]), 'paused');
    assert.strictEqual(sub(rows[5]), `last ${pt(times.f)} (2h ago)`);
    assert.strictEqual(sub(rows[6]), null, 'never ran: no second line');
  });

  await test('Schedule run times are Pacific time whatever the viewer zone', () => {
    const {win} = makePage();
    // 2026-09-27 12:00 UTC is 5:00 AM PDT; 2026-12-01 17:00 UTC is 9:00 AM PST.
    send(win, {
      type: 'cronJobs',
      jobs: [
        job({id: 's', name: 'Summer', nextRunAt: Date.UTC(2026, 8, 27, 12, 0)}),
        job({id: 'w', name: 'Winter', nextRunAt: Date.UTC(2026, 11, 1, 17, 0)}),
      ],
    });
    const subs = Array.from(el(win, 'meta-schedule-list').children).map(
      r => r.querySelector('.sidebar-panel-sub').textContent,
    );
    assert.match(subs[0], /^next Sun, Sep 27, 5:00\s?AM PDT \(/);
    assert.match(subs[1], /^next Tue, Dec 1, 9:00\s?AM PST \(/);
  });

  await test('Schedule rows: edit, run now, pause / resume, copy and delete buttons', () => {
    const {win, posted} = makePage();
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
    eq(rowButtonLabels(rows[0]), [
      'Edit the job',
      'Run the job now',
      'Disable the job',
      'Copy the scheduled task to clipboard',
      'Delete the job',
    ]);
    eq(rowButtonLabels(rows[1]), [
      'Edit the job',
      'Run the job now',
      'Disable the job',
      'Copy the scheduled command to clipboard',
      'Delete the job',
    ]);
    assert.strictEqual(rowButtonLabels(rows[2])[2], 'Enable the job');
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
    // Delete is a two-step inline confirm: the trash icon only reveals
    // Delete / Cancel; Cancel posts nothing, Delete posts the removal.
    posted.length = 0;
    const del = button(rows[0], 'Delete the job');
    del.click();
    const confirm = rows[0].querySelector('.sidebar-item-confirm');
    assert.strictEqual(confirm.style.display, '');
    assert.strictEqual(del.style.display, 'none');
    confirm.querySelector('.sidebar-confirm-no').click();
    eq(posted, []);
    assert.strictEqual(confirm.style.display, 'none');
    del.click();
    confirm.querySelector('.sidebar-confirm-yes').click();
    eq(posted, [{type: 'cronAction', action: 'remove', jobId: 'a'}]);
    // Answering Delete spends the button but keeps the question in
    // place until the reply rebuilds the row: a double click can
    // neither post the removal twice nor land on the row under it.
    assert.strictEqual(confirm.style.display, '');
    assert.ok(confirm.querySelector('.sidebar-confirm-yes').disabled);
    confirm.querySelector('.sidebar-confirm-yes').click();
    eq(posted, [{type: 'cronAction', action: 'remove', jobId: 'a'}]);
    // A poll reply, or the reply to another job's removal, rebuilds the
    // row while the removal is on its way: the question is still
    // answered, so its Delete stays spent.
    send(win, {type: 'cronJobs', jobs: [job({id: 'a'})]});
    send(win, {
      type: 'cronJobs',
      jobs: [job({id: 'a'})],
      action: 'remove',
      jobId: 'c',
    });
    const waiting = el(win, 'meta-schedule-list').querySelector(
      '.sidebar-panel-row',
    );
    assert.notStrictEqual(waiting, rows[0], 'the replies rebuilt the row');
    assert.strictEqual(
      waiting.querySelector('.sidebar-item-confirm').style.display,
      '',
    );
    assert.ok(waiting.querySelector('.sidebar-confirm-yes').disabled);
    waiting.querySelector('.sidebar-confirm-yes').click();
    eq(posted, [
      {type: 'cronAction', action: 'remove', jobId: 'a'},
      {type: 'getAppsStatus'},
    ]);
    // The reply to an action carries the action (a removal's names its
    // job), and an error when the daemon refused it: shown on the status
    // line, cleared by the next clean reply.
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
    send(win, {type: 'cronJobs', jobs: [job({id: 'a'})]});
    assert.strictEqual(status.textContent, '');
    assert.ok(!status.classList.contains('is-error'));
    // The refused removal's reply rebuilt the row: the daemon has
    // answered, so the question comes back with a live Delete.
    const row = el(win, 'meta-schedule-list').querySelector(
      '.sidebar-panel-row',
    );
    assert.notStrictEqual(row, rows[0], 'the reply rebuilt the row');
    assert.strictEqual(
      row.querySelector('.sidebar-item-confirm').style.display,
      '',
    );
    assert.ok(!row.querySelector('.sidebar-confirm-yes').disabled);
    // Cancel folds it; the trash icon is back.
    row.querySelector('.sidebar-confirm-no').click();
    assert.strictEqual(
      row.querySelector('.sidebar-item-confirm').style.display,
      'none',
    );
    assert.strictEqual(
      row.querySelector('.sidebar-item-delete').style.display,
      '',
    );
    // A question still open when a poll reply rebuilds the list is asked
    // again in the new row, with the keyboard where it was.
    button(row, 'Delete the job').click();
    row.querySelector('.sidebar-confirm-yes').focus();
    send(win, {type: 'cronJobs', jobs: [job({id: 'a'})]});
    const rebuilt = el(win, 'meta-schedule-list').querySelector(
      '.sidebar-panel-row',
    );
    assert.notStrictEqual(rebuilt, row, 'the reply rebuilt the row');
    assert.strictEqual(
      rebuilt.querySelector('.sidebar-item-confirm').style.display,
      '',
    );
    assert.strictEqual(
      win.document.activeElement,
      rebuilt.querySelector('.sidebar-confirm-yes'),
    );
    // With the keyboard gone elsewhere meanwhile (the composer), the
    // question is asked again and the keyboard stays where it went.
    el(win, 'task-input').focus();
    send(win, {type: 'cronJobs', jobs: [job({id: 'a'})]});
    const again = el(win, 'meta-schedule-list').querySelector(
      '.sidebar-panel-row',
    );
    assert.notStrictEqual(again, rebuilt, 'the reply rebuilt the row');
    assert.strictEqual(
      again.querySelector('.sidebar-item-confirm').style.display,
      '',
    );
    assert.strictEqual(win.document.activeElement, el(win, 'task-input'));
    // A row gone from the reply has nothing to restore.
    send(win, {type: 'cronJobs', jobs: []});
    assert.strictEqual(
      el(win, 'meta-schedule-list').querySelector('.sidebar-item-confirm'),
      null,
    );
  });

  await test('Schedule rows: the edit button opens an in-place editor that saves or cancels', () => {
    const {win, posted} = makePage();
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
    const {win} = makePage();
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
    const {win, posted} = makePage();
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
    const {win, posted} = makePage();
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
    const {win} = makePage({sockets});
    sockets[0].fireOpen();
    sockets[0].fireMessage({type: 'auth_ok'});
    sockets[0].fireMessage({type: 'pong'});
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

  await test('each Schedule row copies its exact task and shows it in the tooltip', async () => {
    const {win} = makePage();
    const {writes} = stubClipboard(win);
    // A prompt with newlines, quotes and a shell-looking line: the
    // clipboard and the tooltip get it verbatim, never a summary.
    const prompt =
      'Call the run_agent tool IMMEDIATELY with:\n' +
      "  agent = 'src/kiss/agents/seas/rsi7d_sea.py'\n" +
      '  task  = "all. Work inside this checkout."\n\n' +
      "Use 'claude-fable-5-1' for all tasks.";
    send(win, {
      type: 'cronJobs',
      jobs: [
        job({
          id: 'p',
          name: 'Weekly rsi7d',
          what: prompt,
          lastStatus: 'ok in 12m',
        }),
        job({id: 'c', name: 'Sync', kind: 'command', what: 'rsync -a src dst'}),
        job({id: 'n', name: 'No text', what: null}),
      ],
    });
    const rows = Array.from(el(win, 'meta-schedule-list').children);
    const copies = rows.map(r =>
      r.querySelector('.sidebar-panel-row-top > .sidebar-item-copy'),
    );
    assert.ok(
      copies.every(Boolean),
      'every row has a copy button on its name line',
    );
    assert.strictEqual(
      copies[0].getAttribute('aria-label'),
      'Copy the scheduled task to clipboard',
    );
    assert.strictEqual(copies[0].dataset.tooltip, 'Copy the scheduled task');
    assert.strictEqual(
      copies[1].getAttribute('aria-label'),
      'Copy the scheduled command to clipboard',
    );
    assert.strictEqual(copies[1].dataset.tooltip, 'Copy the scheduled command');

    copies[0].click();
    copies[1].click();
    copies[2].click();
    await new Promise(r => setImmediate(r));
    eq(
      writes,
      [prompt, 'rsync -a src dst', ''],
      'the exact prompt or command, unchanged',
    );
    assert.ok(
      copies[0].classList.contains('copied'),
      'the button flashes a check mark',
    );

    // The row's tooltip is the same text (commands prefixed "$ "),
    // then the last run's outcome; it opens on keyboard focus too.
    assert.strictEqual(
      rows[0].dataset.tooltip,
      prompt + '\n\nLast run: ok in 12m',
    );
    assert.strictEqual(rows[1].dataset.tooltip, '$ rsync -a src dst');
    assert.strictEqual(rows[2].dataset.tooltip, '');
    assert.strictEqual(rows[0].tabIndex, 0, 'rows take keyboard focus');
    const tip = win.document.getElementById('custom-tooltip');
    rows[0].dispatchEvent(new win.FocusEvent('focusin', {bubbles: true}));
    assert.ok(tip.classList.contains('visible'));
    assert.strictEqual(tip.textContent, prompt + '\n\nLast run: ok in 12m');
    rows[0].dispatchEvent(new win.FocusEvent('focusout', {bubbles: true}));
    assert.ok(!tip.classList.contains('visible'));
    // Hovering the copy button shows its own tooltip, not the task.
    copies[1].dispatchEvent(new win.FocusEvent('focusin', {bubbles: true}));
    assert.strictEqual(tip.textContent, 'Copy the scheduled command');
  });

  await test('a tooltip that would run off the bottom or right edge stays on screen', () => {
    const {win} = makePage();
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
  // this case keeps its code (the focus refresh and a chat's own pick
  // included) under the sidebarPanels.coverage.js gate, which runs this
  // file alone.
  await test('Machines: the chat header drop-down lists the reachable ones, marks a remote pick, and a focus refreshes the list', () => {
    const {win, posted} = makePage();
    const select = el(win, 'chat-machine');
    send(win, {type: 'configData', config: {}, machine: 'laptop'});
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    eq(
      Array.from(select.options).map(o => o.value),
      ['', 'gpu-box'],
      'this machine, then the reachable registered ones',
    );
    pickMachine(win, 'gpu-box');
    assert.ok(select.classList.contains('remote'));
    // A machine's row names the brand installed there: its welcome
    // screen greets with it (welcomeBrand.test.js has the rest).
    const greeting = () => el(win, 'welcome').querySelector('h2').textContent;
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
    assert.strictEqual(greeting(), 'Welcome to Loop');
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
    posted.length = 0;
    select.dispatchEvent(new win.Event('focus'));
    eq(
      types(posted),
      ['getMachines'],
      'reaching for the list asks for a fresh one',
    );
  });

  await test('Connectors: a grid of logo tiles, connected first; the count; the failure hint', () => {
    const {win} = makePage();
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
    // A connected app is a button too: its click asks what to do with
    // the app (an app without a gateway mode can only be disconnected).
    const brave = tiles[0].firstChild;
    assert.strictEqual(tiles[0].children.length, 1);
    assert.strictEqual(brave.tagName, 'BUTTON');
    assert.strictEqual(brave.type, 'button');
    assert.strictEqual(brave.className, 'app-tile-main');
    assert.strictEqual(
      brave.title,
      'Brave Search: connected. Click to disconnect',
    );
    assert.strictEqual(brave.getAttribute('aria-label'), brave.title);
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
    // Any other app is a button that connects it.
    const matrix = tiles[2].firstChild;
    assert.strictEqual(matrix.tagName, 'BUTTON');
    assert.strictEqual(matrix.type, 'button');
    assert.strictEqual(
      matrix.title,
      'Matrix: status unknown (TimeoutError). Click to connect in a new task',
    );
    assert.strictEqual(matrix.getAttribute('aria-label'), matrix.title);
    const slack = tiles[3].firstChild;
    assert.strictEqual(slack.tagName, 'BUTTON');
    assert.ok(!slack.hasAttribute('role'));
    assert.strictEqual(
      slack.title,
      'Slack: not connected. Click to connect in a new task',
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
    const {win} = makePage();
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
      'Phone Control: connected. Click to disconnect',
    );
    // A page that could not load the logos shows every app that way.
    const bare = makePage({logos: false}).win;
    send(bare, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    eq(
      appTiles(bare).map(t => t.textContent),
      ['BS', 'Gm', 'Ma', 'Sl'],
    );
  });

  await test('Connectors: a glyph is white on its brand colour, dark on a colour too light for white', () => {
    const {win} = makePage();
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
    const {win, posted} = makePage();
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    const line = el(win, 'meta-apps-status');
    const list = el(win, 'meta-apps-list');
    const leave = () =>
      list.dispatchEvent(
        new win.PointerEvent('pointerleave', {pointerType: 'mouse'}),
      );
    const SLACK = 'Slack: not connected. Click to connect in a new task';
    const GMAIL = 'Gmail: connected. Click to disconnect';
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
      'Matrix: status unknown (TimeoutError). Click to connect in a new task',
    );
    // ... and beside the tiles, or off the grid, the line counts.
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
    // so the Tab key stops there.  Its click connects nothing: it asks
    // what to do with the app, and Cancel hands the focus back.
    const gmail = appTile(win, 'gmail').firstChild;
    assert.strictEqual(gmail.tabIndex, 0);
    tabTo(win, gmail);
    assert.strictEqual(line.textContent, GMAIL);
    gmail.click();
    assert.strictEqual(ofType(posted, 'submit').length, 0);
    pressQuestion(win, 'Cancel');
    assert.strictEqual(win.document.activeElement, gmail);
    win.document.activeElement.blur();
    assert.strictEqual(line.textContent, '2 of 4 connected');
    // ... and the pointer's tile comes before it.
    tabTo(win, slackButton(win));
    pointAt(win, appTile(win, 'gmail'));
    assert.strictEqual(line.textContent, GMAIL);
    win.document.activeElement.blur();
    // A mouse points with its position: a button of it or a finger
    // going down elsewhere (which ends a tap's pointing, below) changes
    // nothing, and no more does a finger leaving the grid.
    pointAt(win, slackButton(win));
    for (const pointerType of ['mouse', 'touch']) {
      el(win, 'task-input').dispatchEvent(
        new win.PointerEvent('pointerdown', {bubbles: true, pointerType}),
      );
      assert.strictEqual(line.textContent, SLACK);
    }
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

  await test("Connectors: a finger's first tap names an app and its second connects it, on a page with a mouse too", () => {
    // Review 2026-11-29: the two taps were asked of a page whose
    // primary pointer cannot hover (a phone's), so a finger on the
    // screen of a laptop connected an app it had seen the logo of and
    // no more.  This page is the desktop's: its mouse hovers.
    const {win, posted} = makePage();
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    const line = el(win, 'meta-apps-status');
    const pointed = () =>
      appTiles(win)
        .filter(t => t.classList.contains('is-tapped'))
        .map(t => t.dataset.app);
    const submits = () => ofType(posted, 'submit').length;
    const matrix = appTile(win, 'matrix').querySelector('button');
    const SLACK_TAPPED = 'Slack is not connected. Tap again to connect.';
    // A finger's pointer events and the mouse events a browser makes
    // of a tap point at nothing: the tap's click does.
    pointAt(win, slackButton(win), 'touch');
    assert.strictEqual(line.textContent, '2 of 4 connected');
    tap(win, slackButton(win));
    assert.strictEqual(submits(), 0, 'a first tap launches no task');
    assert.strictEqual(line.textContent, SLACK_TAPPED);
    eq(pointed(), ['slack']);
    // A tap on another tile moves the selection there ...
    tap(win, matrix);
    assert.strictEqual(
      line.textContent,
      'Matrix: status unknown (TimeoutError). Tap again to connect.',
    );
    eq(pointed(), ['matrix']);
    // ... a connected app's tile is named too, and its first tap asks
    // what to do with the app: the question names it and costs nothing ...
    tap(win, appTile(win, 'gmail').firstChild);
    assert.strictEqual(line.textContent, 'Gmail: connected');
    eq(pointed(), ['gmail']);
    eq(questionLabels(win), ['Disconnect', 'Cancel']);
    pressQuestion(win, 'Cancel');
    assert.strictEqual(appQuestion(win), null);
    eq(posted.filter(m => m.type === 'appAction' || m.type === 'submit'), []);
    // ... and a tap beside the tiles, or elsewhere on the page, ends it.
    tap(win, el(win, 'meta-apps-list'));
    assert.strictEqual(line.textContent, '2 of 4 connected');
    eq(pointed(), []);
    tap(win, el(win, 'meta-apps-list'));
    tap(win, slackButton(win));
    tap(win, el(win, 'task-input'));
    assert.strictEqual(line.textContent, '2 of 4 connected');
    eq(pointed(), []);
    tap(win, matrix);
    tap(win, slackButton(win));
    assert.strictEqual(submits(), 0, 'two taps on two tiles launch no task');
    // The mouse over the tapped tile takes the pointing over (the ring
    // goes).  A tap there is a first one all the same: the status line
    // named the app for the mouse, and the finger's user may not have
    // read it.
    pointAt(win, slackButton(win));
    eq(pointed(), []);
    assert.strictEqual(
      line.textContent,
      'Slack: not connected. Click to connect in a new task',
    );
    tap(win, slackButton(win));
    assert.strictEqual(submits(), 0, 'a first tap on the tile under the mouse');
    assert.strictEqual(line.textContent, SLACK_TAPPED);
    eq(pointed(), ['slack']);
    // A pen taps like a finger: on another tile it points there.
    pointerClick(win, matrix, 'pen');
    assert.strictEqual(submits(), 0);
    eq(pointed(), ['matrix']);
    // The second tap on the same tile connects its app.
    tap(win, slackButton(win));
    tap(win, slackButton(win));
    assert.strictEqual(submits(), 1);
    assert.ok(slackButton(win).disabled);
    assert.strictEqual(line.textContent, 'A task is connecting Slack');
    tap(win, slackButton(win));
    assert.strictEqual(submits(), 1);
    // The mouse points by being over a tile, so its first click
    // connects, after a finger was down on the page too ...
    pointAt(win, matrix);
    eq(pointed(), []);
    pointerClick(win, matrix, 'mouse');
    assert.strictEqual(submits(), 2);
    // ... and so does a key's click on the tile with the focus (a
    // click no pointer made).
    const other = makePage();
    send(other.win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    tap(other.win, el(other.win, 'task-input'));
    slackButton(other.win).click();
    assert.strictEqual(ofType(other.posted, 'submit').length, 1);
  });

  await test('Connectors: a tile is disabled while its task runs; a second click launches nothing', () => {
    // Audit 2026-10-18: the app stayed an enabled "Connect" after the
    // click, so a second click (or one on the tile the next probe
    // repainted) opened a second connect chat for the same app.
    const {win, posted} = makePage();
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    const connecting = name =>
      appTile(win, name).classList.contains('connecting');
    assert.ok(!connecting('slack'));
    slackButton(win).click();
    assert.strictEqual(
      ofType(posted, 'submit').length,
      1,
      'the first click opens the connect chat',
    );
    assert.ok(
      slackButton(win).disabled,
      'the tile is disabled while the task runs',
    );
    assert.ok(connecting('slack'));
    assert.strictEqual(slackButton(win).title, 'A task is connecting Slack');
    assert.strictEqual(
      slackButton(win).getAttribute('aria-label'),
      'A task is connecting Slack',
    );
    // A scripted activation of the disabled tile (a `click()` is a
    // no-op on it), or a click that lands on its cell, launches
    // nothing either.
    slackButton(win).dispatchEvent(
      new win.MouseEvent('click', {bubbles: true}),
    );
    appTile(win, 'slack').click();
    assert.strictEqual(
      ofType(posted, 'submit').length,
      1,
      'REGRESSION: a second click launched another task',
    );
    // The next probe repaints the tile still waiting ...
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 2});
    assert.ok(slackButton(win).disabled);
    assert.ok(connecting('slack'));
    slackButton(win).click();
    assert.strictEqual(ofType(posted, 'submit').length, 1);
    // ... and the other apps' tiles are untouched.
    assert.ok(!appTile(win, 'matrix').querySelector('button').disabled);
    assert.ok(!connecting('matrix'));
    // Slack found connected ends the wait: its tile can be clicked
    // again, and the click asks instead of launching a task.
    const connected = APPS.map(a =>
      a.name === 'slack' ? Object.assign({}, a, {authenticated: true}) : a,
    );
    send(win, {type: 'appsStatus', apps: connected, checkedAt: 3});
    assert.ok(!slackButton(win).disabled);
    assert.strictEqual(appTile(win, 'slack').className, 'app-tile connected');
    slackButton(win).click();
    assert.strictEqual(ofType(posted, 'submit').length, 1);
    pressQuestion(win, 'Cancel');
    // Disconnected again later (a revoked token): connecting works again.
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 4});
    assert.ok(!slackButton(win).disabled);
    assert.ok(!connecting('slack'));
    slackButton(win).click();
    assert.strictEqual(ofType(posted, 'submit').length, 2);
  });

  await test('Connectors: a click while the daemon is away launches nothing and connecting works after the reconnect', () => {
    // Review 2026-10-18: the click marked the app as connecting although
    // sendMessage holds prompts back while the daemon is away, so no
    // task existed and the app stayed "Connecting…" until the 30 min
    // wait lapsed; it also left the prompt in a new chat's composer.
    const {win, posted} = makePage();
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    const activeTab = win._testApi.getActiveTabId();
    slackButton(win).click();
    assert.strictEqual(
      ofType(posted, 'submit').length,
      0,
      'nothing is submitted while the daemon is away',
    );
    assert.ok(
      !slackButton(win).disabled,
      'REGRESSION: the tile says it is connecting without a task',
    );
    assert.strictEqual(
      appTile(win, 'slack').className,
      'app-tile disconnected',
    );
    assert.strictEqual(
      slackButton(win).title,
      'Slack: not connected. Click to connect in a new task',
    );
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
    // The reconnect's probe leaves the tile enabled, and a click connects.
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 2});
    assert.ok(!slackButton(win).disabled);
    slackButton(win).click();
    assert.strictEqual(
      ofType(posted, 'submit').length,
      1,
      'REGRESSION: Connect stayed dead after the reconnect',
    );
    assert.ok(slackButton(win).disabled);
  });

  await test('Connectors: a click on a connected app asks whether to use it for tasks or to disconnect it', () => {
    const {win, posted} = makePage();
    send(win, {type: 'appsStatus', apps: appsWithSlack(null), checkedAt: 1});
    const line = el(win, 'meta-apps-status');
    const refresh = el(win, 'meta-apps-refresh');
    const sent = () =>
      posted.filter(m => m.type === 'appAction' || m.type === 'submit');
    const message = () =>
      appQuestion(win).querySelector('.app-ask-message').textContent;
    assert.strictEqual(
      slackButton(win).title,
      'Slack: connected. Click to use it for tasks or disconnect',
    );
    assert.strictEqual(appQuestion(win), null);
    // An app with a gateway mode can take tasks: the question offers
    // that, disconnecting and Cancel, which has the focus.  It is
    // asked in the grid, right after the app's tile, and by no
    // notification.
    tabTo(win, slackButton(win));
    slackButton(win).click();
    assert.strictEqual(
      appQuestion(win).previousElementSibling,
      appTile(win, 'slack'),
    );
    assert.strictEqual(win.document.querySelector('.kiss-notification'), null);
    assert.strictEqual(
      appQuestion(win).querySelector('.app-ask-title').textContent,
      'Slack',
    );
    assert.match(
      message(),
      /^Slack is connected\. Use it to send tasks to .+ and receive the results there, or disconnect it\?$/,
    );
    eq(questionLabels(win), ['Use for tasks', 'Disconnect', 'Cancel']);
    assert.strictEqual(win.document.activeElement, questionButtons(win)[2]);
    // The choices are the question's: a screen reader reads it with
    // the one in focus.  A click beside them takes none.
    assert.strictEqual(
      win.document.activeElement.getAttribute('aria-describedby'),
      appQuestion(win).querySelector('.app-ask-message').id,
    );
    appQuestion(win).querySelector('.app-ask-message').click();
    assert.ok(appQuestion(win));
    // Escape cancels: nothing is sent and the tile has the focus again.
    win.document.activeElement.dispatchEvent(
      new win.KeyboardEvent('keydown', {key: 'Escape', bubbles: true}),
    );
    assert.strictEqual(appQuestion(win), null);
    assert.strictEqual(win.document.activeElement, slackButton(win));
    // An app without a gateway mode can only be disconnected, and
    // asking about another app moves the question there.
    appTile(win, 'gmail').firstChild.click();
    eq(questionLabels(win), ['Disconnect', 'Cancel']);
    assert.strictEqual(message(), 'Gmail is connected. Disconnect it?');
    assert.strictEqual(
      appQuestion(win).previousElementSibling,
      appTile(win, 'gmail'),
    );
    slackButton(win).click();
    assert.strictEqual(win.document.querySelectorAll('.app-ask').length, 1);
    assert.strictEqual(
      appQuestion(win).previousElementSibling,
      appTile(win, 'slack'),
    );
    eq(sent(), []);
    // Disconnect goes to the daemon; until its reply the status line
    // says so and the refresh button spins.
    posted.length = 0;
    pressQuestion(win, 'Disconnect');
    assert.strictEqual(appQuestion(win), null);
    eq(posted, [{type: 'appAction', action: 'disconnect', app: 'slack'}]);
    assert.strictEqual(line.textContent, 'Disconnecting Slack\u2026');
    assert.ok(refresh.classList.contains('spinning'));
    // The reply is the fresh status.  The Schedule subpanel listed the
    // app's channel job, so it is asked again.
    posted.length = 0;
    send(win, {type: 'appsStatus', apps: APPS, action: 'disconnect', app: 'slack'});
    assert.strictEqual(
      appTile(win, 'slack').className,
      'app-tile disconnected',
    );
    assert.strictEqual(line.textContent, '2 of 4 connected');
    assert.ok(!refresh.classList.contains('spinning'));
    eq(posted, [{type: 'getCronJobs'}]);
    // A disconnect that did not go through says why, in the error colour.
    const kept = 'Slack still shows as connected after the disconnect.';
    send(win, {
      type: 'appsStatus',
      apps: appsWithSlack(null),
      action: 'disconnect',
      app: 'slack',
      error: kept,
    });
    assert.strictEqual(line.textContent, kept);
    assert.ok(line.classList.contains('is-error'));
    assert.strictEqual(appTile(win, 'slack').className, 'app-tile connected');
    // While the daemon is away no answer could be acted on: a click
    // asks nothing, and a question left open sends nothing.
    slackButton(win).click();
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    posted.length = 0;
    pressQuestion(win, 'Disconnect');
    slackButton(win).click();
    assert.strictEqual(appQuestion(win), null);
    eq(sent(), []);
    // An action under way when the daemon goes away is over for the
    // page: its reply will not come.  The button rests, and the line
    // keeps saying what was under way until the reconnect's reply,
    // which rewrites it also when it finds no tile changed.
    send(win, {type: 'daemonStatus', connected: true});
    slackButton(win).click();
    pressQuestion(win, 'Disconnect');
    assert.ok(refresh.classList.contains('spinning'));
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    assert.ok(!refresh.classList.contains('spinning'));
    assert.strictEqual(line.textContent, 'Disconnecting Slack\u2026');
    assert.ok(!line.classList.contains('is-error'));
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'appsStatus', apps: appsWithSlack(null)});
    assert.strictEqual(line.textContent, '3 of 4 connected');
  });

  await test('Connectors: Use for tasks launches the set-up task; the badge shows the channel and its click stops it', () => {
    const {win, posted, intervals} = makePage();
    send(win, {type: 'appsStatus', apps: appsWithSlack(null), checkedAt: 1});
    const line = el(win, 'meta-apps-status');
    const badge = () => appTile(win, 'slack').querySelector('.app-channel-badge');
    const firstTab = win._testApi.getActiveTabId();
    assert.strictEqual(badge(), null);
    slackButton(win).click();
    pressQuestion(win, 'Use for tasks');
    assert.strictEqual(appQuestion(win), null);
    // The set-up runs as a task in a new chat: it asks for the chat
    // and the senders and hands the gateway to the cron agent.
    const submit = ofType(posted, 'submit')[0];
    const setupTab = win._testApi.getActiveTabId();
    assert.notStrictEqual(setupTab, firstTab);
    assert.strictEqual(submit.tabId, setupTab);
    assert.match(submit.prompt, /^Set up my Slack app as a task channel for /);
    assert.match(submit.prompt, /Which Slack chat takes the tasks/);
    assert.match(submit.prompt, /Who may send tasks there\? By default only me/);
    assert.match(submit.prompt, /run_agent with agent "cron"/);
    assert.match(submit.prompt, /an always-on slack gateway on that chat id/);
    // Meanwhile the tile is drawn working and cannot be clicked.
    const SETTING_UP = 'A task is setting up Slack as a task channel';
    assert.ok(slackButton(win).disabled);
    assert.ok(appTile(win, 'slack').classList.contains('connecting'));
    assert.strictEqual(slackButton(win).title, SETTING_UP);
    slackButton(win).click();
    assert.strictEqual(appQuestion(win), null);
    // A reply without the channel leaves it waiting; the poll asks
    // for no new probe (the channel is read from the schedule).
    send(win, {type: 'appsStatus', apps: appsWithSlack(null), checkedAt: 2});
    assert.ok(slackButton(win).disabled);
    posted.length = 0;
    intervals.find(i => i.ms === 30000).cb();
    eq(ofType(posted, 'getAppsStatus'), [{type: 'getAppsStatus'}]);
    // The reply that reports the channel ends the wait: the logo
    // carries the badge and the tile says which chat takes the tasks.
    const channel = {chats: ['#general'], error: ''};
    send(win, {type: 'appsStatus', apps: appsWithSlack(channel), checkedAt: 3});
    assert.ok(!slackButton(win).disabled);
    assert.ok(!appTile(win, 'slack').classList.contains('connecting'));
    assert.strictEqual(badge().className, 'app-channel-badge');
    assert.strictEqual(badge().parentElement.className, 'app-logo');
    assert.ok(badge().querySelector('svg[aria-hidden="true"]'));
    assert.strictEqual(
      slackButton(win).title,
      'Slack: takes tasks from #general. Click to stop the channel',
    );
    assert.strictEqual(line.textContent, '3 of 4 connected');
    // A click on the badged tile asks whether to stop the channel.
    tabTo(win, slackButton(win));
    slackButton(win).click();
    eq(questionLabels(win), ['Stop channel', 'Cancel']);
    assert.match(
      appQuestion(win).querySelector('.app-ask-message').textContent,
      /takes tasks from #general on Slack and replies there with the results\. Stop this channel\?$/,
    );
    posted.length = 0;
    pressQuestion(win, 'Stop channel');
    eq(posted, [{type: 'appAction', action: 'stopChannel', app: 'slack'}]);
    assert.strictEqual(
      line.textContent,
      'Stopping the task channel of Slack\u2026',
    );
    // The reply has no channel: the badge is gone, and the tile built
    // in place of the one the question was asked from has the focus.
    send(win, {
      type: 'appsStatus',
      apps: appsWithSlack(null),
      action: 'stopChannel',
      app: 'slack',
    });
    assert.strictEqual(badge(), null);
    assert.strictEqual(win.document.activeElement, slackButton(win));
    assert.strictEqual(
      slackButton(win).title,
      'Slack: connected. Click to use it for tasks or disconnect',
    );
    // A channel whose last check failed has its badge in the error
    // colour, and the tile and the question say so.
    const failing = {chats: ['#general', 'D42'], error: 'not_in_channel'};
    send(win, {type: 'appsStatus', apps: appsWithSlack(failing), checkedAt: 4});
    assert.strictEqual(badge().className, 'app-channel-badge is-failing');
    assert.strictEqual(
      slackButton(win).title,
      'Slack: its task channel is failing. Click to stop the channel',
    );
    slackButton(win).click();
    assert.match(
      appQuestion(win).querySelector('.app-ask-message').textContent,
      /takes tasks from #general, D42 on Slack .+\n\nIts last check failed: not_in_channel$/,
    );
    pressQuestion(win, 'Cancel');
  });

  await test("Connectors: the end of an app's task ends its wait and asks for the outcome", () => {
    const {win, posted, intervals} = makePage();
    send(win, {type: 'appsStatus', apps: appsWithSlack(null), checkedAt: 1});
    const matrix = () => appTile(win, 'matrix').querySelector('button');
    // A set-up that was abandoned: its task ends without a channel.
    slackButton(win).click();
    pressQuestion(win, 'Use for tasks');
    const setupTab = win._testApi.getActiveTabId();
    matrix().click();
    const connectTab = win._testApi.getActiveTabId();
    assert.ok(slackButton(win).disabled && matrix().disabled);
    // Another task's end is not theirs.
    posted.length = 0;
    send(win, {type: 'task_done', tabId: 'another-tab', startTs: 1, endTs: 2});
    eq(ofType(posted, 'getAppsStatus'), []);
    // The set-up task's end asks the daemon at once (the channel is
    // read from the schedule, so the cached probe will do), and the
    // reply leaves the tile to be clicked again.
    send(win, {type: 'task_stopped', tabId: setupTab, startTs: 1, endTs: 2});
    eq(ofType(posted, 'getAppsStatus'), [{type: 'getAppsStatus'}]);
    send(win, {type: 'appsStatus', apps: appsWithSlack(null), checkedAt: 2});
    assert.ok(!slackButton(win).disabled);
    assert.ok(matrix().disabled, 'the other task is still running');
    slackButton(win).click();
    eq(questionLabels(win), ['Use for tasks', 'Disconnect', 'Cancel']);
    pressQuestion(win, 'Cancel');
    // A connect task's end asks for a new probe: the sign-in changed.
    posted.length = 0;
    send(win, {type: 'task_done', tabId: connectTab, startTs: 1, endTs: 2});
    eq(ofType(posted, 'getAppsStatus'), [{type: 'getAppsStatus', refresh: true}]);
    send(win, {type: 'appsStatus', apps: appsWithSlack(null), checkedAt: 3});
    assert.ok(!matrix().disabled);
    // A set-up that never ends stops holding the tile after 30 minutes.
    slackButton(win).click();
    pressQuestion(win, 'Use for tasks');
    assert.ok(slackButton(win).disabled);
    const realNow = win.Date.now;
    win.Date.now = () => realNow() + 31 * 60000;
    intervals.find(i => i.ms === 30000).cb();
    win.Date.now = realNow;
    send(win, {type: 'appsStatus', apps: appsWithSlack(null), checkedAt: 4});
    assert.ok(!slackButton(win).disabled);
  });

  await test('Connectors and Schedule show the same jobs: an action in one asks the other again', () => {
    const {win, posted} = makePage();
    send(win, {type: 'appsStatus', apps: appsWithSlack(null), checkedAt: 1});
    const jobs = [job({id: 'gw', name: 'slack gateway'})];
    // A job paused, resumed or removed in the Schedule subpanel may be
    // an app's channel: the Connectors subpanel is asked again ...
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

  await test('Connectors: an app action tells its progress and its failure on the status line, also with the focus back on the tile', () => {
    const {win} = makePage();
    send(win, {type: 'appsStatus', apps: appsWithSlack(null)});
    const line = el(win, 'meta-apps-status');
    const refresh = el(win, 'meta-apps-refresh');
    const SLACK = 'Slack: connected. Click to use it for tasks or disconnect';
    // By keyboard: Tab to the tile, Enter, Tab to Disconnect, Enter.
    // The question hands the focus back to the tile, which the line
    // names while it has the keyboard's focus.
    tabTo(win, slackButton(win));
    assert.strictEqual(line.textContent, SLACK);
    slackButton(win).click();
    tabTo(win, questionButtons(win)[1]);
    win.document.activeElement.click();
    assert.strictEqual(win.document.activeElement, slackButton(win));
    assert.ok(slackButton(win).matches(':focus-visible'));
    // The line tells of the action all the same, as a live region ...
    assert.strictEqual(line.textContent, 'Disconnecting Slack\u2026');
    assert.strictEqual(line.getAttribute('aria-live'), 'polite');
    // ... until the action's own reply.  A poll's reply meanwhile, also
    // one that builds the tile with the focus anew, leaves the line and
    // the spinning refresh button alone, and no other app is asked
    // about: the action may be changing it.
    send(win, {
      type: 'appsStatus',
      apps: appsWithSlack({chats: ['#general'], error: ''}),
    });
    assert.strictEqual(win.document.activeElement, slackButton(win));
    assert.strictEqual(line.textContent, 'Disconnecting Slack\u2026');
    assert.ok(refresh.disabled && refresh.classList.contains('spinning'));
    appTile(win, 'gmail').firstChild.click();
    assert.strictEqual(appQuestion(win), null);
    // ... and then what went wrong with it, in the error colour.
    const failed = {
      type: 'appsStatus',
      apps: appsWithSlack(null),
      action: 'disconnect',
      app: 'slack',
      error: 'PermissionError: cannot remove the sign-in',
    };
    send(win, failed);
    assert.strictEqual(win.document.activeElement, slackButton(win));
    assert.strictEqual(line.textContent, failed.error);
    assert.ok(line.classList.contains('is-error'));
    assert.strictEqual(line.getAttribute('aria-live'), 'polite');
    assert.ok(!refresh.disabled && !refresh.classList.contains('spinning'));
    // A poll that was in flight during the action is read right after
    // it and brings no news: the failure stays on the line.
    send(win, {type: 'appsStatus', apps: appsWithSlack(null)});
    assert.strictEqual(line.textContent, failed.error);
    assert.ok(line.classList.contains('is-error'));
    // The focus on another tile names that tile again, and so does the
    // mouse over one; the failure is back when the pointer has left.
    tabTo(win, appTile(win, 'gmail').firstChild);
    assert.strictEqual(line.textContent, 'Gmail: connected. Click to disconnect');
    assert.ok(!line.classList.contains('is-error'));
    tabTo(win, slackButton(win));
    slackButton(win).click();
    tabTo(win, questionButtons(win)[1]);
    win.document.activeElement.click();
    send(win, failed);
    assert.strictEqual(line.textContent, failed.error);
    pointAt(win, appTile(win, 'gmail'));
    assert.strictEqual(line.textContent, 'Gmail: connected. Click to disconnect');
    win.document.activeElement.blur();
    el(win, 'meta-apps-list').dispatchEvent(
      new win.PointerEvent('pointerleave', {pointerType: 'mouse'}),
    );
    assert.strictEqual(line.textContent, failed.error);
    // The count is back with a reply that finds a tile changed.
    send(win, {type: 'appsStatus', apps: APPS});
    assert.strictEqual(line.textContent, '2 of 4 connected');
    assert.ok(!line.classList.contains('is-error'));
    send(win, {type: 'appsStatus', apps: appsWithSlack(null)});
    assert.strictEqual(line.textContent, '3 of 4 connected');
    // The reply of an action that went through leaves the line to the
    // tiles again: here to the one the mouse rests on (the reply
    // changes no tile, so none is built anew).
    pointAt(win, appTile(win, 'gmail'));
    tabTo(win, slackButton(win));
    slackButton(win).click();
    tabTo(win, questionButtons(win)[1]);
    win.document.activeElement.click();
    assert.strictEqual(line.textContent, 'Disconnecting Slack\u2026');
    send(win, {
      type: 'appsStatus',
      apps: appsWithSlack(null),
      action: 'disconnect',
      app: 'slack',
    });
    assert.strictEqual(line.textContent, 'Gmail: connected. Click to disconnect');
    // A failure is told with the mouse at rest on a tile too, and
    // while the app is asked about again: the focus on a choice of the
    // question is on no tile.  Back on the tile, the line names tiles.
    slackButton(win).click();
    tabTo(win, questionButtons(win)[1]);
    win.document.activeElement.click();
    send(win, failed);
    assert.strictEqual(line.textContent, failed.error);
    slackButton(win).click();
    assert.strictEqual(win.document.activeElement, questionButtons(win)[2]);
    assert.strictEqual(line.textContent, failed.error);
    pressQuestion(win, 'Cancel');
    assert.strictEqual(line.textContent, 'Gmail: connected. Click to disconnect');
  });

  await test('Connectors: a reply read before the one shown is dropped, and a question goes when its app has changed', () => {
    const {win, posted} = makePage();
    const channel = {chats: ['#general'], error: ''};
    const badge = () => appTile(win, 'slack').querySelector('.app-channel-badge');
    const status = (apps, serial, more) =>
      Object.assign({type: 'appsStatus', apps, run: 'run-a', serial}, more);
    send(win, status(appsWithSlack(channel), 7));
    slackButton(win).click();
    pressQuestion(win, 'Stop channel');
    // The daemon numbers its replies in the order it read the apps in.
    // A poll read before the action and delivered after the action's
    // own reply (another lane to a remote machine) is dropped whole:
    // the badge of the stopped channel stays away.
    send(
      win,
      status(appsWithSlack(null), 9, {action: 'stopChannel', app: 'slack'}),
    );
    assert.strictEqual(badge(), null);
    posted.length = 0;
    send(win, status(appsWithSlack(channel), 8));
    assert.strictEqual(badge(), null);
    assert.strictEqual(appsStatus(win), '3 of 4 connected');
    // A later reading is shown, and so are the first one of a daemon
    // that started anew, whatever its number, and one without a
    // number (an older daemon's).
    send(win, status(appsWithSlack(channel), 10));
    assert.ok(badge());
    send(win, {type: 'appsStatus', apps: appsWithSlack(null), run: 'run-b', serial: 1});
    assert.strictEqual(badge(), null);
    send(win, {type: 'appsStatus', apps: appsWithSlack(channel)});
    assert.ok(badge());
    send(win, {type: 'appsStatus', apps: appsWithSlack(null), run: 'run-b', serial: 1});
    assert.strictEqual(badge(), null);

    // The other order: a poll read after the action arrives before the
    // action's own reply.  None of the older reply's apps are painted
    // (the badge the poll found stays), but it still is the action's
    // outcome: the action is over, its error is on the line and the
    // Schedule subpanel is asked again, once.
    const line = el(win, 'meta-apps-status');
    const refresh = el(win, 'meta-apps-refresh');
    const runB = (apps, serial, more) =>
      Object.assign({type: 'appsStatus', apps, run: 'run-b', serial}, more);
    slackButton(win).click();
    pressQuestion(win, 'Disconnect');
    send(win, runB(appsWithSlack(channel), 3));
    assert.ok(badge());
    assert.strictEqual(line.textContent, 'Disconnecting Slack\u2026');
    posted.length = 0;
    const failure = {action: 'disconnect', app: 'slack', error: 'no such sign-in'};
    send(win, runB(APPS, 2, failure));
    assert.ok(badge());
    assert.strictEqual(line.textContent, failure.error);
    assert.ok(line.classList.contains('is-error'));
    assert.ok(!refresh.classList.contains('spinning'));
    eq(posted, [{type: 'getCronJobs'}]);
    // Without an error the line is back at the count of the apps shown:
    // the failure of the action before is told no more once another
    // is sent, also when the poll in between brought no news.
    slackButton(win).click();
    pressQuestion(win, 'Stop channel');
    send(win, runB(appsWithSlack(channel), 5));
    posted.length = 0;
    send(
      win,
      runB(appsWithSlack(null), 4, {action: 'stopChannel', app: 'slack'}),
    );
    assert.ok(badge());
    assert.strictEqual(line.textContent, '3 of 4 connected');
    assert.ok(!line.classList.contains('is-error'));
    assert.ok(!refresh.classList.contains('spinning'));
    eq(posted, [{type: 'getCronJobs'}]);
    send(win, runB(appsWithSlack(null), 6));
    // A daemon whose action raised answers without apps: none are
    // painted, and what was raised is told all the same.
    slackButton(win).click();
    pressQuestion(win, 'Disconnect');
    posted.length = 0;
    const raised = 'PermissionError: the schedule is read-only';
    send(win, {type: 'appsStatus', action: 'disconnect', app: 'slack', error: raised});
    assert.strictEqual(appTiles(win).length, 4);
    assert.strictEqual(line.textContent, raised);
    assert.ok(!refresh.classList.contains('spinning'));
    eq(posted, [{type: 'getCronJobs'}]);
    posted.length = 0;

    // A question is about an app as its tile was.  A reply that leaves
    // the app as it was leaves the question open ...
    tabTo(win, slackButton(win));
    slackButton(win).click();
    eq(questionLabels(win), ['Use for tasks', 'Disconnect', 'Cancel']);
    send(win, runB(appsWithSlack(null), 7));
    assert.ok(appQuestion(win));
    // ... and one that finds the channel set up (from another page)
    // closes it: its Use for tasks would set up a second channel.  The
    // focus is on the tile built in place of the one it was opened from.
    send(win, runB(appsWithSlack(channel), 8));
    assert.strictEqual(appQuestion(win), null);
    assert.strictEqual(win.document.activeElement, slackButton(win));
    // So does one that finds the app disconnected.
    slackButton(win).click();
    eq(questionLabels(win), ['Stop channel', 'Cancel']);
    send(win, runB(APPS, 9));
    assert.strictEqual(appQuestion(win), null);
    // A reply that changes another app builds the tiles anew around
    // the question, which keeps its place after its app's tile and the
    // focus it holds.
    const gmail = () => appTile(win, 'gmail').firstChild;
    gmail().click();
    send(win, runB(appsWithSlack(null), 10));
    eq(
      Array.from(
        el(win, 'meta-apps-list').children,
        li => li.dataset.app || li.className,
      ),
      ['brave', 'gmail', 'app-ask', 'slack', 'matrix'],
    );
    assert.strictEqual(win.document.activeElement, questionButtons(win)[1]);
    // A question that closes while the focus is elsewhere on the page
    // leaves it there.
    el(win, 'task-input').focus();
    const signedOut = appsWithSlack(null).map(a =>
      a.name === 'gmail' ? {...a, authenticated: false} : a,
    );
    send(win, runB(signedOut, 11));
    assert.strictEqual(appQuestion(win), null);
    assert.strictEqual(win.document.activeElement, el(win, 'task-input'));
    eq(posted, []);
  });

  await test("Connectors: an older daemon's refusal of an app action ends it and says what to do", () => {
    const {win} = makePage();
    send(win, {type: 'appsStatus', apps: appsWithSlack(null)});
    const line = el(win, 'meta-apps-status');
    const refresh = el(win, 'meta-apps-refresh');
    // The refusal answers an action under way: with none (the action
    // is over for the page, another machine being shown by now) it
    // tells nothing.
    send(win, {type: 'error', text: 'Unknown command: appAction'});
    assert.strictEqual(line.textContent, '3 of 4 connected');
    assert.ok(!line.classList.contains('is-error'));
    slackButton(win).click();
    pressQuestion(win, 'Disconnect');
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
  });

  await test('refresh buttons re-request; the connectors one spins until the reply', () => {
    const {win, posted} = makePage();
    posted.length = 0;
    el(win, 'meta-schedule-refresh').click();
    eq(posted, [{type: 'getCronJobs'}]);
    posted.length = 0;
    const btn = el(win, 'meta-apps-refresh');
    assert.strictEqual(btn.getAttribute('aria-label'), 'Refresh connectors');
    assert.strictEqual(btn.title, "Check the connectors' sign-in state again");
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
    posted.length = 0;
    el(win, 'meta-spend-refresh').click();
    eq(posted, [{type: 'getSpendReport'}]);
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
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    assert.ok(!btn.disabled && !btn.classList.contains('spinning'));
    // A dropped connection never answers: the button recovers.
    btn.click();
    send(win, {type: 'daemonStatus', connected: false});
    assert.ok(!btn.disabled && !btn.classList.contains('spinning'));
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
    // rows, whose machine chips carry the labels.
    posted.length = 0;
    send(win, {
      type: 'machines',
      machines: [Object.assign({}, MACHINES[2], {label: 'office-mac'})],
      checkedAt: 2,
    });
    assert.strictEqual(requests().length, 1, 'one refetch');
    assert.strictEqual(requests()[0].offset, 0);
  });

  await test('the subpanels are requested once per connection: a repeated connected status asks nothing more', () => {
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
    const {win, intervals} = makePage();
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
      'No spend recorded yet.',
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
    const {win} = makePage();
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
    const {win} = makePage();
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
    const {win, observers} = makePage();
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
    const {win} = makePage();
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
    const {win} = makePage();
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
    const {win} = makePage();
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

  await test('clicking an app that is not connected submits a connect task in a new tab', () => {
    const {win, posted, intervals} = makePage();
    const inp = el(win, 'task-input');
    inp.value = 'my draft';
    inp.dispatchEvent(new win.Event('input', {bubbles: true}));
    el(win, 'meta-panel').classList.add('open');
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 1});
    const firstTab = win._testApi.getActiveTabId();
    eq(
      chatTabs(win).map(t => t.id),
      [firstTab],
    );
    posted.length = 0;
    slackButton(win).click();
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
    appTile(win, 'matrix').querySelector('button').click();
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

  await test('Recommendations: the section is hidden without a task; with tasks it shows their rows and nothing else', () => {
    const {win} = makePage();
    const section = el(win, 'meta-recommendations');
    assert.ok(section.hidden, 'hidden before the first reply');
    send(win, {type: 'recommendations', generatedAt: 0, tasks: []});
    assert.ok(section.hidden);
    assert.strictEqual(recommendationRows(win).length, 0);
    // A malformed reply (no list, blank entries) has no task either.
    send(win, {type: 'recommendations', tasks: 'bogus'});
    assert.ok(section.hidden);
    send(win, {
      type: 'recommendations',
      generatedAt: 1,
      tasks: ['', '  ', null],
    });
    assert.ok(section.hidden);

    send(win, {
      type: 'recommendations',
      generatedAt: iso(-23),
      tasks: [' ' + FIVE_TASKS[0] + ' ', ...FIVE_TASKS.slice(1)],
    });
    assert.ok(!section.hidden);
    // The card is pinned to the bottom strip: the separator of the
    // section shown above it starts the bottom group (main.css gives
    // it the auto margin), whichever section that is ...
    const pinStarts = () =>
      Array.from(
        el(win, 'meta-panel').querySelectorAll('.meta-pin-start'),
        e => (e.previousElementSibling || e.parentElement).id,
      );
    const above = Array.from(
      el(win, 'meta-panel').querySelectorAll('.meta-section:not([hidden])'),
    ).filter(s => s !== section);
    eq(pinStarts(), ['meta-spend']);
    el(win, 'meta-spend').hidden = true;
    send(win, {type: 'recommendations', tasks: FIVE_TASKS.slice(1)});
    eq(pinStarts(), ['meta-apps']);
    // ... and the section's own header when no section shows above it.
    for (const s of above) s.hidden = true;
    send(win, {type: 'recommendations', tasks: FIVE_TASKS.slice(2)});
    eq(pinStarts(), ['meta-recommendations']);
    assert.ok(section.firstElementChild.classList.contains('meta-pin-start'));
    for (const s of above) s.hidden = false;
    send(win, {type: 'recommendations', tasks: FIVE_TASKS});
    eq(pinStarts(), ['meta-spend']);
    // The section holds its header (the chevron that folds it) and its
    // body, the cards between the two step buttons: no position
    // counter, no refresh button, no status line.
    const body = el(win, 'meta-recommendations-body');
    eq(
      Array.from(section.children, child => child.id || child.className),
      ['sidebar-hdr meta-section-hdr', 'meta-recommendations-body'],
    );
    eq(
      Array.from(body.children, child => child.id || child.dataset.step),
      ['-1', 'meta-recommendations-list', '1'],
    );
    eq(
      Array.from(
        section.querySelectorAll('button'),
        btn => btn.getAttribute('aria-label') || btn.textContent,
      ),
      ['Recommendations', 'Previous recommendation', 'Next recommendation'],
    );
    assert.strictEqual(body.textContent.trim(), FIVE_TASKS.join(''));
    const rows = recommendationRows(win);
    eq(
      rows.map(r => r.textContent),
      FIVE_TASKS,
    );
    eq(
      rows.map(r => r.dataset.task),
      FIVE_TASKS,
    );
    for (const row of rows) {
      assert.strictEqual(row.tabIndex, 0);
      assert.strictEqual(row.dataset.tooltip, 'Open a new chat with this task');
      assert.ok(row.querySelector('.sidebar-panel-name'));
    }
    // A reply without a time shows the rows too.
    send(win, {type: 'recommendations', tasks: FIVE_TASKS.slice(0, 2)});
    assert.strictEqual(recommendationRows(win).length, 2);
    assert.ok(!section.hidden);
    // A later empty reply clears the rows again and hides the section,
    // and the strip holds the free height again.
    send(win, {type: 'recommendations', generatedAt: 0, tasks: []});
    assert.strictEqual(recommendationRows(win).length, 0);
    assert.ok(section.hidden);
    eq(pinStarts(), []);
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
  });

  await test('Recommendations: one task is on show; the next slides in every 30 seconds, the first after the last', () => {
    const {win, intervals, tick} = makePage();
    const body = el(win, 'meta-recommendations-body');
    const cycles = () => recommendationCycles(intervals);
    const slides = () => recommendationSlides(win);
    const reply = tasks =>
      send(win, {type: 'recommendations', generatedAt: NOW, tasks});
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
    tick(4 * 30000);
    eq(recommendationsShown(win), [0], 'the first follows the last');
    eq(slides(), ['in', '', '', '', 'out']);
    tick(2 * 30000);
    // The poll's reply with the same tasks keeps the rows, the one on
    // show and the time it has left.
    const rows = recommendationRows(win);
    tick(20000);
    reply(FIVE_TASKS);
    eq(recommendationsShown(win), [2]);
    assert.ok(recommendationRows(win).every((row, i) => row === rows[i]));
    tick(10000);
    eq(recommendationsShown(win), [3]);
    // The pointer over the body (the task on show, a step button), or
    // the keyboard focus in it, keeps the task there.
    body.dispatchEvent(new win.Event('pointerenter'));
    tick(30000);
    eq(recommendationsShown(win), [3]);
    body.dispatchEvent(new win.Event('pointerleave'));
    rows[3].focus();
    assert.strictEqual(win.document.activeElement, rows[3]);
    tick(30000);
    eq(recommendationsShown(win), [3]);
    rows[3].blur();
    tick(30000);
    eq(recommendationsShown(win), [4]);
    assert.strictEqual(cycles().length, 1, 'one timer at a time');
    // Other tasks start at their first; none ends the rotation.
    reply(FIVE_TASKS.slice(3));
    eq(recommendationsShown(win), [0]);
    eq(slides(), ['', ''], 'new tasks start without a slide');
    tick(30000);
    eq(recommendationsShown(win), [1]);
    reply([]);
    assert.strictEqual(cycles().length, 0);
  });

  await test('Recommendations: the < and > buttons step to the task before and after, which then has its 30 seconds', () => {
    const {win, intervals, tick} = makePage();
    const body = el(win, 'meta-recommendations-body');
    const list = el(win, 'meta-recommendations-list');
    const [prev, next] = body.querySelectorAll('.recommendation-step');
    const slides = () => recommendationSlides(win);
    const back = () => list.classList.contains('recommendation-back');
    const reply = tasks =>
      send(win, {type: 'recommendations', generatedAt: NOW, tasks});
    // The buttons stand left and right of the cards and say what they do.
    assert.deepStrictEqual(Array.from(body.children), [prev, list, next]);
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
    reply(FIVE_TASKS);
    assert.ok(!prev.disabled && !next.disabled);
    // > shows the next task, which slides in as the rotation's does.
    next.click();
    eq(recommendationsShown(win), [1]);
    eq(slides(), ['out', 'in', '', '', '']);
    assert.ok(!back());
    // < shows the one before, sliding the other way; before the first
    // comes the last, and after the last the first.
    prev.click();
    eq(recommendationsShown(win), [0]);
    eq(slides(), ['in', 'out', '', '', '']);
    assert.ok(back());
    prev.click();
    eq(recommendationsShown(win), [4]);
    eq(slides(), ['out', '', '', '', 'in']);
    next.click();
    eq(recommendationsShown(win), [0]);
    eq(slides(), ['in', '', '', '', 'out']);
    assert.ok(!back());
    // The task a step shows has its 30 seconds: the rotation's time
    // starts over, and its next step slides forward whatever the last
    // one did.
    tick(20000);
    prev.click();
    eq(recommendationsShown(win), [4]);
    tick(29999);
    eq(recommendationsShown(win), [4]);
    tick(1);
    eq(recommendationsShown(win), [0]);
    assert.ok(!back());
    assert.strictEqual(recommendationCycles(intervals).length, 1);
    // A press with the mouse leaves no focus on the button, so the
    // rotation goes on once the pointer is gone; a press from the
    // keyboard keeps the focus, and the task, where they are.
    next.focus();
    next.dispatchEvent(
      new win.MouseEvent('click', {bubbles: true, cancelable: true, detail: 1}),
    );
    eq(recommendationsShown(win), [1]);
    assert.notStrictEqual(win.document.activeElement, next);
    tick(30000);
    eq(recommendationsShown(win), [2]);
    next.focus();
    next.click();
    assert.strictEqual(win.document.activeElement, next);
    tick(60000);
    eq(recommendationsShown(win), [3]);
  });

  await test('Recommendations: the chevron folds the card away and the rotation rests until it is back', () => {
    const {win, intervals, tick} = makePage();
    const section = el(win, 'meta-recommendations');
    const toggle = section.querySelector('.meta-section-toggle');
    const cycles = () => recommendationCycles(intervals);
    const reply = tasks =>
      send(win, {type: 'recommendations', generatedAt: NOW, tasks});
    reply(FIVE_TASKS);
    tick(30000);
    eq(recommendationsShown(win), [1]);
    toggle.click();
    assert.ok(section.classList.contains('collapsed'));
    assert.strictEqual(toggle.getAttribute('aria-expanded'), 'false');
    tick(90000);
    eq(recommendationsShown(win), [1], 'the task on show waits');
    // Other tasks arriving meanwhile wait at their first as well.
    reply(FIVE_TASKS.slice(1));
    tick(110000);
    eq(recommendationsShown(win), [0]);
    // Unfolded, the task on show has its 30 seconds.
    toggle.click();
    assert.ok(!section.classList.contains('collapsed'));
    assert.strictEqual(toggle.getAttribute('aria-expanded'), 'true');
    assert.strictEqual(cycles().length, 1, 'one timer at a time');
    tick(29999);
    eq(recommendationsShown(win), [0]);
    tick(1);
    eq(recommendationsShown(win), [1]);
    // The first load of a new version opens the section its user had
    // folded (the metasections block), and the rotation goes on.
    toggle.click();
    send(win, {type: 'tipsData', tips: [], show: false, version: '2026.11.23'});
    assert.ok(!section.classList.contains('collapsed'));
    tick(30000);
    eq(recommendationsShown(win), [2]);
  });

  await test('Schedule: the example over the list inserts its command into the message box', () => {
    const {win} = makePage({desktop: false});
    const inp = el(win, 'task-input');
    const panel = el(win, 'meta-panel');
    const EXAMPLES = {
      'meta-schedule': '/cron every weekday at 9am summarize my unread email',
    };
    // Rows go into the list.
    send(win, {type: 'cronJobs', jobs: [job({id: 'a'})]});
    for (const [id, command] of Object.entries(EXAMPLES)) {
      const body = el(win, id + '-body');
      const list = el(win, id + '-list');
      const line = body.firstElementChild;
      // The first line of the section's scrolling body, over the list
      // and the rows it holds; the status line is over the body.
      assert.ok(body.classList.contains('meta-section-body'));
      assert.strictEqual(body.previousElementSibling.id, id + '-status');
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
      // A click puts the command in the message box, which takes the
      // keyboard, and closes the drawer; Enter and Space press it too.
      panel.classList.add('open');
      inp.value = '';
      cmd.click();
      assert.strictEqual(inp.value, command);
      assert.strictEqual(win.document.activeElement, inp);
      assert.ok(!panel.classList.contains('open'), 'the drawer closes');
      for (const key of ['Enter', ' ']) {
        inp.value = '';
        cmd.dispatchEvent(
          new win.KeyboardEvent('keydown', {key, bubbles: true}),
        );
        assert.strictEqual(inp.value, command);
      }
    }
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

  // ---- The Schedule, Machines, Connectors, Skills Extensions
  // Plugins, Spend and Recommendations subpanels show the machine the
  // chat header's drop-down has picked ----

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
    const {win, posted, intervals} = makePage(opts);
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
    return {win, posted, intervals};
  }

  const jobNames = win =>
    Array.from(
      win.document.querySelectorAll(
        '#meta-schedule-list .sched-row .sidebar-panel-name',
      ),
    ).map(n => n.textContent);

  // The five subpanels that show a machine's data: each one's view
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

  await test('Machines: picking a machine keeps the five subpanels, out of reach, and asks for its data', () => {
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
    // gpu-box suggests no task either: the card goes, and with no line
    // to say it waits the section stays hidden for the next machine.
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
    assert.ok(el(win, 'meta-recommendations').hidden);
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
    el(win, 'meta-schedule-refresh').click();
    el(win, 'meta-apps-refresh').click();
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
  });

  await test('Machines: a machine that did not answer is reported on each status line; the Recommendations card goes', () => {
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
    // Recommendations has no line to report on: this daemon's card
    // goes and the section is hidden.
    assert.strictEqual(recommendationRows(win).length, 0);
    assert.ok(el(win, 'meta-recommendations').hidden);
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
    assert.ok(!el(win, 'meta-recommendations').hidden);
  });

  await test("Machines: an app connected from a machine's subpanel, or its recommendation, opens a chat on that machine", () => {
    const {win, posted} = pageShowingThisMachine();
    el(win, 'meta-panel').classList.add('open');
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
    slackButton(win).click();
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

  await test("Machines: a connected app's question acts on the shown machine; a machine change closes it", () => {
    const {win, posted} = pageShowingThisMachine();
    pickMachine(win, 'gpu-box');
    const channel = {chats: ['#gpu'], error: ''};
    send(win, {
      type: 'appsStatus',
      forwarded: true,
      machine: 'gpu-box',
      apps: appsWithSlack(channel),
      checkedAt: 2,
    });
    slackButton(win).click();
    let from = posted.length;
    pressQuestion(win, 'Stop channel');
    eq(posted.slice(from), [
      {
        type: 'appAction',
        action: 'stopChannel',
        app: 'slack',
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
    slackButton(win).click();
    from = posted.length;
    pressQuestion(win, 'Use for tasks');
    assert.strictEqual(
      posted.slice(from).find(m => m.type === 'submit').machine,
      'gpu-box',
    );
    // A question about an app of the machine left behind is void.
    appTile(win, 'gmail').firstChild.click();
    assert.ok(appQuestion(win));
    pickMachine(win, '');
    assert.strictEqual(appQuestion(win), null);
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
    appTile(win, 'gmail').firstChild.click();
    pressQuestion(win, 'Disconnect');
    assert.strictEqual(appsStatus(win), 'Disconnecting Gmail\u2026');
    pickMachine(win, '');
    send(win, {type: 'appsStatus', apps: APPS, checkedAt: 4});
    assert.strictEqual(appsStatus(win), '2 of 4 connected');
    assert.ok(!el(win, 'meta-apps-refresh').classList.contains('spinning'));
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
  });

  await test('Machines: a machine change while the daemon is away holds the subpanels; the reconnect asks once', () => {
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
    assert.ok(el(win, 'meta-recommendations').hidden);
    // A machine change in a second outage, with no card on show, finds
    // nothing of Recommendations to hold.
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    pickMachine(win, 'gpu-box');
    assert.ok(held(win, 'schedule'));
    assert.ok(!held(win, 'recommendations'));
    assert.ok(el(win, 'meta-recommendations').hidden);
  });

  await test("Machines: a tab switch and the daemon's binding move the subpanels too", () => {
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
    el(win, 'meta-panel').classList.add('open');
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
    slackButton(win).click();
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
    win._testApi.switchToTab(connectTab);
    from = posted.length;
    poll.cb();
    eq(
      posted.slice(from).filter(m => m.type === 'getAppsStatus'),
      [{type: 'getAppsStatus', refresh: true, machine: 'gpu-box'}],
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

  await test('Machines: a poll that finds the header on another machine holds the subpanels first', () => {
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

  await test('Machines: a file tab shown in place of its chat has no machine of its own', () => {
    // The stacked layout, where a content tab replaces the chat (and
    // its hidden header).  The drop-down reads this machine while the
    // file is shown; once its chat is closed elsewhere, the file's Task
    // Info describes where a new chat would run: the global pick.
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
    assert.strictEqual(el(win, 'chat-machine').value, '');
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
    assert.strictEqual(el(win, 'chat-machine').value, '');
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
    eq(options, ['laptop', 'gpu-box']);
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
    eq(dropDownOptions(win), ['laptop', 'gpu-box', 'new-box']);
    send(win, gpuMachines({machine: 'office', machines: MACHINES}));
    eq(dropDownOptions(win), ['laptop', 'gpu-box', 'new-box']);
    // Back on this machine.  The registry was asked of this daemon each
    // time, never of gpu-box.
    pickMachine(win, '');
    eq(
      posted.slice(from).filter(m => m.type === 'getMachines'),
      [{type: 'getMachines'}, {type: 'getMachines'}],
    );
    send(win, gpuMachines());
    eq(dropDownOptions(win), ['laptop', 'gpu-box', 'new-box']);
  });

  report('sidebarPanels');
}

main();

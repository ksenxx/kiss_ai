// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// While the model picker shows a cc/ model, its tooltip is the usage of
// the Claude plan that model runs on, as Claude Code's /usage screen
// gives it: every limit with the share used and the time left until it
// resets.  The page asks the daemon for it (`getClaudeCodeUsage`,
// answered with `claudeCodeUsage`) when the pointer or the keyboard
// focus reaches the picker, at most once a minute for a machine.
//
// Real page: media/chat.html plus media/main.js in jsdom, with the
// page's clock and its 400 ms hover delay in the test's hands.

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  stubRaf,
  captureTimers,
  fireCapturedTimers,
  settle,
  pickMachine,
  click,
  byId,
  ofType,
} = require('./simplify2_harness');
const {MACHINES} = require('./settings_helpers');
const {test, report} = require('./ui_antipattern_harness').makeRunner();

const CC_MODEL = 'cc/claude-opus-5-5';
const API_MODEL = 'claude-opus-5-5';
const MODEL_LIST = [
  {name: CC_MODEL, inp: 0, out: 0, uses: 2, vendor: 'Claude Code'},
  {name: 'cc/sonnet', inp: 0, out: 0, uses: 0, vendor: 'Claude Code'},
  {name: API_MODEL, inp: 5, out: 25, uses: 1, vendor: 'anthropic'},
];

const MINUTE = 60000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;
// Noon, local time: the resets below fall on the days the texts name in
// every time zone.
const NOON = new Date(2026, 10, 26, 12, 0, 0).getTime();
const SESSION_RESET = NOON + 2 * HOUR + 40 * MINUTE + 30000;
const WEEK_RESET = NOON + 4 * DAY + 13 * HOUR + 30 * MINUTE;
// A day away a minute after noon, the latest moment these tests look.
const FABLE_RESET = NOON + DAY + MINUTE;

const EMPTY_BAR = '\u2591'.repeat(20);
const FULL_BAR = '\u2588'.repeat(20);
const READING = CC_MODEL + '\nReading the Claude plan\u2019s usage\u2026';

/** A bar of 20 cells, the first *filled* of them full. */
function bar(filled) {
  return '\u2588'.repeat(filled) + '\u2591'.repeat(20 - filled);
}

/** The local clock time of *at*, as the page words it. */
function clock(at) {
  return new Date(at).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
  });
}

/** The local weekday and clock time of *at*, as the page words another day. */
function dayClock(at) {
  return (
    new Date(at).toLocaleDateString([], {weekday: 'short'}) + ' ' + clock(at)
  );
}

/** *amount* of *currency* as the page's locale writes money. */
function money(amount, currency) {
  return new Intl.NumberFormat([], {style: 'currency', currency}).format(
    amount,
  );
}

/** The report of a Max plan with every kind of limit row and credits. */
function maxPlanReport() {
  return {
    type: 'claudeCodeUsage',
    installed: true,
    plan: 'max',
    available: true,
    limits: [
      {title: 'Current session', percent: 37, resetsAt: SESSION_RESET / 1000},
      {
        title: 'Current week (all models)',
        percent: 21,
        resetsAt: WEEK_RESET / 1000,
      },
      {title: 'Current week (Sonnet only)', percent: 0, resetsAt: null},
      {title: 'Current week (Fable)', percent: 120, resetsAt: FABLE_RESET / 1000},
    ],
    credits: {currency: 'USD', used: 1250, limit: 5000, percent: 25},
  };
}

/** The tooltip of `maxPlanReport()` with *session* as its session block. */
function maxPlanText(session) {
  return [
    CC_MODEL,
    'Claude Max plan',
    ...session,
    '',
    'Current week (all models)',
    bar(4) + ' 21% used',
    'Resets in 4 d 13 h (' + dayClock(WEEK_RESET) + ')',
    '',
    'Current week (Sonnet only)',
    EMPTY_BAR + ' 0% used',
    '',
    'Current week (Fable)',
    FULL_BAR + ' 120% used',
    'Resets in 1 d (' + dayClock(FABLE_RESET) + ')',
    '',
    'Usage credits',
    bar(5) + ' 25% used',
    money(12.5, 'USD') + ' / ' + money(50, 'USD') + ' spent',
    'Resets ' +
      new Date(2026, 11, 1).toLocaleDateString([], {
        month: 'short',
        day: 'numeric',
      }),
  ].join('\n');
}

/** The session block of the Max plan's tooltip, *left* until its reset. */
function sessionBlock(left) {
  return [
    '',
    'Current session',
    bar(7) + ' 37% used',
    'Resets in ' + left + ' (' + clock(SESSION_RESET) + ')',
  ];
}

const NO_PLAN_LIMITS =
  'No plan limits to show: this Claude Code login is billed per token ' +
  '(an API key or a cloud provider), or its token cannot read the ' +
  'plan\u2019s usage (a `claude setup-token` token).';

/**
 * A page whose picker shows *model*, with this daemon's model list
 * delivered, its clock at NOON (`time.now` moves it) and its timers in
 * `timers`.
 */
function usagePage(model) {
  const timers = [];
  const time = {now: NOON};
  const page = makePage({
    modelName: model,
    beforeScripts(win) {
      stubRaf(win);
      captureTimers(win, timers);
      win.Date.now = () => time.now;
    },
    sourceUrl: 'ccusage-main.js',
  });
  send(page.win, {type: 'models', models: MODEL_LIST, selected: model});
  return {win: page.win, posted: page.posted, timers, time};
}

/** Move the pointer onto the picker and wait out the 400 ms hover delay. */
function hover(page) {
  const from = page.timers.length;
  const btn = byId(page.win, 'model-btn');
  btn.dispatchEvent(new page.win.MouseEvent('mouseover', {bubbles: true}));
  btn.dispatchEvent(new page.win.MouseEvent('mouseenter'));
  fireCapturedTimers(page.win, page.timers, from);
}

/** Move the pointer off the picker. */
function leave(page) {
  const btn = byId(page.win, 'model-btn');
  btn.dispatchEvent(new page.win.MouseEvent('mouseout', {bubbles: true}));
  btn.dispatchEvent(new page.win.MouseEvent('mouseleave'));
}

/** The text of the open tooltip; null while none is open. */
function tooltip(win) {
  const tip = byId(win, 'custom-tooltip');
  return tip.classList.contains('visible') ? tip.textContent : null;
}

/** Whether the tooltip is set in the fixed-width font. */
function mono(win) {
  return byId(win, 'custom-tooltip').classList.contains('mono');
}

/** The picker's tooltip text, open or not. */
function pickerTooltip(win) {
  return byId(win, 'model-btn').dataset.tooltip;
}

/** Whom every usage ask posted since index *from* was for. */
function asks(posted, from) {
  return ofType(posted.slice(from), 'getClaudeCodeUsage').map(m =>
    'machine' in m ? m.machine : '(this daemon)',
  );
}

/** Open the picker and click *model*. */
function pick(win, model) {
  click(win, byId(win, 'model-btn'));
  const item = Array.from(
    win.document.querySelectorAll('#model-list .model-item'),
  ).find(
    el =>
      el.querySelector('.model-item-name').textContent.replace(/\u200e/g, '') ===
      model,
  );
  assert.ok(item, 'the picker offers ' + model);
  click(win, item);
}

/**
 * What the picker's tooltip says under the model's name once the daemon
 * answered a hover with *fields*.
 */
function shownFor(fields) {
  const page = usagePage(CC_MODEL);
  hover(page);
  send(page.win, {type: 'claudeCodeUsage', installed: true, ...fields});
  const text = pickerTooltip(page.win);
  page.win.close();
  assert.ok(text.startsWith(CC_MODEL + '\n'), 'the model heads the tooltip');
  return text.slice(CC_MODEL.length + 1);
}

async function main() {
  test('a model that runs on no Claude plan keeps the short tooltip', () => {
    const page = usagePage(API_MODEL);
    hover(page);
    assert.strictEqual(tooltip(page.win), 'Select model');
    assert.ok(!mono(page.win), 'in the page\u2019s font');
    assert.deepStrictEqual(asks(page.posted, 0), [], 'and nothing is asked');
    // A report on its way when the user left a cc/ model paints nothing.
    send(page.win, maxPlanReport());
    assert.strictEqual(pickerTooltip(page.win), 'Select model');
    page.win.close();
  });

  await test('hovering a cc/ model asks once and shows the limits of its plan', async () => {
    const page = usagePage(CC_MODEL);
    const {win, posted, time} = page;
    assert.strictEqual(pickerTooltip(win), 'Select model');
    assert.deepStrictEqual(asks(posted, 0), [], 'nothing is asked unhovered');

    hover(page);
    assert.deepStrictEqual(asks(posted, 0), ['(this daemon)']);
    assert.strictEqual(tooltip(win), READING);
    assert.ok(mono(win), 'bars of characters need cells of one width');

    // The answer repaints the tooltip that is open.
    send(win, maxPlanReport());
    await settle();
    assert.strictEqual(tooltip(win), maxPlanText(sessionBlock('2 h 41 min')));

    // Within the minute a new hover asks nothing and counts the times
    // left from the new moment.
    leave(page);
    assert.strictEqual(tooltip(win), null);
    time.now = NOON + 59000;
    hover(page);
    assert.deepStrictEqual(asks(posted, 0), ['(this daemon)']);
    assert.strictEqual(tooltip(win), maxPlanText(sessionBlock('2 h 40 min')));
    win.close();
  });

  await test('a minute later the next hover reads the usage again', async () => {
    const page = usagePage(CC_MODEL);
    const {win, posted, time} = page;
    hover(page);
    send(win, maxPlanReport());
    leave(page);

    time.now = NOON + MINUTE;
    hover(page);
    assert.strictEqual(asks(posted, 0).length, 2);
    const known = maxPlanText(sessionBlock('2 h 40 min'));
    assert.strictEqual(
      tooltip(win),
      known + '\n\nRefreshing\u2026',
      'the usage on show is marked as being read again',
    );
    send(win, maxPlanReport());
    await settle();
    assert.strictEqual(tooltip(win), known);
    win.close();
  });

  test('keyboard focus opens the usage tooltip at once', () => {
    const page = usagePage(CC_MODEL);
    byId(page.win, 'model-btn').focus();
    assert.deepStrictEqual(asks(page.posted, 0), ['(this daemon)']);
    assert.strictEqual(
      tooltip(page.win),
      READING,
      'the tooltip focus opens is the usage one from the start',
    );
    page.win.close();
  });

  test('a limit whose reset has passed is left out', () => {
    const half = NOON + 30 * MINUTE;
    const text = shownFor({
      plan: 'pro',
      available: true,
      limits: [
        {title: 'Current session', percent: 90, resetsAt: NOON / 1000},
        {title: 'Current week (all models)', percent: 5, resetsAt: half / 1000},
      ],
      credits: null,
    });
    assert.strictEqual(
      text,
      [
        'Claude Pro plan',
        '',
        'Current week (all models)',
        bar(1) + ' 5% used',
        'Resets in 30 min (' + clock(half) + ')',
      ].join('\n'),
    );
  });

  test('a login without readable plan limits, and a CLI that cannot say, are worded', () => {
    assert.strictEqual(
      shownFor({plan: '', available: false, limits: [], credits: null}),
      NO_PLAN_LIMITS,
    );
    assert.strictEqual(
      shownFor({
        installed: false,
        error: "Claude Code CLI ('claude') not found on PATH.",
      }),
      "Claude plan usage unavailable: Claude Code CLI ('claude') not found on PATH.",
    );
    assert.strictEqual(
      shownFor({plan: '', available: true, limits: [], credits: null}),
      'Claude plan\nNo usage limits reported.',
      'a plan the CLI does not name, with no limit of its own',
    );
  });

  test('a server from before the usage read is worded, with no error in the chat', () => {
    const page = usagePage(CC_MODEL);
    const {win, posted} = page;
    const errors = () =>
      Array.from(
        win.document.querySelectorAll('#output div.ev.tr.err'),
        banner => banner.textContent,
      );
    const refusal = {type: 'error', text: 'Unknown command: getClaudeCodeUsage'};
    const restart =
      '\nClaude plan usage unavailable: this server runs an older version. ' +
      'Restart it to finish the update.';
    hover(page);
    // Updated on disk and not yet restarted, it serves this page and
    // does not know the read a hover sent.
    send(win, refusal);
    assert.deepStrictEqual(errors(), []);
    assert.strictEqual(pickerTooltip(win), CC_MODEL + restart);

    // It refuses a registered machine's read as well, before it would
    // forward it, and its refusal names no machine.
    leave(page);
    send(win, {type: 'configData', config: {}, apiKeys: {}, machine: 'laptop'});
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    pickMachine(win, 'gpu-box');
    send(win, {
      type: 'models',
      forwarded: true,
      machine: 'gpu-box',
      models: MODEL_LIST,
      selected: 'cc/sonnet',
    });
    const from = posted.length;
    hover(page);
    assert.deepStrictEqual(asks(posted, from), ['gpu-box']);
    send(win, refusal);
    assert.deepStrictEqual(errors(), []);
    assert.strictEqual(pickerTooltip(win), 'cc/sonnet' + restart);

    // Any other refusal is an error to show.
    send(win, {type: 'error', text: 'Unknown command: getAdjacentTask'});
    assert.deepStrictEqual(errors(), ['Error: Unknown command: getAdjacentTask']);
    win.close();
  });

  test('usage credits show the spend, against the monthly limit when there is one', () => {
    const credits = (plan, fields) => ({
      plan: plan,
      available: true,
      limits: [],
      credits: {currency: 'USD', used: null, limit: null, percent: null, ...fields},
    });
    // A seat with no limit of its own: its organisation may have one.
    assert.strictEqual(
      shownFor(credits('team', {used: 300})),
      'Claude Team plan\n\nUsage credits\n' + money(3, 'USD') + ' spent',
    );
    // A personal plan with none: the report names no spend.
    assert.strictEqual(
      shownFor(credits('max', {})),
      'Claude Max plan\n\nUsage credits\nUnlimited',
    );
    // The amounts are in the currency's minor unit: the yen has none.
    const yen = shownFor(
      credits('team', {currency: 'JPY', used: 1250, limit: 5000, percent: 25}),
    );
    assert.ok(
      yen.includes(
        '\n' + money(1250, 'JPY') + ' / ' + money(5000, 'JPY') + ' spent\n',
      ),
      yen,
    );
  });

  test('the open list keeps the short tooltip; a pick shows the picked model\u2019s', () => {
    const page = usagePage(CC_MODEL);
    const {win} = page;
    hover(page);
    send(win, {
      type: 'claudeCodeUsage',
      installed: true,
      plan: '',
      available: false,
      limits: [],
      credits: null,
    });
    const btn = byId(win, 'model-btn');
    assert.strictEqual(pickerTooltip(win), CC_MODEL + '\n' + NO_PLAN_LIMITS);

    // The list opens where the tall tooltip would be.
    click(win, btn);
    assert.strictEqual(pickerTooltip(win), 'Select model');
    click(win, btn);
    assert.strictEqual(pickerTooltip(win), CC_MODEL + '\n' + NO_PLAN_LIMITS);

    pick(win, API_MODEL);
    assert.strictEqual(pickerTooltip(win), 'Select model');
    // Another cc/ model runs on the same plan: no new read is needed.
    pick(win, 'cc/sonnet');
    assert.strictEqual(pickerTooltip(win), 'cc/sonnet\n' + NO_PLAN_LIMITS);
    assert.strictEqual(asks(page.posted, 0).length, 1);
    win.close();
  });

  test('an agent\u2019s switch to a cc/ model shows that model\u2019s plan usage', () => {
    const page = usagePage(API_MODEL);
    const {win, posted} = page;
    const tabId = win._testApi.getActiveTabId();
    send(win, {type: 'status', running: true, tabId: tabId});
    send(win, {type: 'modelPick', model: CC_MODEL, source: 'agent', tabId: tabId});
    hover(page);
    assert.deepStrictEqual(asks(posted, 0), ['(this daemon)']);
    assert.strictEqual(tooltip(win), READING);
    win.close();
  });

  await test('a dropped connection forgets the ask; the next hover asks again', async () => {
    const page = usagePage(CC_MODEL);
    const {win, posted, time} = page;
    hover(page);
    assert.strictEqual(tooltip(win), READING);

    // The answer will never come: nothing is being read any more, and
    // the open tooltip is the short one again, in the page's font.
    send(win, {type: 'daemonStatus', connected: false});
    await settle();
    assert.strictEqual(tooltip(win), 'Select model');
    assert.ok(!mono(win));
    leave(page);
    hover(page);
    assert.strictEqual(asks(posted, 0).length, 1, 'no ask while the daemon is away');

    // Back within the minute of the lost ask: asked anew all the same.
    send(win, {type: 'daemonStatus', connected: true});
    leave(page);
    hover(page);
    assert.strictEqual(asks(posted, 0).length, 2);
    send(win, maxPlanReport());

    // A refresh the outage swallows leaves the usage read before it.
    leave(page);
    time.now = NOON + MINUTE;
    hover(page);
    assert.ok(pickerTooltip(win).endsWith('\n\nRefreshing\u2026'));
    send(win, {type: 'daemonStatus', connected: false});
    assert.strictEqual(
      pickerTooltip(win),
      maxPlanText(sessionBlock('2 h 40 min')),
    );
    win.close();
  });

  test('a registered machine\u2019s picker asks that machine and keeps its usage apart', () => {
    const page = usagePage(CC_MODEL);
    const {win, posted} = page;
    send(win, {type: 'configData', config: {}, apiKeys: {}, machine: 'laptop'});
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    hover(page);
    send(win, maxPlanReport());
    leave(page);

    // gpu-box's default is a cc/ model of its own claude login.
    pickMachine(win, 'gpu-box');
    send(win, {
      type: 'models',
      forwarded: true,
      machine: 'gpu-box',
      models: MODEL_LIST,
      selected: 'cc/sonnet',
    });
    assert.strictEqual(
      pickerTooltip(win),
      'Select model',
      'this daemon\u2019s usage is not gpu-box\u2019s',
    );
    const from = posted.length;
    hover(page);
    assert.deepStrictEqual(asks(posted, from), ['gpu-box']);
    assert.strictEqual(
      tooltip(win),
      'cc/sonnet\nReading the Claude plan\u2019s usage\u2026',
    );
    send(win, {
      type: 'claudeCodeUsage',
      forwarded: true,
      machine: 'gpu-box',
      error: 'gpu-box did not answer',
    });
    assert.strictEqual(
      pickerTooltip(win),
      'cc/sonnet\nClaude plan usage unavailable: gpu-box did not answer',
    );

    // Back on this daemon: its own usage, read before.
    leave(page);
    pickMachine(win, '');
    assert.strictEqual(
      pickerTooltip(win),
      maxPlanText(sessionBlock('2 h 41 min')),
    );
    win.close();
  });

  report('modelPickerClaudeUsage');
}

main().catch(e => {
  console.error(e);
  process.exit(1);
});

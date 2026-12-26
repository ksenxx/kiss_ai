// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end tests for the composer drawer in the remote web app.
//
// On a phone the composer starts folded. New chat and the bubble
// open it; switching chats or starting a task folds it again. On
// desktop the user's choice holds across reloads.
// (The task's text is no longer a fixed drawer above the transcript: it
// opens the transcript as a regular event panel, see
// taskPanelExpandFullText.test.js.)

'use strict';

const assert = require('assert');
const {
  makePage: makeSharedPage,
  send,
  readyTabId,
  byId,
  click: clickEl,
  clickTab,
  captureTimers,
  fireCapturedTimers,
  loadRemoteCss,
} = require('./simplify2_harness');

/**
 * A remote-chat page with the drawer CSS; `initialState` is the state a
 * previous page persisted (a reopen) and `getState()` reads the state
 * this one persists last.  With `timeouts` the page's setTimeout calls
 * are recorded (simplify2_harness.captureTimers) and returned as `timers`.
 */
function makePage(opts) {
  const {
    stripDrawerButtons = false,
    userAgent,
    userAgentData,
    maxTouchPoints,
    timeouts = false,
    initialState,
  } = opts || {};
  let timers;
  const page = makeSharedPage({
    bodyClass: 'remote-chat',
    initialState,
    userAgent,
    sourceUrl: 'drawer-main.js',
    beforeScripts: win => {
      if (stripDrawerButtons) {
        win.document.getElementById('input-drawer-btn').remove();
      }
      if (userAgentData !== undefined) {
        Object.defineProperty(win.navigator, 'userAgentData', {
          value: userAgentData,
          configurable: true,
        });
      }
      if (maxTouchPoints !== undefined) {
        Object.defineProperty(win.navigator, 'maxTouchPoints', {
          value: maxTouchPoints,
          configurable: true,
        });
      }
      loadRemoteCss(win, true);
      if (timeouts) timers = captureTimers(win);
    },
  });
  return Object.assign(page, {timers});
}

function click(win, id) {
  clickEl(win, byId(win, id));
}

function cs(win, id) {
  return win.getComputedStyle(win.document.getElementById(id));
}

function showTaskPanel(win, posted) {
  send(win, {
    type: 'task_events',
    events: [],
    task: 'refactor the parser and keep the CLI flags backward compatible',
    tabId: readyTabId(posted),
    chat_id: 'chat-drawer',
  });
  assert.ok(
    win.document.querySelector('#output .task-panel'),
    'the transcript must open with the task panel after a task replay',
  );
}

function setRunning(win, posted, running) {
  send(win, {
    type: 'status',
    running: running,
    tabId: readyTabId(posted),
    startTs: running ? Date.now() : 0,
  });
}

function assertBtnState(win, id, expanded) {
  const btn = win.document.getElementById(id);
  assert.strictEqual(
    btn.getAttribute('aria-expanded'),
    expanded ? 'true' : 'false',
    `#${id} aria-expanded must be ${expanded}`,
  );
  const label = btn.getAttribute('aria-label') || '';
  const want = expanded ? /^Collapse / : /^Expand /;
  assert.ok(
    want.test(label),
    `#${id} aria-label must start with "${expanded ? 'Collapse' : 'Expand'}" (got "${label}")`,
  );
  assert.strictEqual(
    btn.dataset.tooltip,
    label,
    `#${id} tooltip must say what its name says`,
  );
}

// How the composer stands: all of it on show; folded by the phone
// (a docked tablet keeps the button bar); folded by the user's press
// on #input-drawer-btn, which leaves that button alone to bring the
// rest back.
const OPEN = 'open';
const PHONE_FOLD = 'folded by the phone';
const USER_FOLD = 'folded by the user';

/** Whether `el` is on show by its own style: displayed, and not hidden. */
function onShow(win, el) {
  const style = win.getComputedStyle(el);
  return style.display !== 'none' && style.visibility !== 'hidden';
}

/** The ids of the children of #`id` that are on show, in order. */
function shownChildren(win, id) {
  return Array.from(win.document.getElementById(id).children)
    .filter(child => onShow(win, child))
    .map(child => child.id);
}

/** The composer stands as `state` says: OPEN, PHONE_FOLD or USER_FOLD. */
function assertInputDrawer(win, state, why) {
  const classes = win.document.getElementById('input-area').classList;
  assert.strictEqual(
    classes.contains('drawer-collapsed'),
    state !== OPEN,
    `input drawer must be ${state}: ${why}`,
  );
  // Only the user's own fold takes the button bar along.
  assert.strictEqual(
    classes.contains('drawer-folded'),
    state === USER_FOLD,
    `input drawer must be ${state}: ${why}`,
  );
  assertBtnState(win, 'input-drawer-btn', state === OPEN);
  // A fold does not take the row of the text area out of the page: the
  // row closes (main.css #input-wrap), and a closed row is hidden, the
  // text area in it too, which so takes no focus and is not read out.
  const row = cs(win, 'input-wrap');
  assert.deepStrictEqual(
    [
      row.display,
      row.gridTemplateRows,
      row.visibility,
      cs(win, 'task-input').visibility,
    ],
    state === OPEN
      ? ['grid', '1fr', 'visible', 'visible']
      : ['grid', '0fr', 'hidden', 'hidden'],
    `the text area must be ${state === OPEN ? 'visible' : 'hidden'}: ${why}`,
  );
  // The button stays in every state, with what holds it: it folds the
  // composer away, or brings it back.
  const chain = ['input-area', 'input-container', 'input-footer'].map(id =>
    shownChildren(win, id),
  );
  const bar = shownChildren(win, 'footer-tools');
  assert.strictEqual(bar[0], 'input-drawer-btn', `the button stays: ${why}`);
  if (state === USER_FOLD) {
    assert.deepStrictEqual(
      chain.concat([bar]),
      [
        ['input-container'],
        ['input-footer'],
        ['footer-tools'],
        ['input-drawer-btn'],
      ],
      `only the button must stay of the composer: ${why}`,
    );
  } else {
    assert.ok(chain[0].includes('input-container'), why);
    assert.deepStrictEqual(
      chain[2],
      ['footer-tools', 'input-actions'],
      `the button bar below the text area must stay visible: ${why}`,
    );
    assert.ok(
      bar.includes('new-chat-btn') && bar.includes('more-menu-wrap'),
      `the button bar must keep its buttons: ${why}`,
    );
  }
}

/**
 * What the stylesheets of the page declare for `prop` in the rules
 * whose selector ends in `target` ('#send-btn', '#send-btn:hover'):
 * the value of the last of them that sets it.  jsdom resolves no
 * var() of a shorthand and computes neither a hover nor a
 * pseudo-element, so what such a rule says is read from the parsed
 * rule.  A selector that contains `skip` is left out.
 */
function declared(win, target, prop, skip = null) {
  let value = '';
  for (const sheet of win.document.styleSheets) {
    value = declaredIn(sheet.cssRules, target, prop, skip) || value;
  }
  return value;
}

// declared() over *rules*, those inside a group (a @media) included.
function declaredIn(rules, target, prop, skip) {
  let value = '';
  for (const rule of rules) {
    if (!rule.selectorText && rule.cssRules) {
      value = declaredIn(rule.cssRules, target, prop, skip) || value;
      continue;
    }
    const names = (rule.selectorText || '').split(',').map(s => s.trim());
    if (!names.some(name => name.endsWith(target) && !(skip && name.includes(skip)))) continue;
    value = rule.style.getPropertyValue(prop) || value;
  }
  return value;
}

// The shipped defaults: no task drawer, composer reachable.
function testDefaults() {
  const {win, posted} = makePage();
  showTaskPanel(win, posted);
  const d = win.document;

  const inputBtn = d.getElementById('input-drawer-btn');
  assert.ok(inputBtn, '#input-drawer-btn must exist');
  assert.strictEqual(
    d.getElementById('footer-tools').firstElementChild,
    inputBtn,
    'the button leads the button bar, at the far end from Send',
  );
  assert.strictEqual(
    inputBtn.getAttribute('aria-controls'),
    'input-container',
    'input drawer toggle must declare its controlled region',
  );
  assert.strictEqual(
    d.getElementById('task-panel'),
    null,
    'no fixed task panel (and no task drawer) sits above the transcript',
  );

  assertInputDrawer(win, OPEN, 'the composer opens reachable');
  assert.strictEqual(
    cs(win, 'output').flexGrow,
    '1',
    '#output must be the flex:1 child that absorbs freed drawer space',
  );
  win.close();
}

function testInputDrawerToggle() {
  const {win} = makePage();
  const d = win.document;
  const area = d.getElementById('input-area');

  d.getElementById('autocomplete').style.display = 'block';
  const bar = d.createElement('div');
  bar.id = 'fake-merge-bar';
  bar.style.display = 'flex';
  area.insertBefore(bar, area.firstChild);

  click(win, 'input-drawer-btn');
  assertInputDrawer(win, USER_FOLD, 'a press on the button folds the composer');
  assert.strictEqual(
    cs(win, 'autocomplete').display,
    'none',
    'collapsed input drawer must hide the autocomplete popover ' +
      'even with an inline display:block',
  );
  assert.strictEqual(
    cs(win, 'fake-merge-bar').display,
    'none',
    'collapsed input drawer must hide action bars inserted into ' +
      '#input-area even with inline display styles',
  );
  assert.strictEqual(
    cs(win, 'output').flexGrow,
    '1',
    '#output must keep flex:1 so it absorbs the freed space',
  );

  click(win, 'input-drawer-btn');
  assertInputDrawer(win, OPEN, 'a second press brings the composer back');
  assert.strictEqual(
    cs(win, 'fake-merge-bar').display,
    'flex',
    'expanding must restore inline-styled action bars',
  );
  win.close();
}

function testPersistenceAcrossReopen() {
  const wv1 = makePage();
  showTaskPanel(wv1.win, wv1.posted);
  click(wv1.win, 'input-drawer-btn');
  assert.ok(wv1.getState(), 'toggling the drawer must persist state');
  wv1.win.close();

  const wv2 = makePage({initialState: wv1.getState()});
  showTaskPanel(wv2.win, wv2.posted);
  assertInputDrawer(
    wv2.win,
    USER_FOLD,
    'a re-opened page restores the composer the user collapsed',
  );

  click(wv2.win, 'input-drawer-btn');
  wv2.win.close();

  const wv3 = makePage({initialState: wv2.getState()});
  assertInputDrawer(
    wv3.win,
    OPEN,
    'a re-opened page restores the re-expanded composer',
  );
  wv3.win.close();
}

// The fold is the page's, as the drawer preferences have always been:
// one pair of flags, which persistTabState keeps in the session
// storage of the browser tab.  Every chat tab of the page shows the
// composer as the last press left it.
function testFoldHoldsOnEveryChatTab() {
  const {win, posted} = makePage();
  const first = readyTabId(posted);
  showTaskPanel(win, posted);
  send(win, {
    type: 'tabs_state',
    tabs: [
      {tabId: first, chatId: 'chat-drawer', title: 'a'},
      {tabId: 'tab-other', chatId: 'chat-other', title: 'b'},
    ],
  });

  click(win, 'input-drawer-btn');
  assertInputDrawer(win, USER_FOLD, 'folded on the first chat');
  clickTab(win, 'tab-other');
  assertInputDrawer(win, USER_FOLD, 'the second chat shows the fold too');
  click(win, 'input-drawer-btn');
  assertInputDrawer(win, OPEN, 'brought back on the second chat');
  clickTab(win, first);
  assertInputDrawer(win, OPEN, 'the first chat has the composer back too');
  win.close();
}

function testDrawerStateSurvivesTaskChurn() {
  const {win, posted} = makePage();
  showTaskPanel(win, posted);

  click(win, 'input-drawer-btn');
  setRunning(win, posted, true);
  send(win, {
    type: 'task_events',
    events: [],
    task: 'a brand new task text arriving mid-flight',
    tabId: readyTabId(posted),
    chat_id: 'chat-drawer',
  });
  setRunning(win, posted, false);

  assertInputDrawer(
    win,
    USER_FOLD,
    'status/task churn must not re-open the composer the user closed',
  );
  win.close();
}

// While the text box shows, the button is a small handle on the top
// edge of the composer box, lifted 2px so that it ends where the first
// line of the text begins: its offsets put its 20px of height from
// 12px above that edge to 8px under it (no transform, which would
// slide while a fold turns the handle into the twin).  In the button
// bar (the composer folded)
// it is the round twin of Send: the rules of Send's size, shape,
// colours and hover name it too, so the two look alike, and on a phone
// a finger gets 44px of it.
function testDrawerButtonIsTheTwinOfSend() {
  const {win} = makePage({userAgent: UA_IPHONE});
  click(win, 'input-drawer-btn');
  const handle = cs(win, 'input-drawer-btn');
  assert.deepStrictEqual(
    [handle.position, handle.top, handle.width, handle.height, handle.borderRadius],
    ['absolute', '-12px', '44px', '20px', '999px'],
    'over an open composer the button is a pill on its top edge',
  );
  click(win, 'input-drawer-btn');
  assertInputDrawer(win, USER_FOLD, 'folded to measure the button in the bar');
  const twin = cs(win, 'input-drawer-btn');
  const sendBtn = cs(win, 'send-btn');
  assert.deepStrictEqual(
    [twin.width, twin.height, twin.borderRadius],
    ['36px', '36px', '50%'],
    'the button is a 36px disc',
  );
  for (const prop of [
    'width',
    'height',
    'border-radius',
    'border-top-style',
    'display',
    'align-items',
    'justify-content',
    'flex-shrink',
    'cursor',
    'color',
    'background-color',
    'transition',
  ]) {
    assert.strictEqual(
      twin.getPropertyValue(prop),
      sendBtn.getPropertyValue(prop),
      `the button must have the ${prop} of Send`,
    );
  }
  // The ground of the two, and what the pointer does to them: the
  // ground stays, the two lift and glow.
  const ground = declared(win, '#send-btn', 'background');
  assert.ok(ground, 'Send has a ground of its own');
  assert.strictEqual(
    declared(win, '#input-drawer-btn', 'background', ':not(.drawer-collapsed'),
    ground,
    'the button must have the ground of Send',
  );
  for (const prop of ['transform', 'box-shadow']) {
    const hover = declared(win, '#send-btn:hover:not(:disabled)', prop);
    assert.ok(hover, `Send answers the pointer with its ${prop}`);
    assert.strictEqual(
      declared(win, '#input-drawer-btn:hover', prop, ':not(.drawer-collapsed'),
      hover,
      `the button must have the ${prop} of Send under the pointer`,
    );
  }
  // Under a finger the button carries a box that takes the press, as
  // far out on every side as --touch-min is more than the button:
  // 44px of a 36px button.
  assert.ok(
    win.document.querySelector('body.remote-mobile #input-drawer-btn'),
    "the page is a phone's",
  );
  const target = '#input-drawer-btn::after';
  assert.strictEqual(twin.position, 'relative');
  assert.strictEqual(declared(win, target, 'position'), 'absolute');
  assert.strictEqual(
    declared(win, target, 'inset', ':not(.drawer-collapsed'),
    'min(0px, (100% - var(--touch-min)) / 2)',
    'a finger gets --touch-min of the button each way',
  );
  assert.strictEqual(
    win.getComputedStyle(win.document.documentElement).getPropertyValue('--touch-min'),
    '44px',
  );
  win.close();
}

function testDrawerButtonsLoseFocusAfterClick() {
  const {win} = makePage();
  const el = win.document.getElementById('input-drawer-btn');
  el.focus();
  assert.strictEqual(
    win.document.activeElement,
    el,
    '#input-drawer-btn must be focusable (test setup)',
  );
  // A pointer click (detail 1); a keyboard-originated click (detail
  // 0) keeps focus by design, see ui_antipattern_keyboard.test.js.
  el.dispatchEvent(
    new win.MouseEvent('click', {bubbles: true, cancelable: true, detail: 1}),
  );
  assert.notStrictEqual(
    win.document.activeElement,
    el,
    '#input-drawer-btn must not keep focus after being clicked (same ' +
      'blur-after-click contract as every other chat control)',
  );
  win.close();
}

function testRemoteCollapsedPadding() {
  const {win, posted} = makePage();
  showTaskPanel(win, posted);
  click(win, 'input-drawer-btn');
  assert.strictEqual(
    cs(win, 'input-area').paddingTop,
    '10px',
    'remote: collapsed input drawer must get the slim remote padding',
  );
  win.close();
}

function testMissingDrawerButtonsGracefulBoot() {
  const {win, posted} = makePage({stripDrawerButtons: true});
  assert.strictEqual(
    win.document.getElementById('input-drawer-btn'),
    null,
    'harness sanity: the drawer button was stripped',
  );
  assert.ok(
    posted.some(m => m.type === 'ready'),
    'main.js must boot (post ready) even without the drawer button',
  );
  win.close();
}

const UA_IPHONE =
  'Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) ' +
  'AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 ' +
  'Mobile/15E148 Safari/604.1';
const UA_ANDROID =
  'Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 ' +
  '(KHTML, like Gecko) Chrome/125.0.0.0 Mobile Safari/537.36';
const UA_IPAD_MASQUERADE =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) ' +
  'AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15';
const UA_DESKTOP =
  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 ' +
  '(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36';

function testMobileRemoteStartsFolded() {
  for (const [name, ua] of [
    ['iPhone Safari', UA_IPHONE],
    ['Android Chrome', UA_ANDROID],
  ]) {
    const {win, posted} = makePage({userAgent: ua});
    showTaskPanel(win, posted);
    const d = win.document;
    assert.ok(
      d.body.classList.contains('remote-mobile'),
      `${name}: the body is marked as a phone's`,
    );
    assertInputDrawer(win, PHONE_FOLD, `${name}: idle, folded`);
    click(win, 'input-drawer-btn');
    assertInputDrawer(win, OPEN, `${name}: the bubble opens the composer`);
    const container = d.getElementById('input-container');
    assert.ok(
      container.contains(d.getElementById('task-input')),
      'the input textbox must live inside the composer',
    );
    assert.ok(
      container.contains(d.getElementById('input-footer')),
      'the buttons panel must live inside the composer',
    );
    assert.notStrictEqual(
      cs(win, 'task-input').display,
      'none',
      `${name}: the input textbox itself must be visible`,
    );
    assert.notStrictEqual(
      cs(win, 'input-footer').display,
      'none',
      `${name}: the buttons must be visible`,
    );
    assert.strictEqual(
      cs(win, 'output').flexGrow,
      '1',
      `${name}: #output must absorb the freed space`,
    );
    win.close();
  }
}

function testMobileRemoteFollowsRunningState() {
  const {win, posted} = makePage({userAgent: UA_IPHONE});
  showTaskPanel(win, posted);
  click(win, 'input-drawer-btn');
  assertInputDrawer(win, OPEN, 'opened before a run');

  setRunning(win, posted, true);
  assertInputDrawer(win, PHONE_FOLD, 'a running task folds a phone composer');

  setRunning(win, posted, false);
  assertInputDrawer(win, PHONE_FOLD, 'a finished task does not open the composer');
  win.close();
}

function testMobileRemoteChangesChatFolded() {
  const {win} = makePage({userAgent: UA_ANDROID});
  assertInputDrawer(win, PHONE_FOLD, 'nothing running yet');
  send(win, {
    type: 'tabs_state',
    tabs: [
      {tabId: 'tab-live', chatId: 'chat-live', title: 'live', workDir: ''},
      {tabId: 'tab-idle', chatId: 'chat-idle', title: 'idle', workDir: ''},
    ],
  });
  win._testApi.switchToTab('tab-live');
  send(win, {
    type: 'status',
    running: true,
    attached: true,
    tabId: 'tab-live',
    startTs: 1000,
  });
  assertInputDrawer(win, PHONE_FOLD, 'the app opened on a run already going');
  click(win, 'input-drawer-btn');
  // The run ends; the next one, which the page sees start, folds it.
  send(win, {type: 'status', running: false, tabId: 'tab-live'});
  send(win, {type: 'status', running: true, tabId: 'tab-live', startTs: 2000});
  assertInputDrawer(win, PHONE_FOLD, 'a run seen to start folds it');
  click(win, 'input-drawer-btn');
  win._testApi.switchToTab('tab-idle');
  assertInputDrawer(win, PHONE_FOLD, 'an idle chat opens folded too');
  win._testApi.switchToTab('tab-live');
  assertInputDrawer(win, PHONE_FOLD, 'back on the running chat');
  win.close();
}

function testDesktopRemoteDefaults() {
  const {win, posted} = makePage({userAgent: UA_DESKTOP});
  showTaskPanel(win, posted);
  assertInputDrawer(win, OPEN, 'desktop remote: the composer is reachable');
  setRunning(win, posted, true);
  assertInputDrawer(
    win,
    OPEN,
    'a desktop screen fits both, so a running task keeps the composer',
  );
  assert.ok(
    !win.document.body.classList.contains('remote-mobile'),
    "a desktop body is not marked as a phone's",
  );
  // "+" works the fold on a phone only: a desktop composer stays as it
  // stands.
  click(win, 'new-chat-btn');
  assertInputDrawer(win, OPEN, 'desktop: + leaves the composer alone');
  win.close();
}

function testUserAgentDataMobileRemote() {
  const wvMobile = makePage({
    userAgent: UA_DESKTOP,
    userAgentData: {mobile: true},
  });
  setRunning(wvMobile.win, wvMobile.posted, true);
  assertInputDrawer(
    wvMobile.win,
    PHONE_FOLD,
    'userAgentData.mobile=true is a phone: fold the running composer',
  );
  wvMobile.win.close();

  const wvDesktop = makePage({
    userAgent: UA_DESKTOP,
    userAgentData: {mobile: false},
  });
  setRunning(wvDesktop.win, wvDesktop.posted, true);
  assertInputDrawer(
    wvDesktop.win,
    OPEN,
    'userAgentData.mobile=false keeps the composer while running',
  );
  wvDesktop.win.close();
}

function testIpadMasqueradeRemote() {
  const wvIpad = makePage({
    userAgent: UA_IPAD_MASQUERADE,
    maxTouchPoints: 5,
  });
  setRunning(wvIpad.win, wvIpad.posted, true);
  assertInputDrawer(
    wvIpad.win,
    PHONE_FOLD,
    'Macintosh UA with a multi-touch screen is an iPad',
  );
  wvIpad.win.close();

  const wvMac = makePage({
    userAgent: UA_IPAD_MASQUERADE,
    maxTouchPoints: 0,
  });
  setRunning(wvMac.win, wvMac.posted, true);
  assertInputDrawer(
    wvMac.win,
    OPEN,
    'Macintosh UA without touch is a real Mac',
  );
  wvMac.win.close();
}

function testMobileUserChoicePersists() {
  const wv1 = makePage({userAgent: UA_IPHONE});
  showTaskPanel(wv1.win, wv1.posted);
  click(wv1.win, 'input-drawer-btn');
  click(wv1.win, 'input-drawer-btn');
  assertInputDrawer(wv1.win, USER_FOLD, 'the user folded the composer away');
  setRunning(wv1.win, wv1.posted, false);
  assertInputDrawer(
    wv1.win,
    USER_FOLD,
    'an idle phone must not undo the fold the user asked for',
  );
  wv1.win.close();

  const wv2 = makePage({userAgent: UA_IPHONE, initialState: wv1.getState()});
  showTaskPanel(wv2.win, wv2.posted);
  assertInputDrawer(
    wv2.win,
    USER_FOLD,
    'a reload restores the user-folded drawer',
  );
  setRunning(wv2.win, wv2.posted, false);
  assertInputDrawer(
    wv2.win,
    USER_FOLD,
    'an idle phone must not undo the restored fold either',
  );
  setRunning(wv2.win, wv2.posted, true);
  click(wv2.win, 'input-drawer-btn');
  setRunning(wv2.win, wv2.posted, true);
  assertInputDrawer(wv2.win, OPEN, 'a repeated status leaves a manual expansion alone');
  const reloaded = makePage({userAgent: UA_IPHONE, initialState: wv2.getState()});
  assertInputDrawer(reloaded.win, PHONE_FOLD, 'a manual expansion does not survive reload');
  reloaded.win.close();
  wv2.win.close();
}

// A blob from an older build has no `*UserSet` flags, so it cannot prove the
// user ever clicked anything: the defaults win.
function testLegacyStateUsesDeviceDefault() {
  const folded = {
    tabs: [{title: 'old chat', chatId: 'tab-1'}],
    activeTabIndex: 0,
    chatId: 'tab-1',
    inputDrawerCollapsed: true,
  };
  for (const ua of [UA_IPHONE, UA_DESKTOP]) {
    const initial = ua === UA_IPHONE ? PHONE_FOLD : OPEN;
    const wv = makePage({userAgent: ua, initialState: folded});
    assertInputDrawer(wv.win, initial, 'old state uses the device default');
    wv.win.close();

    const wvV2 = makePage({
      userAgent: ua,
      initialState: {...folded, drawersVersion: 2},
    });
    assertInputDrawer(wvV2.win, initial, 'v2 state uses the device default');
    wvV2.win.close();
  }

  const wvNew = makePage({
    userAgent: UA_IPHONE,
    initialState: {...folded, inputDrawerUserSet: true, drawersVersion: 3},
  });
  assertInputDrawer(
    wvNew.win,
    USER_FOLD,
    'a current blob that records the click restores the folded composer',
  );
  wvNew.win.close();
}

// null is what the remote web app's transport returns on a first boot.
function testMalformedStateGracefulBoot() {
  for (const bad of ['garbage', 42, true, null]) {
    const {win, posted} = makePage({userAgent: UA_IPHONE, initialState: bad});
    assert.ok(
      posted.some(m => m.type === 'ready'),
      `main.js must boot with ${JSON.stringify(bad)} as its persisted state`,
    );
    assertInputDrawer(
      win,
      PHONE_FOLD,
      `a ${JSON.stringify(bad)} blob falls back to the phone default`,
    );
    win.close();
  }
}

// On a phone a code-driven focus of the composer raises the software
// keyboard over whatever the user was looking at. Touching a tab, closing
// one, the server's `focusInput` nudge (sent on every reconnect) and a
// task finishing must all leave the focus alone there, including the
// composer's deferred 100/300 ms re-focus timers, which the test fires by
// hand right after each action. Tapping "+" is the exception: the user
// asked for a new chat to type in. On a desktop every action focuses the
// composer as before.
function testMobileRemoteNeverFocusesComposerByCode() {
  for (const [name, userAgent, focuses] of [
    ['iPhone remote', UA_IPHONE, false],
    ['Android remote', UA_ANDROID, false],
    ['desktop remote', UA_DESKTOP, true],
  ]) {
    const {win, posted, timers} = makePage({userAgent, timeouts: true});
    const d = win.document;
    const inp = d.getElementById('task-input');
    let focusCalls = 0;
    inp.addEventListener('focus', () => {
      focusCalls++;
    });
    const bootTab = readyTabId(posted);
    send(win, {
      type: 'tabs_state',
      tabs: [
        {tabId: bootTab, chatId: 'chat-a', title: 'a', workDir: ''},
        {tabId: 'tab-b', chatId: 'chat-b', title: 'b', workDir: ''},
        {tabId: 'tab-c', chatId: 'chat-c', title: 'c', workDir: ''},
      ],
    });
    // Chats have no tab row of their own: a chat is shown through the
    // Chats-panel pick (switchToTab) and a lone chat is closed from
    // another surface, which the daemon mirrors as a snapshot without it.
    const snapshot = ids =>
      send(win, {
        type: 'tabs_state',
        tabs: ids.map(id => ({
          tabId: id,
          chatId: id === bootTab ? 'chat-a' : `chat-${id.slice(-1)}`,
          title: id.slice(-1),
          workDir: '',
        })),
      });
    const steps = [
      ['touching a tab', () => win._testApi.switchToTab('tab-b')],
      ['closing the active tab', () => snapshot([bootTab, 'tab-c'])],
      // A background tab whose agent is asking a question: touching it
      // (and landing on it after closing its neighbour) puts the
      // composer in answer mode, which is another focus path.
      [
        'touching a tab with a pending question',
        () => {
          send(win, {type: 'askUser', tabId: 'tab-c', question: 'Which one?'});
          win._testApi.switchToTab('tab-c');
        },
      ],
      [
        'closing a tab next to an asking tab',
        () => {
          win._testApi.switchToTab(bootTab);
          snapshot(['tab-c']);
          assert.strictEqual(
            win._testApi.getActiveTabId(),
            'tab-c',
            `${name}: the asking tab takes over after the close`,
          );
        },
      ],
      ['opening a new chat', () => click(win, 'new-chat-btn'), true],
      ['the server focusInput nudge', () => send(win, {type: 'focusInput'})],
      [
        'a task finishing',
        () =>
          send(win, {
            type: 'task_done',
            tabId: win._testApi.getActiveTabId(),
            startTs: 1000,
            endTs: 2000,
          }),
      ],
    ];
    for (const [what, act, focusesOnPhone] of steps) {
      inp.blur();
      focusCalls = 0;
      const armedBefore = timers.length;
      act();
      fireCapturedTimers(win, timers, armedBefore);
      if (focuses || focusesOnPhone) {
        assert.ok(focusCalls > 0, `${name}: ${what} must focus the composer`);
      } else {
        assert.strictEqual(
          focusCalls,
          0,
          `${name}: ${what} must not focus the composer (keyboard pops up)`,
        );
        assert.notStrictEqual(
          d.activeElement,
          inp,
          `${name}: ${what} left the focus on the composer`,
        );
      }
    }
    win.close();
  }
}

// "+" on a phone opens the new chat with its textbox unfolded and focused
// when a running task folded it, and later news of the task running
// elsewhere does not fold it again. Test the sidebar row first, then
// the composer's own New chat button when the composer is open.
function testMobileNewChatUnfoldsAndFocusesComposer() {
  const {win, posted, getState} = makePage({userAgent: UA_IPHONE});
  const d = win.document;
  const inp = d.getElementById('task-input');
  showTaskPanel(win, posted);
  setRunning(win, posted, true);
  assertInputDrawer(
    win,
    PHONE_FOLD,
    'the running task folds the phone composer',
  );

  inp.blur();
  click(win, 'new-chat-row');
  const newTab = win._testApi.getActiveTabId();
  assert.notStrictEqual(newTab, readyTabId(posted), '+ opens a new chat');
  assertInputDrawer(win, OPEN, '+ unfolds the textbox of the new chat');
  assert.strictEqual(d.activeElement, inp, '+ focuses the textbox');

  send(win, {
    type: 'tabs_state',
    tabs: [
      {tabId: readyTabId(posted), chatId: 'chat-drawer', title: 'a'},
      {tabId: newTab, chatId: '', title: 'new chat'},
      {tabId: 'tab-other', chatId: 'chat-other', title: 'b'},
    ],
  });
  send(win, {type: 'status', running: true, tabId: 'tab-other', startTs: 5});
  assertInputDrawer(
    win,
    OPEN,
    'a task running in another chat leaves the new chat textbox open',
  );

  // Back on the running chat the phone folds the composer again.
  win._testApi.switchToTab('tab-other');
  send(win, {type: 'status', running: true, tabId: 'tab-other', startTs: 5});
  assertInputDrawer(win, PHONE_FOLD, 'a running chat on screen folds it again');

  // The button brings the composer back, and a second press folds it
  // the user's way: "+" goes with the rest of the button bar.
  click(win, 'input-drawer-btn');
  click(win, 'input-drawer-btn');
  assertInputDrawer(win, USER_FOLD, 'the user folded the composer by hand');
  // Brought back by hand, the composer holds while the task runs.
  click(win, 'input-drawer-btn');
  send(win, {type: 'status', running: true, tabId: 'tab-other', startTs: 5});
  assertInputDrawer(win, OPEN, 'the user brought the composer back by hand');
  inp.blur();
  click(win, 'new-chat-btn');
  assertInputDrawer(win, OPEN, '+ keeps the textbox of the new chat');
  assert.strictEqual(d.activeElement, inp, '+ focuses the textbox again');
  // "+" also ended the hold of that hand-made choice, for a reload
  // too: a task that runs in the chat on screen folds the composer.
  const reopened = makePage({userAgent: UA_IPHONE, initialState: getState()});
  showTaskPanel(reopened.win, reopened.posted);
  setRunning(reopened.win, reopened.posted, true);
  assertInputDrawer(
    reopened.win,
    PHONE_FOLD,
    'a reload keeps the fold handed back to the running state',
  );
  reopened.win.close();
  // Back on the running chat the phone folds the composer once more.
  win._testApi.switchToTab('tab-other');
  send(win, {type: 'status', running: true, tabId: 'tab-other', startTs: 5});
  assertInputDrawer(
    win,
    PHONE_FOLD,
    '+ handed the fold back to the running state',
  );
  win.close();
}

async function runTests() {
  const tests = [
    testDefaults,
    testInputDrawerToggle,
    testPersistenceAcrossReopen,
    testFoldHoldsOnEveryChatTab,
    testDrawerStateSurvivesTaskChurn,
    testDrawerButtonIsTheTwinOfSend,
    testDrawerButtonsLoseFocusAfterClick,
    testRemoteCollapsedPadding,
    testMissingDrawerButtonsGracefulBoot,
    testMobileRemoteStartsFolded,
    testMobileRemoteFollowsRunningState,
    testMobileRemoteChangesChatFolded,
    testDesktopRemoteDefaults,
    testUserAgentDataMobileRemote,
    testIpadMasqueradeRemote,
    testMobileUserChoicePersists,
    testLegacyStateUsesDeviceDefault,
    testMalformedStateGracefulBoot,
    testMobileRemoteNeverFocusesComposerByCode,
    testMobileNewChatUnfoldsAndFocusesComposer,
  ];
  for (const t of tests) {
    await t();
    console.log('PASS', t.name);
  }
}

runTests().then(
  () => console.log('\nAll tests passed'),
  err => {
    console.error('FAIL:', err && err.stack ? err.stack : err);
    process.exit(1);
  },
);

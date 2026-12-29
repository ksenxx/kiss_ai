// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The welcome screen's starters, and how the screen leaves (main.js):
//
// * A press on a starter (#welcome-chips .welcome-chip) types its
//   prompt into the message box the way typing does (where the caret
//   is, the clear button shown), leaves the caret at the end of the
//   box and sends nothing; a press elsewhere on the welcome screen
//   types nothing.
// * The welcome screen gives way to the first task of its chat
//   (sendWelcomeOff): where the stylesheet gives the leave a time
//   (#welcome.leaving, its animation-duration) the screen lies over
//   the page for that long, fixed where it stood, and is then taken
//   out; where it gives none the screen is gone at once.  A welcome
//   screen that comes back, and a chat that leaves the screen, end
//   the leave.
// * A page reloaded on a chat that shows a task keeps the welcome
//   screen out of sight until the daemon has listed the tabs: it is
//   not flashed before the chat's transcript.
// * A tab the daemon lists with a chat shows no welcome screen while
//   the daemon's word on that chat is owed; a chat the daemon then
//   says has no task (in its offer of the chat's transcript, or in
//   its answer to a request for one) shows it, and comes back on it
//   after a reload.
// * The welcome screen a page came back on goes as soon as the daemon's
//   offer of the chat's transcript names a task (another surface ran
//   it meanwhile): it is not shown until that transcript is here.
//
// The real chat.html + main.js run in jsdom, which lays nothing out
// and resolves no `animation` shorthand: a rule with the longhand
// gives the leave its time here, and the time the real stylesheet
// gives it is measured in a browser
// (tests/webapp/test_welcome_starters.py).

'use strict';

const assert = require('assert');
const harness = require('./simplify2_harness');
const {send, click, sleep, typeInto, ofType, lastMsg, plain} = harness;
const {readyTabId, snapshotEntry, flushMicrotasks} = harness;

// The time the stylesheet of these pages gives the leave.
const LEAVE_MS = 40;
const TASK = 'Fix the login bug';

/**
 * A chat page; its main.js is named for the coverage gate
 * (welcomeStarters.coverage.js).
 *
 * @param {{leave?: string, state?: object}} [opts] `leave`: the
 *   animation-duration the page's stylesheet gives #welcome.leaving
 *   (no such rule when left out); `state`: what an earlier page
 *   persisted (a reload).
 * @returns {{win: object, posted: Array<object>, getState: Function,
 *   tabId: string, welcome: Element, output: Element}}
 */
function makePage(opts) {
  const {leave, state} = opts || {};
  const made = harness.makePage({
    bodyClass: 'remote-chat',
    sourceUrl: 'welcomestarters-main.js',
    initialState: state,
    beforeScripts: win => {
      if (leave === undefined) return;
      const style = win.document.createElement('style');
      style.textContent = `#welcome.leaving { animation-duration: ${leave}; }`;
      win.document.head.appendChild(style);
    },
  });
  return {
    ...made,
    tabId: readyTabId(made.posted),
    welcome: made.win.document.getElementById('welcome'),
    output: made.win.document.getElementById('output'),
  };
}

/** How the welcome screen stands on the page. */
function standing(page) {
  const {welcome, output, win} = page;
  return {
    in:
      welcome.parentNode === output
        ? 'transcript'
        : welcome.parentNode === win.document.body
          ? 'page'
          : 'nowhere',
    shown: welcome.style.display !== 'none',
    leaving: welcome.classList.contains('leaving'),
    fixed: welcome.style.position === 'fixed',
    // No key, press or screen reader reaches what is seen to go, and
    // the page's scripts can tell that it goes.
    inert: welcome.inert === true,
    marked: 'leaving' in welcome.dataset,
  };
}

/**
 * What the daemon answers a page's `ready` for a tab bound to a chat
 * (server.py _defer_replay): the tab's state, then the offer of its
 * transcript, which names the task the tab is pinned to or else the
 * chat's latest one ('' for a chat with none; a machine's relay names
 * none, remote_tabs.py _replay_deferred_frame).
 */
function offerTranscript(win, tabId, latestTaskId, pinnedTaskId) {
  send(win, {type: 'status', running: false, tabId});
  const offer = {type: 'replay_deferred', tabId, chatId: 'chat-' + tabId, taskId: ''};
  if (pinnedTaskId) offer.taskId = pinnedTaskId;
  else if (latestTaskId !== undefined) offer.latestTaskId = latestTaskId;
  send(win, offer);
}

/**
 * What the daemon answers a request for the transcript of a chat that
 * has none (server.py _replay_session, nothing to replay): the tab's
 * state alone, which says that the chat has no task.  An answer that
 * a machine's relay passes on names the request (`replayId`).
 */
function answerNoTranscript(win, tabId, replayId) {
  const answer = {type: 'status', running: false, tabId};
  if (replayId) answer.replayId = replayId;
  send(win, {...answer, latestTaskId: '', access: 'owner', sharedBy: ''});
}

const AT_REST = {leaving: false, fixed: false, inert: false, marked: false};
const ON_SCREEN = {in: 'transcript', shown: true, ...AT_REST};
const GONE = {in: 'transcript', shown: false, ...AT_REST};
const LEAVING = {
  in: 'page',
  shown: false,
  leaving: true,
  fixed: true,
  inert: true,
  marked: true,
};
const TAKEN_OUT = {in: 'nowhere', shown: false, ...AT_REST};

async function testAStarterTypesItsPromptAndSendsNothing() {
  const {win, posted, welcome} = makePage();
  const doc = win.document;
  const input = doc.getElementById('task-input');
  const clear = doc.getElementById('input-clear-btn');
  const chips = Array.from(welcome.querySelectorAll('#welcome-chips .welcome-chip'));
  assert.deepStrictEqual(
    chips.map(c => c.querySelector('.welcome-chip-title').textContent),
    [
      'Build a product', 'Automate a workflow', 'Research and solve a complex problem',
      'Deliver a project', 'Optimize a software', 'Train an AI model',
    ],
  );
  assert.ok(chips.every(c => c.type === 'button' && c.dataset.prompt));
  assert.deepStrictEqual(
    chips.map(c => c.querySelector('.welcome-chip-sub').textContent),
    [
      'From idea to production', 'From process to execution',
      'From investigation to validated solution', 'From objective to completion',
      'From profile to measured speedup', 'From data to evaluated model',
    ],
  );
  // Decorative icons must not change the accessible names of the buttons.
  assert.ok(chips.every(c => c.querySelector('.welcome-chip-icon[aria-hidden="true"] svg')));

  // A press elsewhere on the welcome screen types nothing.
  click(win, welcome.querySelector('h2'));
  assert.strictEqual(input.value, '');
  assert.strictEqual(clear.style.display, 'none');

  // A press on a starter, on its title here: its prompt is in the box
  // as if typed, the caret after it.
  const [product, , problem] = chips.map(c => c.dataset.prompt);
  click(win, chips[0].querySelector('.welcome-chip-title'));
  assert.strictEqual(input.value, product);
  assert.strictEqual(doc.activeElement, input);
  assert.deepStrictEqual([input.selectionStart, input.selectionEnd], [product.length, product.length]);
  assert.notStrictEqual(clear.style.display, 'none');
  // Another goes in where the caret is.
  click(win, chips[2].querySelector('.welcome-chip-icon svg'));
  assert.strictEqual(input.value, product + problem);
  assert.strictEqual(input.selectionStart, (product + problem).length);
  // So does one pressed over a draft, and the caret then ends the box
  // all the same: the user's own words go on after the draft.
  typeInto(win, input, 'abcde');
  input.setSelectionRange(0, 0);
  click(win, chips[0]);
  assert.strictEqual(input.value, product + 'abcde');
  assert.deepStrictEqual(
    [input.selectionStart, input.selectionEnd],
    [product.length + 5, product.length + 5],
  );
  assert.deepStrictEqual(ofType(posted, 'submit'), [], 'nothing is sent');
  assert.deepStrictEqual(standing({welcome, win, output: doc.getElementById('output')}), ON_SCREEN);

  // The user's own words go on from there, and Send sends the lot.
  typeInto(win, input, product + ' Use a calendar view.');
  click(win, doc.getElementById('send-btn'));
  await flushMicrotasks();
  assert.strictEqual(lastMsg(posted, 'submit').prompt, product + ' Use a calendar view.');
  win.close();
  console.log('  ok - a starter types its prompt into the message box and sends nothing');
}

async function testTheWelcomeScreenIsSeenToGo() {
  const page = makePage({leave: LEAVE_MS / 1000 + 's'});
  const {win, tabId, welcome} = page;
  assert.deepStrictEqual(standing(page), ON_SCREEN);
  // The first task of the chat is on its way: the daemon echoes its
  // text.  The screen lies over the page, where it stood (jsdom lays
  // every box out at 0, 0), and is hidden as far as the page's logic
  // goes.
  send(win, {type: 'setTaskText', text: TASK, tabId});
  assert.deepStrictEqual(standing(page), LEAVING);
  assert.deepStrictEqual(
    ['left', 'top', 'width', 'height'].map(side => welcome.style[side]),
    ['0px', '0px', '0px', '0px'],
  );
  // The task's transcript takes the screen under it.
  send(win, {type: 'clear', chat_id: 'c1', tabId});
  send(win, {type: 'status', running: true, tabId, taskId: 'task-1'});
  assert.deepStrictEqual(standing(page), LEAVING);
  // Its time is up: taken out, and laid out by the stylesheet alone.
  await sleep(LEAVE_MS + 40);
  assert.deepStrictEqual(standing(page), TAKEN_OUT);
  assert.strictEqual(welcome.getAttribute('style'), 'display: none;');

  // The text of a message for the running task is echoed too: the
  // chat shows no welcome screen, and nothing leaves.
  send(win, {type: 'setTaskText', text: 'and mind the tests', tabId});
  assert.deepStrictEqual(standing(page), TAKEN_OUT);

  // A new chat has the welcome screen as it ever was.
  click(win, win.document.getElementById('new-chat-btn'));
  assert.deepStrictEqual(standing(page), ON_SCREEN);
  assert.strictEqual(welcome.getAttribute('style'), '');
  win.close();
  console.log('  ok - the welcome screen is seen to go, for the time the stylesheet gives it');
}

function testAScreenThatGoesKeepsTheRowsItIsLaidOutIn() {
  const page = makePage({leave: '30s'});
  const {win, tabId, welcome} = page;
  // jsdom lays no grid out: what a browser tells of the screen's rows
  // is told here.  Chromium tells six digits of a height, and a very
  // large one with an exponent.
  const told = '170.078px 48px 0px 9999.99px 10000px 12345.6px 1e+06px';
  const computed = win.getComputedStyle;
  win.getComputedStyle = (el, pseudo) => {
    const style = computed.call(win, el, pseudo);
    if (el !== welcome) return style;
    return new Proxy(style, {
      get: (target, key) =>
        key === 'gridTemplateRows' ? told : Reflect.get(target, key, target),
    });
  };
  send(win, {type: 'setTaskText', text: TASK, tabId});
  assert.deepStrictEqual(standing(page), LEAVING);
  const held = welcome.style.gridTemplateRows.split(' ');
  // A row is held one higher in its sixth digit: the browser cuts a
  // height down to a 64th of a pixel, and the row is no lower then
  // than it was (170.078125px is told as 170.078px) ...
  assert.deepStrictEqual(
    held.slice(0, 4).map(height => [
      Math.round(parseFloat(height) * 1e4),
      height.endsWith('px'),
    ]),
    [
      [1700790, true],
      [480001, true],
      [0, true],
      [100000000, true],
    ],
  );
  // ... and one whose sixth digit is more than such a step, or that
  // is told in another way, is held as it is told.
  assert.deepStrictEqual(held.slice(4), ['10000px', '12345.6px', '1e+06px']);
  win.close();
  console.log('  ok - a screen that goes keeps the rows it is laid out in');
}

function testWhereNothingMovesTheWelcomeScreenIsGoneAtOnce() {
  // No time for the leave: none named (a stylesheet without the
  // rule), or none wanted (0s, as where motion is reduced).
  for (const leave of [undefined, '0s']) {
    const page = makePage({leave});
    send(page.win, {type: 'setTaskText', text: TASK, tabId: page.tabId});
    assert.deepStrictEqual(standing(page), GONE, String(leave));
    send(page.win, {type: 'clear', chat_id: 'c1', tabId: page.tabId});
    assert.deepStrictEqual(standing(page), TAKEN_OUT, String(leave));
    page.win.close();
  }
  console.log('  ok - where nothing moves the welcome screen is gone at once');
}

async function testALeaveEndsWhenTheScreenComesBackOrTheChatLeaves() {
  // A leave that the page must end: its own time is far off.
  const page = makePage({leave: '30s'});
  const {win, tabId} = page;
  // The daemon has the page's tab in its list: it stays open when
  // another chat is opened.
  send(win, {type: 'tabs_state', tabs: [snapshotEntry(tabId, 'new chat')]});
  send(win, {type: 'setTaskText', text: TASK, tabId});
  assert.deepStrictEqual(standing(page), LEAVING);
  // The daemon resets the chat before the task has a transcript (its
  // answer to the tab's `newChat`): the welcome screen is back.
  send(win, {type: 'showWelcome', tabId});
  assert.deepStrictEqual(standing(page), ON_SCREEN);
  assert.strictEqual(page.welcome.getAttribute('style'), '');

  // It leaves again, the task starts, and the user opens another chat
  // meanwhile: the chat left takes its leave with it, and the new
  // one has the welcome screen.
  send(win, {type: 'setTaskText', text: TASK, tabId});
  send(win, {type: 'status', running: true, tabId, taskId: 'task-1'});
  assert.deepStrictEqual(standing(page), LEAVING);
  click(win, win.document.getElementById('new-chat-btn'));
  assert.notStrictEqual(win._testApi.getActiveTabId(), tabId);
  assert.deepStrictEqual(standing(page), ON_SCREEN);
  assert.strictEqual(page.welcome.getAttribute('style'), '');
  // The chat left shows none when it is back on screen.
  win._testApi.switchToTab(tabId);
  assert.deepStrictEqual(standing(page), TAKEN_OUT);
  win.close();
  console.log('  ok - a welcome screen that comes back, and a chat that leaves, end the leave');
}

function testAReloadOnAChatWithATaskShowsNoWelcomeScreen() {
  const snapshot = {type: 'tabs_state', tabs: [snapshotEntry('t1', TASK, 'chat-1')]};
  // A page on a chat with no task says so when it goes away, and the
  // next one starts with the welcome screen in sight.
  const fresh = makePage();
  fresh.win.dispatchEvent(new fresh.win.Event('pagehide'));
  assert.strictEqual(fresh.getState().chatHasTask, false);
  const freshAgain = makePage({state: plain(fresh.getState())});
  assert.strictEqual(freshAgain.welcome.style.visibility, '');
  assert.deepStrictEqual(standing(freshAgain), ON_SCREEN);
  fresh.win.close();
  freshAgain.win.close();

  // A page whose chat shows a task.
  const first = makePage();
  send(first.win, snapshot);
  send(first.win, {
    type: 'task_events',
    tabId: 't1',
    chat_id: 'chat-1',
    task: TASK,
    events: [{type: 'prompt', text: TASK}],
  });
  first.win.dispatchEvent(new first.win.Event('pagehide'));
  const state = plain(first.getState());
  assert.strictEqual(state.chatHasTask, true);
  first.win.close();

  // The page is reloaded: the welcome screen of the tab it starts
  // with keeps its place, out of sight...
  const next = makePage({state});
  assert.strictEqual(next.welcome.style.visibility, 'hidden');
  assert.deepStrictEqual(standing(next), ON_SCREEN);
  // ...and what the page saves meanwhile says the same, for a reload
  // before the daemon has answered.
  next.win.dispatchEvent(new next.win.Event('pagehide'));
  assert.strictEqual(next.getState().chatHasTask, true);
  // The daemon lists the tabs: the chat is back on screen, with no
  // welcome screen while its transcript is on its way.
  send(next.win, snapshot);
  assert.strictEqual(next.win._testApi.getActiveTabId(), 't1');
  assert.strictEqual(next.welcome.style.visibility, '');
  assert.strictEqual(standing(next).shown, false);
  // Nor is there one while the daemon tells the tab's state, offers
  // its transcript, answers the page's request for it with the state
  // again, and sends it.
  offerTranscript(next.win, 't1', '7');
  assert.strictEqual(standing(next).shown, false);
  assert.strictEqual(lastMsg(next.posted, 'resumeSession').tabId, 't1');
  send(next.win, {type: 'status', running: false, tabId: 't1'});
  assert.strictEqual(standing(next).shown, false);
  send(next.win, {
    type: 'task_events',
    tabId: 't1',
    chat_id: 'chat-1',
    task: TASK,
    task_id: '7',
    events: [{type: 'prompt', text: TASK}],
  });
  assert.strictEqual(standing(next).shown, false);
  next.win.close();
  console.log('  ok - a reload on a chat with a task shows no welcome screen');
}

function testAChatTheDaemonSaysHasNoTaskShowsItsWelcomeScreen() {
  const page = makePage();
  const {win} = page;
  const api = win._testApi;
  const starters = () => page.output.querySelectorAll('#welcome .welcome-chip').length;
  // The daemon lists five tabs, each with a chat.  The one on screen
  // shows no welcome screen while the daemon's word on its chat is
  // owed, nor at the tab's state, which comes first.
  const ids = ['t1', 't2', 't3', 't4', 't5'];
  send(win, {
    type: 'tabs_state',
    tabs: ids.map(id => snapshotEntry(id, 'named ' + id, 'chat-' + id)),
  });
  assert.strictEqual(api.getActiveTabId(), 't1');
  assert.strictEqual(standing(page).shown, false);
  send(win, {type: 'status', running: false, tabId: 't1'});
  assert.strictEqual(standing(page).shown, false);
  // Its chat has no task: the welcome screen, with its starters.  It
  // stays when the daemon answers the page's request for the
  // transcript with the tab's state alone.
  offerTranscript(win, 't1', '');
  assert.deepStrictEqual(standing(page), ON_SCREEN);
  assert.strictEqual(starters(), 6);
  send(win, {type: 'status', running: false, tabId: 't1'});
  assert.deepStrictEqual(standing(page), ON_SCREEN);

  // Behind it: a chat with no task, a chat with one, a tab pinned to
  // a task, and a chat whose first task runs, with no row yet.
  offerTranscript(win, 't2', '');
  offerTranscript(win, 't3', '7');
  offerTranscript(win, 't4', undefined, '9');
  send(win, {type: 'status', running: true, attached: true, tabId: 't5'});
  send(win, {type: 'replay_deferred', tabId: 't5', chatId: 'chat-t5', taskId: '', latestTaskId: ''});
  for (const id of ['t3', 't4', 't5']) {
    api.switchToTab(id);
    assert.strictEqual(standing(page).shown, false, id);
  }
  api.switchToTab('t2');
  assert.deepStrictEqual(standing(page), ON_SCREEN);
  // The first comes back on its welcome screen, and the page says so
  // when it goes away.
  api.switchToTab('t1');
  assert.deepStrictEqual(standing(page), ON_SCREEN);
  assert.strictEqual(starters(), 6);
  win.dispatchEvent(new win.Event('pagehide'));
  const state = plain(page.getState());
  assert.deepStrictEqual([state.chatId, state.chatHasTask], ['t1', false]);

  // A tab that shows a task keeps it, whatever the daemon holds of
  // it (a run that failed as it started has no row): on screen...
  send(win, {type: 'setTaskText', text: TASK, tabId: 't1'});
  send(win, {type: 'clear', chat_id: 'chat-t1', tabId: 't1'});
  offerTranscript(win, 't1', '');
  assert.strictEqual(standing(page).shown, false);
  // ...and behind another tab.
  api.switchToTab('t2');
  offerTranscript(win, 't1', '');
  api.switchToTab('t1');
  assert.strictEqual(standing(page).shown, false);
  assert.ok(page.output.textContent.includes(TASK));
  win.close();

  // The page is reloaded on the chat with no task: the welcome screen
  // is in sight from the start, and stays while the daemon lists the
  // tabs and says again that the chat has no task.
  const next = makePage({state});
  assert.deepStrictEqual(standing(next), ON_SCREEN);
  send(next.win, {
    type: 'tabs_state',
    tabs: ids.map(id => snapshotEntry(id, 'named ' + id, 'chat-' + id)),
  });
  assert.strictEqual(next.win._testApi.getActiveTabId(), 't1');
  assert.deepStrictEqual(standing(next), ON_SCREEN);
  offerTranscript(next.win, 't1', '');
  assert.deepStrictEqual(standing(next), ON_SCREEN);
  next.win.close();

  // Another surface ran the chat's first task meanwhile: the welcome
  // screen the page comes back on stays at an offer that names no
  // task at all (a machine's relay says nothing of its chat's tasks)
  // and goes as soon as one names the task, ahead of the transcript
  // the page then asks for...
  const late = makePage({state});
  send(late.win, {
    type: 'tabs_state',
    tabs: ids.map(id => snapshotEntry(id, 'named ' + id, 'chat-' + id)),
  });
  send(late.win, {type: 'replay_deferred', tabId: 't1', chatId: 'chat-t1', taskId: ''});
  assert.deepStrictEqual(standing(late), ON_SCREEN);
  offerTranscript(late.win, 't1', '7');
  assert.deepStrictEqual(standing(late), GONE);
  assert.strictEqual(lastMsg(late.posted, 'resumeSession').tabId, 't1');
  // ...as does that of a chat behind it, at an offer that names the
  // task its tab is pinned to.
  offerTranscript(late.win, 't2', '');
  offerTranscript(late.win, 't2', undefined, '9');
  late.win._testApi.switchToTab('t2');
  assert.strictEqual(standing(late).shown, false);
  late.win.close();
  console.log('  ok - a chat the daemon says has no task shows its welcome screen');
}

function testAnAnswerWithNoTranscriptShowsTheWelcomeScreen() {
  const listed = {
    type: 'tabs_state',
    tabs: [snapshotEntry('ta', 'new chat', 'chat-ta'), snapshotEntry('tb', 'new chat', 'chat-tb')],
  };
  const starters = page => page.output.querySelectorAll('#welcome .welcome-chip').length;
  // The reader goes from one chat to the other and back: the welcome
  // screen, with its starters, on each.
  const onBothChats = (page, label) => {
    for (const id of ['ta', 'tb', 'ta']) {
      page.win._testApi.switchToTab(id);
      assert.deepStrictEqual(standing(page), ON_SCREEN, `${label}: ${id}`);
      assert.strictEqual(starters(page), 6, `${label}: ${id}`);
    }
  };

  // Another surface opens two chats that have no task: the daemon
  // lists their tabs and answers that surface's requests for the
  // transcripts to every page, with the state of each tab alone.
  const live = makePage();
  send(live.win, listed);
  assert.strictEqual(live.win._testApi.getActiveTabId(), 'ta');
  assert.strictEqual(standing(live).shown, false);
  // A state that says nothing of the chat's tasks leaves the tab as it
  // is: the daemon's word on the chat is owed still.
  send(live.win, {type: 'status', running: false, tabId: 'ta', access: 'owner', sharedBy: ''});
  assert.strictEqual(standing(live).shown, false);
  answerNoTranscript(live.win, 'ta');
  answerNoTranscript(live.win, 'tb');
  onBothChats(live, 'chats opened elsewhere');
  // The same answer again (the page asked, or reconnected) leaves the
  // welcome screen where its reader has scrolled it.
  live.output.scrollTop = 120;
  answerNoTranscript(live.win, 'ta');
  assert.strictEqual(live.output.scrollTop, 120);

  // A task sent to the chat on screen is on its way (its text is
  // echoed, the welcome screen gone): an answer made before the task
  // started does not bring the welcome screen back, neither before
  // the task's transcript opens nor over it.
  send(live.win, {type: 'setTaskText', text: TASK, tabId: 'ta'});
  assert.deepStrictEqual(standing(live), GONE);
  answerNoTranscript(live.win, 'ta');
  assert.deepStrictEqual(standing(live), GONE);
  send(live.win, {type: 'status', running: true, tabId: 'ta'});
  send(live.win, {type: 'clear', chat_id: 'chat-ta', tabId: 'ta'});
  send(live.win, {type: 'status', running: false, tabId: 'ta'});
  answerNoTranscript(live.win, 'ta');
  assert.strictEqual(standing(live).shown, false);
  assert.ok(live.output.textContent.includes(TASK));
  live.win.close();

  // A page that goes away from a chat before the daemon has said
  // whether it has a task saves it as one that may have (chatHasTask)...
  const waiting = makePage();
  send(waiting.win, listed);
  waiting.win.dispatchEvent(new waiting.win.Event('pagehide'));
  const state = plain(waiting.getState());
  assert.deepStrictEqual([state.chatId, state.chatHasTask], ['ta', true]);
  // The chat behind it, with a task on its way: an answer made before
  // that task leaves its tab with no welcome screen to come back to.
  send(waiting.win, {type: 'setTaskText', text: TASK, tabId: 'tb'});
  answerNoTranscript(waiting.win, 'tb');
  waiting.win._testApi.switchToTab('tb');
  assert.strictEqual(standing(waiting).shown, false);
  waiting.win.close();

  // ...and the next page comes back on that chat with no welcome
  // screen.  Requests for the transcripts of that chat and of the one
  // behind it, which this page never showed, are answered with the
  // tabs' states alone: the welcome screen, on each.
  const back = makePage({state});
  assert.strictEqual(back.welcome.style.visibility, 'hidden');
  send(back.win, listed);
  assert.strictEqual(back.win._testApi.getActiveTabId(), 'ta');
  assert.strictEqual(standing(back).shown, false);
  answerNoTranscript(back.win, 'ta');
  assert.deepStrictEqual(standing(back), ON_SCREEN);
  assert.strictEqual(back.welcome.style.visibility, '');
  answerNoTranscript(back.win, 'tb');
  onBothChats(back, 'a reload');
  back.win.close();

  // A machine's relay offers the transcript of its chat with no word
  // on the chat's tasks (remote_tabs.py _replay_deferred_frame): a tab
  // that waits for the daemon's word stays as it is, the page asks for
  // the transcript of the one on screen, and the machine's answer,
  // passed on as it is, says that the chat has none.
  const relayed = makePage({state});
  send(relayed.win, listed);
  offerTranscript(relayed.win, 'ta');
  offerTranscript(relayed.win, 'tb');
  assert.strictEqual(standing(relayed).shown, false);
  let asked = lastMsg(relayed.posted, 'resumeSession');
  assert.deepStrictEqual([asked.chatId, asked.tabId, asked.scoped], ['chat-ta', 'ta', true]);
  answerNoTranscript(relayed.win, 'ta', 'replay-1');
  assert.deepStrictEqual(standing(relayed), ON_SCREEN);
  assert.strictEqual(starters(relayed), 6);
  // The reader opens the other tab: no welcome screen until its
  // transcript, asked for now, is answered the same way.
  relayed.win._testApi.switchToTab('tb');
  assert.strictEqual(standing(relayed).shown, false);
  asked = lastMsg(relayed.posted, 'resumeSession');
  assert.deepStrictEqual([asked.chatId, asked.tabId, asked.scoped], ['chat-tb', 'tb', true]);
  answerNoTranscript(relayed.win, 'tb', 'replay-2');
  onBothChats(relayed, "a machine's chats");
  relayed.win.close();
  console.log('  ok - an answer that names no transcript shows the welcome screen');
}

async function main() {
  await testAStarterTypesItsPromptAndSendsNothing();
  await testTheWelcomeScreenIsSeenToGo();
  testAScreenThatGoesKeepsTheRowsItIsLaidOutIn();
  testWhereNothingMovesTheWelcomeScreenIsGoneAtOnce();
  await testALeaveEndsWhenTheScreenComesBackOrTheChatLeaves();
  testAReloadOnAChatWithATaskShowsNoWelcomeScreen();
  testAChatTheDaemonSaysHasNoTaskShowsItsWelcomeScreen();
  testAnAnswerWithNoTranscriptShowsTheWelcomeScreen();
  console.log('welcomeStarters: all tests passed');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});

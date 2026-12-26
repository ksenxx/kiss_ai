// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests of the project panels of the Chats list: the
// real chat.html, main.js and projects.js over a recording transport.
//
// With Group by: Project (the default) and at least one project:
//
// * every project is a foldable panel, under Pinned when it is pinned,
//   else under Running while a task of one of its chats runs, else
//   under Projects; the chats that are in no project stay under their
//   days;
// * the panel's header is the Projects icon, the name, the fold button
//   and "…": unfolding lists every chat of the project (a page of its
//   own, asked from the daemon), the menu of "…" pins or unpins the
//   project and opens its settings, and a click on the header starts a
//   new chat in the project;
// * a pinned chat of a project, and a pinned task of a chat that is
//   not pinned, are listed under Pinned, out of the project's panel
//   and of the chat's, and go back when the pin is lifted;
// * a panel whose page was a full one ends with "Show more chats";
// * Group by: Chat or None, a search, a tag and the list of another
//   machine's tasks show no panel.
//
// projectsPage.test.js covers the Projects page and the chat header's
// project drop-down.

'use strict';

const assert = require('assert');
const {
  send,
  click,
  byId,
  ofType,
  typeInto,
  pickMachine,
  sleep,
  captureTimers,
  fireCapturedTimers,
} = require('./simplify2_harness');
const {makeRunner, key} = require('./ui_antipattern_harness');
const {MACHINES} = require('./settings_helpers');
const {
  groupedSession,
  pressFilterOption,
  tickedFilterOptions,
  selectFilter,
  rowByTitle,
  chatHeader,
  layOutHistoryList,
} = require('./history_helpers');
const {
  currentDir,
  errorNotifications,
  workDirChecks,
} = require('./workdir_helpers');
const {
  windows,
  T,
  PAGE,
  project,
  PAPER,
  SITE,
  CHAT_PROJECTS,
  STREAM,
  PAPER_ROWS,
  plain,
  openList,
  streamRequests,
  projectRequests,
  projectGeneration,
  pageRequest,
  sendStream,
  sendProjectPage,
  rowsOf,
  pageOf,
  rowCount,
  moreRows,
  showTask,
  panelOf,
  press,
  bodyShape,
  shape,
  transfer,
  drag,
  pressAndRelease,
  startDrag,
  dropTargets,
  moves,
  answerMove,
  menuToggles,
} = require('./historyProjects_helpers');

const {test, report} = makeRunner({windows});

/**
 * Put a finger on `target`, at (x, y) of the window: what a tap, a
 * scroll or a long press begins with.  `second`: another finger is on
 * the screen already.
 */
function fingerOn(win, target, x, y, second) {
  target.dispatchEvent(
    new win.PointerEvent('pointerdown', {
      bubbles: true,
      pointerId: second ? 3 : 2,
      pointerType: 'touch',
      isPrimary: !second,
      clientX: x,
      clientY: y,
    }),
  );
}

/**
 * Fire the touch event `type` of the finger put on `target`, which is
 * at (x, y) now, over `under`: jsdom lays nothing out, so the test
 * says what is there (null: nothing of the page).  A lifted finger
 * (touchend) says pointerup first, as in a browser.  Returns the
 * touch event.
 */
function touch(win, target, type, x, y, under) {
  win.document.elementFromPoint = () => under;
  if (type === 'touchend') {
    win.dispatchEvent(new win.PointerEvent('pointerup', {pointerId: 2, pointerType: 'touch'}));
  }
  const ev = new win.TouchEvent(type, {
    bubbles: true,
    cancelable: true,
    touches: type === 'touchend' ? [] : [{clientX: x, clientY: y}],
  });
  target.dispatchEvent(ev);
  return ev;
}

/** The browser takes the press of the finger put on `target` from the page: it scrolls. */
function takeFinger(win, target) {
  target.dispatchEvent(new win.PointerEvent('pointercancel', {bubbles: true, pointerId: 2}));
}

/**
 * The finger put down since `timers[from]` stays for the long press:
 * the timer that waits for it fires now.  False when none waits.
 */
function holdFinger(win, timers, from) {
  const waits = timers.slice(from).filter(t => t.ms === 500 && !t.cleared);
  const held = waits.length;
  assert.ok(held <= 1, 'one long press at most');
  fireCapturedTimers(win, waits);
  return held === 1;
}

/**
 * jsdom lays nothing out, so the test says where the list is in the
 * window (from `top` to `bottom` px down) and how far it scrolls
 * (`most` px): `scrollTop` stays between 0 and that, as in a browser.
 */
function layOutList(win, top, bottom, most) {
  const list = byId(win, 'history-list');
  let scrolled = 0;
  list.getBoundingClientRect = () => ({top, bottom});
  Object.defineProperty(list, 'scrollTop', {
    get: () => scrolled,
    set: to => {
      scrolled = Math.max(0, Math.min(most, to));
    },
  });
  return list;
}

/**
 * The time of a frame passes under the finger that holds a chat, over
 * `under` now: the list's next step is due.  False when none waits.
 */
function frame(win, timers, under) {
  win.document.elementFromPoint = () => under;
  const waits = timers.filter(t => t.ms === 16 && !t.cleared && !t.fired);
  const due = waits.length;
  assert.ok(due <= 1, 'one step at most');
  fireCapturedTimers(win, waits);
  return due === 1;
}

test('a project is a foldable panel of the list: unfolding lists its chats, its menu opens its settings and its header starts a new chat in it', () => {
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS);
  // The pinned project, the other one, then the chat that is in none.
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:p2',
    'sep:Projects',
    'project:p1',
    'sep:Today',
    'chat:c4[task 14]',
  ]);
  const header = panelOf(win, 'p1').querySelector('.history-project-header');
  assert.deepStrictEqual(
    Array.from(header.children, c => c.className.split(' ').pop()),
    [
      'history-project-icon',
      'history-project-title',
      'history-project-collapse',
      'history-project-more',
      'history-project-actions',
    ],
  );
  assert.strictEqual(header.querySelector('.history-project-title').textContent, 'Paper');
  assert.ok(header.querySelector('.history-project-icon svg'), 'the Projects icon');
  const fold = header.querySelector('.history-project-collapse');
  assert.deepStrictEqual(
    [fold.getAttribute('aria-expanded'), fold.dataset.tooltip],
    ['false', 'Show chats'],
  );

  // Unfolding asks the daemon for the project's rows, and lists every
  // chat of it: the tasks stay grouped by chat.
  let from = posted.length;
  click(win, fold);
  assert.deepStrictEqual(projectRequests(posted, from), [
    pageRequest(posted, 'p1', '', 0, PAGE),
  ]);
  assert.deepStrictEqual(
    [fold.getAttribute('aria-expanded'), fold.dataset.tooltip],
    ['true', 'Hide chats'],
  );
  assert.strictEqual(shape(win)[3], 'project:p1{Loading...}');
  sendProjectPage(win, posted, 'p1', PAPER_ROWS);
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:p2',
    'sep:Projects',
    'project:p1{chat:c1[task 11,task 10] chat:c2[task 12]}',
    'sep:Today',
    'chat:c4[task 14]',
  ]);
  // A rebuild keeps the keyboard on a task's row under the project.
  rowByTitle(win, 'task 11').focus();
  sendProjectPage(win, posted, 'p1', PAPER_ROWS.concat(groupedSession('c2', 9, T - 60)));
  assert.strictEqual(shape(win)[3], 'project:p1{chat:c1[task 11,task 10] chat:c2[task 12,task 9]}');
  assert.strictEqual(win.document.activeElement, rowByTitle(win, 'task 11'));
  sendProjectPage(win, posted, 'p1', PAPER_ROWS);

  // Folding keeps the rows; unfolding asks again, and a page that
  // changed nothing leaves the list as it is.
  const chat = win.document.querySelector('.history-chat-group[data-chat-id="c1"]');
  press(win, 'p1', 'history-project-collapse');
  assert.strictEqual(shape(win)[3], 'project:p1');
  from = posted.length;
  press(win, 'p1', 'history-project-collapse');
  assert.strictEqual(projectRequests(posted, from).length, 1);
  sendProjectPage(win, posted, 'p1', PAPER_ROWS);
  assert.strictEqual(
    win.document.querySelector('.history-chat-group[data-chat-id="c1"]'),
    chat,
  );
  // A refresh of the list asks for the unfolded project's rows again,
  // not for those of a folded one; a project without a chat says so.
  from = posted.length;
  send(win, {type: 'tasks_updated'});
  assert.deepStrictEqual(projectRequests(posted, from).map(r => r.project), ['p1']);
  press(win, 'p2', 'history-project-collapse');
  // A reply that lists nothing.
  send(win, {
    type: 'history',
    project: 'p2',
    limit: PAGE,
    generation: projectGeneration(posted, 'p2', 0, PAGE),
  });
  assert.strictEqual(shape(win)[1], 'project:p2{No chats yet}');
  // The rows of a project folded since they were asked for are dropped.
  press(win, 'p2', 'history-project-collapse');
  sendProjectPage(win, posted, 'p2', [STREAM[2]]);
  press(win, 'p2', 'history-project-collapse');
  assert.strictEqual(shape(win)[1], 'project:p2{No chats yet}');

  // "…" is the button of the project's menu, which reads as a chat's:
  // the pin, then the settings (jsdom has no popover to open: the
  // menu's buttons are pressed where they are).  The pages above drew
  // the panel anew: its header is the one on screen now.
  const shown = panelOf(win, 'p1').querySelector('.history-project-header');
  const menu = shown.querySelector('.history-project-actions');
  assert.strictEqual(
    shown.querySelector('.history-project-more').popoverTargetElement,
    menu,
  );
  assert.strictEqual(menu.getAttribute('popover'), 'auto');
  assert.deepStrictEqual(
    Array.from(menu.children, b => b.getAttribute('aria-label')),
    ['Pin project', 'Project settings'],
  );
  // "Project settings" opens the Projects page at the project's
  // settings; a press in the menu is not a click on the header.
  press(win, 'p1', 'history-project-settings');
  const settings = win.document.querySelector(
    '.projects-tab-view .project-panel[data-project-id="p1"]',
  );
  assert.strictEqual(win.document.activeElement, settings.querySelector('.project-name'));
  assert.ok(!byId(win, 'sidebar').classList.contains('open'), 'in front of the drawer');
  assert.strictEqual(byId(win, 'chat-project').value, '', 'no new chat in the project');

  // A click on the header: a new chat, in the project.
  click(win, panelOf(win, 'p1').querySelector('.history-project-header'));
  assert.strictEqual(byId(win, 'chat-project').value, 'p1');
  assert.ok(!byId(win, 'chat-project-wrap').hidden);
  // The chat on screen is that new chat: its project is the one marked
  // in the list.  A first task that goes to a registered machine takes
  // the chat into no project of this daemon.
  const marked = () =>
    ['p1', 'p2'].filter(id =>
      panelOf(win, id).classList.contains('history-active-project'),
    );
  assert.deepStrictEqual(marked(), ['p1']);
  send(win, {type: 'machines', machines: MACHINES});
  pickMachine(win, 'gpu-box');
  assert.deepStrictEqual(marked(), []);
  pickMachine(win, '');
  assert.deepStrictEqual(marked(), ['p1']);
  // The mark goes with the chat on screen, here another new chat that
  // is in no project, and follows a pick in the header.
  const inPaper = win._testApi.getActiveTabId();
  win._testApi.createNewTab();
  assert.deepStrictEqual(marked(), []);
  win._testApi.switchToTab(inPaper);
  assert.deepStrictEqual(marked(), ['p1']);
  selectFilter(win, 'chat-project', 'p2');
  assert.deepStrictEqual(marked(), ['p2']);
  selectFilter(win, 'chat-project', '');
  assert.deepStrictEqual(marked(), []);

  // The header's new chat is a chat of this machine, whose projects
  // these are, whatever machine the header's drop-down shows: here the
  // new chat on screen, which was gpu-box's, is brought home.
  pickMachine(win, 'gpu-box');
  assert.ok(byId(win, 'chat-project-wrap').hidden);
  click(win, panelOf(win, 'p2').querySelector('.history-project-header'));
  assert.strictEqual(win._testApi.getActiveTabId(), inPaper);
  assert.strictEqual(byId(win, 'chat-machine').value, '');
  assert.ok(!byId(win, 'chat-project-wrap').hidden);
  assert.strictEqual(byId(win, 'chat-project').value, 'p2');
  assert.deepStrictEqual(marked(), ['p2']);
});

test('"Pin project" and "Unpin project" of a project\u2019s menu tell the daemon, whose list of the projects moves the panel', () => {
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS);
  // What the pin of project `id` reads: its name, whether it is
  // pressed and lit, and whether its glyph is the filled one.
  const reads = id => {
    const pin = panelOf(win, id).querySelector('.history-project-pin');
    return [
      pin.getAttribute('aria-label'),
      pin.getAttribute('aria-pressed'),
      pin.classList.contains('pinned'),
      pin.innerHTML.includes('fill="currentColor"'),
    ];
  };
  assert.deepStrictEqual(reads('p1'), ['Pin project', 'false', false, false]);
  assert.deepStrictEqual(reads('p2'), ['Unpin project', 'true', true, true]);

  // A press tells the daemon, which stores the pin; the panel moves
  // when the daemon lists the projects anew.
  press(win, 'p1', 'history-project-pin');
  press(win, 'p2', 'history-project-pin');
  assert.deepStrictEqual(plain(ofType(posted, 'setProjectPinned')), [
    {type: 'setProjectPinned', projectId: 'p1', pinned: true},
    {type: 'setProjectPinned', projectId: 'p2', pinned: false},
  ]);
  assert.strictEqual(byId(win, 'chat-project').value, '', 'a press in the menu starts no chat');
  send(win, {
    type: 'projects',
    projects: [project('p1', 'Paper', {isPinned: true}), project('p2', 'Site')],
    chatProjects: CHAT_PROJECTS,
  });
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:p1',
    'sep:Projects',
    'project:p2',
    'sep:Today',
    'chat:c4[task 14]',
  ]);
  assert.deepStrictEqual(reads('p1'), ['Unpin project', 'true', true, true]);
  assert.deepStrictEqual(reads('p2'), ['Pin project', 'false', false, false]);
});

test('a pinned chat of a project and a pinned task are listed under Pinned on their own, and go back when unpinned', () => {
  // Chat c1 of Paper is pinned, and its task 10 too; so is task 12 of
  // Paper's chat c2, which is not.  Chat c5 is in no project: its two
  // tasks ran at the same instant.
  const pins = s =>
    Object.assign(
      {},
      s,
      s.id === 'c1' && {chat_is_pinned: true},
      (s.task_id === 10 || s.task_id === 12) && {is_pinned: true},
    );
  const twins = [groupedSession('c5', 21, T - 70), groupedSession('c5', 20, T - 70)];
  const older = groupedSession('c2', 9, T - 60);
  const {win, posted} = openList(
    [PAPER, SITE],
    CHAT_PROJECTS,
    STREAM.map(pins).concat(twins),
  );
  const pin = title => rowByTitle(win, title).querySelector('.sidebar-item-pin');
  const chatPin = () => chatHeader(win, 'c1').querySelector('.history-chat-pin');

  // Paper is folded, and what is pinned in it is listed all the same:
  // the chat's panel with every task of it, and the task's row.
  const top = [
    'sep:Pinned',
    'chat:c1[task 11,task 10]',
    'project:p2',
    'row:task 12',
    'sep:Projects',
  ];
  const days = ['sep:Today', 'chat:c4[task 14]', 'chat:c5[task 21,task 20]'];
  assert.deepStrictEqual(shape(win), top.concat('project:p1', days));
  assert.deepStrictEqual(
    [chatPin(), pin('task 12'), pin('task 10')].map(p => p.getAttribute('aria-label')),
    ['Unpin chat', 'Unpin task', 'Unpin task'],
  );

  // Unfolded, Paper lists what is left of its chats, and says where
  // they are when nothing is.  Its page holds the pinned rows too:
  // each is listed once.
  press(win, 'p1', 'history-project-collapse');
  assert.strictEqual(shape(win)[5], 'project:p1{Loading...}');
  sendProjectPage(win, posted, 'p1', PAPER_ROWS.map(pins));
  assert.strictEqual(shape(win)[5], 'project:p1{Listed under Pinned}');
  // While a filter hides everything pinned of Paper, nothing of it is
  // listed under Pinned: Paper says nothing, as a project whose chats
  // a filter hides.
  pressFilterOption(win, 'favorites', 'Only favorites');
  assert.deepStrictEqual(bodyShape(panelOf(win, 'p1')), ['']);
  pressFilterOption(win, 'favorites', 'All');
  assert.strictEqual(shape(win)[5], 'project:p1{Listed under Pinned}');
  sendProjectPage(win, posted, 'p1', PAPER_ROWS.map(pins).concat(older));
  assert.deepStrictEqual(shape(win), top.concat('project:p1{chat:c2[task 9]}', days));
  assert.deepStrictEqual(
    Array.from(
      byId(win, 'history-list').querySelectorAll('.sidebar-item-text'),
      text => text.textContent,
    ).sort(),
    ['task 10', 'task 11', 'task 12', 'task 14', 'task 20', 'task 21', 'task 9'],
  );

  // The chat's pin lifted: its panel is back under Paper, and its
  // pinned task, no longer in a pinned chat, is listed on its own.
  click(win, chatPin());
  assert.deepStrictEqual(
    shape(win),
    [
      'sep:Pinned',
      'project:p2',
      'row:task 12',
      'row:task 10',
      'sep:Projects',
      'project:p1{chat:c1[task 11] chat:c2[task 9]}',
    ].concat(days),
  );
  // A task's pin lifted: its row is back in its chat's panel, the
  // newest first.
  click(win, pin('task 12'));
  click(win, pin('task 10'));
  assert.deepStrictEqual(
    shape(win),
    [
      'sep:Pinned',
      'project:p2',
      'sep:Projects',
      'project:p1{chat:c1[task 11,task 10] chat:c2[task 12,task 9]}',
    ].concat(days),
  );
  assert.deepStrictEqual(
    plain(posted.filter(m => /^set(Chat)?Pinned$/.test(m.type))),
    [
      {type: 'setChatPinned', chatId: 'c1', isPinned: false},
      {type: 'setPinned', taskId: 12, isPinned: false},
      {type: 'setPinned', taskId: 10, isPinned: false},
    ],
  );
  // Of two tasks of one instant, the one pinned and unpinned is back
  // where it was.
  click(win, pin('task 21'));
  assert.deepStrictEqual(shape(win).slice(1, 3), ['project:p2', 'row:task 21']);
  assert.strictEqual(shape(win).pop(), 'chat:c5[task 20]');
  click(win, pin('task 21'));
  assert.deepStrictEqual(shape(win).slice(-3), days);

  // A chat that goes back under a project whose panel ends with "Show
  // more chats" is listed ahead of that button.
  const full = pageOf('a', 1000);
  const inPaper = {};
  for (const row of full) inPaper[row.id] = 'p1';
  full[3] = Object.assign({}, full[3], {chat_is_pinned: true});
  const long = openList([PAPER], inPaper, []);
  press(long.win, 'p1', 'history-project-collapse');
  sendProjectPage(long.win, long.posted, 'p1', full);
  assert.deepStrictEqual(shape(long.win).slice(0, 2), ['sep:Pinned', 'chat:a-3[task 997]']);
  click(long.win, chatHeader(long.win, 'a-3').querySelector('.history-chat-pin'));
  const body = panelOf(long.win, 'p1').querySelector('.history-project-body');
  assert.ok(body.contains(chatHeader(long.win, 'a-3')));
  assert.strictEqual(body.lastElementChild, moreRows(long.win, 'p1'));
});

test('an older chat that joins a project whose rows are all listed is listed in its panel', () => {
  // A project of one full page of rows, and of one row more: both
  // panels list every row, so neither ends with "Show more chats".
  for (const beyond of [0, 1]) {
    const rows = pageOf('a', 1000).concat(rowsOf('c1', 700, beyond));
    const inPaper = {c1: 'p1'};
    for (const row of rows) inPaper[row.id] = 'p1';
    const {win, posted} = openList([PAPER], inPaper, []);
    press(win, 'p1', 'history-project-collapse');
    sendProjectPage(win, posted, 'p1', rows.slice(0, PAGE));
    click(win, moreRows(win, 'p1'));
    sendProjectPage(win, posted, 'p1', rows.slice(PAGE), PAGE);
    assert.strictEqual(moreRows(win, 'p1'), null);
    assert.strictEqual(rowCount(win, 'p1'), rows.length);

    // A refresh asks for one row more than the panel holds: the rows
    // it holds, coming back alone, leave the panel as it is.
    let from = posted.length;
    send(win, {type: 'tasks_updated'});
    assert.deepStrictEqual(projectRequests(posted, from), [
      pageRequest(posted, 'p1', '', 0, rows.length + 1),
    ]);
    sendProjectPage(win, posted, 'p1', rows.slice(), 0, rows.length + 1);
    assert.strictEqual(moreRows(win, 'p1'), null);
    assert.strictEqual(rowCount(win, 'p1'), rows.length);

    // An older chat joins the project (from the chat header's project
    // drop-down of another window, say): its row is the one more that
    // is asked for, and a page as long as was asked for may have
    // another after it.
    from = posted.length;
    send(win, {
      type: 'projects',
      projects: [PAPER],
      chatProjects: Object.assign({old: 'p1'}, inPaper),
    });
    assert.deepStrictEqual(projectRequests(posted, from), [
      pageRequest(posted, 'p1', '', 0, rows.length + 1),
    ]);
    const older = groupedSession('old', 1, T - 9000);
    sendProjectPage(win, posted, 'p1', rows.concat(older), 0, rows.length + 1);
    assert.ok(
      panelOf(win, 'p1').contains(rowByTitle(win, 'task 1')),
      'BUG: the older chat of the project is not listed',
    );
    assert.strictEqual(rowCount(win, 'p1'), rows.length + 1);
    assert.ok(moreRows(win, 'p1'));
  }
});

test('the projects changing while the first page of the list is on its way leaves the next page to be asked for', () => {
  // `held`: a press on the list is held when the projects change, so
  // the list is built again when the press ends.
  for (const held of [false, true]) {
    const timers = [];
    const {win, posted} = openList([PAPER], {c1: 'p1'}, [], {
      beforeScripts: w => captureTimers(w, timers),
    });
    const list = byId(win, 'history-list');
    // A refresh: its page is on its way when another project appears,
    // and the list is built again from the rows it holds (none).
    send(win, {type: 'tasks_updated'});
    if (held) list.dispatchEvent(new win.MouseEvent('mousedown', {bubbles: true}));
    send(win, {type: 'projects', projects: [PAPER, SITE], chatProjects: {c1: 'p1'}});
    if (held) {
      assert.strictEqual(panelOf(win, 'p2'), null, 'not under a held press');
      const released = timers.length;
      win.dispatchEvent(new win.MouseEvent('mouseup', {bubbles: true}));
      fireCapturedTimers(win, timers, released);
    }
    assert.ok(panelOf(win, 'p2'));
    // The page: a full one, so another may follow it.
    sendStream(win, posted, rowsOf('c4', 100, 50));
    const from = posted.length;
    list.dispatchEvent(new win.Event('scroll'));
    assert.deepStrictEqual(
      streamRequests(posted.slice(from)).map(m => m.offset),
      [50],
      (held ? 'held: ' : '') + 'BUG: the end of the list asks for no more rows',
    );
    if (!held) continue;
    // That next page lands while another rebuild waits for a press
    // that never ends: the list built when the press is given up (5 s)
    // holds its rows too.
    list.dispatchEvent(new win.MouseEvent('mousedown', {bubbles: true}));
    send(win, {type: 'projects', projects: [PAPER], chatProjects: {c1: 'p1'}});
    sendStream(win, posted, rowsOf('c5', 50, 50), {offset: 50});
    // 5 s on the page's clock, which openList froze at T (not this
    // process's clock: before noon it is behind T).
    win.Date.now = () => T * 1000 + 5000;
    timers.find(t => t.ms === 5000 && !t.cleared && !t.fired).cb();
    assert.strictEqual(panelOf(win, 'p2'), null);
    assert.strictEqual(
      list.querySelectorAll('.sidebar-item').length,
      100,
      'BUG: the page that landed under the press is gone',
    );
  }
});

test('the list built again while a page is on its way asks for no page of its own, and a page answered twice ends no wait but its own', () => {
  const {win, posted} = openList([PAPER], {c1: 'p1'}, []);
  const list = byId(win, 'history-list');
  // Laid out, and short of rows: the list asks for more by itself.
  layOutHistoryList(win, 400);
  const offsets = from => streamRequests(posted.slice(from)).map(m => m.offset);
  const renameProject = name =>
    send(win, {type: 'projects', projects: [project('p1', name)], chatProjects: {c1: 'p1'}});
  const loaders = () => list.querySelectorAll('#history-loader').length;

  // The first page of a refresh is on its way when the projects change.
  let from = posted.length;
  send(win, {type: 'tasks_updated'});
  renameProject('Paper 2');
  renameProject('Paper 3');
  assert.deepStrictEqual(offsets(from), [0], 'BUG: the page on its way was asked for again');
  sendStream(win, posted, []);

  // A first page that leaves the list short: the next page is on its
  // way, announced, when the projects change again.
  from = posted.length;
  sendStream(win, posted, rowsOf('c4', 100, 1), {limit: 1});
  assert.deepStrictEqual([offsets(from), loaders()], [[1], 1]);
  renameProject('Paper 4');
  renameProject('Paper 5');
  assert.deepStrictEqual(
    [offsets(from), loaders()],
    [[1], 1],
    'BUG: the rows on their way were asked for again, or are no longer announced',
  );
  assert.strictEqual(panelOf(win, 'p1').querySelector('.history-project-title').textContent, 'Paper 5');

  // That page lands; the one after it is on its way when the daemon
  // answers the landed one a second time: the wait is not over.
  sendStream(win, posted, rowsOf('c4', 99, 1), {offset: 1, limit: 1});
  assert.deepStrictEqual(offsets(from), [1, 2]);
  sendStream(win, posted, rowsOf('c4', 99, 1), {offset: 1, limit: 1});
  list.dispatchEvent(new win.Event('scroll'));
  assert.deepStrictEqual(
    [offsets(from), loaders(), list.querySelectorAll('.sidebar-item').length],
    [[1, 2], 1, 2],
    'BUG: a page answered twice ended the wait for the next one',
  );
  // The page awaited ends the stream: nothing more is asked for.
  sendStream(win, posted, [], {offset: 2, limit: 1});
  assert.deepStrictEqual([offsets(from), loaders()], [[1, 2], 0]);
});

test('Group by offers Project, Chat and None; a search and the list of another machine show no panel', () => {
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS);
  assert.deepStrictEqual(tickedFilterOptions(win, 'group'), ['Project']);
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', PAPER_ROWS);
  const byProject = shape(win);
  assert.strictEqual(byProject[3], 'project:p1{chat:c1[task 11,task 10] chat:c2[task 12]}');

  // Chat: every chat on its own under its day, no panel, and no
  // project's rows asked for.
  let from = posted.length;
  pressFilterOption(win, 'group', 'Chat');
  assert.deepStrictEqual(shape(win), [
    'sep:Today',
    'chat:c4[task 14]',
    'chat:c1[task 11,task 10]',
    'chat:c3[task 13]',
    'chat:c2[task 12]',
  ]);
  assert.strictEqual(win.localStorage.getItem('kissSorcar.historyByProject'), '0');
  send(win, {type: 'tasks_updated'});
  assert.strictEqual(projectRequests(posted, from).length, 0);
  sendStream(win, posted, STREAM);

  // None: the flat list.
  pressFilterOption(win, 'group', 'None');
  assert.deepStrictEqual(shape(win), [
    'sep:Today',
    'row:task 14',
    'row:task 11',
    'row:task 13',
    'row:task 12',
    'row:task 10',
  ]);

  // Project again: the unfolded project's rows are asked for anew and
  // the list is rebuilt from the rows it holds.
  from = posted.length;
  pressFilterOption(win, 'group', 'Project');
  assert.strictEqual(win.localStorage.getItem('kissSorcar.historyByProject'), '1');
  assert.deepStrictEqual(projectRequests(posted, from).map(r => r.project), ['p1']);
  assert.strictEqual(streamRequests(posted.slice(from)).length, 0, 'no refetch of the list');
  assert.deepStrictEqual(shape(win), byProject);

  // A search lists its matches by chat, and its end brings the panels
  // back.
  const search = byId(win, 'history-search');
  typeInto(win, search, 'task 1');
  sendStream(win, posted, STREAM);
  assert.ok(!shape(win).some(s => s.startsWith('project:')), 'no panel in a search');
  assert.ok(shape(win).some(s => s.startsWith('chat:c1[')));
  typeInto(win, search, '');
  sendStream(win, posted, STREAM);
  assert.deepStrictEqual(shape(win), byProject);

  // The projects are this machine's: the list of a registered
  // machine's tasks shows none, the list of this machine's shows them.
  const machines = {machines: ['gpu-box']};
  sendStream(win, posted, STREAM, machines);
  from = posted.length;
  selectFilter(win, 'hf-machine', 'gpu-box');
  sendStream(
    win,
    posted,
    [groupedSession('c1', 90, T - 5, {machine: 'gpu-box'})],
    machines,
  );
  assert.deepStrictEqual(shape(win), ['sep:Today', 'chat:c1[task 90]']);
  assert.strictEqual(projectRequests(posted, from).length, 0);
  selectFilter(win, 'hf-machine', '__local__');
  sendStream(win, posted, STREAM, machines);
  assert.deepStrictEqual(shape(win), byProject);

  // The stored choice is the one a page starts with: Chat, or the flat
  // list.  A page whose storage cannot be read starts with Project.
  const again = openList([PAPER], CHAT_PROJECTS, STREAM, {
    beforeScripts: w => w.localStorage.setItem('kissSorcar.historyByProject', '0'),
  });
  assert.deepStrictEqual(tickedFilterOptions(again.win, 'group'), ['Chat']);
  assert.ok(!shape(again.win).some(s => s.startsWith('project:')));
  const flat = openList([PAPER], CHAT_PROJECTS, STREAM, {
    beforeScripts: w => w.localStorage.setItem('kissSorcar.historyLegacyView', '1'),
  });
  assert.deepStrictEqual(tickedFilterOptions(flat.win, 'group'), ['None']);
  const opaque = openList([PAPER], CHAT_PROJECTS, STREAM, {url: null});
  assert.deepStrictEqual(tickedFilterOptions(opaque.win, 'group'), ['Project']);
  assert.ok(shape(opaque.win).includes('project:p1'));
});

test('a project with a running task is listed under Running; the project of the chat on screen is marked, and the list follows the chats in a project', () => {
  const scrolled = [];
  const running = STREAM.map(s =>
    s.task_id === 12 ? Object.assign({}, s, {is_running: true}) : s,
  );
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS, running, {
    beforeScripts: w => {
      w.Element.prototype.scrollIntoView = function () {
        scrolled.push(this);
      };
    },
  });
  // Paper has a task that runs: under Running, a spinner for its icon.
  assert.deepStrictEqual(shape(win), [
    'sep:Running',
    'project:p1',
    'sep:Pinned',
    'project:p2',
    'sep:Today',
    'chat:c4[task 14]',
  ]);
  const icon = panelOf(win, 'p1').querySelector('.history-project-icon');
  assert.ok(icon.classList.contains('status-spinner'));
  assert.strictEqual(icon.querySelector('svg'), null);
  assert.ok(panelOf(win, 'p2').querySelector('.history-project-icon svg'));

  // The chat on screen is in Paper: its panel is marked, folded or
  // not, and while it is folded its header stands for the task's row.
  showTask(win, 'c1', 10);
  assert.ok(panelOf(win, 'p1').classList.contains('history-active-project'));
  assert.ok(!panelOf(win, 'p2').classList.contains('history-active-project'));
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', [running[1], running[3], running[4]]);
  press(win, 'p1', 'history-project-collapse');
  scrolled.length = 0;
  showTask(win, 'c1', 11);
  // The header in the list, by identity: an element built like it is
  // deep-equal to it.
  assert.strictEqual(scrolled.length, 1);
  assert.strictEqual(
    scrolled[0],
    panelOf(win, 'p1').querySelector('.history-project-header'),
  );
  press(win, 'p1', 'history-project-collapse');
  // The unfold's page is in: news that comes while a page is on its
  // way waits for it.
  sendProjectPage(win, posted, 'p1', [running[1], running[3], running[4]]);

  // A chat that enters a project is listed under it once its rows
  // came; one that left is listed under its day again.
  let from = posted.length;
  send(win, {
    type: 'projects',
    projects: [PAPER, SITE],
    chatProjects: {c1: 'p1', c3: 'p2', c4: 'p1'},
  });
  assert.deepStrictEqual(projectRequests(posted, from).map(r => r.project), ['p1']);
  assert.deepStrictEqual(shape(win), [
    'sep:Running',
    'chat:c2[task 12]',
    'sep:Pinned',
    'project:p2',
    'sep:Projects',
    'project:p1{chat:c1[task 11,task 10]}',
  ]);
  sendProjectPage(win, posted, 'p1', [running[0], running[1], running[4]]);
  assert.strictEqual(shape(win)[5], 'project:p1{chat:c4[task 14] chat:c1[task 11,task 10]}');

  // A project's page holds the tasks that ran on this machine: a row
  // of one of its chats that another machine's history brought is
  // listed from the list's own rows, with its chat.
  sendStream(win, posted, [
    groupedSession('c1', 91, T - 5, {machine: 'gpu-box'}),
    running[2],
  ]);
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:p2',
    'sep:Projects',
    'project:p1{chat:c1[task 91,task 11,task 10] chat:c4[task 14]}',
  ]);

  // A project that is deleted takes its panel and its fold with it:
  // its chats are listed under their days.
  send(win, {type: 'projects', projects: [SITE], chatProjects: {c3: 'p2'}});
  sendStream(win, posted, STREAM);
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:p2',
    'sep:Today',
    'chat:c4[task 14]',
    'chat:c1[task 11,task 10]',
    'chat:c2[task 12]',
  ]);
  send(win, {type: 'projects', projects: [PAPER, SITE], chatProjects: CHAT_PROJECTS});
  assert.strictEqual(shape(win)[3], 'project:p1', 'a project of the same id starts folded');

  // A later page of the list: a row of a project's chat is counted in
  // the project's panel, any other row is listed.
  sendStream(
    win,
    posted,
    [groupedSession('c2', 9, T - 100), groupedSession('c5', 8, T - 110)],
    {offset: STREAM.length},
  );
  assert.deepStrictEqual(shape(win).slice(-3), [
    'sep:Today',
    'chat:c4[task 14]',
    'chat:c5[task 8]',
  ]);

  // A chat the daemon bound to a registered machine is in no project
  // of this one, whatever its id.
  assert.ok(panelOf(win, 'p1').classList.contains('history-active-project'));
  send(win, {
    type: 'tabMachine',
    tabId: win._testApi.getActiveTabId(),
    machine: 'gpu-box',
  });
  showTask(win, 'c1', 10);
  assert.ok(!panelOf(win, 'p1').classList.contains('history-active-project'));
});

test('a chat opened from the list comes on screen in its folder: its project\u2019s default, else the default of Settings; nothing is asked of the daemon', () => {
  const paper = project('p1', 'Paper', {settings: {default_work_dir: '/work/paper'}});
  const elsewhere = groupedSession('c9', 15, T - 60, {machine: 'gpu-box'});
  const {win, posted} = openList([paper, SITE], CHAT_PROJECTS, STREAM.concat(elsewhere));
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', PAPER_ROWS);
  // Press a row, then the daemon replays that task of that chat into
  // the tab on screen.
  const open = (row, chatId, taskId) => {
    click(win, row);
    send(win, {
      type: 'task_events',
      events: [],
      task: 'task ' + taskId,
      task_id: taskId,
      tabId: win._testApi.getActiveTabId(),
      chat_id: chatId,
    });
  };

  // A task's row of a chat in Paper: the chat runs in Paper's folder.
  open(rowByTitle(win, 'task 11'), 'c1', 11);
  assert.strictEqual(currentDir(win), '/work/paper');
  // A chat in no project runs in the default folder of Settings, and
  // the chat's panel of Paper in Paper's again.
  open(chatHeader(win, 'c4'), 'c4', 14);
  assert.strictEqual(currentDir(win), '/work/ws');
  open(chatHeader(win, 'c1'), 'c1', 11);
  assert.strictEqual(currentDir(win), '/work/paper');

  // The default of Settings changes: Paper's chat stays where it is; a
  // chat in no project, and one whose project (Site) has no folder of
  // its own, are in the new default.
  send(win, {type: 'workDirChanged', workDir: '/work/default'});
  assert.strictEqual(currentDir(win), '/work/paper');
  open(chatHeader(win, 'c4'), 'c4', 14);
  assert.strictEqual(currentDir(win), '/work/default');
  press(win, 'p2', 'history-project-collapse');
  sendProjectPage(win, posted, 'p2', [STREAM[2]]);
  open(rowByTitle(win, 'task 13'), 'c3', 13);
  assert.strictEqual(currentDir(win), '/work/default');
  // A chat of another machine: the defaults are this machine's folders.
  open(chatHeader(win, 'c1'), 'c1', 11);
  assert.strictEqual(currentDir(win), '/work/paper');
  click(win, rowByTitle(win, 'task 15'));
  send(win, {
    type: 'tabMachine',
    tabId: win._testApi.getActiveTabId(),
    machine: 'gpu-box',
  });
  assert.notStrictEqual(currentDir(win), '/work/paper');
  assert.notStrictEqual(currentDir(win), '/work/default');

  // No folder was checked and the daemon's default was not moved.
  assert.deepStrictEqual(workDirChecks(posted), []);
  assert.strictEqual(ofType(posted, 'setWorkDir').length, 0);
  assert.deepStrictEqual(errorNotifications(win), []);
});

test("a project's rows read what the daemon last said once the star of a click is over", () => {
  // The rows of an unfolded project come from the project's own page,
  // which the pages of the list do not replace: the star of a click
  // whose bound passed stayed on them however the list was built again
  // (audit 2026-11-21, W13/F2).
  const timers = [];
  let now = T * 1000;
  const row = favorite => [groupedSession('c1', 11, T - 20, {is_favorite: favorite})];
  const {win, posted} = openList([PAPER], {c1: 'p1'}, row(false), {
    beforeScripts: w => captureTimers(w, timers),
  });
  win.Date.now = () => now;
  const pending = () => win._testApi.pendingHistoryFlagCount();
  const star = () => panelOf(win, 'p1').querySelector('[data-flag="is_favorite"]');
  const boundPasses = () => {
    now += 10100;
    timers.find(t => t.ms === 10100 && !t.cleared && !t.fired).cb();
    assert.strictEqual(pending(), 0, 'the click is over at its bound');
  };
  // The list built again from the rows it holds, the project's too.
  const rebuilt = () => {
    for (const id of ['hf-group-chat', 'hf-group-project']) {
      byId(win, id).checked = true;
      byId(win, id).dispatchEvent(new win.Event('change', {bubbles: true}));
    }
    return star().getAttribute('aria-pressed');
  };
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', row(false));

  // No word of the daemon's by the bound: its last one is back.
  star().click();
  assert.strictEqual(star().getAttribute('aria-pressed'), 'true');
  boundPasses();
  assert.strictEqual(rebuilt(), 'false', 'BUG: the star of a click that is over was built again');

  // The daemon's word at the bound is the click's, in a page that reads
  // like the rows held: it stays.
  star().click();
  boundPasses();
  sendProjectPage(win, posted, 'p1', row(true));
  assert.strictEqual(rebuilt(), 'true', 'BUG: the star the daemon confirmed was taken back');

  // A page of the list agrees within the bound: so does the row of the
  // project's page, whose own value it replaces.
  star().click();
  sendStream(win, posted, row(false));
  assert.strictEqual(pending(), 0, 'the list agreed');
  assert.strictEqual(rebuilt(), 'false', 'BUG: the star the daemon agreed to drop was built again');
});

test('a star set and cleared again before the pages asked for come is not agreed to by what they read: the last click shows until its bound, whose refetch reads the daemon', () => {
  const timers = [];
  let now = T * 1000;
  const row = favorite => [groupedSession('c1', 11, T - 20, {is_favorite: favorite})];
  const {win, posted} = openList([PAPER], {c1: 'p1'}, row(false), {
    beforeScripts: w => captureTimers(w, timers),
  });
  win.Date.now = () => now;
  const shown = () => [
    panelOf(win, 'p1').querySelector('[data-flag="is_favorite"]').getAttribute('aria-pressed'),
    win._testApi.pendingHistoryFlagCount(),
  ];
  const click = () => panelOf(win, 'p1').querySelector('[data-flag="is_favorite"]').click();
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', row(false));
  // The list's page and the project's are asked for, and the star is
  // set and cleared again before either comes.
  send(win, {type: 'tasks_updated'});
  click();
  click();
  assert.deepStrictEqual(shown(), ['false', 1]);
  // The list's page was read before the clicks, the project's between
  // the two writes: neither is the daemon's answer to the last click.
  sendStream(win, posted, row(false));
  assert.deepStrictEqual(shown(), ['false', 1], 'BUG: a page read before the clicks agreed to them');
  sendProjectPage(win, posted, 'p1', row(true));
  assert.deepStrictEqual(shown(), ['false', 1], 'BUG: a page read between the writes took the last click back');
  // The bound passes: the list is asked for again, and reads the
  // daemon's value, whatever became of the writes.
  const from = posted.length;
  now += 10100;
  timers.find(t => t.ms === 10100 && !t.cleared && !t.fired).cb();
  assert.strictEqual(streamRequests(posted.slice(from)).length, 1, 'the bound asks for the list');
  sendStream(win, posted, row(true));
  sendProjectPage(win, posted, 'p1', row(true));
  assert.deepStrictEqual(shown(), ['true', 0], 'the daemon is read once the click is over');
});

test("a flag the daemon agreed to is on the chat's other copy too, which Group by shows next", () => {
  // The list's own page and the page of an unfolded project each hold
  // the rows of a chat in the project, and a click marks the copy on
  // screen only: the daemon's agreement left the other copy, which no
  // click had marked, with the flag it had before (audit 2026-11-21,
  // W13/F2).
  const flags = ['is_favorite', 'is_pinned', 'chat_is_favorite', 'chat_is_pinned'];
  const row = value => [
    groupedSession('c1', 11, T - 20, Object.fromEntries(flags.map(f => [f, value]))),
  ];
  const {win, posted} = openList([PAPER], {c1: 'p1'}, row(false));
  const button = flag => byId(win, 'history-list').querySelector('[data-flag="' + flag + '"]');
  // Every flag is clicked and `confirm` brings the daemon's agreement;
  // then Group by `id` is chosen: what the copy it shows reads.
  const clickedThenGroupedBy = (confirm, id) => {
    flags.forEach(flag => button(flag).click());
    confirm();
    assert.strictEqual(win._testApi.pendingHistoryFlagCount(), 0, 'the daemon agreed');
    byId(win, id).checked = true;
    byId(win, id).dispatchEvent(new win.Event('change', {bubbles: true}));
    return flags.map(flag => button(flag).getAttribute('aria-pressed'));
  };
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', row(false));

  // Set on the project's copy, confirmed by the project's page: the
  // list's copy is shown, and no page of the list is asked for.
  assert.deepStrictEqual(
    clickedThenGroupedBy(() => sendProjectPage(win, posted, 'p1', row(true)), 'hf-group-chat'),
    flags.map(() => 'true'),
    "BUG: the list's copy lost the flags the daemon confirmed",
  );
  // Cleared on the list's copy, confirmed by the list's page: the
  // project's copy is shown before the page asked for it comes.
  assert.deepStrictEqual(
    clickedThenGroupedBy(() => sendStream(win, posted, row(false)), 'hf-group-project'),
    flags.map(() => 'false'),
    "BUG: the project's copy kept the flags the daemon agreed to drop",
  );
});

test('a chat dragged by its header onto a project moves into it: the panel under the pointer shows the drop, and the daemon is told', () => {
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS);
  const list = byId(win, 'history-list');
  const bar = win.document.querySelector('.history-drop-bar');
  assert.strictEqual(bar.previousElementSibling, list, 'the bar is under the list');
  assert.ok(bar.hidden);

  // The drag carries the chat's title.  c4 is in no project: there is
  // none to take it out of, so no bar.
  const carried = startDrag(win, 'c4');
  assert.strictEqual(carried.effectAllowed, 'move');
  assert.deepStrictEqual(carried.data, {'text/plain': 'task 14'});
  assert.ok(bar.hidden);

  // Over a project a drop is allowed, and the panel says so: the one
  // under the pointer, alone -- from the moment the drag comes over
  // it (dragenter, all a browser says when the element under the
  // pointer changes) and while it stays there (dragover).
  for (const [id, type] of [['p1', 'dragenter'], ['p2', 'dragover']]) {
    carried.dropEffect = 'none';
    const header = panelOf(win, id).querySelector('.history-project-header');
    assert.ok(drag(win, header, type, carried).defaultPrevented, id);
    assert.strictEqual(carried.dropEffect, 'move');
    assert.deepStrictEqual(dropTargets(win), [panelOf(win, id)]);
  }
  // Where a drop would move nothing, none is allowed and nothing says
  // otherwise: the rest of the list (the chat is in no project as it
  // is) and the page outside the list, where the composer, which
  // takes dropped files, takes no chat.
  for (const el of [chatHeader(win, 'c4'), list, byId(win, 'task-input')]) {
    assert.ok(!drag(win, el, 'dragover', carried).defaultPrevented);
    assert.deepStrictEqual(dropTargets(win), []);
  }
  assert.ok(!byId(win, 'input-container').classList.contains('drag-over'));

  // Dropped on Paper, which is folded: the daemon is told and the chat
  // is in the project at once, under no day any more.
  drag(win, panelOf(win, 'p1'), 'dragover', carried);
  let from = posted.length;
  assert.ok(drag(win, panelOf(win, 'p1'), 'drop', carried).defaultPrevented);
  assert.deepStrictEqual(moves(posted, from), [['c4', 'p1']]);
  assert.deepStrictEqual(dropTargets(win), []);
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:p2',
    'sep:Projects',
    'project:p1',
  ]);
  // The daemon's word that the chat moved, which every page gets,
  // changes nothing on the page that moved it.
  from = posted.length;
  answerMove(win, posted, 'c4', 'p1');
  assert.strictEqual(posted.length, from);
  // Unfolded, the project lists the chat with its others.
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', [STREAM[0]].concat(PAPER_ROWS));
  assert.strictEqual(
    shape(win)[3],
    'project:p1{chat:c4[task 14] chat:c1[task 11,task 10] chat:c2[task 12]}',
  );

  // Dropped on Site, unfolded a moment ago: its first page is still on
  // its way, and the panel lists the chat alone until then.  That page
  // was asked for before the move and does not have the chat: it is
  // not taken.  The one asked for after the move, which follows the
  // daemon's answer to the move, is.
  press(win, 'p2', 'history-project-collapse');
  drag(win, panelOf(win, 'p2'), 'drop', startDrag(win, 'c4'));
  assert.strictEqual(shape(win)[1], 'project:p2{chat:c4[task 14]}');
  sendProjectPage(win, posted, 'p2', [STREAM[2]]);
  assert.strictEqual(shape(win)[1], 'project:p2{chat:c4[task 14]}');
  // Another page's move of the chat, which the daemon made before
  // this one, comes first: the page shows its own move, which the
  // daemon has yet to answer (P261-9).
  send(win, {type: 'chatProject', chatId: 'c4', projectId: 'p1', moveId: 'other-page'});
  assert.strictEqual(
    shape(win)[1],
    'project:p2{chat:c4[task 14]}',
    'BUG - another page\u2019s move took the chat',
  );
  answerMove(win, posted, 'c4', 'p2');
  sendProjectPage(win, posted, 'p2', [STREAM[0], STREAM[2]]);
  assert.strictEqual(shape(win)[1], 'project:p2{chat:c4[task 14] chat:c3[task 13]}');

  // Moved to Paper and at once back to Site: the daemon's answer to
  // the first move does not undo the second, which the page shows
  // through both answers.
  drag(win, panelOf(win, 'p1'), 'drop', startDrag(win, 'c4'));
  drag(win, panelOf(win, 'p2'), 'drop', startDrag(win, 'c4'));
  for (const id of ['p1', 'p2']) {
    answerMove(win, posted, 'c4', id);
    assert.strictEqual(shape(win)[1], 'project:p2{chat:c4[task 14] chat:c3[task 13]}', id);
  }

  // The daemon echoes the moves' ids: a move it reports that names
  // none (a task's of its chat) is not the answer to the page's.
  drag(win, panelOf(win, 'p1'), 'drop', startDrag(win, 'c4'));
  send(win, {type: 'chatProject', chatId: 'c4', projectId: 'p2'});
  assert.strictEqual(shape(win)[1], 'project:p2{chat:c3[task 13]}');
  answerMove(win, posted, 'c4', 'p1');
  assert.strictEqual(shape(win)[1], 'project:p2{chat:c3[task 13]}');
});

test('a daemon older than the page echoes no moveId: its answers are those to the page\u2019s moves of a chat, in their order, and the chat is not held for ever', () => {
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS, STREAM);
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', PAPER_ROWS);
  press(win, 'p2', 'history-project-collapse');
  sendProjectPage(win, posted, 'p2', [STREAM[2]]);
  drag(win, panelOf(win, 'p1'), 'drop', startDrag(win, 'c4'));
  drag(win, panelOf(win, 'p2'), 'drop', startDrag(win, 'c4'));
  const held = shape(win)[1];
  assert.match(held, /chat:c4/);
  // The answer to the first move leaves the second shown.
  send(win, {type: 'chatProject', chatId: 'c4', projectId: 'p1'});
  assert.strictEqual(shape(win)[1], held);
  // The answer to the second settles it: another page's later move of
  // the chat shows.
  send(win, {type: 'chatProject', chatId: 'c4', projectId: 'p2'});
  send(win, {type: 'chatProject', chatId: 'c4', projectId: ''});
  assert.doesNotMatch(shape(win)[1], /chat:c4/);
  // A refusal that names no move settles the move too.
  drag(win, panelOf(win, 'p1'), 'drop', startDrag(win, 'c3'));
  assert.doesNotMatch(shape(win)[1], /chat:c3/);
  send(win, {type: 'error', code: 'chat_project_refused', chatId: 'c3', text: 'gone'});
  send(win, {type: 'chatProject', chatId: 'c3', projectId: 'p2'});
  assert.match(shape(win)[1], /chat:c3/);
});

test('a chat is dragged out of its project onto the bar under the list or the rest of the list, and from one project to another: an unfolded panel lists it at once', () => {
  // A row of c4 that another machine's history brought, and a task of
  // c2 older than the rows the list holds: Paper's page alone has it.
  const remote = groupedSession('c4', 94, T - 5, {machine: 'gpu-box'});
  const older = groupedSession('c2', 9, T - 5000);
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS, [remote].concat(STREAM));
  const bar = win.document.querySelector('.history-drop-bar');
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', PAPER_ROWS.concat(older));
  press(win, 'p2', 'history-project-collapse');
  sendProjectPage(win, posted, 'p2', [STREAM[2]]);
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:p2{chat:c3[task 13]}',
    'sep:Projects',
    'project:p1{chat:c1[task 11,task 10] chat:c2[task 12,task 9]}',
    'sep:Today',
    'chat:c4[task 94,task 14]',
  ]);

  // c2 is in Paper: while it is dragged, the bar that takes a chat out
  // of its project shows.  Its own project takes no drop; the bar does,
  // and so does the rest of the list, where the bar says so.
  let carried = startDrag(win, 'c2');
  assert.ok(!bar.hidden);
  assert.ok(!drag(win, panelOf(win, 'p1'), 'dragover', carried).defaultPrevented);
  assert.deepStrictEqual(dropTargets(win), []);
  for (const el of [bar, chatHeader(win, 'c4')]) {
    assert.ok(drag(win, el, 'dragover', carried).defaultPrevented);
    assert.deepStrictEqual(dropTargets(win), [bar]);
  }
  // Dropped on Site, which is unfolded: the panel lists the chat at
  // once, in its place among the project's, with every row the list
  // holds of it.  The daemon is told before it is asked for the rows
  // of the unfolded projects, which it answers in that order.
  let from = posted.length;
  drag(win, panelOf(win, 'p2').querySelector('.history-project-body'), 'drop', carried);
  assert.ok(bar.hidden);
  assert.deepStrictEqual(shape(win).slice(0, 4), [
    'sep:Pinned',
    'project:p2{chat:c3[task 13] chat:c2[task 12,task 9]}',
    'sep:Projects',
    'project:p1{chat:c1[task 11,task 10]}',
  ]);
  const sent = posted.slice(from).filter(m => m.type === 'setChatProject' || m.project);
  assert.deepStrictEqual(
    sent.map(m => m.type + ':' + (m.project || m.projectId)),
    ['setChatProject:p2', 'getHistory:p1', 'getHistory:p2'],
  );
  // A page of Site asked for before the move comes first: it does not
  // have the chat, which stays where the list shows it.  After the
  // daemon's answer to the move, its pages are what the panels list.
  sendProjectPage(win, posted, 'p2', [STREAM[2]]);
  assert.strictEqual(shape(win)[1], 'project:p2{chat:c3[task 13] chat:c2[task 12,task 9]}');
  answerMove(win, posted, 'c2', 'p2');
  sendProjectPage(win, posted, 'p1', [STREAM[1], STREAM[4]]);
  sendProjectPage(win, posted, 'p2', [STREAM[2], STREAM[3], older]);
  assert.strictEqual(shape(win)[1], 'project:p2{chat:c3[task 13] chat:c2[task 12,task 9]}');

  // c4, of no project, dropped on Site: the newest of its chats.  The
  // row another machine brought stays the list's own, with its chat.
  carried = startDrag(win, 'c4');
  assert.ok(bar.hidden, 'c4 has no project to leave');
  drag(win, panelOf(win, 'p2'), 'drop', carried);
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:p2{chat:c4[task 94,task 14] chat:c3[task 13] chat:c2[task 12,task 9]}',
    'sep:Projects',
    'project:p1{chat:c1[task 11,task 10]}',
  ]);

  // Out of the project: c3 on the bar, c2 on the rest of the list.
  carried = startDrag(win, 'c3');
  from = posted.length;
  assert.ok(drag(win, bar, 'drop', carried).defaultPrevented);
  assert.deepStrictEqual(moves(posted, from), [['c3', '']]);
  assert.ok(bar.hidden);
  assert.deepStrictEqual(shape(win).slice(-2), ['sep:Today', 'chat:c3[task 13]']);
  carried = startDrag(win, 'c2');
  from = posted.length;
  drag(win, chatHeader(win, 'c3'), 'drop', carried);
  assert.deepStrictEqual(moves(posted, from), [['c2', '']]);
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:p2{chat:c4[task 94,task 14]}',
    'sep:Projects',
    'project:p1{chat:c1[task 11,task 10]}',
    'sep:Today',
    'chat:c3[task 13]',
    'chat:c2[task 12]',
  ]);
});

test('only a chat that this machine holds is dragged, by its header but not by a control of it, while the list shows the projects', () => {
  const stream = [
    groupedSession('c9', 19, T - 5, {machine: 'gpu-box'}),
    groupedSession('', 17, T - 7),
  ].concat(STREAM);
  const {win, posted} = openList([PAPER], {c1: 'p1', c2: 'p1'}, stream);
  const bar = win.document.querySelector('.history-drop-bar');
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', PAPER_ROWS);
  /** Whether a press on `el` of chat `chatId`'s header lets the header be dragged. */
  const dragsFrom = (chatId, el) => {
    pressAndRelease(win, el);
    return chatHeader(win, chatId).draggable;
  };
  const title = chatId => chatHeader(win, chatId).querySelector('.history-chat-title');

  // A press on the title or anywhere else on the header drags it; one
  // on a control of the header is that control's: the fold button,
  // the "…" button, the menu and the rename box.
  const header = chatHeader(win, 'c4');
  assert.ok(dragsFrom('c4', title('c4')));
  assert.ok(dragsFrom('c4', header));
  for (const ctrl of ['.history-chat-collapse', '.sidebar-item-more', '.sidebar-item-actions']) {
    assert.ok(!dragsFrom('c4', header.querySelector(ctrl)), ctrl);
  }
  click(win, header.querySelector('.history-chat-rename'));
  const box = header.querySelector('.history-chat-title-input');
  assert.ok(!dragsFrom('c4', box), 'the rename box keeps its text selection');
  key(win, box, 'Escape');
  // Not a chat only another machine holds, nor a task of no chat.
  assert.ok(!dragsFrom('c9', title('c9')), "another machine's");
  assert.ok(!dragsFrom('', title('')), 'no chat');

  // What is dragged from a header that cannot be (its selected text),
  // from elsewhere on the page or into the page (a file) is no chat:
  // the list takes no drop of it.
  let carried = transfer();
  for (const el of [chatHeader(win, 'c9'), byId(win, 'task-input')]) {
    drag(win, el, 'dragstart', carried);
  }
  assert.deepStrictEqual(carried.data, {});
  const from = posted.length;
  for (const type of ['dragover', 'drop']) {
    assert.ok(!drag(win, panelOf(win, 'p1'), type, carried).defaultPrevented, type);
  }
  assert.deepStrictEqual(dropTargets(win), []);

  // The project a chat is in takes no drop of it: one made there
  // moves nothing and ends the drag.
  carried = startDrag(win, 'c1');
  for (const type of ['dragover', 'drop']) {
    assert.ok(!drag(win, panelOf(win, 'p1'), type, carried).defaultPrevented, type);
    assert.deepStrictEqual(dropTargets(win), []);
  }
  assert.ok(bar.hidden, 'the drag is over');
  assert.ok(!drag(win, bar, 'dragover', carried).defaultPrevented, 'over');
  assert.deepStrictEqual(moves(posted, from), []);

  // Firefox names the text under the pointer, not its element; over
  // the page itself nothing is dropped.
  carried = startDrag(win, 'c1');
  assert.ok(!bar.hidden);
  const text = win.document
    .createTreeWalker(win.document.querySelector('.history-drop-bar'), 4)
    .nextNode();
  assert.strictEqual(text.nodeType, 3);
  assert.ok(drag(win, text, 'dragover', carried).defaultPrevented);
  assert.deepStrictEqual(dropTargets(win), [bar]);
  assert.ok(!drag(win, win.document, 'dragover', carried).defaultPrevented);
  assert.deepStrictEqual(dropTargets(win), []);
  // A drag that ends without a drop (Escape, a drop outside the
  // window) leaves the chat where it is.
  drag(win, chatHeader(win, 'c1'), 'dragend', carried);
  assert.ok(bar.hidden);
  // The end of a drag may go untold (its header left the page): the
  // next press, wherever it lands, is proof that it is over.
  carried = startDrag(win, 'c1');
  drag(win, bar, 'dragover', carried);
  win.document.dispatchEvent(new win.PointerEvent('pointerdown', {pointerId: 1}));
  assert.ok(bar.hidden);
  assert.deepStrictEqual(dropTargets(win), []);
  assert.deepStrictEqual(moves(posted, from), []);

  // Grouped by chat the list shows no project to drop a chat on:
  // nothing is dragged.
  pressFilterOption(win, 'group', 'Chat');
  assert.ok(!dragsFrom('c4', title('c4')));
  pressFilterOption(win, 'group', 'Project');
  assert.ok(dragsFrom('c4', title('c4')));
});

test('a finger held on a chat\u2019s header lifts the chat: its title follows the finger, what is under the finger shows the drop, and lifting the finger there moves the chat', () => {
  const timers = [];
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS, STREAM, {
    beforeScripts: w => captureTimers(w, timers),
  });
  const doc = win.document;
  const bar = doc.querySelector('.history-drop-bar');
  const ghost = () => doc.querySelector('.history-drag-ghost');
  const title = chatId => chatHeader(win, chatId).querySelector('.history-chat-title');
  const paper = panelOf(win, 'p1').querySelector('.history-project-header');

  // A browser's own drag is not for a finger: under one the header is
  // not draggable, and a long press on it lifts the chat.  Its title
  // shows where the finger is.
  let armed = timers.length;
  fingerOn(win, title('c4'), 30, 60);
  assert.strictEqual(chatHeader(win, 'c4').draggable, false);
  assert.strictEqual(ghost(), null, 'not before the long press');
  assert.ok(holdFinger(win, timers, armed));
  assert.strictEqual(ghost().textContent, 'task 14');
  assert.strictEqual(ghost().parentElement, doc.body);
  assert.deepStrictEqual([ghost().style.left, ghost().style.top], ['30px', '60px']);
  assert.ok(bar.hidden, 'c4 is in no project');
  // The finger moves: the list does not scroll, the title follows and
  // the project under the finger shows the drop.
  let ev = touch(win, title('c4'), 'touchmove', 40, 300, paper);
  assert.ok(ev.defaultPrevented);
  assert.deepStrictEqual([ghost().style.left, ghost().style.top], ['40px', '300px']);
  assert.deepStrictEqual(dropTargets(win), [panelOf(win, 'p1')]);
  // Lifted there, the finger drops the chat into the project.  Its
  // release is no tap, which would open the chat.
  let from = posted.length;
  ev = touch(win, title('c4'), 'touchend', 40, 300, paper);
  assert.ok(ev.defaultPrevented, 'no click follows');
  assert.deepStrictEqual(moves(posted, from), [['c4', 'p1']]);
  assert.strictEqual(ghost(), null);
  assert.deepStrictEqual(dropTargets(win), []);
  assert.deepStrictEqual(shape(win), ['sep:Pinned', 'project:p2', 'sep:Projects', 'project:p1']);

  // A chat that is in a project: the bar that takes it out shows once
  // the chat is lifted.  Over nothing of the page no drop shows, and
  // the finger lifted there moves nothing, and is no tap either.
  answerMove(win, posted, 'c4', 'p1');
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', [STREAM[0]].concat(PAPER_ROWS));
  from = posted.length;
  armed = timers.length;
  fingerOn(win, title('c2'), 30, 120);
  assert.ok(bar.hidden);
  holdFinger(win, timers, armed);
  assert.ok(!bar.hidden);
  assert.ok(touch(win, title('c2'), 'touchmove', 30, 900, null).defaultPrevented);
  assert.deepStrictEqual(dropTargets(win), []);
  assert.ok(touch(win, title('c2'), 'touchend', 30, 900, null).defaultPrevented);
  assert.ok(bar.hidden);
  assert.strictEqual(ghost(), null);
  // Over the bar, the bar shows the drop and takes the chat out.
  armed = timers.length;
  fingerOn(win, title('c2'), 30, 120);
  holdFinger(win, timers, armed);
  touch(win, title('c2'), 'touchmove', 30, 700, bar);
  assert.deepStrictEqual(dropTargets(win), [bar]);
  touch(win, title('c2'), 'touchend', 30, 700, bar);
  assert.deepStrictEqual(moves(posted, from), [['c2', '']]);
  assert.ok(bar.hidden);

  // A tap, as any press shorter than the long one, lifts nothing: its
  // release is the tap's own, and the long press is awaited no more.
  from = posted.length;
  armed = timers.length;
  fingerOn(win, title('c1'), 30, 90);
  assert.ok(!touch(win, title('c1'), 'touchend', 30, 90, title('c1')).defaultPrevented);
  assert.ok(!holdFinger(win, timers, armed));
  // A finger that moves before the long press is over scrolls the
  // list: nothing refuses the scroll, the browser takes the press from
  // the page, and no chat is lifted however long the finger stays.
  armed = timers.length;
  fingerOn(win, title('c1'), 30, 90);
  assert.ok(!touch(win, title('c1'), 'touchmove', 30, 80, title('c1')).defaultPrevented);
  takeFinger(win, title('c1'));
  assert.ok(!holdFinger(win, timers, armed));
  for (const type of ['touchmove', 'touchend']) {
    assert.ok(!touch(win, title('c1'), type, 30, 40, paper).defaultPrevented, type);
  }
  takeFinger(win, title('c1'));
  // A finger on a control of the header leaves the control its tap.
  armed = timers.length;
  fingerOn(win, chatHeader(win, 'c1').querySelector('.sidebar-item-more'), 200, 90);
  assert.ok(!holdFinger(win, timers, armed));

  // A lifted chat moves nowhere once the browser takes the press, or
  // a second finger is put on the screen.
  armed = timers.length;
  fingerOn(win, title('c1'), 30, 90);
  holdFinger(win, timers, armed);
  touch(win, title('c1'), 'touchmove', 30, 700, bar);
  takeFinger(win, title('c1'));
  assert.strictEqual(ghost(), null);
  assert.deepStrictEqual(dropTargets(win), []);
  assert.ok(bar.hidden);
  armed = timers.length;
  fingerOn(win, title('c1'), 30, 90);
  holdFinger(win, timers, armed);
  touch(win, title('c1'), 'touchmove', 30, 700, bar);
  // The second finger, on another chat's header, lifts nothing however
  // long it stays there, and the release of the first moves nothing.
  armed = timers.length;
  fingerOn(win, title('c2'), 30, 150, true);
  assert.strictEqual(ghost(), null);
  assert.deepStrictEqual(dropTargets(win), []);
  assert.ok(!holdFinger(win, timers, armed));
  assert.ok(!touch(win, title('c1'), 'touchend', 30, 700, bar).defaultPrevented);
  assert.deepStrictEqual(moves(posted, from), []);
});

test('a finger that holds a chat near the bottom or the top edge of the list scrolls the list under it, the faster the nearer, until it leaves the edge, the list ends or the finger is lifted', () => {
  const timers = [];
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS, STREAM, {
    beforeScripts: w => captureTimers(w, timers),
  });
  const list = layOutList(win, 100, 500, 20);
  const title = chatHeader(win, 'c4').querySelector('.history-chat-title');
  const paper = panelOf(win, 'p1').querySelector('.history-project-header');
  const move = (y, under) => touch(win, title, 'touchmove', 30, y, under);
  const armed = timers.length;
  // The chat is lifted near the bottom edge: nothing scrolls before
  // the finger moves.
  fingerOn(win, title, 30, 480);
  assert.ok(holdFinger(win, timers, armed));
  assert.ok(!frame(win, timers, title));
  // 20 px from the bottom edge the list goes down 7 px a frame under
  // the resting finger, 4 px from it 11 px, and stops at its end.
  move(480, title);
  assert.strictEqual(list.scrollTop, 7);
  assert.ok(frame(win, timers, title));
  assert.strictEqual(list.scrollTop, 14);
  // A finger that moves while the list scrolls hurries nothing: the
  // step that is due takes the list on, by where the finger is then.
  move(482, title);
  move(496, title);
  assert.strictEqual(list.scrollTop, 14);
  assert.ok(frame(win, timers, title));
  assert.strictEqual(list.scrollTop, 20);
  assert.ok(frame(win, timers, title));
  assert.ok(!frame(win, timers, title), 'the list is at its end');
  // Away from the edges, and outside the list, nothing scrolls.
  for (const y of [300, 148, 452, 99, 501]) {
    move(y, title);
    assert.deepStrictEqual([list.scrollTop, frame(win, timers, title)], [20, false], y);
  }
  // 10 px from the top edge the list goes up 10 px a frame; the
  // project that comes under the resting finger shows the drop.
  move(110, title);
  assert.deepStrictEqual([list.scrollTop, dropTargets(win)], [10, []]);
  assert.ok(frame(win, timers, paper));
  assert.deepStrictEqual([list.scrollTop, dropTargets(win)], [0, [panelOf(win, 'p1')]]);
  assert.ok(frame(win, timers, paper));
  assert.ok(!frame(win, timers, paper), 'the list is at its top');
  // A finger that leaves the edge while the list scrolls stops it:
  // the step that is due moves nothing, and none follows.
  move(496, title);
  move(300, title);
  assert.ok(frame(win, timers, title));
  assert.deepStrictEqual([list.scrollTop, frame(win, timers, title)], [11, false]);
  // So does lifting the finger, which drops the chat where its last
  // move showed: on the project it came over while the list scrolled.
  move(110, title);
  assert.ok(frame(win, timers, title));
  assert.deepStrictEqual([list.scrollTop, dropTargets(win)], [0, []]);
  move(496, paper);
  assert.deepStrictEqual([list.scrollTop, dropTargets(win)], [0, [panelOf(win, 'p1')]]);
  assert.ok(frame(win, timers, paper));
  const from = posted.length;
  touch(win, title, 'touchend', 30, 496, paper);
  assert.deepStrictEqual([list.scrollTop, frame(win, timers, paper)], [11, false]);
  assert.deepStrictEqual(moves(posted, from), [['c4', 'p1']]);
});

test('"Move to project" of a chat\u2019s menu lists where the chat can go, and a line of it moves the chat there', () => {
  const stream = [groupedSession('c9', 19, T - 5, {machine: 'gpu-box'})].concat(STREAM);
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS, stream);
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', PAPER_ROWS);
  const menuOf = chatId => chatHeader(win, chatId).querySelector('.sidebar-item-actions');
  const entryOf = chatId => menuOf(chatId).querySelector('.history-chat-move');
  /** The lines under "Move to project" of chat `chatId`'s menu. */
  const lines = chatId =>
    Array.from(menuOf(chatId).querySelectorAll('.history-chat-move-target'));
  const labels = chatId => lines(chatId).map(l => l.getAttribute('aria-label'));
  /** The second click of a double click, which finds `el` under the pointer. */
  const secondClick = el =>
    el.dispatchEvent(
      new win.MouseEvent('click', {bubbles: true, cancelable: true, detail: 2}),
    );

  // c4 is in no project: it can go to each project.  The places are
  // listed under the line once it is pressed, and the first of them
  // takes the keyboard.
  menuToggles(win, menuOf('c4'), 'open');
  assert.strictEqual(entryOf('c4').getAttribute('aria-label'), 'Move to project');
  assert.ok(!entryOf('c4').hidden);
  assert.deepStrictEqual(labels('c4'), []);
  click(win, entryOf('c4'));
  assert.deepStrictEqual(labels('c4'), ['Move to Paper', 'Move to Site']);
  assert.strictEqual(entryOf('c4').nextElementSibling, lines('c4')[0]);
  assert.strictEqual(win.document.activeElement, lines('c4')[0]);
  // Pressed again, also by the second click of a double click, it
  // lists them once; a menu that closes keeps its lines, and one that
  // opens starts without them.
  click(win, entryOf('c4'));
  assert.strictEqual(lines('c4').length, 2);
  secondClick(entryOf('c4'));
  assert.strictEqual(lines('c4').length, 2);
  menuToggles(win, menuOf('c4'), 'closed');
  assert.strictEqual(lines('c4').length, 2);
  menuToggles(win, menuOf('c4'), 'open');
  assert.deepStrictEqual(labels('c4'), []);
  click(win, entryOf('c4'));
  let from = posted.length;
  // The second click of the double click that listed the places finds
  // one where the pointer rests, in a menu that was placed again: it
  // moves nothing, and the places stay listed.
  secondClick(lines('c4')[1]);
  assert.deepStrictEqual(moves(posted, from), []);
  assert.strictEqual(lines('c4').length, 2);
  click(win, lines('c4')[1]);
  assert.deepStrictEqual(moves(posted, from), [['c4', 'p2']]);
  assert.ok(!shape(win).includes('chat:c4[task 14]'), 'c4 is in Site, which is folded');

  // c1 is in Paper: it can go to the other project, or out of its own.
  menuToggles(win, menuOf('c1'), 'open');
  click(win, entryOf('c1'));
  assert.deepStrictEqual(labels('c1'), ['Move to Site', 'Remove from project']);
  from = posted.length;
  click(win, lines('c1')[1]);
  assert.deepStrictEqual(moves(posted, from), [['c1', '']]);
  assert.ok(shape(win).includes('chat:c1[task 11,task 10]'), 'c1 is under its day');

  // The line is not there for a chat that cannot be moved: one only
  // another machine holds has it hidden.
  menuToggles(win, menuOf('c9'), 'open');
  assert.ok(entryOf('c9').hidden);
  // Nor where the chat can go nowhere: there is no project.
  const none = openList([], {});
  const menu = chatHeader(none.win, 'c4').querySelector('.sidebar-item-actions');
  menuToggles(none.win, menu, 'open');
  assert.ok(menu.querySelector('.history-chat-move').hidden);
});

test('a move the daemon refuses is undone: a notification says why, and the chat is listed where the daemon has it', () => {
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS);
  drag(win, panelOf(win, 'p1'), 'drop', startDrag(win, 'c4'));
  assert.ok(!shape(win).includes('chat:c4[task 14]'));
  const from = posted.length;
  const [refused] = ofType(posted, 'setChatProject').slice(-1);
  send(win, {
    type: 'error',
    code: 'chat_project_refused',
    chatId: 'c4',
    moveId: refused.moveId,
    text: 'This project no longer exists.',
  });
  assert.deepStrictEqual(
    Array.from(
      win.document.querySelectorAll('.kiss-notification-error .kiss-notification-message'),
      el => el.textContent,
    ),
    ['The chat was not moved: This project no longer exists.'],
  );
  assert.ok(
    !byId(win, 'output').textContent.includes('no longer exists'),
    'no banner in the transcript of the chat on screen',
  );
  assert.strictEqual(ofType(posted.slice(from), 'getProjects').length, 1);
  send(win, {type: 'projects', projects: [SITE], chatProjects: {c3: 'p2'}});
  assert.deepStrictEqual(shape(win), [
    'sep:Pinned',
    'project:p2',
    'sep:Today',
    'chat:c4[task 14]',
    'chat:c1[task 11,task 10]',
    'chat:c2[task 12]',
  ]);

  // A list of the chats in projects that was asked for before a move
  // says nothing of that move: its chat stays where the page moved it,
  // into a project or out of one, until the daemon answers the move.
  const bar = win.document.querySelector('.history-drop-bar');
  press(win, 'p2', 'history-project-collapse');
  sendProjectPage(win, posted, 'p2', [STREAM[2]]);
  drag(win, panelOf(win, 'p2'), 'drop', startDrag(win, 'c2'));
  drag(win, bar, 'drop', startDrag(win, 'c3'));
  const moved = [
    'sep:Pinned',
    'project:p2{chat:c2[task 12]}',
    'sep:Today',
    'chat:c4[task 14]',
    'chat:c1[task 11,task 10]',
    'chat:c3[task 13]',
  ];
  assert.deepStrictEqual(shape(win), moved);
  send(win, {type: 'projects', projects: [SITE], chatProjects: {c3: 'p2'}});
  assert.deepStrictEqual(shape(win), moved);
  answerMove(win, posted, 'c2', 'p2');
  answerMove(win, posted, 'c3', '');
  assert.deepStrictEqual(shape(win), moved);

  // A move whose answer went with the connection that ended is
  // answered by the list the page asks for when it connects again.
  drag(win, bar, 'drop', startDrag(win, 'c2'));
  assert.ok(shape(win).includes('chat:c2[task 12]'));
  const asked = posted.length;
  for (const status of [{connected: true}, {connected: false}, {connected: true, unconfirmed: []}]) {
    send(win, Object.assign({type: 'daemonStatus'}, status));
  }
  assert.strictEqual(ofType(posted.slice(asked), 'getProjects').length, 1);
  send(win, {type: 'projects', projects: [SITE], chatProjects: {c2: 'p2'}});
  assert.ok(!shape(win).includes('chat:c2[task 12]'));

  // Moves made while the daemon is away go out when it is back (the
  // transport says which commands it still owes) and are answered as
  // usual: the answer to the first of two does not undo the second.
  send(win, {type: 'daemonStatus', connected: false});
  const awayFrom = posted.length;
  drag(win, panelOf(win, 'p2'), 'drop', startDrag(win, 'c4'));
  drag(win, bar, 'drop', startDrag(win, 'c4'));
  const away = shape(win);
  assert.ok(away.includes('chat:c4[task 14]'));
  const owed = ofType(posted.slice(awayFrom), 'setChatProject');
  assert.deepStrictEqual(moves(posted, awayFrom), [['c4', 'p2'], ['c4', '']]);
  send(win, {type: 'daemonStatus', connected: true, unconfirmed: owed});
  for (const move of owed) {
    send(win, Object.assign({}, move, {type: 'chatProject'}));
    assert.deepStrictEqual(shape(win), away, 'after the answer to ' + move.projectId);
  }
});

test('the running task of the chat on screen unfolds its project, until the user folds it; a panel it unfolded folds again when another chat comes on screen', () => {
  const scrolled = [];
  // Task 12 of chat c2, which is in Paper, runs.
  const live = STREAM.map(s =>
    s.task_id === 12 ? Object.assign({}, s, {is_running: true}) : s,
  );
  const paperRows = [live[3], live[1], live[4]];
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS, live, {
    beforeScripts: w => {
      w.Element.prototype.scrollIntoView = function () {
        scrolled.push(this);
      };
    },
  });
  const tabId = win._testApi.getActiveTabId();
  /**
   * The tab of the chat on screen begins (true) or ceases to run a
   * task, and the daemon answers the refresh of the list that follows.
   */
  const runs = running => {
    send(win, {type: 'status', running, tabId});
    sendStream(win, posted, live);
  };
  /** Which of project `id`'s panel, chat `chatId`'s and task `title`'s row carry `cls`. */
  const marked = (cls, id, chatId, title) =>
    [panelOf(win, id), chatHeader(win, chatId).parentElement, rowByTitle(win, title)].map(
      el => el.classList.contains(cls),
    );
  const folded = id => panelOf(win, id).classList.contains('collapsed');

  // The chat on screen is in Paper, and nothing runs in its tab: the
  // folded panel is marked, and stays folded.
  showTask(win, 'c2', 12);
  assert.ok(folded('p1'));
  assert.ok(panelOf(win, 'p1').classList.contains('history-active-project'));
  assert.ok(!panelOf(win, 'p1').classList.contains('history-active-running'));

  // Its task begins to run: the panel unfolds, which asks for the
  // project's rows, and the project, the chat and the row of the task
  // that runs carry the running mark.  The row comes into view.
  const from = posted.length;
  runs(true);
  assert.ok(projectRequests(posted, from).every(r => r.project === 'p1'));
  assert.ok(projectRequests(posted, from).length > 0);
  scrolled.length = 0;
  sendProjectPage(win, posted, 'p1', paperRows);
  assert.strictEqual(
    shape(win)[1],
    'project:p1{chat:c2[task 12] chat:c1[task 11,task 10]}',
  );
  assert.deepStrictEqual(marked('history-active-running', 'p1', 'c2', 'task 12'), [true, true, true]);
  assert.ok(!chatHeader(win, 'c2').parentElement.classList.contains('collapsed'));
  assert.ok(chatHeader(win, 'c1').parentElement.classList.contains('collapsed'));
  assert.strictEqual(scrolled[scrolled.length - 1], rowByTitle(win, 'task 12'));
  // A task of the chat that does not run: its row is the one on
  // screen, without the mark of a running task.
  showTask(win, 'c2', 9);
  assert.deepStrictEqual(marked('history-active-running', 'p1', 'c2', 'task 12'), [true, true, false]);
  showTask(win, 'c2', 12);

  // The user folds the panel: it is theirs, through the list's
  // refreshes; the folded header keeps the mark.
  press(win, 'p1', 'history-project-collapse');
  send(win, {type: 'tasks_updated'});
  sendStream(win, posted, live);
  assert.ok(folded('p1'));
  assert.ok(panelOf(win, 'p1').classList.contains('history-active-running'));
  // The task ends, and another begins: the fold stays the user's.
  runs(false);
  assert.ok(!panelOf(win, 'p1').classList.contains('history-active-running'));
  runs(true);
  assert.ok(folded('p1'));
  // The chat moves to Site, in another browser: its running task is
  // found there, whatever the user folded where the chat was.
  send(win, {type: 'chatProject', chatId: 'c2', projectId: 'p2'});
  assert.deepStrictEqual([folded('p1'), folded('p2')], [true, false]);
  // The task ends and the chat moves back: a chat whose task is over
  // unfolds no project, and Site, which the task had unfolded, folds.
  runs(false);
  send(win, {type: 'chatProject', chatId: 'c2', projectId: 'p1'});
  assert.deepStrictEqual([folded('p1'), folded('p2')], [true, true]);
  // Its next task is found where the chat is now: what the user
  // folded before the chat moved says nothing of it.
  runs(true);
  assert.deepStrictEqual([folded('p1'), folded('p2')], [false, true]);

  // Another chat comes on screen, in Site, and its task runs: Site
  // unfolds.  The user's unfolding of another project is no fold of
  // the running task's.
  showTask(win, 'c3', 13);
  assert.ok(!folded('p2'));
  sendProjectPage(win, posted, 'p2', [live[2]]);
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', paperRows);
  assert.ok(!folded('p1'));
  assert.ok(!folded('p2'));
  // The chat is dragged to Paper, which the user unfolded: the panel
  // the task had unfolded folds again, and Paper lists the chat.
  drag(win, panelOf(win, 'p1'), 'drop', startDrag(win, 'c3'));
  assert.ok(folded('p2'));
  assert.ok(shape(win).some(s => s.startsWith('project:p1{') && s.includes('chat:c3[task 13]')));
  assert.ok(panelOf(win, 'p1').classList.contains('history-active-running'));
  // Dragged back on to Site, which is folded: its running task unfolds
  // the panel, which lists the chat at once, ahead of the daemon's
  // page of its rows.
  drag(win, panelOf(win, 'p2'), 'drop', startDrag(win, 'c3'));
  assert.ok(!folded('p2'));
  assert.ok(shape(win).some(s => s.startsWith('project:p2{') && s.includes('chat:c3[task 13]')));
  // A chat of no project comes on screen: Paper, unfolded by the
  // user, stays so.
  showTask(win, 'c4', 14);
  assert.ok(!folded('p1'));
  assert.deepStrictEqual(
    [panelOf(win, 'p1'), panelOf(win, 'p2')].map(p => p.className.includes('history-active')),
    [false, false],
  );
});

test('the project a running task unfolded is forgotten with its panel: when the list groups by chat, and when the project is deleted', () => {
  const live = STREAM.map(s =>
    s.task_id === 13 ? Object.assign({}, s, {is_running: true}) : s,
  );
  const {win, posted} = openList([PAPER, SITE], CHAT_PROJECTS, live);
  const tabId = win._testApi.getActiveTabId();
  const folded = id => panelOf(win, id).classList.contains('collapsed');

  // Grouped by chat there is no panel to unfold when the task of c3,
  // which is in Site, begins to run; grouped by project again, the
  // panel is unfolded.
  pressFilterOption(win, 'group', 'Chat');
  showTask(win, 'c3', 13);
  const from = posted.length;
  send(win, {type: 'status', running: true, tabId});
  assert.strictEqual(projectRequests(posted, from).length, 0);
  pressFilterOption(win, 'group', 'Project');
  assert.ok(!folded('p2'));
  sendProjectPage(win, posted, 'p2', [live[2]]);
  // Another chat comes on screen while the list groups by chat: the
  // panel the task unfolded is folded when the projects are listed
  // again.
  pressFilterOption(win, 'group', 'Chat');
  showTask(win, 'c4', 14);
  pressFilterOption(win, 'group', 'Project');
  assert.ok(folded('p2'));

  // The project of the running task is deleted while it is unfolded:
  // one that takes its id later starts folded.
  showTask(win, 'c3', 13);
  assert.ok(!folded('p2'));
  send(win, {type: 'projects', projects: [PAPER], chatProjects: {c1: 'p1', c2: 'p1'}});
  assert.strictEqual(panelOf(win, 'p2'), null);
  send(win, {type: 'status', running: false, tabId});
  send(win, {type: 'projects', projects: [PAPER, SITE], chatProjects: {c1: 'p1', c2: 'p1'}});
  assert.ok(folded('p2'));
});

// The last tests are asynchronous (a parked page lands a timer turn
// after the release): the totals wait for them.
(async () => {
  await test('a page of the list parked for a held press or an open rename box outlives the project page that lands meanwhile', async () => {
    const inPaper = groupedSession('c1', 11, T - 20);
    // A full page of the list's own rows: another may follow it.
    const loose = rowsOf('c4', 100, 50);
    const added = groupedSession('c5', 15, T - 5);
    // `late`: the project's page lands after the release, before the
    // parked page does.
    for (const [hold, late] of [
      ['press', false],
      ['rename', false],
      ['press', true],
    ]) {
      const {win, posted} = openList([PAPER], {c1: 'p1'}, loose.concat(inPaper));
      press(win, 'p1', 'history-project-collapse');
      sendProjectPage(win, posted, 'p1', [inPaper]);
      let release;
      if (hold === 'press') {
        rowByTitle(win, 'task 100').dispatchEvent(
          new win.MouseEvent('mousedown', {bubbles: true}),
        );
        release = () =>
          win.dispatchEvent(new win.MouseEvent('mouseup', {bubbles: true}));
      } else {
        click(win, chatHeader(win, 'c4').querySelector('.history-chat-rename'));
        const box = chatHeader(win, 'c4').querySelector('.history-chat-title-input');
        release = () => key(win, box, 'Escape');
      }
      // A refresh brings a chat that is in no project: its page waits
      // for the release.  The page of the project's rows, which the
      // refresh asked for too, follows with a changed row.
      send(win, {type: 'tasks_updated'});
      sendStream(win, posted, [added].concat(loose, inPaper));
      assert.strictEqual(rowByTitle(win, 'task 15'), null, 'parked');
      if (late) release();
      sendProjectPage(win, posted, 'p1', [
        Object.assign({}, inPaper, {title: 'task 11 again'}),
      ]);
      if (!late) {
        assert.strictEqual(rowByTitle(win, 'task 15'), null, 'still parked');
        release();
      }
      await sleep(0);
      const what = hold + (late ? ', released first' : '');
      assert.ok(
        rowByTitle(win, 'task 15'),
        what + ': BUG: the newer page of the list is gone',
      );
      assert.ok(
        panelOf(win, 'p1').contains(rowByTitle(win, 'task 11 again')),
        what + ": the project's page is listed",
      );
      // No page is on its way any more: the end of the list asks for
      // the next one.
      const from = posted.length;
      byId(win, 'history-list').dispatchEvent(new win.Event('scroll'));
      assert.deepStrictEqual(
        streamRequests(posted.slice(from)).map(m => m.offset),
        [52],
        what + ': BUG: the list is left waiting for a page that is not coming',
      );
    }
  });

  await test('the list is not rebuilt under a dragged chat: a page that lands meanwhile waits for the end of the drag, however long it takes', async () => {
    const added = groupedSession('c5', 15, T - 5);
    for (const end of ['drop', 'dragend']) {
      const timers = [];
      const {win, posted} = openList([PAPER], {c1: 'p1'}, STREAM, {
        beforeScripts: w => captureTimers(w, timers),
      });
      const carried = startDrag(win, 'c4');
      const header = chatHeader(win, 'c4');
      send(win, {type: 'tasks_updated'});
      sendStream(win, posted, [added].concat(STREAM));
      assert.strictEqual(rowByTitle(win, 'task 15'), null, 'parked');
      // The drag outlasts the bound of a press whose release never
      // came: it is no such press, and the page stays parked.
      win.Date.now = () => T * 1000 + 6000;
      const safety = timers.filter(t => t.ms === 5000 && !t.cleared && !t.fired);
      assert.strictEqual(safety.length, 1, 'the timer of a stale press is armed');
      safety[0].cb();
      await sleep(0);
      assert.strictEqual(rowByTitle(win, 'task 15'), null, 'still parked');
      assert.strictEqual(chatHeader(win, 'c4'), header, 'the dragged header is the list\u2019s');
      const from = posted.length;
      if (end === 'drop') drag(win, panelOf(win, 'p1'), 'drop', carried);
      else drag(win, header, 'dragend', carried);
      await sleep(0);
      assert.ok(rowByTitle(win, 'task 15'), end + ': the parked page lands');
      assert.deepStrictEqual(moves(posted, from), end === 'drop' ? [['c4', 'p1']] : []);
      assert.strictEqual(shape(win).includes('chat:c4[task 14]'), end === 'dragend');
    }
  });

  await test('a page hidden or left under a finger takes its press, whose release may never come: no chat is lifted or stays lifted, and the page that waited lands', async () => {
    const added = groupedSession('c5', 15, T - 5);
    const leave = {
      hidden: win => {
        Object.defineProperty(win.document, 'hidden', {value: true, configurable: true});
        win.document.dispatchEvent(new win.Event('visibilitychange'));
      },
      left: win => win.dispatchEvent(new win.Event('blur')),
    };
    for (const how of Object.keys(leave)) {
      for (const lifted of [false, true]) {
        const timers = [];
        const {win, posted} = openList([PAPER], {c1: 'p1'}, STREAM, {
          beforeScripts: w => captureTimers(w, timers),
        });
        const title = chatHeader(win, 'c4').querySelector('.history-chat-title');
        const paper = panelOf(win, 'p1').querySelector('.history-project-header');
        const what = how + (lifted ? ' with a chat lifted' : ' before the long press is over');
        fingerOn(win, title, 30, 60);
        if (lifted) {
          holdFinger(win, timers, 0);
          touch(win, title, 'touchmove', 30, 300, paper);
        }
        send(win, {type: 'tasks_updated'});
        sendStream(win, posted, [added].concat(STREAM));
        assert.strictEqual(rowByTitle(win, 'task 15'), null, 'parked');
        const from = posted.length;
        leave[how](win);
        if (!lifted) {
          assert.ok(!holdFinger(win, timers, 0), what + ': BUG: the long press is still awaited');
        }
        await sleep(0);
        assert.strictEqual(
          win.document.querySelector('.history-drag-ghost'),
          null,
          what + ': BUG: a chat is lifted',
        );
        assert.deepStrictEqual(dropTargets(win), [], what);
        assert.ok(
          rowByTitle(win, 'task 15'),
          what + ': BUG: the list waits for a release that may never come',
        );
        // A release that does come, on the rows the landed page drew,
        // is not taken and moves nothing.
        const release = touch(
          win,
          chatHeader(win, 'c4').querySelector('.history-chat-title'),
          'touchend',
          30,
          300,
          panelOf(win, 'p1').querySelector('.history-project-header'),
        );
        assert.ok(
          !release.defaultPrevented,
          what + ': the late release is taken',
        );
        assert.deepStrictEqual(moves(posted, from), [], what);
      }
    }
  });
  report('historyProjects');
})();

// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// What the suites of the project panels of the Chats list share
// (historyProjects.test.js and the suites it names): the projects and
// the rows they list, the page with the Chats drawer open (openList),
// what the page asks the daemon for and what the daemon answers, how
// the list reads (shape), and what moves a chat between projects: a
// drag with the mouse (startDrag, drag) or with a finger (fingerOn,
// holdFinger, touch) and the chat's menu (menuToggles).
'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  click,
  byId,
  ofType,
  plain,
  fireCapturedTimers,
} = require('./simplify2_harness');
const {
  groupedSession,
  todayNoonSec,
  freezeClock,
  chatHeader,
  shownTitles,
} = require('./history_helpers');

// The pages openList made: a suite hands them to its runner, which
// closes them when a test has ended.
const windows = [];

// Noon today: every row of these tests ran today.  The pages' clock
// stands at that instant (openList), so a run that crosses midnight
// still lists the rows under Today.
const T = todayNoonSec();
// The rows of one project the list asks for at a time.
const PAGE = 200;

/** A project as the daemon's `projects` event lists it. */
function project(id, name, extra) {
  return Object.assign(
    {
      id,
      name,
      description: '',
      settings: {},
      isPinned: false,
      createdAt: T - 9000,
      updatedAt: T - 9000,
    },
    extra,
  );
}

const PAPER = project('p1', 'Paper');
const SITE = project('p2', 'Site', {isPinned: true});
// Chats c1 and c2 are in Paper, c3 is in Site, c4 is in no project.
const CHAT_PROJECTS = {c1: 'p1', c2: 'p1', c3: 'p2'};
const STREAM = [
  groupedSession('c4', 14, T - 10),
  groupedSession('c1', 11, T - 20),
  groupedSession('c3', 13, T - 30),
  groupedSession('c2', 12, T - 40),
  groupedSession('c1', 10, T - 50),
];
// The page of Paper's rows: the tasks of c1 and c2.
const PAPER_ROWS = [STREAM[1], STREAM[3], STREAM[4]];

/**
 * A page with the Chats drawer open that knows `projects` and the
 * chats in them and lists `stream` (default STREAM).  `pageOpts` are
 * further options of the page (`beforeScripts`, `url`); its
 * `beforeScripts` runs after the page's clock is frozen at T.
 */
function openList(projects, chatProjects, stream, pageOpts) {
  const {beforeScripts, ...opts} = pageOpts || {};
  const page = makePage(
    Object.assign(
      {
        bodyClass: 'remote-chat',
        extraScripts: ['projects.js'],
        sourceUrl: {'main.js': 'projects-main.js', 'projects.js': 'projects-page.js'},
        beforeScripts: w => {
          freezeClock(w, T * 1000);
          if (beforeScripts) beforeScripts(w);
        },
      },
      opts,
    ),
  );
  windows.push(page.win);
  byId(page.win, 'sidebar').classList.add('open');
  send(page.win, {type: 'configData', config: {work_dir: '/work/ws'}, apiKeys: {}});
  send(page.win, {type: 'projects', projects, chatProjects});
  sendStream(page.win, page.posted, stream || STREAM);
  return page;
}

/** The page's requests for the list's own rows. */
function streamRequests(posted) {
  return ofType(posted, 'getHistory').filter(m => !m.project);
}

/** The page's requests for the rows of projects, from `posted[from]` on. */
function projectRequests(posted, from) {
  return plain(ofType(posted.slice(from || 0), 'getHistory').filter(m => m.project));
}

/**
 * The generation of the list's view: what its last request for its own
 * rows carries, and the daemon's answers to the view's requests echo.
 */
function generation(posted) {
  const req = streamRequests(posted).pop();
  return req ? req.generation : 0;
}

/**
 * The number (`generation`) of the page's last request for project
 * `id`'s rows from row `offset` on, `limit` of them, else of its last
 * request for the project (0: none).  Each project request carries a
 * number of its own, which its reply echoes.
 */
function projectGeneration(posted, id, offset, limit) {
  const asked = projectRequests(posted).filter(m => m.project === id);
  const req =
    asked.filter(m => m.offset === offset && m.limit === limit).pop() ||
    asked.pop();
  return req ? req.generation : 0;
}

/**
 * What the page sends for `limit` rows of project `id` from row
 * `offset` on, under the WORKDIR filter `workDir` and for the rows of
 * scope `scope` (default: every row), numbered as the last such
 * request (projectGeneration).
 */
function pageRequest(posted, id, workDir, offset, limit, scope) {
  return {
    type: 'getHistory',
    project: id,
    workDir,
    scope: scope || '',
    offset,
    limit,
    generation: projectGeneration(posted, id, offset, limit),
  };
}

/** Answer the list's last request for its own rows with `sessions`. */
function sendStream(win, posted, sessions, extra) {
  send(
    win,
    Object.assign(
      {type: 'history', offset: 0, generation: generation(posted), sessions},
      extra,
    ),
  );
}

/**
 * The daemon's page of project `id`'s rows from row `offset` on, asked
 * to hold `limit` rows (default: one page): the answer to the last
 * such request.
 */
function sendProjectPage(win, posted, id, sessions, offset, limit) {
  const at = offset || 0;
  const rows = limit || PAGE;
  send(win, {
    type: 'history',
    project: id,
    offset: at,
    limit: rows,
    generation: projectGeneration(posted, id, at, rows),
    sessions,
  });
}

/**
 * The daemon's answer to the page's request `req` (projectRequests)
 * with `sessions`: it echoes the request's project, offset, limit and
 * generation.
 */
function answerRequest(win, req, sessions) {
  send(win, {
    type: 'history',
    project: req.project,
    offset: req.offset,
    limit: req.limit,
    generation: req.generation,
    sessions,
  });
}

/** `count` rows of chat `chat`, newest first: tasks `first`, `first` - 1, ... */
function rowsOf(chat, first, count) {
  const rows = [];
  for (let i = 0; i < count; i++) {
    rows.push(groupedSession(chat, first - i, T - 5000 + first - i));
  }
  return rows;
}

/**
 * A full page of rows, newest first: tasks `first`, `first` - 1, ...,
 * each the one task of a chat of its own (`<chat>-0`, `<chat>-1`, ...).
 */
function pageOf(chat, first) {
  const rows = [];
  for (let i = 0; i < PAGE; i++) {
    rows.push(groupedSession(chat + '-' + i, first - i, T - 5000 + first - i));
  }
  return rows;
}

/** How many task rows the panel of project `id` holds. */
function rowCount(win, id) {
  return panelOf(win, id).querySelectorAll('.sidebar-item').length;
}

/** "Show more chats" of project `id`'s panel, or null. */
function moreRows(win, id) {
  return panelOf(win, id).querySelector('.history-project-more-rows');
}

/** Have the chat on screen show task `taskId` of chat `chatId`. */
function showTask(win, chatId, taskId) {
  send(win, {
    type: 'task_settings',
    tabId: win._testApi.getActiveTabId(),
    taskId: String(taskId),
    settings: {model: 'm', chat_id: chatId, task_id: taskId, start_ts: 1},
  });
}

/** The panel of project `id` in the list. */
function panelOf(win, id) {
  return win.document.querySelector(
    '#history-list .history-project[data-project-id="' + id + '"]',
  );
}

/** Press the button `.cls` of project `id`'s panel. */
function press(win, id, cls) {
  click(win, panelOf(win, id).querySelector('.' + cls));
}

/** A chat panel as `chat:<id>[<its visible rows' titles>]`. */
function chatShape(group) {
  const titles = shownTitles(group.querySelectorAll('.sidebar-item'));
  return 'chat:' + group.dataset.chatId + '[' + titles.join(',') + ']';
}

/** What the body of a project's `panel` shows, in order. */
function bodyShape(panel) {
  const body = panel.querySelector(':scope > .history-project-body');
  const chats = Array.from(body.querySelectorAll(':scope > .history-chat-group'))
    .filter(g => g.style.display !== 'none')
    .map(chatShape);
  const parts = chats.length
    ? chats
    : [body.querySelector('.history-project-note').textContent];
  if (body.querySelector('.history-project-more-rows')) parts.push('more');
  return parts;
}

/**
 * The visible top-level children of the list: `sep:<label>`, a chat
 * panel (chatShape), `row:<title>` and a project's panel, which reads
 * `project:<id>` while folded and `project:<id>{<its body>}` unfolded.
 */
function shape(win) {
  return Array.from(byId(win, 'history-list').children)
    .filter(el => el.style.display !== 'none')
    .map(el => {
      if (el.classList.contains('history-day-sep')) return 'sep:' + el.textContent;
      if (el.classList.contains('history-chat-group')) return chatShape(el);
      if (el.classList.contains('sidebar-item')) {
        return 'row:' + el.querySelector('.sidebar-item-text').textContent;
      }
      const name = 'project:' + el.dataset.projectId;
      return el.classList.contains('collapsed')
        ? name
        : name + '{' + bodyShape(el).join(' ') + '}';
    });
}

/**
 * What a drag carries, as far as the page uses it: the data set on it
 * and the effects.  jsdom has no DataTransfer.
 */
function transfer() {
  const data = {};
  return {
    data,
    effectAllowed: 'uninitialized',
    dropEffect: 'none',
    setData(type, value) {
      data[type] = value;
    },
  };
}

/**
 * Fire the drag event `type` on `target` with what the drag carries, as
 * a browser does (jsdom has no DragEvent).  Returns the event.
 */
function drag(win, target, type, carried) {
  const ev = new win.Event(type, {bubbles: true, cancelable: true});
  ev.dataTransfer = carried;
  target.dispatchEvent(ev);
  return ev;
}

/** Press the mouse on `target`: what a drag, or a click, begins with. */
function pressOn(win, target) {
  target.dispatchEvent(
    new win.PointerEvent('pointerdown', {bubbles: true, pointerId: 1, pointerType: 'mouse'}),
  );
  target.dispatchEvent(new win.MouseEvent('mousedown', {bubbles: true}));
}

/** Press the mouse on `target` and let go of it there: nothing is dragged. */
function pressAndRelease(win, target) {
  pressOn(win, target);
  win.dispatchEvent(new win.PointerEvent('pointerup', {pointerId: 1, pointerType: 'mouse'}));
  win.dispatchEvent(new win.MouseEvent('mouseup'));
}

/**
 * Begin to drag chat `chatId` by the title of its header (a drag
 * swallows the release of its press).  Returns what the drag carries.
 */
function startDrag(win, chatId) {
  const header = chatHeader(win, chatId);
  pressOn(win, header.querySelector('.history-chat-title'));
  assert.strictEqual(header.draggable, true, chatId + ' can be dragged');
  const carried = transfer();
  drag(win, header, 'dragstart', carried);
  return carried;
}

/** What shows that a drop would move the dragged chat there. */
function dropTargets(win) {
  return Array.from(win.document.querySelectorAll('.history-drop-target'));
}

/**
 * The daemon's answer, which every page gets, to the newest move of
 * chat `chatId` to project `projectId` (`''`: out of its project) the
 * page asked for: the chatProject that echoes its moveId.
 */
function answerMove(win, posted, chatId, projectId) {
  const move = ofType(posted, 'setChatProject')
    .filter(m => m.chatId === chatId && m.projectId === projectId)
    .pop();
  send(win, {type: 'chatProject', chatId, projectId, moveId: move.moveId});
}

/** The moves the page asked the daemon for from `posted[from]` on: [chat, project]. */
function moves(posted, from) {
  return ofType(posted.slice(from), 'setChatProject').map(m => [m.chatId, m.projectId]);
}

/**
 * The row menu `menu` opens ('open') or closes ('closed'), as its "…"
 * button, Escape or a press elsewhere make it: jsdom opens no popover.
 */
function menuToggles(win, menu, newState) {
  for (const type of ['beforetoggle', 'toggle']) {
    const ev = new win.Event(type);
    ev.newState = newState;
    menu.dispatchEvent(ev);
  }
}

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

module.exports = {
  answerMove,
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
  generation,
  projectGeneration,
  pageRequest,
  sendStream,
  sendProjectPage,
  answerRequest,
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
  menuToggles,
  fingerOn,
  touch,
  holdFinger,
};

// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The lines of the chat (media/main.js, the `chatlines-coverage`
// region): the Task Info line of a task and compact mode's Artifacts
// line.  A line of the chat is the header line of a tool call, which
// a click, Enter or Space opens and folds, over a body.
//
// The Task Info line opens to the task's progress and to the list of
// its figures and settings.  The line of the tab's own task stands
// after the task's text while the task runs, with the Timeline line
// before the Live card in compact mode's view, and after the task's
// Trajectory panel once the task is over; another task of the thread
// has a line of its own.  The Artifacts line stands in compact mode's
// view once a tool call of the task has made a picture, and opens to
// those pictures, oldest first, each over a line that says what made
// it.
//
// The tests drive the real page (chat.html + main.js) through window
// messages and DOM events, as the daemon and the reader do.  The
// Timeline line and the rest of compact mode are in
// compactMode.test.js.

'use strict';

const assert = require('assert');
const {
  click,
  send,
  loadMainCss,
  isDisplayed,
  flushMicrotasks,
  ofType,
  plain,
  fakeGeometry,
  bottom,
  PNG_B64,
} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {lastPoll, replyToPoll, pollCount, POLL_MS} = require('./remote_drawer_helpers');
const {historyRows, makeRow} = require('./history_helpers');
const {
  openWindows,
  MIN,
  makePage,
  startTask,
  finishTask,
  advance,
  tool,
  timeline,
  artifacts,
  taskInfo,
  pictures,
  sight,
  shape,
  trajectory,
  inside,
} = require('./compactMode_helpers');

const {test, report} = makeRunner({windows: openWindows});

const DASH = '\u2014';
// What separates the parts of the line under a picture of the Artifacts line.
const DOT = ' \u00b7 ';
// The lines of compact mode's view and its Live card: of a task that
// has made no picture, and of one that has.
const VIEW = ['#task-info', '.compact-timeline', '#compact-live'];
const VIEW_WITH_PICTURES = [
  '#task-info',
  '.compact-timeline',
  '.compact-artifacts',
  '#compact-live',
];
// The lines of a task that is over, with the mode or without it: of
// a task that made no picture, and of one that did.
const OVER = ['#task-info', '.compact-timeline'];
const OVER_WITH_PICTURES = ['#task-info', '.compact-timeline', '.compact-artifacts'];

/** A chat page whose page script the coverage gate of this suite reads. */
function makeLinePage(opts) {
  return makePage(Object.assign({sourceUrl: 'chatlines-main.js'}, opts));
}

/** The Task Info line of the tab's own task, wherever the page keeps it. */
function ownLine(page) {
  return page.win.document.getElementById('task-info');
}

/** Whether the chat line *line* is open, checking that its header says so. */
function isOpen(line) {
  const open = !line.classList.contains('collapsed');
  assert.strictEqual(
    line.firstElementChild.getAttribute('aria-expanded'),
    String(open),
    'the header of a line says whether the line is open',
  );
  return open;
}

/** A click on the header of the chat line *line*: it opens, or folds. */
function toggle(page, line) {
  click(page.win, line.firstElementChild);
}

/** Press *key* on *el*, as a reader who moved to it with the keyboard does. */
function press(page, el, key) {
  el.dispatchEvent(
    new page.win.KeyboardEvent('keydown', {key, bubbles: true, cancelable: true}),
  );
}

/** The reader scrolls the chat to *top*. */
function userScroll(page, top) {
  page.O.scrollTop = top;
  page.O.dispatchEvent(new page.win.Event('scroll'));
}

/** The rows in sight of a task's info list, as {label: text}. */
function infoRows(line) {
  const rows = {};
  for (const item of line.querySelectorAll('.meta-list > .meta-item')) {
    if (item.hidden) continue;
    const label = item.querySelector('.meta-label').textContent;
    rows[label.replace(/:$/, '')] = item.querySelector('.meta-value').textContent;
  }
  return rows;
}

/** The picture file *path* (none: a picture that names no file) of a tool result. */
function png(path) {
  const picture = {mime: 'image/png', b64: PNG_B64};
  return path ? Object.assign({path}, picture) : picture;
}

/** The tool call *call* of the task running in *tabId* and its result, which shows *images*. */
function makes(page, call, images, tabId) {
  const id = tabId || page.tabId;
  send(page.win, Object.assign({type: 'tool_call', tabId: id}, call));
  send(page.win, {
    type: 'tool_result',
    name: call.name,
    content: 'saved',
    images,
    tabId: id,
  });
}

/** The lines of the chat and the Live card of the transcript on screen, in their order. */
function standing(page) {
  return Array.from(page.O.children)
    .filter(el => el.matches('.chat-line, #compact-live'))
    .map(el => (el.id ? '#' + el.id : '.' + el.classList[1]));
}

/** The figures the Artifacts line on screen holds. */
function figures(page) {
  return Array.from(artifacts(page).lastElementChild.children);
}

/** What the figures of the Artifacts line on screen say under their pictures. */
function captions(page) {
  return figures(page).map(f => f.querySelector('figcaption').textContent);
}

/**
 * The time badge of an event stamped *ms*, built in the process
 * locale as the page builds it: the suite passes under any LC_ALL.
 */
function stamp(page, ms) {
  const d = new page.win.Date(ms);
  const day = d.toLocaleDateString([], {month: 'short', day: 'numeric', year: 'numeric'});
  const time = d.toLocaleTimeString([], {
    hour: 'numeric',
    minute: '2-digit',
    second: '2-digit',
  });
  return day + ' ' + time;
}

/** The requests for a replayed picture the page has posted, oldest first. */
function pictureAsks(page) {
  return ofType(page.posted, 'getReplayImage');
}

/**
 * A chat page whose IntersectionObserver records what it watches:
 * `page.observer` is the one of the replayed pictures, and
 * `page.comesIntoView(img)` is what the browser tells it of a picture
 * scrolled into view.
 */
function pageWithObserver(opts) {
  const observers = [];
  const page = makeLinePage(
    Object.assign(
      {
        before(win) {
          win.IntersectionObserver = class {
            constructor(callback, options) {
              this.callback = callback;
              this.options = options || {};
              this.targets = new Set();
              observers.push(this);
            }
            observe(el) {
              this.targets.add(el);
            }
            unobserve(el) {
              this.targets.delete(el);
            }
            disconnect() {
              this.targets.clear();
            }
          };
        },
      },
      opts,
    ),
  );
  page.observer = observers.find(o => o.options.rootMargin === '400px');
  assert.ok(page.observer, 'setup: the observer of the replayed pictures');
  page.comesIntoView = img =>
    page.observer.callback([{isIntersecting: true, target: img}]);
  return page;
}

/**
 * A running task of the page's first tab opened from its stored
 * events: it took a screenshot, which the replay carries as a handle.
 */
function replayRunningTask(page) {
  const {win, tabId} = page;
  send(win, {type: 'status', running: true, tabId, startTs: page.now - 2 * MIN});
  send(win, {
    type: 'task_events',
    tabId,
    task: 'do something',
    task_id: 'running-1',
    events: [
      {type: 'prompt', text: 'do something'},
      {type: 'tool_call', name: 'screenshot', description: 'The login page'},
      {
        type: 'tool_result',
        name: 'screenshot',
        content: 'saved',
        images: [
          {path: 'login.png', mime: 'image/png', lazy: {taskId: 'running-1', index: 0}},
        ],
      },
      {type: 'tool_call', name: 'Read', path: 'f1.txt'},
    ],
  });
}

/**
 * The task of the page's first tab names itself *taskId*, as the
 * daemon's events of a task do: from here on what its Trajectory
 * line stands for leaves the page.
 */
function names(page, taskId) {
  const {win, tabId} = page;
  send(win, {type: 'tool_call', name: 'Read', path: 'named.txt', tabId, taskId});
  send(win, {type: 'tool_result', name: 'Read', content: 'data', tabId});
}

/**
 * The steps of the running transcript on screen, in their order:
 * `gone` for one whose panel has left the page (an empty panel keeps
 * its place), else the name of the tool whose call the panel holds.
 */
function steps(page) {
  return Array.from(page.O.querySelectorAll(':scope > [data-gone], :scope > .tc'), el =>
    el.dataset.gone ? 'gone' : el.querySelector(':scope > .tc-h > .tc-h-name').textContent,
  );
}

/**
 * The daemon sends the page's first tab the task *taskId* again,
 * whole: the reader opened its Trajectory line, a transcript that
 * reads without compact mode asked for its events, or the page
 * joined the daemon again.  The task took a screenshot; *ended*
 * events close a task that is over.
 */
function sentAgain(page, taskId, ended) {
  send(page.win, {
    type: 'task_events',
    tabId: page.tabId,
    task: 'do something',
    task_id: taskId,
    events: [
      {type: 'prompt', text: 'do something'},
      {type: 'tool_call', name: 'Read', path: 'named.txt'},
      {type: 'tool_result', name: 'Read', content: 'data'},
      {type: 'tool_call', name: 'screenshot', description: 'The login page'},
      {
        type: 'tool_result',
        name: 'screenshot',
        content: 'saved',
        images: [{path: '/w/shots/login.png', mime: 'image/png', lazy: {taskId, index: 0}}],
      },
      {type: 'tool_call', name: 'Read', path: 'f1.txt'},
    ].concat(ended || []),
  });
}

/** The daemon's answer to the request *ask* for a replayed picture. */
function pictureArrives(page, ask) {
  send(page.win, {type: 'replayImage', token: ask.token, mime: 'image/png', b64: PNG_B64});
}

/**
 * The reader saves the chat of the page's first tab, whose task
 * *taskId* compact mode took steps of.  The copy is of the
 * transcript whole, so the page has the daemon send the task again
 * first (sentAgain: *ended* events close a task that is over), then
 * asks for the chat's tasks, whose events bring the pictures the
 * page has not fetched.  Returns the copy the page hands the daemon,
 * which saves it.
 */
function savesChat(page, taskId, ended) {
  const {win, posted} = page;
  const sent = ofType(posted, 'resumeSession').length;
  click(win, win.document.getElementById('share-btn'));
  assert.strictEqual(ofType(posted, 'resumeSession').length, sent + 1);
  sentAgain(page, taskId, ended);
  const ask = ofType(posted, 'shareChatTasks').pop();
  const shot = {path: '/w/shots/login.png', mime: 'image/png', b64: PNG_B64};
  send(win, {
    type: 'share_tasks',
    tabId: ask.tabId,
    chatId: ask.chatId,
    token: ask.token,
    tasks: [
      {
        task: 'do something',
        task_id: taskId,
        events: [
          {type: 'prompt', text: 'do something'},
          {type: 'tool_result', name: 'screenshot', content: 'saved', images: [shot]},
        ],
      },
    ],
    truncated: false,
  });
  const copy = ofType(posted, 'shareChat').pop();
  send(win, {type: 'share_done', ok: true, path: '/w/chat.html', tabId: page.tabId});
  return copy;
}

/**
 * A task that was over when its chat was opened, as the daemon sends
 * it to a page that loads a transcript in pieces: its text, an empty
 * Trajectory panel whose events the daemon holds, and its result.
 * *pictured* of the panels the daemon holds show a picture.
 */
function replayOldTask(page, pictured) {
  const stub = {type: 'trajectory', count: 2, lazy: {taskId: 'old-1', upto: 7}};
  if (pictured) stub.pictured = pictured;
  send(page.win, {
    type: 'task_events',
    tabId: page.tabId,
    chat_id: 'chat-old',
    task_id: 'old-1',
    task: 'My old task',
    events: [
      {type: 'lazy_gap', of: 'tool_call'},
      stub,
      {type: 'result', summary: '<p>done</p>', success: true},
    ],
  });
}

/** The events of that task's Trajectory panel: it took *shots* screenshots. */
function oldTaskEvents(shots) {
  const events = [{type: 'prompt', text: 'My old task'}];
  for (let i = 0; i < shots; i++) {
    events.push(
      {type: 'tool_call', name: 'screenshot', description: 'The login page'},
      {
        type: 'tool_result',
        name: 'screenshot',
        content: 'saved',
        images: [
          {path: '/w/shots/login.png', mime: 'image/png', lazy: {taskId: 'old-1', index: i}},
        ],
      },
    );
  }
  events.push(
    {type: 'tool_call', name: 'Read', path: 'f1.txt'},
    {type: 'tool_result', name: 'Read', content: 'data'},
    {type: 'lazy_gap', of: 'result'},
  );
  return events;
}

/** The requests for the events of a panel the page has posted, oldest first. */
function eventAsks(page) {
  return ofType(page.posted, 'getTaskEvents').map(plain);
}

/**
 * The daemon's answer to the request *ask* for the events of a
 * panel: {events}, or {error} where it could not read them.
 */
function eventsArrive(page, ask, answer) {
  send(
    page.win,
    Object.assign({type: 'taskEventsPiece', taskId: ask.taskId, seg: -1, token: ask.token}, answer),
  );
}

/**
 * An earlier task of the thread, read back to above the task on
 * screen: it took a screenshot, and tells its settings and figures.
 */
function spliceOlderTask(page) {
  send(page.win, {
    type: 'adjacent_task_events',
    tabId: page.tabId,
    direction: 'prev',
    task: 'older task',
    task_id: 'older-0123456789',
    extra: JSON.stringify({startTs: page.now - 10 * MIN, endTs: page.now - 8 * MIN}),
    events: [
      {
        type: 'task_settings',
        settings: {
          task_id: 'older-0123456789',
          chat_id: 'chat-0123456789',
          parent_task_id: 'parent-0123456789',
          model: 'old-model',
          work_dir: '/old',
          max_budget: 2,
          user: 'ann@example.org',
        },
      },
      {type: 'prompt', text: 'older task'},
      {type: 'tool_call', name: 'screenshot', description: 'An old page'},
      {type: 'tool_result', name: 'screenshot', content: 'saved', images: [png('old.png')]},
      {type: 'usage_info', total_tokens: 999, cost: '9.99', total_steps: 99},
      {type: 'result', summary: '<p>old done</p>', success: true},
    ],
  });
  const older = page.O.querySelector(':scope > .adjacent-task');
  assert.ok(older, 'setup: the older task is in the thread on screen');
  return older;
}

/** Show the file a.md in the place of the chat of the page's first tab. */
function showFile(page) {
  const {win, tabId} = page;
  send(win, {
    type: 'fileContent',
    name: 'a.md',
    path: '/w/a.md',
    content: '<h1>a</h1>',
    tabId,
  });
  assert.notStrictEqual(win._testApi.getActiveTabId(), tabId, 'setup: the file is shown');
}

async function main() {
  test("the Task Info line heads the welcome page of a chat with no task yet, then follows the task's text", () => {
    const page = makeLinePage();
    const {win} = page;
    loadMainCss(win);
    const line = ownLine(page);
    const welcome = win.document.getElementById('welcome');
    const home = win.document.getElementById('task-info-home');
    // No task yet: the line is the first thing of the welcome page,
    // folded, and no child of the transcript of its own.  Where it
    // waits at other times is unseen and no part of the transcript.
    assert.strictEqual(welcome.firstElementChild, line);
    assert.ok(home.hidden);
    assert.ok(!page.O.contains(home));
    assert.deepStrictEqual(sight(page), ['#welcome']);
    assert.ok(!isOpen(line));
    assert.ok(isDisplayed(win, line.firstElementChild));
    assert.ok(!isDisplayed(win, line.lastElementChild), 'folded: no row in sight');
    // Opened, it lists what the chat's next task would run under.  No
    // task runs: there is no progress to show, and none is asked for.
    toggle(page, line);
    assert.ok(isOpen(line));
    assert.ok(isDisplayed(win, win.document.getElementById('meta-list')));
    assert.ok(!isDisplayed(win, win.document.getElementById('meta-info')));
    assert.strictEqual(infoRows(line).Time, 'Ready');
    advance(page, MIN);
    assert.strictEqual(pollCount(page), 0);
    // A sync of the line leaves it open where it stands.
    win._testApi.createNewTab();
    win._testApi.switchToTab(page.tabId);
    assert.strictEqual(welcome.firstElementChild, line);
    assert.ok(isOpen(line), 'open as the reader left it in this chat');
    // So does the daemon's answer to the chat's `newChat`, which lays
    // the welcome page out anew: the keyboard stays on the header.
    line.firstElementChild.focus();
    send(win, {type: 'showWelcome', tabId: page.tabId});
    assert.strictEqual(welcome.firstElementChild, line);
    assert.ok(isOpen(line), 'open as the reader holds it');
    assert.strictEqual(win.document.activeElement, line.firstElementChild);
    // The task's text is on its way (the daemon's echo of the
    // submit): the welcome page goes, and the line has left it by
    // then, for where it waits unseen.
    send(win, {type: 'setTaskText', text: 'do something', tabId: page.tabId});
    assert.strictEqual(line.parentNode, home);
    assert.ok(!isDisplayed(win, line.firstElementChild));
    // The task starts: its line stands right after its text, folded.
    startTask(page);
    const text = page.O.querySelector(':scope > .task-panel');
    assert.strictEqual(taskInfo(page), line);
    assert.strictEqual(line.previousElementSibling, text);
    assert.strictEqual(line.className, 'chat-line task-info collapsed');
    const hdr = line.firstElementChild;
    assert.strictEqual(hdr.className, 'tc-h collapse-header');
    assert.strictEqual(hdr.textContent, 'Task Info');
    assert.strictEqual(hdr.getAttribute('role'), 'button');
    assert.strictEqual(hdr.tabIndex, 0);
    assert.strictEqual(hdr.getAttribute('aria-controls'), line.lastElementChild.id);
    assert.ok(!isOpen(line));
    assert.ok(isDisplayed(win, hdr));
    assert.ok(!isDisplayed(win, line.lastElementChild), 'folded: no row in sight');
    // The task's events come after it: it is none of them.
    tool(page, 1);
    tool(page, 2);
    assert.deepStrictEqual(shape(page), [
      'Prompt do something',
      'Read f1.txt',
      'Read f2.txt',
      'open: Thinking',
    ]);
    assert.strictEqual(line.previousElementSibling, text);
  });

  test('a click, Enter and Space open and fold the Task Info line', () => {
    const page = makeLinePage();
    const {win} = page;
    loadMainCss(win);
    startTask(page);
    const line = taskInfo(page);
    const hdr = line.firstElementChild;
    const body = line.lastElementChild;
    click(win, hdr);
    assert.ok(isOpen(line));
    assert.ok(isDisplayed(win, body));
    assert.ok(isDisplayed(win, win.document.getElementById('meta-list')));
    press(page, hdr, 'Enter');
    assert.ok(!isOpen(line));
    assert.ok(!isDisplayed(win, body));
    press(page, hdr, ' ');
    assert.ok(isOpen(line));
    // Another key is no click, nor is one pressed inside the header.
    press(page, hdr, 'a');
    press(page, hdr.firstElementChild, 'Enter');
    assert.ok(isOpen(line));
    click(win, hdr);
    assert.ok(!isOpen(line));
  });

  await test("opened, the line lists the task's figures and settings, kept up to date", async () => {
    const page = makeLinePage();
    const {win, tabId} = page;
    startTask(page);
    const line = taskInfo(page);
    toggle(page, line);
    send(win, {
      type: 'task_settings',
      tabId,
      settings: {
        simple: true,
        model: 'test-model',
        max_budget: 5,
        work_dir: '/repo',
        chat_id: 'chat-0123456789',
        task_id: 'task-0123456789',
      },
    });
    send(win, {type: 'usage_info', tabId, total_tokens: 12345, cost_usd: 0.5, total_steps: 3});
    await flushMicrotasks();
    assert.deepStrictEqual(infoRows(line), {
      Tokens: '12.3K',
      Cost: '$0.50',
      Steps: '3',
      Time: 'Running 2m 0s',
      Machine: DASH,
      Workdir: '/repo',
      'Max budget': '$5.00',
      Date: DASH,
      Model: 'test-model',
      'Chat id': 'chat-012',
      'Task id': 'task-012',
      Tags: DASH,
    });
    // The figures follow the run, and the end of the task leaves the
    // time it took.
    send(win, {type: 'usage_info', tabId, total_tokens: 20000, cost_usd: 1.25, total_steps: 7});
    advance(page, MIN);
    await flushMicrotasks();
    assert.strictEqual(infoRows(line).Tokens, '20.0K');
    assert.strictEqual(infoRows(line).Cost, '$1.25');
    assert.strictEqual(infoRows(line).Steps, '7');
    assert.strictEqual(infoRows(line).Time, 'Running 3m 0s');
    finishTask(page);
    await flushMicrotasks();
    assert.strictEqual(infoRows(taskInfo(page)).Time, '3m 0s');
    assert.strictEqual(infoRows(taskInfo(page)).Tokens, '20.0K');
  });

  test("the open line tells the task's progress and keeps it asked for; folded, it asks nothing", () => {
    const page = makeLinePage();
    const {win} = page;
    loadMainCss(win);
    startTask(page);
    tool(page, 1);
    const line = taskInfo(page);
    const info = win.document.getElementById('meta-info');
    const report = win.document.getElementById('meta-info-content');
    advance(page, MIN);
    assert.strictEqual(pollCount(page), 0, 'folded: nothing is asked');
    // Opened, it asks at once and then every five seconds, and shows
    // the report over the list.
    toggle(page, line);
    assert.strictEqual(pollCount(page), 1);
    replyToPoll(win, lastPoll(page), {
      sig: 'sig-1',
      updatedAt: page.now,
      content: 'Half of the files are **read**.',
    });
    assert.strictEqual(info.parentNode, line.lastElementChild);
    assert.strictEqual(info.nextElementSibling.id, 'meta-list');
    assert.ok(isDisplayed(win, info));
    assert.strictEqual(report.textContent.trim(), 'Half of the files are read.');
    advance(page, POLL_MS);
    assert.strictEqual(pollCount(page), 2);
    advance(page, POLL_MS);
    assert.strictEqual(pollCount(page), 3);
    // Folded, it asks no more; opened again, at once.
    toggle(page, line);
    advance(page, MIN);
    assert.strictEqual(pollCount(page), 3);
    toggle(page, line);
    assert.strictEqual(pollCount(page), 4);
    // A task that is over has no progress to tell: the open line
    // shows its list alone, and asks nothing.
    finishTask(page);
    assert.ok(isOpen(taskInfo(page)));
    assert.ok(!isDisplayed(win, info));
    assert.ok(isDisplayed(win, win.document.getElementById('meta-list')));
    advance(page, MIN);
    assert.strictEqual(pollCount(page), 4);
  });

  test("the line moves under the task's Trajectory panel when the task ends, and stays in the chat", () => {
    const page = makeLinePage();
    const {win, tabId} = page;
    startTask(page);
    tool(page, 1);
    const line = taskInfo(page);
    toggle(page, line);
    finishTask(page);
    // The task's text, its Trajectory, the line, the Timeline line
    // of a task that is over (folded: a task that runs has it in
    // compact mode's view alone), the result.
    assert.strictEqual(taskInfo(page), line);
    assert.strictEqual(line.previousElementSibling, trajectory(page));
    assert.deepStrictEqual(standing(page), OVER);
    assert.strictEqual(line.nextElementSibling, timeline(page));
    assert.ok(!isOpen(timeline(page)));
    assert.ok(timeline(page).nextElementSibling.classList.contains('rc'), 'the result follows');
    assert.ok(isOpen(line), 'open as the reader left it');
    // It is no event of the task: the Trajectory holds the events alone.
    assert.deepStrictEqual(inside(page), ['Prompt do something', 'Read f1.txt']);
    toggle(page, line);
    assert.ok(!isOpen(line));
    toggle(page, line);
    assert.ok(isOpen(line));

    // A task that ends with no event to fold has no Trajectory panel:
    // its line stays after its text.
    const bare = makeLinePage();
    send(bare.win, {type: 'setTaskText', text: 'do nothing', tabId: bare.tabId});
    send(bare.win, {type: 'clear', tabId: bare.tabId, chat_id: 'chat-bare'});
    send(bare.win, {type: 'status', running: true, tabId: bare.tabId, startTs: bare.now});
    finishTask(bare);
    assert.strictEqual(trajectory(bare), null, 'setup: no Trajectory panel');
    assert.strictEqual(
      taskInfo(bare).previousElementSibling,
      bare.O.querySelector(':scope > .task-panel'),
    );
    assert.deepStrictEqual(standing(bare), OVER);

    // A finished task opened from the history has its lines as well,
    // folded, under its Trajectory.
    const old = makeLinePage();
    send(old.win, {
      type: 'task_events',
      tabId: old.tabId,
      chat_id: 'chat-old',
      task_id: '42',
      task: 'My old task',
      events: [
        {type: 'prompt', text: 'My old task'},
        {type: 'tool_call', name: 'Read', path: 'f1.txt'},
        {type: 'tool_result', name: 'Read', content: 'data'},
        {type: 'result', summary: '<p>done</p>', success: true},
      ],
    });
    assert.strictEqual(taskInfo(old).previousElementSibling, trajectory(old));
    assert.ok(!isOpen(taskInfo(old)));
    assert.deepStrictEqual(standing(old), OVER);
    assert.ok(!isOpen(timeline(old)));
    assert.deepStrictEqual(sight(old).slice(0, 2), ['open: Task', 'Trajectory 2 events']);
    // The tab on screen is the one the lines follow: a new tab, with
    // no task yet, has the Task Info line at the head of its welcome
    // page, folded, and no other; an event of another tab moves
    // nothing.
    win._testApi.createNewTab();
    assert.strictEqual(taskInfo(page), null, 'the transcript of a tab with no task has no line');
    assert.strictEqual(ownLine(page).parentNode.id, 'welcome');
    assert.ok(!isOpen(ownLine(page)));
    assert.strictEqual(win.document.querySelector('.compact-timeline'), null);
    tool(page, 2, tabId);
    assert.strictEqual(ownLine(page).parentNode.id, 'welcome');
    // Back in the tab of the task that is over, its lines are back.
    win._testApi.switchToTab(tabId);
    assert.deepStrictEqual(standing(page), OVER);
    assert.ok(isOpen(taskInfo(page)));
  });

  test("the lines of a chat opened from the Chats list wait for its transcript: none stands under its bare text", () => {
    const page = makeLinePage();
    const {win, posted} = page;
    const row = makeRow({id: 'chat-old', task_id: 'old-1', title: 'My old task', has_events: true});
    send(win, {type: 'history', offset: 0, generation: 0, sessions: [row]});
    historyRows(win)[0].click();
    const asked = ofType(posted, 'resumeSession').pop();
    assert.strictEqual(asked.chatId, 'chat-old');
    assert.ok(page.O.querySelector(':scope > .task-panel'));
    assert.deepStrictEqual(standing(page), []);
    // The daemon tells the tab's state before it sends the transcript.
    send(win, {type: 'status', running: false, tabId: asked.tabId});
    assert.deepStrictEqual(standing(page), []);
    replayOldTask(Object.assign({}, page, {tabId: asked.tabId}));
    assert.deepStrictEqual(standing(page), OVER);
    assert.strictEqual(taskInfo(page).previousElementSibling, trajectory(page));
  });

  test('a file shown in the place of the chat takes the line off; the chat is back with the line as it was', () => {
    const page = makeLinePage();
    const {win, tabId} = page;
    startTask(page);
    tool(page, 1);
    const line = taskInfo(page);
    toggle(page, line);
    assert.strictEqual(pollCount(page), 1);
    showFile(page);
    assert.strictEqual(taskInfo(page), null);
    assert.strictEqual(line.parentNode.id, 'task-info-home');
    // The chat's task goes on behind the file: its events put no line
    // back, and nothing asks for its progress.
    tool(page, 2);
    assert.strictEqual(taskInfo(page), null);
    advance(page, MIN);
    assert.strictEqual(pollCount(page), 1);
    // Back in the chat the line is open as the reader left it, after
    // the task's text, and asks at once.
    win._testApi.switchToTab(tabId);
    assert.strictEqual(taskInfo(page), line);
    assert.ok(isOpen(line));
    assert.strictEqual(line.previousElementSibling, page.O.querySelector(':scope > .task-panel'));
    assert.strictEqual(pollCount(page), 2);
    // A task that ends behind a file has its line under its
    // Trajectory when the chat is back.
    showFile(page);
    finishTask(page);
    assert.strictEqual(taskInfo(page), null);
    win._testApi.switchToTab(tabId);
    assert.strictEqual(taskInfo(page), line);
    assert.strictEqual(line.previousElementSibling, trajectory(page));
    assert.ok(isOpen(line));
  });

  test("whether the line is open is the transcript's: it goes with the tab, and a new task starts folded", () => {
    const page = makeLinePage();
    const {win, tabId} = page;
    const api = win._testApi;
    startTask(page);
    const line = taskInfo(page);
    toggle(page, line);
    assert.strictEqual(pollCount(page), 1);
    // Another tab shows no task yet: the line heads its welcome page,
    // folded, and nothing is asked there, open or not.
    api.createNewTab();
    const second = api.getActiveTabId();
    assert.strictEqual(taskInfo(page), null);
    assert.strictEqual(line.parentNode.id, 'welcome');
    assert.ok(!isOpen(line));
    toggle(page, line);
    advance(page, MIN);
    assert.strictEqual(pollCount(page), 1);
    // Its own task has the line folded, though the reader opened it
    // on the welcome page and the first tab's is open.
    startTask(page, second);
    assert.strictEqual(taskInfo(page), line, 'the one line of the page');
    assert.ok(!isOpen(line));
    advance(page, MIN);
    assert.strictEqual(pollCount(page), 1);
    // Back in the first tab the line is open as the reader left it,
    // and its task's progress is asked for again.
    api.switchToTab(tabId);
    assert.ok(isOpen(taskInfo(page)));
    assert.strictEqual(pollCount(page), 2, 'asked once, at once');
    advance(page, POLL_MS);
    assert.strictEqual(pollCount(page), 3, 'and every five seconds from then');
    api.switchToTab(second);
    assert.ok(!isOpen(taskInfo(page)));
    // Opened there and folded here, each tab keeps its own.
    toggle(page, line);
    api.switchToTab(tabId);
    toggle(page, line);
    api.switchToTab(second);
    assert.ok(isOpen(taskInfo(page)));
    api.switchToTab(tabId);
    assert.ok(!isOpen(taskInfo(page)));
    // The next task of a tab has a transcript of its own: its line is
    // folded, though the reader left the last task's open.
    toggle(page, line);
    finishTask(page);
    assert.ok(isOpen(taskInfo(page)));
    startTask(page);
    assert.ok(!isOpen(taskInfo(page)));
    assert.strictEqual(
      taskInfo(page).previousElementSibling,
      page.O.querySelector(':scope > .task-panel'),
    );
  });

  test('compact mode stands the lines before the Live card: Task Info, Timeline, and Artifacts once the task has made a picture', () => {
    const page = makeLinePage({stored: 'on'});
    const {win} = page;
    loadMainCss(win);
    startTask(page);
    assert.deepStrictEqual(standing(page), VIEW);
    tool(page, 1);
    assert.deepStrictEqual(standing(page), VIEW);
    assert.deepStrictEqual(
      shape(page),
      ['#compact-live', 'Trajectory 2 events', 'Thinking'],
      "under the task's text: the lines, the card, then the task's events",
    );
    assert.strictEqual(
      win.document.querySelector('.compact-artifacts'),
      null,
      'a task that has made no picture has no Artifacts line',
    );
    // The view goes and comes back, which moves the Task Info line
    // both times: the keyboard stays on the header that had it.
    const held = taskInfo(page).firstElementChild;
    held.focus();
    for (const view of [[], VIEW]) {
      click(win, page.btn);
      assert.deepStrictEqual(standing(page).slice(1), view.slice(1));
      assert.strictEqual(win.document.activeElement, held);
    }
    // The first picture a tool call makes brings the line, folded.
    makes(page, {name: 'screenshot', description: 'The login page'}, [
      png('/w/shots/login.png'),
    ]);
    assert.deepStrictEqual(standing(page), VIEW_WITH_PICTURES);
    assert.strictEqual(shape(page)[0], '#compact-live');
    const line = artifacts(page);
    assert.strictEqual(line.className, 'chat-line compact-artifacts collapsed');
    const hdr = line.firstElementChild;
    const body = line.lastElementChild;
    assert.strictEqual(hdr.className, 'tc-h collapse-header');
    assert.strictEqual(hdr.textContent, 'Artifacts');
    assert.strictEqual(hdr.getAttribute('role'), 'button');
    assert.strictEqual(hdr.tabIndex, 0);
    // Each header names the body it opens, and no two the same one.
    const named = [line, timeline(page)].map(l =>
      l.firstElementChild.getAttribute('aria-controls'),
    );
    assert.deepStrictEqual(named, [body.id, timeline(page).lastElementChild.id]);
    assert.ok(body.id && named[0] !== named[1]);
    assert.strictEqual(body.className, 'chat-line-b compact-artifacts-b');
    assert.ok(!isOpen(line));
    assert.ok(isDisplayed(win, hdr));
    assert.ok(!isDisplayed(win, body));
    assert.strictEqual(body.childElementCount, 0, 'folded, it holds no picture');
    // It follows the view from event to event, one line however many
    // pictures the task makes.
    tool(page, 2);
    makes(page, {name: 'screenshot'}, [png('/w/shots/home.png')]);
    assert.deepStrictEqual(standing(page), VIEW_WITH_PICTURES);
    assert.strictEqual(shape(page)[0], '#compact-live');
    assert.strictEqual(artifacts(page), line);
    assert.strictEqual(win.document.querySelectorAll('.compact-artifacts').length, 1);
    assert.strictEqual(body.childElementCount, 0);
    // Enter and Space open and fold it, as a click does.
    press(page, hdr, 'Enter');
    assert.ok(isOpen(line));
    assert.ok(isDisplayed(win, body));
    assert.strictEqual(figures(page).length, 2);
    assert.ok(isDisplayed(win, figures(page)[0].firstElementChild));
    press(page, hdr, ' ');
    assert.ok(!isOpen(line));
    assert.strictEqual(body.childElementCount, 0);
    click(win, hdr);
    assert.ok(isOpen(line));
    assert.strictEqual(figures(page).length, 2);
    // The Task Info line before it opens and folds on its own.
    toggle(page, taskInfo(page));
    assert.ok(isOpen(taskInfo(page)));
    assert.ok(isOpen(line));
    assert.deepStrictEqual(standing(page), VIEW_WITH_PICTURES);
  });

  test('opened, the Artifacts line shows the pictures oldest first, each over a line saying what made it', () => {
    const page = makeLinePage({stored: 'on'});
    const {win, tabId} = page;
    startTask(page);
    // A picture of a result whose call the transcript does not show,
    // then a screenshot that says what it shows and when it was taken.
    send(win, {
      type: 'tool_result',
      name: 'screenshot',
      content: 'saved',
      images: [png('/w/lone.png')],
      tabId,
    });
    const taken = page.now;
    makes(page, {name: 'screenshot', description: 'The login page', ts: taken}, [
      png('/w/shots/login.png'),
    ]);
    const line = artifacts(page);
    toggle(page, line);
    const first = [
      'Picture' + DOT + 'lone.png',
      'The login page' + DOT + 'login.png' + DOT + stamp(page, taken),
    ];
    assert.deepStrictEqual(captions(page), first);
    // Each is a copy of the transcript's picture over its line.
    const copies = figures(page);
    copies.forEach((figure, i) => {
      const source = pictures(page)[i];
      const copy = figure.firstElementChild;
      assert.strictEqual(figure.className, 'compact-artifact');
      assert.strictEqual(figure.childElementCount, 2);
      assert.strictEqual(copy.className, 'tr-img');
      assert.notStrictEqual(copy, source, 'the picture stays where it is');
      assert.strictEqual(source.closest('.compact-artifacts'), null);
      assert.ok(copy.src.startsWith('data:image/png;base64,'));
      assert.strictEqual(copy.src, source.src);
      assert.strictEqual(copy.alt, source.alt);
      assert.strictEqual(figure.lastElementChild.className, 'compact-artifact-cap');
    });
    assert.strictEqual(copies[1].firstElementChild.alt, '/w/shots/login.png');
    // A click on a copy shows it in full, and capped again; the
    // transcript's picture is as it was.
    const copy = copies[1].firstElementChild;
    click(win, copy);
    assert.ok(copy.classList.contains('tr-img-full'));
    assert.ok(!pictures(page)[1].classList.contains('tr-img-full'));
    click(win, copy);
    assert.ok(!copy.classList.contains('tr-img-full'));
    click(win, copy);
    // The pictures that come while the line is open are added after
    // the ones it shows, which stay as they are.  A call that does
    // not say what it does is named by its tool; a picture without a
    // file has none to name.
    makes(page, {name: 'screenshot'}, [png('/w/shots/home.png')]);
    makes(page, {name: 'Bash', command: 'python plot.py', description: 'Draw the plot'}, [
      png('plot.png'),
      png(),
    ]);
    assert.deepStrictEqual(captions(page), first.concat([
      'screenshot' + DOT + 'home.png',
      'Draw the plot' + DOT + 'plot.png',
      'Draw the plot',
    ]));
    assert.strictEqual(figures(page)[0], copies[0], 'the same element');
    assert.strictEqual(figures(page)[1], copies[1], 'the same element');
    assert.ok(copy.classList.contains('tr-img-full'), 'in full, as the reader left it');
    assert.strictEqual(pictures(page).length, 5);
    // Folded, the line holds no picture; opened, all of them again.
    toggle(page, line);
    assert.ok(!isOpen(line));
    assert.strictEqual(line.lastElementChild.childElementCount, 0);
    toggle(page, line);
    assert.strictEqual(captions(page).length, 5);
    assert.strictEqual(captions(page)[0], first[0]);
  });

  test('the Artifacts line goes with the view, and comes back as the reader left it in that transcript', () => {
    const page = makeLinePage({stored: 'on'});
    const {win, tabId} = page;
    const api = win._testApi;
    const login = 'The login page' + DOT + 'login.png';
    startTask(page);
    makes(page, {name: 'screenshot', description: 'The login page'}, [
      png('/w/shots/login.png'),
    ]);
    const line = artifacts(page);
    const body = line.lastElementChild;
    toggle(page, line);
    assert.deepStrictEqual(captions(page), [login]);
    // The mode goes off: the view goes, and the line with it.  The
    // picture stays where the transcript has it.
    click(win, page.btn);
    assert.strictEqual(artifacts(page), null);
    assert.ok(!line.isConnected);
    assert.strictEqual(body.childElementCount, 0, 'away, it holds no picture');
    assert.deepStrictEqual(standing(page), ['#task-info']);
    assert.strictEqual(pictures(page).length, 1);
    makes(page, {name: 'screenshot'}, [png('/w/shots/home.png')]);
    assert.strictEqual(artifacts(page), null, 'a picture made without the mode brings no line');
    // The mode is on again: the line is open, as the reader left it,
    // with the picture made meanwhile.
    click(win, page.btn);
    assert.deepStrictEqual(standing(page), VIEW_WITH_PICTURES);
    assert.strictEqual(artifacts(page), line);
    assert.ok(isOpen(line));
    const both = [login, 'screenshot' + DOT + 'home.png'];
    assert.deepStrictEqual(captions(page), both);

    // Another tab shows no task: no view, no line.
    api.createNewTab();
    const second = api.getActiveTabId();
    assert.strictEqual(win.document.querySelector('.compact-artifacts'), null);
    assert.strictEqual(body.childElementCount, 0);
    // Its own task has the line once it has made a picture, folded,
    // though the first tab's is open; it lists that task's pictures
    // alone, whatever the first tab's task makes meanwhile.
    startTask(page, second);
    assert.deepStrictEqual(standing(page), VIEW);
    makes(page, {name: 'screenshot', description: 'Another page'}, [png('/w/other.png')], second);
    assert.deepStrictEqual(standing(page), VIEW_WITH_PICTURES);
    assert.ok(!isOpen(artifacts(page)));
    makes(page, {name: 'screenshot', description: 'Off screen'}, [png('/w/off.png')], tabId);
    toggle(page, line);
    assert.deepStrictEqual(captions(page), ['Another page' + DOT + 'other.png']);
    toggle(page, line);
    // Back in the first tab the line is open, with the picture its
    // task made off screen; each tab keeps its own.
    api.switchToTab(tabId);
    assert.ok(isOpen(artifacts(page)));
    const three = both.concat(['Off screen' + DOT + 'off.png']);
    assert.deepStrictEqual(captions(page), three);
    api.switchToTab(second);
    assert.ok(!isOpen(artifacts(page)));
    assert.strictEqual(body.childElementCount, 0);
    api.switchToTab(tabId);
    assert.deepStrictEqual(captions(page), three);

    // A file shown in the place of the chat takes the view; a picture
    // made behind the file is listed when the chat is back.
    showFile(page);
    assert.strictEqual(win.document.querySelector('.compact-artifacts'), null);
    makes(page, {name: 'screenshot', description: 'Behind the file'}, [png('/w/behind.png')]);
    assert.strictEqual(win.document.querySelector('.compact-artifacts'), null);
    api.switchToTab(tabId);
    assert.ok(isOpen(artifacts(page)));
    assert.deepStrictEqual(
      captions(page),
      three.concat(['Behind the file' + DOT + 'behind.png']),
    );

    // A task that replaces the running one has made no picture: no
    // line.  Its first picture brings the line, folded: the reader
    // opened the one of another transcript.
    send(win, {type: 'setTaskText', text: 'another task', tabId});
    send(win, {type: 'clear', tabId, chat_id: 'chat-' + tabId});
    send(win, {type: 'prompt', text: 'another task', tabId});
    assert.deepStrictEqual(standing(page), VIEW);
    makes(page, {name: 'screenshot', description: 'A new page'}, [png('/w/new.png')]);
    assert.deepStrictEqual(standing(page), VIEW_WITH_PICTURES);
    assert.ok(!isOpen(artifacts(page)));
    toggle(page, line);
    const made = ['A new page' + DOT + 'new.png'];
    assert.deepStrictEqual(captions(page), made);
    // The task ends: the card goes, and the lines stay after the Task
    // Info line of the task that is over.  The Artifacts line is open
    // as the reader left it, over the picture the transcript keeps.
    finishTask(page);
    assert.deepStrictEqual(standing(page), OVER_WITH_PICTURES);
    assert.strictEqual(artifacts(page), line);
    assert.ok(isOpen(line));
    assert.deepStrictEqual(captions(page), made);
    assert.strictEqual(pictures(page).length, 1);
    assert.strictEqual(figures(page)[0]._source, pictures(page)[0]);
    // The mode has no say in the lines of a task that is over.
    click(win, page.btn);
    assert.deepStrictEqual(standing(page), OVER_WITH_PICTURES);
    assert.ok(isOpen(line));
    assert.deepStrictEqual(captions(page), made);
    // They go with the tab, and come back with it.  The task of the
    // second tab still runs: without the mode it has the Task Info
    // line alone.
    api.switchToTab(second);
    assert.deepStrictEqual(standing(page), ['#task-info']);
    assert.strictEqual(body.childElementCount, 0);
    api.switchToTab(tabId);
    assert.deepStrictEqual(standing(page), OVER_WITH_PICTURES);
    assert.ok(isOpen(line));
    assert.deepStrictEqual(captions(page), made);
    // A file shown in the place of the chat takes them off.
    showFile(page);
    assert.deepStrictEqual(standing(page), []);
    assert.strictEqual(win.document.querySelector('.compact-artifacts'), null);
    assert.strictEqual(body.childElementCount, 0);
    api.switchToTab(tabId);
    assert.deepStrictEqual(standing(page), OVER_WITH_PICTURES);
    assert.deepStrictEqual(captions(page), made);
  });

  test('a transcript sent again for the task on screen has the lines as the reader left them', () => {
    const page = makeLinePage({stored: 'on'});
    const {win} = page;
    const login = 'The login page' + DOT + 'login.png';
    startTask(page);
    names(page, 't1');
    makes(page, {name: 'screenshot', description: 'The login page'}, [
      png('/w/shots/login.png'),
    ]);
    tool(page, 1);
    toggle(page, taskInfo(page));
    toggle(page, artifacts(page));
    assert.deepStrictEqual(captions(page), [login]);
    // The task comes again, whole: the lines the reader opened are
    // open, the one they left folded is folded, and the Artifacts
    // line shows the picture of the transcript that came.
    sentAgain(page, 't1');
    assert.deepStrictEqual(standing(page), VIEW_WITH_PICTURES);
    assert.ok(isOpen(taskInfo(page)));
    assert.ok(isOpen(artifacts(page)));
    assert.ok(!isOpen(timeline(page)));
    assert.deepStrictEqual(captions(page), [login]);
    assert.strictEqual(figures(page)[0]._source, pictures(page)[0]);
    // A line the reader folded comes back folded.
    toggle(page, taskInfo(page));
    sentAgain(page, 't1');
    assert.ok(!isOpen(taskInfo(page)));
    assert.ok(isOpen(artifacts(page)));
    // Without the mode the open Task Info line tells the task's
    // progress: it is open in the transcript that comes, and the
    // progress stays asked for.  The Artifacts line, away meanwhile,
    // is open when the mode is on again.
    toggle(page, taskInfo(page));
    click(win, page.btn);
    sentAgain(page, 't1');
    assert.deepStrictEqual(standing(page), ['#task-info']);
    assert.ok(isOpen(taskInfo(page)));
    const asked = pollCount(page);
    advance(page, POLL_MS);
    assert.strictEqual(pollCount(page), asked + 1);
    click(win, page.btn);
    assert.deepStrictEqual(standing(page), VIEW_WITH_PICTURES);
    assert.ok(isOpen(taskInfo(page)));
    assert.ok(isOpen(artifacts(page)));
    assert.deepStrictEqual(captions(page), [login]);
    // The transcript of another task has its lines folded, whatever
    // the reader did with those of the one before it.
    sentAgain(page, 't2');
    assert.deepStrictEqual(standing(page), VIEW_WITH_PICTURES);
    assert.ok(!isOpen(taskInfo(page)));
    assert.ok(!isOpen(artifacts(page)));
    // A task that is over keeps its lines as the reader left them
    // when the daemon sends it again (the page joined it anew).
    finishTask(page);
    assert.deepStrictEqual(standing(page), OVER_WITH_PICTURES);
    toggle(page, taskInfo(page));
    toggle(page, artifacts(page));
    const result = [{type: 'result', summary: '<p>done</p>', success: true}];
    sentAgain(page, 't2', result);
    assert.deepStrictEqual(standing(page), OVER_WITH_PICTURES);
    assert.ok(isOpen(taskInfo(page)));
    assert.ok(isOpen(artifacts(page)));
    assert.ok(!isOpen(timeline(page)));
    assert.deepStrictEqual(captions(page), [login]);
    assert.strictEqual(figures(page)[0]._source, pictures(page)[0]);
    sentAgain(page, 't1', result);
    assert.deepStrictEqual(standing(page), OVER_WITH_PICTURES);
    assert.ok(!isOpen(taskInfo(page)));
    assert.ok(!isOpen(artifacts(page)));
  });

  test('the Artifacts line of a task that was over when its chat was opened has the daemon send the pictures', () => {
    const page = makeLinePage();
    const {tabId} = page;
    const login = 'The login page' + DOT + 'login.png';
    // The transcript came without the events of the task: its
    // Trajectory panel is empty, and the daemon says that one of the
    // panels it holds shows a picture.  The line stands for it.
    replayOldTask(page, 1);
    const panel = trajectory(page);
    assert.ok(panel.classList.contains('lazy-unloaded'), 'setup: the daemon holds the events');
    assert.strictEqual(pictures(page).length, 0, 'setup: no picture on the page');
    assert.deepStrictEqual(standing(page), OVER_WITH_PICTURES);
    const line = artifacts(page);
    const body = line.lastElementChild;
    assert.ok(!isOpen(line));
    assert.strictEqual(body.dataset.note, undefined);
    assert.deepStrictEqual(eventAsks(page), [], 'folded, the line asks for nothing');

    // Opened, it asks for the events of the panel and says that they
    // are on their way.  The panel stays folded.
    toggle(page, line);
    const [first] = eventAsks(page);
    assert.deepStrictEqual(eventAsks(page), [
      {type: 'getTaskEvents', taskId: 'old-1', tabId, token: first.token, upto: 7},
    ]);
    assert.strictEqual(body.dataset.note, 'Loading…');
    assert.strictEqual(body.childElementCount, 0);
    assert.ok(panel.classList.contains('collapsed'));
    // Folded, it says nothing; opened while the answer is on its way,
    // it asks no second time.
    toggle(page, line);
    assert.strictEqual(body.dataset.note, undefined);
    toggle(page, line);
    assert.strictEqual(body.dataset.note, 'Loading…');
    assert.strictEqual(eventAsks(page).length, 1);

    // The daemon could not read them: the line says why, and stays.
    eventsArrive(page, first, {error: 'The task is gone.'});
    assert.strictEqual(body.dataset.note, 'The task is gone.');
    assert.deepStrictEqual(standing(page), OVER_WITH_PICTURES);
    assert.strictEqual(eventAsks(page).length, 1);
    // Folded and opened again, it asks again.
    toggle(page, line);
    toggle(page, line);
    assert.strictEqual(eventAsks(page).length, 2);
    assert.strictEqual(body.dataset.note, 'Loading…');
    // The events are in: the line shows the picture of the panel,
    // which is folded as it was, and says nothing more.
    eventsArrive(page, eventAsks(page)[1], {events: oldTaskEvents(1)});
    assert.ok(!panel.classList.contains('lazy-unloaded'));
    assert.ok(panel.classList.contains('collapsed'));
    assert.strictEqual(body.dataset.note, undefined);
    assert.deepStrictEqual(captions(page), [login]);
    assert.strictEqual(figures(page)[0]._source, pictures(page)[0]);
    // From here on the line reads the page, as that of any task.
    toggle(page, line);
    toggle(page, line);
    assert.deepStrictEqual(captions(page), [login]);
    assert.strictEqual(eventAsks(page).length, 2);

    // A reader who opens the Trajectory panel has the events sent as
    // well: the line, folded meanwhile, opens to the pictures and
    // asks for nothing.
    const read = makeLinePage();
    replayOldTask(read, 2);
    click(read.win, trajectory(read).querySelector(':scope > .collapse-header'));
    eventsArrive(read, eventAsks(read)[0], {events: oldTaskEvents(2)});
    assert.deepStrictEqual(standing(read), OVER_WITH_PICTURES);
    assert.ok(!isOpen(artifacts(read)));
    toggle(read, artifacts(read));
    assert.deepStrictEqual(captions(read), [login, login]);
    assert.strictEqual(eventAsks(read).length, 1);

    // A task that made no picture has no Artifacts line, before its
    // events are on the page and after.
    const bare = makeLinePage();
    replayOldTask(bare, 0);
    assert.deepStrictEqual(standing(bare), OVER);
    click(bare.win, trajectory(bare).querySelector(':scope > .collapse-header'));
    eventsArrive(bare, eventAsks(bare)[0], {events: oldTaskEvents(0)});
    assert.deepStrictEqual(standing(bare), OVER);
  });

  test('a step that made a picture stays on the page behind the Trajectory line, for the Artifacts line', () => {
    const page = makeLinePage({stored: 'on'});
    const {win, tabId} = page;
    loadMainCss(win);
    const login = 'The login page' + DOT + 'login.png';
    startTask(page);
    names(page, 't1');
    makes(page, {name: 'screenshot', description: 'The login page'}, [
      png('/w/shots/login.png'),
    ]);
    tool(page, 1);
    tool(page, 2);
    tool(page, 3);
    // What the Trajectory line stands for has left the page: the
    // prompt and the calls that read a file.  The call that took the
    // screenshot is whole, out of sight like them (the last call is
    // whole too: its result may still come).
    assert.strictEqual(shape(page)[1], 'Trajectory 6 events');
    assert.deepStrictEqual(steps(page), ['gone', 'gone', 'screenshot', 'gone', 'gone', 'Read']);
    const shot = pictures(page)[0];
    assert.ok(!isDisplayed(win, shot.closest('.tc')), 'folded away with the other steps');
    toggle(page, artifacts(page));
    assert.deepStrictEqual(captions(page), [login]);
    assert.strictEqual(figures(page)[0]._source, shot);
    // A `summary` call folds the steps before it and leaves the ones
    // with a picture out: both pictures stay, in the order made.
    makes(page, {name: 'screenshot', description: 'The home page'}, [
      png('/w/shots/home.png'),
    ]);
    tool(page, 4);
    send(win, {type: 'tool_call', name: 'summary', description: 'Two pictures.', tabId});
    send(win, {type: 'tool_result', name: 'summary', content: 'ok', tabId});
    tool(page, 5);
    tool(page, 6);
    assert.deepStrictEqual(steps(page), ['gone', 'screenshot', 'screenshot', 'gone', 'Read']);
    assert.deepStrictEqual(captions(page), [login, 'The home page' + DOT + 'home.png']);
    assert.strictEqual(figures(page)[0]._source, shot, 'the same picture as before the call');
    assert.ok(pictures(page).every(img => !isDisplayed(win, img.closest('.tc'))));
  });

  test('Save chat copies the steps with their pictures and no line of the chat; the lines stay as they were', () => {
    const page = makeLinePage({stored: 'on'});
    const {win} = page;
    const login = 'The login page' + DOT + 'login.png';
    startTask(page);
    names(page, 't1');
    makes(page, {name: 'screenshot', description: 'The login page'}, [
      png('/w/shots/login.png'),
    ]);
    tool(page, 1);
    toggle(page, taskInfo(page));
    toggle(page, artifacts(page));
    const copy = savesChat(page, 't1');
    // The step that took the screenshot is in the copy with its
    // picture; the lines of the chat are the page's own.
    assert.ok(['named.txt', 'f1.txt', 'login.png'].every(name => copy.html.includes(name)));
    assert.ok(copy.html.includes('src="data:image/png;base64,' + PNG_B64 + '"'));
    assert.deepStrictEqual(
      copy.html.match(/chat-line|id="task-info"|compact-[a-z]+|data-gone/g),
      null,
    );
    // On screen the lines are as the reader left them.
    assert.deepStrictEqual(standing(page), VIEW_WITH_PICTURES);
    assert.ok(isOpen(taskInfo(page)));
    assert.ok(isOpen(artifacts(page)));
    assert.ok(!isOpen(timeline(page)));
    assert.deepStrictEqual(captions(page), [login]);

    // The lines of a task that is over are the page's own as well:
    // the copy of its transcript has none of them, and they stay.
    finishTask(page);
    assert.deepStrictEqual(standing(page), OVER_WITH_PICTURES);
    const over = savesChat(page, 't1', [{type: 'result', summary: '<p>done</p>', success: true}]);
    assert.notStrictEqual(over, copy);
    assert.ok(over.html.includes('login.png'));
    assert.ok(over.html.includes('src="data:image/png;base64,' + PNG_B64 + '"'));
    assert.deepStrictEqual(
      over.html.match(/chat-line|id="task-info"|compact-[a-z]+|data-gone/g),
      null,
    );
    assert.deepStrictEqual(standing(page), OVER_WITH_PICTURES);
    assert.ok(isOpen(artifacts(page)));
    assert.deepStrictEqual(captions(page), [login]);
  });

  test('the pictures of a message and those of another task of the thread are no artifacts', () => {
    const page = makeLinePage({stored: 'on'});
    const {win, tabId} = page;
    startTask(page);
    // The picture the task was sent with, one typed into the running
    // task, and the screenshot of an earlier task of the thread, read
    // back to above the task on screen.
    send(win, {type: 'attachments', images: [png('sent.png')], files: [], tabId});
    send(win, {
      type: 'prompt',
      steer: true,
      text: 'look at this',
      promptIds: ['p-1'],
      images: [png('typed.png')],
      tabId,
    });
    const older = spliceOlderTask(page);
    assert.strictEqual(page.O.querySelectorAll('.sent-files .tr-img').length, 2, 'setup');
    assert.strictEqual(older.querySelectorAll('.tr-images .tr-img').length, 1, 'setup');
    assert.deepStrictEqual(standing(page), VIEW);
    assert.strictEqual(win.document.querySelector('.compact-artifacts'), null);
    // The first picture a tool call of the task makes brings the
    // line, which lists that picture alone.
    makes(page, {name: 'screenshot', description: 'The login page'}, [
      png('/w/shots/login.png'),
    ]);
    assert.deepStrictEqual(standing(page), VIEW_WITH_PICTURES);
    toggle(page, artifacts(page));
    assert.deepStrictEqual(captions(page), ['The login page' + DOT + 'login.png']);
  });

  test('a replayed picture not fetched yet is fetched for its copy when the copy comes into view', () => {
    const page = pageWithObserver({stored: 'on'});
    const {tabId} = page;
    replayRunningTask(page);
    const source = pictures(page)[0];
    assert.strictEqual(source.getAttribute('src'), null, 'setup: the replay left the picture out');
    assert.ok(page.observer.targets.has(source), 'setup: fetched when it comes into view');
    // The view of a task opened from its events has the line, folded.
    assert.deepStrictEqual(standing(page), VIEW_WITH_PICTURES);
    const line = artifacts(page);
    assert.ok(!isOpen(line));
    // Opened, it shows a copy that waits to come into view, as the
    // transcript's picture does.
    toggle(page, line);
    assert.deepStrictEqual(captions(page), ['The login page' + DOT + 'login.png']);
    const copy = figures(page)[0].firstElementChild;
    assert.strictEqual(copy.getAttribute('src'), null);
    assert.strictEqual(copy.alt, 'login.png');
    assert.ok(page.observer.targets.has(copy));
    assert.strictEqual(pictureAsks(page).length, 0);
    // In view, it is asked for: the picture of that task, as the tab's
    // machine has it.
    page.comesIntoView(copy);
    assert.strictEqual(pictureAsks(page).length, 1);
    const ask = pictureAsks(page)[0];
    assert.deepStrictEqual(
      {taskId: ask.taskId, index: ask.index, tabId: ask.tabId},
      {taskId: 'running-1', index: 0, tabId},
    );
    assert.ok(!page.observer.targets.has(copy));
    pictureArrives(page, ask);
    assert.ok(copy.src.startsWith('data:image/png;base64,'));
    assert.strictEqual(source.getAttribute('src'), null, 'the copy alone was fetched');
    // A line folded and opened shows a new copy, which waits again.
    toggle(page, line);
    toggle(page, line);
    const again = figures(page)[0].firstElementChild;
    assert.notStrictEqual(again, copy);
    assert.ok(page.observer.targets.has(again));
    // Folded before the copy came into view, the line lets it go: it
    // is watched no more, and a sighting the browser had queued asks
    // for nothing.
    toggle(page, line);
    assert.ok(!page.observer.targets.has(again));
    page.comesIntoView(again);
    assert.strictEqual(pictureAsks(page).length, 1);
    // Once the transcript's picture is fetched, a copy shows it at once.
    page.comesIntoView(source);
    assert.strictEqual(pictureAsks(page).length, 2);
    pictureArrives(page, pictureAsks(page)[1]);
    toggle(page, line);
    const shown = figures(page)[0].firstElementChild;
    assert.strictEqual(shown.src, source.src);
    assert.ok(shown.src.startsWith('data:image/png;base64,'));
    assert.ok(!page.observer.targets.has(shown));
    assert.strictEqual(pictureAsks(page).length, 2);

    // A browser that cannot tell what is in view asks for a copy as
    // the line shows it.
    const old = makeLinePage({stored: 'on'});
    replayRunningTask(old);
    assert.strictEqual(pictureAsks(old).length, 1, 'setup: the picture of the transcript');
    toggle(old, artifacts(old));
    assert.strictEqual(pictureAsks(old).length, 2);
    pictureArrives(old, pictureAsks(old)[1]);
    assert.ok(figures(old)[0].firstElementChild.src.startsWith('data:image/png;base64,'));
    assert.strictEqual(pictures(old)[0].getAttribute('src'), null);
  });

  test('a copy the line lets go while its picture is on its way is asked for no more', () => {
    const page = pageWithObserver({stored: 'on'});
    replayRunningTask(page);
    const line = artifacts(page);
    toggle(page, line);
    const copy = figures(page)[0].firstElementChild;
    page.comesIntoView(copy);
    assert.strictEqual(pictureAsks(page).length, 1, 'setup: the copy is asked for');
    // The line folds before the daemon answers, and the connection
    // drops: a picture still awaited is watched again, to be asked
    // for anew once it is in view.  The copy is gone: nothing watches
    // it.
    toggle(page, line);
    send(page.win, {type: 'daemonStatus', connected: false, reconnecting: true});
    assert.ok(!page.observer.targets.has(copy));

    // A browser that cannot tell what is in view asks anew at once:
    // for the picture of the transcript, not for the copy that is gone.
    const old = makeLinePage({stored: 'on'});
    replayRunningTask(old);
    toggle(old, artifacts(old));
    toggle(old, artifacts(old));
    assert.strictEqual(pictureAsks(old).length, 2, 'setup: the picture and its copy');
    send(old.win, {type: 'daemonStatus', connected: false, reconnecting: true});
    assert.strictEqual(pictureAsks(old).length, 3);
  });

  test('the line under a picture that could not be fetched still names its file', () => {
    const page = pageWithObserver({stored: 'on'});
    replayRunningTask(page);
    const source = pictures(page)[0];
    page.comesIntoView(source);
    // The daemon has no such picture.
    send(page.win, {type: 'replayImage', token: pictureAsks(page)[0].token});
    assert.ok(source.classList.contains('inline-img-missing'), 'setup: it cannot be shown');
    toggle(page, artifacts(page));
    assert.deepStrictEqual(captions(page), ['The login page' + DOT + 'login.png']);
  });

  await test("another task of the thread has a Task Info line of its own, which opens to that task's rows", async () => {
    const page = makeLinePage();
    const {win, tabId} = page;
    startTask(page);
    send(win, {
      type: 'task_settings',
      tabId,
      settings: {
        simple: true,
        model: 'test-model',
        max_budget: 5,
        work_dir: '/repo',
        chat_id: 'chat-0123456789',
        task_id: 'task-0123456789',
      },
    });
    send(win, {type: 'usage_info', tabId, total_tokens: 12345, cost_usd: 0.5, total_steps: 3});
    await flushMicrotasks();
    const own = taskInfo(page);
    toggle(page, own);
    const ownRows = infoRows(own);
    assert.strictEqual(ownRows.Model, 'test-model', 'setup');

    // An earlier task of the thread is read back to above the task
    // on screen: its line stands under its Trajectory panel, folded.
    const older = spliceOlderTask(page);
    const line = older.querySelector(':scope > .chat-line');
    assert.strictEqual(line.className, 'chat-line task-info collapsed');
    assert.strictEqual(line.id, '', 'the page has one #task-info');
    assert.strictEqual(line.previousElementSibling, older.querySelector(':scope > .trajectory'));
    assert.ok(line.nextElementSibling.classList.contains('rc'), 'its result follows');
    const hdr = line.firstElementChild;
    assert.strictEqual(hdr.textContent, 'Task Info');
    assert.strictEqual(hdr.getAttribute('role'), 'button');
    assert.strictEqual(hdr.tabIndex, 0);
    assert.strictEqual(
      win.document.getElementById(hdr.getAttribute('aria-controls')),
      line.lastElementChild,
      'its header names its own body',
    );
    assert.ok(!isOpen(line));
    assert.strictEqual(line.lastElementChild.childElementCount, 0);
    // Opened, it lists what that task used and how it was set.
    toggle(page, line);
    assert.ok(isOpen(line));
    assert.deepStrictEqual(infoRows(line), {
      Tokens: '999',
      Cost: '$9.99',
      Steps: '99',
      Time: '2m 0s',
      Machine: DASH,
      Workdir: '/old',
      'Max budget': '$2.00',
      User: 'ann@example.org',
      Date: DASH,
      Model: 'old-model',
      'Chat id': 'chat-012',
      'Task id': 'older-01',
      'Parent task': 'parent-0',
    });
    // Its ids are buttons: a click, Enter or Space puts the whole id
    // into the message box.
    const input = win.document.getElementById('task-input');
    const ids = Array.from(line.querySelectorAll('.meta-value[role="button"]'));
    assert.deepStrictEqual(
      ids.map(el => [el.textContent, el.dataset.insertId, el.tabIndex]),
      [
        ['chat-012', 'chat-0123456789', 0],
        ['older-01', 'older-0123456789', 0],
        ['parent-0', 'parent-0123456789', 0],
      ],
    );
    click(win, ids[1]);
    assert.strictEqual(input.value, 'older-0123456789');
    input.value = '';
    press(page, ids[0], 'Enter');
    assert.strictEqual(input.value, 'chat-0123456789');
    input.value = '';
    press(page, ids[2], ' ');
    assert.strictEqual(input.value, 'parent-0123456789');
    input.value = '';
    // The rows of the tab's own task are its own, as they were.
    assert.deepStrictEqual(infoRows(own), ownRows);
    assert.ok(isOpen(own));
    // Folded and opened again, by the keyboard as well, the line
    // shows the list it wrote when it first opened.
    const list = line.querySelector('.meta-list');
    press(page, hdr, 'Enter');
    assert.ok(!isOpen(line));
    press(page, hdr, ' ');
    assert.ok(isOpen(line));
    assert.strictEqual(line.querySelector('.meta-list'), list);
    assert.strictEqual(line.querySelectorAll('.meta-list').length, 1);

    // A task of which the daemon tells no more than its text has its
    // line after that text, with nothing known: no id to insert.
    send(win, {
      type: 'adjacent_task_events',
      tabId,
      direction: 'prev',
      task: 'oldest task',
      events: [],
    });
    const oldest = page.O.querySelector(':scope > .adjacent-task');
    assert.notStrictEqual(oldest, older, 'setup: above the older task');
    const bare = oldest.querySelector(':scope > .chat-line');
    assert.strictEqual(bare.previousElementSibling, oldest.querySelector(':scope > .task-panel'));
    toggle(page, bare);
    assert.deepStrictEqual(infoRows(bare), {
      Tokens: DASH,
      Cost: DASH,
      Steps: DASH,
      Time: DASH,
      Machine: DASH,
      Workdir: DASH,
      'Max budget': DASH,
      Date: DASH,
      Model: DASH,
      'Chat id': DASH,
      'Task id': DASH,
    });
    assert.strictEqual(bare.querySelector('[role="button"]:not(.collapse-header)'), null);
    assert.strictEqual(win.document.querySelectorAll('#task-info').length, 1);
    assert.deepStrictEqual(infoRows(own), ownRows);
  });

  test('what a line shows or takes away leaves a running chat at its end, and a reader where they are', () => {
    const page = makeLinePage({stored: 'on'});
    const {win} = page;
    const geo = {sh: 3000, ch: 500};
    fakeGeometry(page.O, geo);
    startTask(page);
    makes(page, {name: 'screenshot', description: 'The login page'}, [
      png('/w/shots/login.png'),
    ]);
    userScroll(page, bottom(geo));
    // The chat of a running task follows its end, which a line that
    // opens moves, and so does a copy shown in full.
    geo.sh += 300;
    toggle(page, taskInfo(page));
    assert.strictEqual(page.O.scrollTop, bottom(geo));
    geo.sh += 300;
    toggle(page, artifacts(page));
    assert.strictEqual(page.O.scrollTop, bottom(geo));
    geo.sh += 300;
    click(win, figures(page)[0].firstElementChild);
    assert.strictEqual(page.O.scrollTop, bottom(geo));
    // A reader who scrolled up stays there.
    userScroll(page, 1000);
    geo.sh += 300;
    click(win, figures(page)[0].firstElementChild);
    toggle(page, artifacts(page));
    toggle(page, taskInfo(page));
    assert.strictEqual(page.O.scrollTop, 1000);
    // An idle chat does not follow its end: the line that opens under
    // the reader's eyes leaves them where they are.
    finishTask(page);
    userScroll(page, bottom(geo));
    const place = page.O.scrollTop;
    geo.sh += 300;
    toggle(page, taskInfo(page));
    assert.ok(isOpen(taskInfo(page)));
    assert.strictEqual(page.O.scrollTop, place);
  });

  report('chatLines');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});

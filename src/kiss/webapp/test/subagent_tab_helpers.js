// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
'use strict';

// DOM helpers shared by the run_parallel / run_agent sub-agent tab suites
// (page built by simplify2_harness.makePage, or by any bootstrap that
// evals media/main.js into chat.html).

const assert = require('assert');
const {send, ofType, readyTabId} = require('./simplify2_harness');

/** Every sub-agent tab rendered in the tab bar, in DOM order. */
function subagentTabEls(win) {
  return Array.from(
    win.document.querySelectorAll('#tab-list .chat-tab.subagent-tab'),
  );
}

/** The first tool-call panel whose header names *toolName*, or null. */
function toolPanel(win, toolName) {
  const headers = win.document.querySelectorAll('#output .ev.tc .tc-h');
  for (const h of headers) {
    const txt = h.textContent.replace(/^[^A-Za-z]+/, '').trim();
    if (txt.startsWith(toolName)) return h.closest('.ev.tc');
  }
  return null;
}

/** Click *panel*'s header chevron (collapse or expand it). */
function togglePanel(win, panel) {
  panel
    .querySelector('.tc-h')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
}

/**
 * The daemon reports every sub-agent in *tabIds* finished: the one way
 * a sub-agent's tab closes (it has no close control).
 */
function finishFanOut(win, tabIds) {
  for (const id of tabIds) send(win, {type: 'subagentDone', tab_id: id});
}

/**
 * What the daemon says of finished children when it replays their
 * parent: one `subagentDone` per task, naming the task and the tab id
 * `tabIdFor(taskId, i)` gives (a stable id, or the id the fan-out
 * opened).
 */
function announceFinished(win, taskIds, tabIdFor) {
  taskIds.forEach((taskId, i) =>
    send(win, {
      type: 'subagentDone',
      tab_id: tabIdFor(taskId, i),
      task_id: taskId,
    }),
  );
}

/** The tab ids of the sub-agent tabs in the strip, in strip order. */
function openSubTabIds(win) {
  return subagentTabEls(win).map(el => el.dataset.tabId);
}

/**
 * Play daemon frame *msg* on *page*: `send`, then (for a transport
 * client from `transport_page_helpers.makeWebappClient`) `drain()`, so
 * the frames the message provoked are in `posted` for the caller.
 */
function deliver(page, msg) {
  send(page.win, msg);
  if (page.drain) page.drain();
}

/**
 * Boot a parent task that spawns *n* sub-agents through run_parallel on
 * *page* (`{win, posted}` from any chat.html builder, or a transport
 * client, whose frames are drained for you), exactly the way
 * the backend drives the page: `status running`, the run_parallel
 * `tool_call`, then `new_tab` + `openSubagentTab` per sub-agent.
 *
 * @param {{replay?: boolean}} [opts] `replay` follows every
 *   `openSubagentTab` with the child's (empty) `task_events` transcript,
 *   the way the daemon does, which binds the tab to its task id.
 * @returns {{win: object, posted: Array<object>, parentId: string,
 *   panel: Element, taskIds: Array<string>, subTabIds: Array<string>}}
 */
function bootParallelRun(n, page, opts) {
  const {win, posted} = page;
  const replay = !!(opts && opts.replay);
  if (page.drain) page.drain();
  const parentId = readyTabId(posted);

  deliver(page, {
    type: 'status',
    running: true,
    tabId: parentId,
    startTs: Date.now(),
  });
  const taskNames = [];
  for (let i = 0; i < n; i++) taskNames.push('sub ' + (i + 1));
  deliver(page, {
    type: 'tool_call',
    name: 'run_parallel',
    tabId: parentId,
    extras: {tasks: JSON.stringify(taskNames)},
  });
  const panel = toolPanel(win, 'run_parallel');
  assert.ok(panel, 'run_parallel tool_call must render a .ev.tc panel');

  const taskIds = [];
  const subTabIds = [];
  for (let i = 0; i < n; i++) {
    const taskId = 'sub-task-' + (i + 1);
    taskIds.push(taskId);
    const tabId = spawnSubagent(page, parentId, taskId, 'sub ' + (i + 1), i);
    subTabIds.push(tabId);
    if (replay) {
      deliver(page, {
        type: 'task_events',
        tabId,
        task: 'sub ' + (i + 1),
        task_id: taskId,
        events: [],
      });
    }
  }
  assert.strictEqual(
    subagentTabEls(win).length,
    n,
    'each spawned sub-agent must get its own tab',
  );
  assert.strictEqual(
    activeTabId(win),
    parentId,
    'precondition: spawning sub-agents must leave the user on the parent',
  );
  return {win, posted, parentId, panel, taskIds, subTabIds};
}

// A successful Write tool_result body, exactly as json_printer.py emits it.
function writeSuccess(filePath, content) {
  return (
    'Successfully wrote ' +
    String(content || '').length +
    ' characters to ' +
    filePath
  );
}

/** A sub-agent writes its report: the Write tool_call and its result. */
function writeReport(win, filePath, content, extra) {
  send(
    win,
    Object.assign(
      {type: 'tool_call', name: 'Write', path: filePath, content: content},
      extra || {},
    ),
  );
  send(
    win,
    Object.assign(
      {
        type: 'tool_result',
        content: writeSuccess(filePath, content),
        is_error: false,
        tool_name: 'Write',
        path: filePath,
      },
      extra || {},
    ),
  );
}

/** The requests the page posted for finished tasks' reports, in order. */
function reportRequests(posted) {
  return ofType(posted, 'openFile').filter(m =>
    String(m.token).startsWith('report:'),
  );
}

/**
 * Play the daemon for report request *req*: its `fileContent` reply,
 * echoing the request's token and tab.
 *
 * @param {object} win The page window.
 * @param {object} req A request of `reportRequests`.
 * @param {string} [content] The file's text as read from disk; none
 *   for a reply that carries no text (an `error`).
 * @param {object} [extra] Reply fields to add or replace: `path`, where
 *   the daemon found the file (default: the request's path, resolved in
 *   its folder, `/ws` when it names none), `error`, `machine`.
 */
function answerReport(win, req, content, extra) {
  const dir = /^[\\/]/.test(req.path) ? '' : (req.workDir || '/ws') + '/';
  const reply = {type: 'fileContent', token: req.token, tabId: req.tabId};
  reply.path = dir + req.path;
  if (typeof content === 'string') {
    Object.assign(reply, {content, version: '1:' + content.length});
  }
  Object.assign(reply, extra);
  reply.name = reply.path.split(/[\\/]/).pop();
  send(win, reply);
}

/** Every open content tab (file, report) of the tab registry. */
function contentTabs(win) {
  return win._testApi.openTabs().filter(t => t.isContentTab);
}

/** The open content tab whose title contains *name*, or undefined. */
function contentTabFor(win, name) {
  return contentTabs(win).find(t => t.title.indexOf(name) >= 0);
}

/** The content tabs the tab strip lists (the file screen only). */
function stripContentTabEls(win) {
  return Array.from(
    win.document.querySelectorAll('#tab-list .chat-tab.content-tab'),
  );
}

/** The tab id of the active entry of the tab strip, or null. */
function stripActive(win) {
  const el = win.document.querySelector('#tab-list .chat-tab.active');
  return el ? el.dataset.tabId : null;
}

/** Whether the tab strip (`#tab-bar`) is on view. */
function stripShown(win) {
  return win.document.getElementById('tab-bar').style.display !== 'none';
}

/** The tab-bar element of tab *tabId*, or null. */
function tabEl(win, tabId) {
  return win.document.querySelector(
    '#tab-list .chat-tab[data-tab-id=' + JSON.stringify(tabId) + ']',
  );
}

/** Every rendered report iframe of the content tab area. */
function reportFrames(win) {
  return Array.from(
    win.document.querySelectorAll(
      '#content-tab-area .content-tab-view iframe.content-html-frame',
    ),
  );
}

/** The srcdoc of the one report iframe on view (asserts there is one). */
function visibleSrcdoc(win) {
  const frames = reportFrames(win).filter(
    f => f.closest('.content-tab-view').style.display !== 'none',
  );
  assert.strictEqual(frames.length, 1, 'expected exactly one visible frame');
  return frames[0].getAttribute('srcdoc') || '';
}

/** The id of the tab on view. */
function activeTabId(win) {
  return win._testApi.getActiveTabId();
}

/** Whether the chat (`#output`) is the surface on screen. */
function chatSurfaceVisible(win) {
  const out = win.document.getElementById('output');
  return !!out && out.style.display !== 'none';
}

/** One finger's touch event of *type* on *target* at x (y is 100). */
function touch(win, type, target, x) {
  const at = [{clientX: x, clientY: 100}];
  const lifted = type === 'touchend' || type === 'touchcancel';
  const e = new win.Event(type, {bubbles: true, cancelable: true});
  Object.defineProperty(e, 'touches', {value: lifted ? [] : at});
  Object.defineProperty(e, 'changedTouches', {value: at});
  target.dispatchEvent(e);
}

/**
 * A fast one-finger drag across *target* from x = *from* to x = *to*;
 * *during* runs before the finger lifts.  The page's clock stands still
 * for the gesture: mobileSwipe.js times a touch with `Date.now`, and a
 * stalled run between two events would turn the drag into a slow one.
 */
function swipe(win, target, from, to, during) {
  const running = win.Date.now;
  const at = running.call(win.Date);
  win.Date.now = () => at;
  try {
    touch(win, 'touchstart', target, from);
    touch(win, 'touchmove', target, to);
    if (during) during();
    touch(win, 'touchend', target, to);
  } finally {
    win.Date.now = running;
  }
}

/** The user swipes left on the chat: the file screen comes on view. */
function swipeLeftToFileScreen(win) {
  swipe(win, win.document.getElementById('output'), 300, 100);
}

/**
 * Spawn one sub-agent the way the daemon does: `new_tab` for `taskId`
 * under `parentId`, which must make the page post a `resumeSession`
 * for that task, then `openSubagentTab` on the tab the page chose.
 *
 * @param {object} page `{win, posted}` (a harness page or a transport
 *   client, whose frames are drained into `posted` after each message).
 * @param {string} parentId The parent tab id.
 * @param {string} taskId The sub-agent's task id.
 * @param {string} desc The tab's description.
 * @param {number} idx The child's index in its fan-out.
 * @param {object} [opts] `extra` adds fields to the `openSubagentTab`
 *   frame.
 * @returns {string} The sub-agent's tab id.
 */
function spawnSubagent(page, parentId, taskId, desc, idx, opts) {
  const {win, posted} = page;
  const extra = (opts && opts.extra) || {};
  const before = posted.length;
  deliver(page, {
    type: 'new_tab',
    task_id: taskId,
    parent_tab_id: parentId,
    taskId: '',
  });
  const resume = posted
    .slice(before)
    .find(m => m.type === 'resumeSession' && m.taskId === taskId);
  assert.ok(
    resume,
    'new_tab for ' +
      taskId +
      ' under parent ' +
      parentId +
      ' must make the page post resumeSession (a tab must open for ' +
      'EVERY sub-agent)',
  );
  deliver(
    page,
    Object.assign(
      {
        type: 'openSubagentTab',
        tab_id: resume.tabId,
        parent_tab_id: parentId,
        description: desc,
        task_id: taskId,
        taskIndex: idx,
      },
      extra,
    ),
  );
  assert.ok(
    subagentTabEls(win).some(el => el.dataset.tabId === resume.tabId),
    'sub-agent ' + taskId + ' must get its own OPEN tab',
  );
  return resume.tabId;
}

/** Announce the running child t1 under a new tab id in a retag scenario. */
function announceRetaggedSubagent(win, parentId, tabId) {
  send(win, {
    type: 'openSubagentTab',
    tab_id: tabId,
    parent_tab_id: parentId,
    description: 'sub 1',
    task_id: 't1',
  });
}

/** Defer registered chats B and C until a close-action test brings them on screen. */
function deferChatTranscripts(win) {
  for (const id of ['tab-b', 'tab-c']) {
    send(win, {type: 'status', running: false, tabId: id});
    send(win, {
      type: 'replay_deferred',
      tabId: id,
      chatId: id === 'tab-b' ? 'c-b' : 'c-c',
      taskId: '',
    });
  }
}

module.exports = {
  announceRetaggedSubagent,
  deferChatTranscripts,
  announceFinished,
  openSubTabIds,
  subagentTabEls,
  toolPanel,
  togglePanel,
  finishFanOut,
  bootParallelRun,
  writeSuccess,
  writeReport,
  reportRequests,
  answerReport,
  contentTabs,
  contentTabFor,
  stripContentTabEls,
  stripActive,
  stripShown,
  tabEl,
  reportFrames,
  visibleSrcdoc,
  activeTabId,
  chatSurfaceVisible,
  touch,
  swipe,
  swipeLeftToFileScreen,
  spawnSubagent,
};

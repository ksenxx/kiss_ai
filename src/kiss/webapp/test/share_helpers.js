// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
'use strict';

// Helpers shared by the share-page suites (shareChat, shareSubagents,
// shareThemeToggle): clicking the share button, answering the page's
// shareChatTasks request, and running media/share.js in the document
// _build_share_page (web_server.py) writes.

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {JSDOM} = require('jsdom');
const {
  MEDIA,
  send,
  lastMsg,
  click: clickIn,
  readyTabId,
} = require('./simplify2_harness');
const {trackWindow} = require('./workdir_helpers');

const SHARE_JS = fs.readFileSync(path.join(MEDIA, 'share.js'), 'utf8');

/** Dispatch a bubbling, cancelable click on `el`. */
function click(el) {
  clickIn(el.ownerDocument.defaultView, el);
}

/**
 * Click the share button, answer the page's shareChatTasks request with
 * `tasks` (plus the fields of `replyExtra`), and return the resulting
 * shareChat command (or undefined when none was sent).  Only the
 * messages this click produced count: on a page that already shared
 * once, an earlier export is never returned for a share that sent none.
 */
function shareWithTasks(wv, tasks, replyExtra) {
  const win = wv.win;
  const from = wv.posted.length;
  click(win.document.getElementById('share-btn'));
  const req = lastMsg(wv.posted.slice(from), 'shareChatTasks');
  assert.ok(req, 'clicking share must ask the daemon for the chat tasks');
  send(win, {
    type: 'share_tasks',
    tabId: req.tabId,
    chatId: req.chatId,
    tasks: tasks || [],
    truncated: false,
    ...(replyExtra || {}),
  });
  return lastMsg(wv.posted.slice(from), 'shareChat') || undefined;
}

/**
 * Load share.js into a fresh page whose #app holds `bodyHtml`, the
 * exact document shape _build_share_page writes.  The window is
 * tracked: workdir_helpers' closeWindows() closes it.
 */
function makeSharePage(bodyHtml) {
  const dom = new JSDOM(
    '<!DOCTYPE html><html><body><div id="app">' +
      bodyHtml +
      '</div></body></html>',
    {runScripts: 'dangerously', pretendToBeVisual: true},
  );
  const win = dom.window;
  win.scrollTo = function () {};
  win.eval(SHARE_JS + '\n//# sourceURL=share.js');
  trackWindow(win);
  return win;
}

/**
 * Drive one small task through the chat page *wv* so #task-panel and
 * #output hold real panels, then return the tab id.  Every event
 * carries *taskId* so the page adopts it as the on-screen task's id,
 * as the daemon's taskId-stamped stream does.
 */
function runSmallTask(wv, chatId, taskId) {
  const win = wv.win;
  const TAB = readyTabId(wv.posted);
  const now = Date.now();
  // The daemon's order: the prompt echo, then the 'clear' that opens
  // the transcript with the task panel, then the live stream.
  send(win, {type: 'setTaskText', text: 'list the files', tabId: TAB});
  send(win, {type: 'clear', chat_id: chatId, tabId: TAB});
  send(win, {type: 'status', running: true, tabId: TAB, startTs: now});
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'ls -la',
    description: 'List files',
    tabId: TAB,
    taskId,
    ts: now,
  });
  send(win, {
    type: 'tool_result',
    content: 'file-one.txt\nfile-two.txt',
    tool_name: 'Bash',
    tabId: TAB,
    taskId,
    ts: now,
  });
  return TAB;
}

module.exports = {
  click,
  shareWithTasks,
  makeSharePage,
  runSmallTask,
  SHARE_JS,
};

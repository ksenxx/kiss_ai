// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Shared readers of the file-path links main.js renders into #output
// (clickFilePath*.test.js, *FileLinks.test.js, worktree*Recheck.test.js):
// a verified path becomes a `[data-path]` link, an unverified one is
// demoted to a `[data-path-missing]` span.

'use strict';

const fs = require('fs');
const path = require('path');
const harness = require('./simplify2_harness');

/**
 * The verified file links in `#output` whose `data-path` is exactly `p`.
 *
 * @returns {Array<Element>} The matching link elements, in document order.
 */
function findLinks(win, p) {
  return Array.from(
    win.document.querySelectorAll('#output [data-path]'),
  ).filter(el => el.dataset.path === p);
}

/**
 * The demoted (not clickable) path spans in `#output` whose
 * `data-path-missing` is exactly `p`.
 *
 * @returns {Array<Element>} The matching span elements, in document order.
 */
function findMissing(win, p) {
  return Array.from(
    win.document.querySelectorAll('#output [data-path-missing]'),
  ).filter(el => el.getAttribute('data-path-missing') === p);
}

/**
 * A chat page whose working directory is `workDir` and whose launch
 * animation is over, so path checks go out at once.
 *
 * @returns {{win: Window, posted: Array<object>}} The harness page.
 */
function makeWorkDirPage(workDir) {
  const page = harness.makePage();
  harness.send(page.win, {
    type: 'configData',
    config: {work_dir: workDir},
    apiKeys: {},
  });
  page.win._testApi.endLaunch();
  return page;
}

/**
 * The page's pending file-link bookkeeping as `{spans, checks}`.  The
 * probe's object is built in the JSDOM realm; it is copied into this one
 * so deepStrictEqual compares values rather than prototypes.
 */
function pendingCounts(win) {
  const c = win._testApi.pendingFileLinkCounts();
  return {spans: c.spans, checks: c.checks};
}

/** Whether `p` is an existing file or directory on the real file system. */
function existsOnRealFs(p) {
  try {
    const st = fs.statSync(p);
    return st.isFile() || st.isDirectory();
  } catch {
    return false;
  }
}

/**
 * A `checkPaths` answerer (for `answerCheckPaths`) that resolves
 * relative paths (against the message's workDir, else `defaultDir`)
 * and consults the real file system, as the web server does.
 */
function checkPathsOnRealFs(defaultDir) {
  return function (msg) {
    const results = {};
    for (const p of msg.paths) {
      const abs = path.resolve(msg.workDir || defaultDir, p);
      results[p] = existsOnRealFs(abs);
    }
    return results;
  };
}

/**
 * The `checkPaths` commands the page posted, oldest first, each copied
 * into this realm as `{tabId, workDir, paths}` plus `machine` when the
 * command carries one (the page builds them in the JSDOM realm, whose
 * Arrays deepStrictEqual rejects).  `paths` keeps the page's order.
 */
function checkPathCommands(posted) {
  return posted
    .filter(m => m && m.type === 'checkPaths')
    .map(m => {
      const cmd = {
        tabId: m.tabId,
        workDir: m.workDir,
        paths: Array.from(m.paths || []),
      };
      if (m.machine !== undefined) cmd.machine = m.machine;
      return cmd;
    });
}

/**
 * Deliver a `tool_result` for `tabId` whose body mentions file paths:
 * the ordinary way a candidate span is born.
 */
function sendToolResult(win, tabId, content, workDir) {
  harness.send(win, {type: 'tool_result', content, tabId, workDir});
}

/**
 * Open a second chat tab and leave one unanswered path check in each
 * tab: `./src/a.py` in the first (brought back on screen) and
 * `./src/b.py` in the second (now in the background).
 *
 * @returns {{first: string, second: string}} The two tab ids.
 */
function twoTabsWithPendingLinks(win, workDir) {
  const {first, second} = harness.twoTabs(win);
  harness.clickTab(win, first);
  sendToolResult(win, first, 'visible ./src/a.py', workDir);
  sendToolResult(win, second, 'hidden ./src/b.py', workDir);
  return {first, second};
}

/**
 * A chat page whose Monaco editor is the harness stub.
 *
 * @param {Array<string>} [extraScripts] Further page scripts to load.
 * @returns {object} makePage's page plus `created`, the editors made.
 */
function pageWithMonaco(extraScripts) {
  let created;
  const page = harness.makePage({
    extraScripts,
    beforeScripts: win => {
      created = harness.stubMonaco(win);
    },
  });
  return Object.assign(page, {created});
}

/**
 * The daemon's fileContent reply to a link the user clicked in the chat
 * of *tabId* (so the chat is on screen when it lands); *extra* fields
 * override the reply's.
 */
function openFile(win, tabId, filePath, content, extra) {
  win._testApi.switchToTab(tabId);
  harness.send(win, {
    type: 'fileContent',
    path: filePath,
    name: filePath.split('/').pop(),
    tabId,
    content,
    version: '1:1',
    ...extra,
  });
}

module.exports = {
  pageWithMonaco,
  openFile,
  findLinks,
  findMissing,
  makeWorkDirPage,
  pendingCounts,
  existsOnRealFs,
  checkPathsOnRealFs,
  checkPathCommands,
  sendToolResult,
  twoTabsWithPendingLinks,
};

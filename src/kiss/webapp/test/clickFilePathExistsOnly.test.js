// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (jsdom page) tests of the checkPaths -> pathsExist -> click
// -> openFile chain in media/main.js: a path the agent mentions is
// clickable only once the daemon confirmed it exists.  The daemon end of
// the chain is src/kiss/tests/server/test_file_link_resolution.py.

'use strict';

const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const harness = require('./simplify2_harness');
const {send, click: clickEl, answerCheckPaths} = harness;
const {findLinks, checkPathsOnRealFs} = require('./file_link_helpers');

// The temp workspace (tmpDir, made just before the tests run) holds
// real.txt and no missing.txt.  Text names its files relative to it:
// os.tmpdir() may contain a space, which no bare path in text can, so
// absolute paths are exercised through the tool_call `path` argument,
// which takes any path.
const realFile = './real.txt';
const missingFile = './missing.txt';

/** The absolute path of `rel` inside the temp workspace. */
function inTmp(rel) {
  return path.join(tmpDir, rel);
}

/** Answer a `checkPaths` command against the real temp workspace. */
function answerOnRealFs(msg) {
  return checkPathsOnRealFs(tmpDir)(msg);
}

// makePage loads the real chat page (chat.html + api.js + main.js)
// in jsdom.  When autoReply is true, every posted `checkPaths` command is
// answered with a `pathsExist` reply computed against the REAL filesystem,
// exactly like the remote web server does.
function makePage(opts) {
  const autoReply = !opts || opts.autoReply !== false;
  return harness.makePage({
    beforeScripts: win => {
      if (autoReply) answerCheckPaths(win, answerOnRealFs);
    },
  });
}

function testExistingPathIsClickable() {
  const {win, posted} = makePage();
  send(win, {type: 'prompt', text: 'see ' + realFile + ' for details'});
  const links = findLinks(win, realFile);
  assert.strictEqual(links.length, 1, 'existing path must become clickable');
  assert.ok(
    links[0].classList.contains('kiss-filelink'),
    'verified link must carry the kiss-filelink class',
  );
  clickEl(win, links[0]);
  const opens = posted.filter(m => m.type === 'openFile');
  assert.strictEqual(opens.length, 1, 'click must post one openFile');
  assert.strictEqual(opens[0].path, realFile);
  assert.strictEqual(
    opens[0].line,
    undefined,
    'no line is sent when the path has no :line suffix',
  );
  win.close();
  console.log('  ok - existing path is clickable and opens');
}

// A long run of "+" beside a path is scanned once (path detection used
// to retry the run's first component at every "+", freezing the page),
// and a "+" inside a real path still links, as does a relative path
// right after a "+" the start of a path may not follow (":+").
function testPlusRunBesidePathIsLinear() {
  const {win} = makePage();
  const plusFile = './c++/a+b.txt';
  fs.mkdirSync(inTmp('c++'));
  fs.writeFileSync(inTmp(plusFile), '');
  const run = '+'.repeat(100000);
  // CPU time, not wall time: a loaded machine may deschedule this
  // process for seconds, while a quadratic scan burns CPU.
  const cpuUsage = process.threadCpuUsage || process.cpuUsage;
  const began = cpuUsage.call(process);
  send(win, {
    type: 'prompt',
    text:
      run +
      ' ' +
      realFile +
      ' ' +
      run +
      'x ' +
      plusFile +
      ' :' +
      run +
      'x Changes:+c++/a+b.txt',
  });
  const spent = cpuUsage.call(process, began);
  assert.ok(
    (spent.user + spent.system) / 1000 < 3000,
    'detected in linear time',
  );
  assert.strictEqual(findLinks(win, realFile).length, 1);
  assert.strictEqual(findLinks(win, plusFile).length, 1);
  assert.strictEqual(findLinks(win, 'c++/a+b.txt').length, 1);
  win.close();
  console.log('  ok - a run of + beside a path is scanned once');
}

function testMissingPathIsNotClickable() {
  const {win, posted} = makePage();
  send(win, {
    type: 'prompt',
    text: 'compare ' + realFile + ' with ' + missingFile + ' now',
  });
  assert.strictEqual(
    findLinks(win, realFile).length,
    1,
    'existing path must be clickable',
  );
  assert.strictEqual(
    findLinks(win, missingFile).length,
    0,
    'missing path must NOT be clickable (no [data-path])',
  );
  const missing = Array.from(
    win.document.querySelectorAll('#output [data-path-missing]'),
  ).filter(el => el.textContent === missingFile);
  assert.strictEqual(
    missing.length,
    1,
    'missing path text must still be visible as plain text',
  );
  assert.ok(
    !missing[0].classList.contains('kiss-filelink'),
    'missing path must not be styled as a link',
  );
  clickEl(win, missing[0]);
  const opens = posted.filter(m => m.type === 'openFile');
  assert.strictEqual(
    opens.length,
    0,
    'clicking a missing path must NOT post openFile',
  );
  win.close();
  console.log('  ok - missing path is not clickable');
}

function testDirectoryPathIsClickable() {
  const {win, posted} = makePage();
  const dirPath = './somedir';
  send(win, {type: 'prompt', text: 'look in ' + dirPath + ' please'});
  const links = findLinks(win, dirPath);
  assert.strictEqual(
    links.length,
    1,
    'existing directory path must become clickable',
  );
  clickEl(win, links[0]);
  const opens = posted.filter(m => m.type === 'openFile');
  assert.strictEqual(opens.length, 1, 'click must post one openFile');
  assert.strictEqual(opens[0].path, dirPath);
  win.close();
  console.log('  ok - directory path is clickable and opens');
}

function testLineSuffixCheckedAgainstStrippedPath() {
  const {win, posted} = makePage();
  send(win, {type: 'prompt', text: 'crash at ' + realFile + ':42 today'});
  const checks = posted.filter(m => m.type === 'checkPaths');
  assert.strictEqual(checks.length, 1, 'one checkPaths must be posted');
  assert.deepStrictEqual(
    Array.from(checks[0].paths),
    [realFile],
    'checkPaths must send the path with the :line suffix stripped',
  );
  const links = findLinks(win, realFile + ':42');
  assert.strictEqual(links.length, 1, 'path:line must be clickable');
  clickEl(win, links[0]);
  const opens = posted.filter(m => m.type === 'openFile');
  assert.strictEqual(opens.length, 1);
  assert.strictEqual(opens[0].path, realFile);
  assert.strictEqual(opens[0].line, 42, 'line must be parsed on click');
  win.close();
  console.log('  ok - :line suffix stripped for check, kept for open');
}

function testMissingPathWithLineSuffixNotClickable() {
  const {win} = makePage();
  send(win, {
    type: 'tool_call',
    name: 'Read',
    path: realFile,
  });
  send(win, {
    type: 'tool_result',
    content: 'no such file: ' + missingFile + ':7',
    is_error: true,
  });
  assert.strictEqual(
    findLinks(win, missingFile + ':7').length,
    0,
    'missing path with :line in tool error must NOT be clickable',
  );
  win.close();
  console.log('  ok - missing path with :line in tool error not clickable');
}

function testCheckPathsDeduplicatesWithinOneMessage() {
  const {win, posted} = makePage();
  send(win, {
    type: 'prompt',
    text: 'open ' + realFile + ' twice ' + realFile,
  });
  const checks = posted.filter(m => m.type === 'checkPaths');
  assert.strictEqual(checks.length, 1, 'one checkPaths for one panel');
  const occurrences = checks[0].paths.filter(p => p === realFile);
  assert.strictEqual(
    occurrences.length,
    1,
    'the same path must be checked only once per message',
  );
  assert.strictEqual(
    findLinks(win, realFile).length,
    2,
    'both occurrences must become clickable',
  );
  win.close();
  console.log('  ok - checkPaths dedupes paths within a message');
}

function testFileCreatedMidRunBecomesClickableInNewPanel() {
  // Existence results must NOT be cached forever: a file the agent
  // creates mid-run must be clickable in panels rendered afterwards.
  const {win, posted} = makePage();
  const lateFile = './late.txt';
  try {
    send(win, {type: 'prompt', text: 'will write ' + lateFile + ' soon'});
    assert.strictEqual(
      findLinks(win, lateFile).length,
      0,
      'path must not be clickable before the file exists',
    );
    fs.writeFileSync(inTmp(lateFile), 'created later\n');
    send(win, {type: 'prompt', text: 'wrote ' + lateFile + ' now'});
    const checks = posted.filter(
      m => m.type === 'checkPaths' && m.paths.indexOf(lateFile) >= 0,
    );
    assert.strictEqual(
      checks.length,
      2,
      'a NEW panel must re-check existence (no stale cache)',
    );
    assert.strictEqual(
      findLinks(win, lateFile).length,
      1,
      'file created mid-run must be clickable in the new panel',
    );
  } finally {
    fs.rmSync(inTmp(lateFile), {force: true});
  }
  win.close();
  console.log('  ok - file created mid-run becomes clickable in new panels');
}

function testFileDeletedMidRunNotClickableInNewPanel() {
  const {win} = makePage();
  const fleeting = './fleeting.txt';
  fs.writeFileSync(inTmp(fleeting), 'x\n');
  try {
    send(win, {type: 'prompt', text: 'first ' + fleeting});
    assert.strictEqual(
      findLinks(win, fleeting).length,
      1,
      'existing file must be clickable at first',
    );
    fs.rmSync(inTmp(fleeting));
    send(win, {type: 'prompt', text: 'again ' + fleeting});
    assert.strictEqual(
      findLinks(win, fleeting).length,
      1,
      'only the pre-deletion panel keeps its link',
    );
    const missing = Array.from(
      win.document.querySelectorAll('#output [data-path-missing]'),
    ).filter(el => el.textContent === fleeting);
    assert.strictEqual(
      missing.length,
      1,
      'file deleted mid-run must render as plain text in the new panel',
    );
  } finally {
    fs.rmSync(inTmp(fleeting), {force: true});
  }
  win.close();
  console.log('  ok - file deleted mid-run is not clickable in new panels');
}

function testUnverifiedPathIsNotClickable() {
  // No pathsExist reply ever arrives (e.g. host lost the message):
  // the path must stay non-clickable rather than optimistically open.
  const {win, posted} = makePage({autoReply: false});
  send(win, {type: 'prompt', text: 'open ' + realFile + ' now'});
  assert.strictEqual(
    findLinks(win, realFile).length,
    0,
    'unverified path must NOT be clickable before the pathsExist reply',
  );
  const cand = Array.from(
    win.document.querySelectorAll('#output [data-path-candidate]'),
  ).filter(el => el.dataset.pathCandidate === realFile);
  assert.strictEqual(cand.length, 1, 'candidate span must hold the text');
  clickEl(win, cand[0]);
  assert.strictEqual(
    posted.filter(m => m.type === 'openFile').length,
    0,
    'clicking an unverified path must NOT post openFile',
  );
  win.close();
  console.log('  ok - unverified path is not clickable');
}

function testLateReplyPromotesCandidates() {
  const {win, posted} = makePage({autoReply: false});
  send(win, {type: 'prompt', text: 'open ' + realFile + ' now'});
  const checks = posted.filter(m => m.type === 'checkPaths');
  assert.strictEqual(checks.length, 1);
  // Deliver the reply later, as the real host does asynchronously.
  send(win, {
    type: 'pathsExist',
    results: answerOnRealFs(checks[0]),
    workDir: checks[0].workDir,
    tabId: checks[0].tabId,
  });
  const links = findLinks(win, realFile);
  assert.strictEqual(
    links.length,
    1,
    'late pathsExist reply must promote the candidate to a link',
  );
  clickEl(win, links[0]);
  assert.strictEqual(
    posted.filter(m => m.type === 'openFile').length,
    1,
    'promoted link must open on click',
  );
  win.close();
  console.log('  ok - late pathsExist reply promotes candidates');
}

function testPendingPathNotResentWhileAwaitingReply() {
  const {win, posted} = makePage({autoReply: false});
  send(win, {type: 'prompt', text: 'open ' + realFile + ' now'});
  send(win, {type: 'prompt', text: 'still ' + realFile + ' here'});
  const checks = posted.filter(
    m => m.type === 'checkPaths' && m.paths.indexOf(realFile) >= 0,
  );
  assert.strictEqual(
    checks.length,
    1,
    'a pending path must not be re-sent while its reply is in flight',
  );
  win.close();
  console.log('  ok - pending paths are not re-sent');
}

function testPartialReplyLeavesOtherPathsPending() {
  const {win, posted} = makePage({autoReply: false});
  send(win, {type: 'prompt', text: 'see ' + realFile + ' and ' + missingFile});
  // A reply about unrelated paths must not resolve these candidates.
  send(win, {
    type: 'pathsExist',
    results: {'/unrelated/other.txt': true},
    workDir: '',
  });
  assert.strictEqual(findLinks(win, realFile).length, 0);
  // The real reply then resolves both candidates.
  const checks = posted.filter(m => m.type === 'checkPaths');
  send(win, {
    type: 'pathsExist',
    results: answerOnRealFs(checks[0]),
    workDir: checks[0].workDir,
  });
  assert.strictEqual(findLinks(win, realFile).length, 1);
  assert.strictEqual(findLinks(win, missingFile).length, 0);
  win.close();
  console.log('  ok - partial replies leave unrelated candidates pending');
}

function testMalformedPathsExistIgnored() {
  const {win} = makePage({autoReply: false});
  send(win, {type: 'prompt', text: 'open ' + realFile + ' now'});
  send(win, {type: 'pathsExist'});
  send(win, {type: 'pathsExist', results: null});
  send(win, {type: 'pathsExist', results: 'bogus'});
  send(win, {type: 'pathsExist', results: {}, workDir: 123});
  assert.strictEqual(
    findLinks(win, realFile).length,
    0,
    'malformed pathsExist replies must be ignored',
  );
  win.close();
  console.log('  ok - malformed pathsExist replies are ignored');
}

const FILELINK_SPANS =
  '[data-path], [data-path-candidate], [data-path-missing]';

function assertNoNestedFileLinkSpans(win, when) {
  const panel = win.document.querySelector('#output .bash-panel-content');
  for (const span of panel.querySelectorAll(FILELINK_SPANS)) {
    assert.strictEqual(
      span.querySelectorAll(FILELINK_SPANS).length,
      0,
      'no nested filelink spans ' + when,
    );
  }
}

/** A `beforeScripts` hook: frames are queued and run by win.flushRaf(). */
function queueFrames(win) {
  win.flushRaf = harness.queueRaf(win).run;
}

/** Stream *text* as the running Bash tool's output and flush the frame. */
function streamBash(win, tabId, text) {
  send(win, {type: 'system_output', text, tabId});
  win.flushRaf();
}

// A running Bash tool's streamed output is linkified again on every frame
// flush, over a panel that already holds the earlier chunks' spans:
// candidates whose checkPaths reply is still out, then the link and the
// demoted (missing) path the reply made of them.  No later pass may wrap
// those spans again, and the missing path stays demoted.
function testLinkifierIdempotentOnCandidatesAndMissing() {
  const {win, posted} = harness.makePage({beforeScripts: queueFrames});
  const tabId = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'ls',
    tabId,
    callId: 1,
  });
  streamBash(win, tabId, 'see ' + realFile + ' and ' + missingFile + '\n');
  assert.strictEqual(
    win.document.querySelectorAll('#output [data-path-candidate]').length,
    2,
    'setup: both paths are candidates while their check is out',
  );
  streamBash(win, tabId, 'more\n');
  assertNoNestedFileLinkSpans(win, 'over candidates');
  const check = posted.filter(m => m.type === 'checkPaths')[0];
  send(win, {
    type: 'pathsExist',
    results: answerOnRealFs(check),
    workDir: check.workDir,
    tabId: check.tabId,
  });
  streamBash(win, tabId, 'done\n');
  assertNoNestedFileLinkSpans(win, 'over a link and a missing path');
  assert.strictEqual(findLinks(win, realFile).length, 1);
  assert.strictEqual(findLinks(win, missingFile).length, 0);
  win.close();
  console.log('  ok - linkifier is idempotent with existence checks');
}

function testToolCallExistingPathArgIsClickable() {
  const {win, posted} = makePage();
  const absRealFile = inTmp(realFile);
  send(win, {type: 'tool_call', name: 'Read', path: absRealFile});
  const links = findLinks(win, absRealFile);
  assert.strictEqual(
    links.length,
    1,
    'existing tool_call path arg must be clickable',
  );
  clickEl(win, links[0]);
  assert.ok(
    posted.some(m => m.type === 'openFile' && m.path === absRealFile),
    'click on existing tool_call path arg must post openFile',
  );
  win.close();
  console.log('  ok - existing tool_call path arg is clickable');
}

function testToolCallMissingPathArgNotClickable() {
  // The direct tool_call path hook must go through the same existence
  // gate as linkified text: nonexistent paths stay plain text.
  const {win, posted} = makePage();
  const absMissingFile = inTmp(missingFile);
  send(win, {type: 'tool_call', name: 'Read', path: absMissingFile});
  assert.strictEqual(
    findLinks(win, absMissingFile).length,
    0,
    'missing tool_call path arg must NOT be clickable',
  );
  const spans = Array.from(
    win.document.querySelectorAll('#output .tp[data-path-missing]'),
  ).filter(el => el.textContent === absMissingFile);
  assert.strictEqual(spans.length, 1, 'path arg text must stay visible');
  clickEl(win, spans[0]);
  assert.strictEqual(
    posted.filter(m => m.type === 'openFile').length,
    0,
    'clicking a missing tool_call path arg must NOT post openFile',
  );
  win.close();
  console.log('  ok - missing tool_call path arg is not clickable');
}

function testWorkDirMismatchedReplyDoesNotResolve() {
  // A pathsExist reply is only valid for spans checked under the SAME
  // workDir; a reply for another workDir must not flip candidates.
  const {win, posted} = makePage({autoReply: false});
  send(win, {type: 'prompt', text: 'open ' + realFile + ' now'});
  const checks = posted.filter(m => m.type === 'checkPaths');
  assert.strictEqual(checks.length, 1);
  const results = {};
  results[realFile] = true;
  send(win, {
    type: 'pathsExist',
    results,
    workDir: '/somewhere/else',
  });
  assert.strictEqual(
    findLinks(win, realFile).length,
    0,
    'reply correlated to a different workDir must not promote spans',
  );
  send(win, {
    type: 'pathsExist',
    results,
    workDir: checks[0].workDir,
  });
  assert.strictEqual(
    findLinks(win, realFile).length,
    1,
    'reply for the matching workDir must promote the span',
  );
  win.close();
  console.log('  ok - pathsExist replies are correlated by workDir');
}

function testReplayResolvesAgainstOwnerTabWorkDir() {
  // Replayed task events must verify paths against the workDir of the
  // tab that owns them (from task extras), not the default workDir.
  const wd2 = path.join(tmpDir, 'wd2');
  fs.mkdirSync(path.join(wd2, 'sub'), {recursive: true});
  fs.writeFileSync(path.join(wd2, 'sub', 'rel.txt'), 'x\n');
  const {win, posted} = makePage();
  send(win, {
    type: 'task_events',
    task: 'replayed task',
    extra: JSON.stringify({work_dir: wd2}),
    events: [
      {
        type: 'result',
        summary: 'edited sub/rel.txt and sub/gone.txt',
        success: true,
        total_tokens: 1,
        cost: '$0.01',
      },
    ],
  });
  const checks = posted.filter(
    m => m.type === 'checkPaths' && m.paths.indexOf('sub/rel.txt') >= 0,
  );
  assert.ok(checks.length >= 1, 'replayed panel must be verified');
  for (const c of checks) {
    assert.strictEqual(
      c.workDir,
      wd2,
      'replayed panels must check against the owner tab workDir',
    );
  }
  assert.strictEqual(
    findLinks(win, 'sub/rel.txt').length,
    1,
    'relative path existing under the tab workDir must be clickable',
  );
  assert.strictEqual(
    findLinks(win, 'sub/gone.txt').length,
    0,
    'relative path missing under the tab workDir must not be clickable',
  );
  win.close();
  console.log('  ok - replayed events resolve against owner tab workDir');
}

function testBackgroundTabResolvesAgainstItsOwnWorkDir() {
  // Events replayed into a NON-active tab must use that tab's workDir,
  // not the active tab's.
  const wd3 = path.join(tmpDir, 'wd3');
  fs.mkdirSync(path.join(wd3, 'bgsub'), {recursive: true});
  fs.writeFileSync(path.join(wd3, 'bgsub', 'bg.txt'), 'x\n');
  const {win, posted} = makePage();
  const api = win._testApi;
  const tab1Id = api.getActiveTabId();
  // A second chat opened without leaving the first for good: the "+"
  // button would retire the idle first chat, and this test needs both.
  api.createNewTab();
  const tab2Id = api.getActiveTabId();
  assert.ok(tab2Id && tab2Id !== tab1Id, 'a second tab must have been created');
  api.switchToTab(tab1Id);
  assert.strictEqual(api.getActiveTabId(), tab1Id);
  send(win, {
    type: 'task_events',
    tabId: tab2Id,
    task: 'background task',
    extra: JSON.stringify({work_dir: wd3}),
    events: [
      {
        type: 'result',
        summary: 'wrote bgsub/bg.txt and bgsub/none.txt',
        success: true,
        total_tokens: 1,
        cost: '$0.01',
      },
    ],
  });
  const checks = posted.filter(
    m => m.type === 'checkPaths' && m.paths.indexOf('bgsub/bg.txt') >= 0,
  );
  assert.ok(checks.length >= 1, 'background tab panel must be verified');
  for (const c of checks) {
    assert.strictEqual(
      c.workDir,
      wd3,
      'background tab panels must check against THEIR tab workDir',
    );
  }
  // Switch to the background tab: its replayed panel must show the
  // existing relative path as clickable and the missing one as text.
  api.switchToTab(tab2Id);
  assert.strictEqual(api.getActiveTabId(), tab2Id);
  assert.strictEqual(findLinks(win, 'bgsub/bg.txt').length, 1);
  assert.strictEqual(findLinks(win, 'bgsub/none.txt').length, 0);
  // The click names the owner tab and its work dir, so the daemon can
  // resolve the relative path.
  clickEl(win, findLinks(win, 'bgsub/bg.txt')[0]);
  const opens = posted.filter(m => m.type === 'openFile');
  assert.strictEqual(opens.length, 1);
  assert.strictEqual(opens[0].path, 'bgsub/bg.txt');
  assert.strictEqual(opens[0].workDir, wd3);
  assert.strictEqual(opens[0].tabId, tab2Id);
  win.close();
  console.log('  ok - background tab panels resolve against their workDir');
}

function runTests() {
  testExistingPathIsClickable();
  testPlusRunBesidePathIsLinear();
  testMissingPathIsNotClickable();
  testDirectoryPathIsClickable();
  testLineSuffixCheckedAgainstStrippedPath();
  testMissingPathWithLineSuffixNotClickable();
  testCheckPathsDeduplicatesWithinOneMessage();
  testFileCreatedMidRunBecomesClickableInNewPanel();
  testFileDeletedMidRunNotClickableInNewPanel();
  testUnverifiedPathIsNotClickable();
  testLateReplyPromotesCandidates();
  testPendingPathNotResentWhileAwaitingReply();
  testPartialReplyLeavesOtherPathsPending();
  testMalformedPathsExistIgnored();
  testLinkifierIdempotentOnCandidatesAndMissing();
  testToolCallExistingPathArgIsClickable();
  testToolCallMissingPathArgNotClickable();
  testWorkDirMismatchedReplyDoesNotResolve();
  testReplayResolvesAgainstOwnerTabWorkDir();
  testBackgroundTabResolvesAgainstItsOwnWorkDir();
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kiss-filelink-'));
try {
  fs.writeFileSync(inTmp(realFile), 'hello\n');
  fs.mkdirSync(inTmp('somedir'));
  runTests();
  console.log('clickFilePathExistsOnly.test.js: all tests passed');
} finally {
  fs.rmSync(tmpDir, {recursive: true, force: true});
}

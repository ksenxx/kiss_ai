// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end tests for the coalesced stream-tail sweep: a streamed
// delta chunk (thinking_delta / text_delta / system_output) whose DOM
// write is buffered into a pending animation-frame flush must SKIP the
// synchronous per-event tail (older-panel collapse, chevron sweep,
// visible-task re-derivation, auto-scroll pass) and replay it in ONE
// coalesced sweep per frame — with the exact same end-of-frame state a
// per-event tail produced.  Chunks that open a thoughts panel, chunks
// rendered without a pending flush, and environments whose
// requestAnimationFrame runs callbacks synchronously must keep the
// original per-event tail.
//
// Unreachable-branch note (no mocks are used, per testing policy):
// inside the deferTail condition, `thinkRaf && !thinkEl` and
// `bashRaf && !bashPanel` cannot occur — thinking_end cancels thinkRaf
// before clearing thinkEl, and tool_call zeroes bashRaf when it
// clears bashPanel — so the `!!tState.thinkEl` / `!!tState.bashPanel`
// guards are pure defence and their false sides are untestable
// end-to-end.

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  stubRaf,
  queueRaf,
  nextFrames,
  stubGeometry,
  fakeGeometry,
  bottom,
  startRunningTask,
} = require('./simplify2_harness');

function makePage(opts) {
  opts = opts || {};
  return makeChatPage({
    bodyClass: 'remote-chat',
    sourceUrl: 'streamtail-main.js',
    beforeScripts(win) {
      // Class-keyed fake geometry lets a test give scroll geometry to
      // panels that are created *during* event handling (per-element
      // fakeGeometry own properties still take precedence).
      stubGeometry(win);

      // Environments (and many existing suites) where rAF runs the
      // callback synchronously and returns 0: the flush handle stays 0,
      // so every chunk must keep the original per-event tail.
      if (opts.syncRaf) stubRaf(win);
      // Frames that run when the test says so (queueRaf).
      if (opts.frames) Object.assign(opts.frames, queueRaf(win));
    },
  });
}

const label = 'remote webapp';

/**
 * Unfold every tool panel of the transcript on screen by hand (not
 * pinned), so the sweep's own rule, fold all but the newest two panels,
 * decides what a wrongly applied sweep would change.  Returns them.
 */
function openToolPanels(O) {
  const panels = Array.from(O.querySelectorAll('.ev.tc'));
  for (const p of panels) p.classList.remove('collapsed');
  return panels;
}

/** Count the animation frames the page requests from now on. */
function countFrameRequests(win) {
  const frames = {count: 0};
  const request = win.requestAnimationFrame;
  win.requestAnimationFrame = callback => {
    frames.count += 1;
    return request.call(win, callback);
  };
  return frames;
}

/** Run one finished Bash step (call and result) in tab `tabId`. */
function sendBashStep(win, tabId, command) {
  send(win, {type: 'tool_call', name: 'Bash', command, tabId});
  send(win, {type: 'tool_result', content: 'ok', is_error: false, tabId});
}

// --------------------------------------------------------------------
// system_output chunks: the older-panel collapse a chunk used to run
// synchronously (via streamEnd) is deferred to the per-frame sweep,
// and the end-of-frame state is identical: text flushed, older panel
// collapsed, chat scrolled to the bottom.
// --------------------------------------------------------------------

async function testBashChunkDefersTailSweepReplaysIt() {
  const {win, posted} = makePage();
  const O = win.document.getElementById('output');
  const geo = {sh: 3000, ch: 500};
  fakeGeometry(O, geo);
  startRunningTask(win, posted);

  // A system_output WITHOUT a bash panel is not a buffered chunk: it
  // renders synchronously and keeps the synchronous tail.
  send(win, {type: 'system_output', text: 'plain sys line\n'});
  assert.ok(
    O.querySelector('.ev.sys'),
    'BUG (' + label + '): non-buffered system_output must render synchronously',
  );

  // The stream keeps its newest two panels open, so the panel whose
  // collapse is watched needs two panels behind it.
  send(win, {type: 'tool_call', name: 'Bash', command: 'make zero'});
  const panel1 = O.querySelector('.ev.tc');
  assert.ok(panel1, 'first tool_call panel missing');
  send(win, {type: 'tool_call', name: 'Bash', command: 'make one'});
  send(win, {type: 'system_output', text: 'one\n'});
  // A tool panel is rendered folded: open the watched one by hand so
  // that only the next tool_call's tail can fold it.
  panel1.classList.remove('collapsed');
  send(win, {type: 'tool_call', name: 'Bash', command: 'make two'});
  const panels = O.querySelectorAll('.ev.tc');
  assert.strictEqual(panels.length, 3, 'expected three tool panels');
  const panel2 = panels[2];
  assert.ok(
    panel1.classList.contains('collapsed'),
    'BUG (' +
      label +
      '): a tool_call (full synchronous tail) must collapse the ' +
      'older panel immediately',
  );

  // Re-expand the older panel, then stream a buffered chunk into the
  // new panel: the chunk must NOT collapse it synchronously (the tail
  // is deferred)...
  panel1.classList.remove('collapsed');
  geo.sh += 400;
  send(win, {type: 'system_output', text: 'two\n'});
  assert.ok(
    !panel1.classList.contains('collapsed'),
    'BUG (' +
      label +
      '): a buffered system_output chunk ran the per-event tail ' +
      'synchronously instead of deferring it to the per-frame sweep',
  );
  const bash2 = panel2.querySelector('.bash-panel-content');
  assert.strictEqual(
    bash2.textContent,
    '',
    'chunk text must still be buffered before the flush frame',
  );

  // ...but the per-frame sweep must replay the collapse, the flush
  // must apply the text, and the chat must sit at its bottom.
  await nextFrames(win);
  assert.ok(
    panel1.classList.contains('collapsed'),
    'BUG (' +
      label +
      '): the per-frame sweep did not replay the older-panel collapse',
  );
  assert.strictEqual(
    bash2.textContent,
    'two\n',
    'BUG (' + label + '): the flush frame did not apply chunk text',
  );
  assert.strictEqual(
    O.scrollTop,
    bottom(geo),
    'BUG (' + label + '): the chat is not at its bottom after the flush frame',
  );
  win.close();
  console.log(
    '  ok - buffered bash chunk defers the tail, sweep replays it (' +
      label +
      ')',
  );
}

// --------------------------------------------------------------------
// text_delta chunks: the first chunk after a tool_result adopts the
// provisional thoughts panel and counts a step — it must keep the
// FULL synchronous tail.  Later chunks with a pending flush defer,
// and the end-of-frame text and scroll state are unchanged.
// --------------------------------------------------------------------

async function testTextDeltaStreamParity() {
  const {win, posted} = makePage();
  const O = win.document.getElementById('output');
  const geo = {sh: 3000, ch: 500};
  fakeGeometry(O, geo);
  startRunningTask(win, posted);
  const statusSteps = win.document.getElementById('status-steps');

  send(win, {type: 'tool_call', name: 'Bash', command: 'true'});
  send(win, {type: 'tool_result', content: 'ok', is_error: false});
  send(win, {type: 'text_delta', text: 'hello '});
  assert.strictEqual(
    statusSteps.textContent,
    'Steps: 1',
    'BUG: a text_delta that adopts the thoughts panel counts a step ' +
      'and must keep the synchronous tail',
  );
  geo.sh += 300;
  send(win, {type: 'text_delta', text: 'world'});
  const txt = O.querySelector('.llm-panel .txt');
  assert.ok(txt, 'streamed text element missing');
  assert.strictEqual(
    txt.textContent,
    '',
    'chunk text must still be buffered before the flush frame',
  );
  // The sweep is armed once per frame: a chunk that joins it (and the
  // pending flush) requests no frame of its own.
  const frames = countFrameRequests(win);
  send(win, {type: 'text_delta', text: '!'});
  assert.strictEqual(
    frames.count,
    0,
    'BUG: a chunk joining the pending sweep requested another frame',
  );
  await nextFrames(win);
  assert.strictEqual(
    txt.textContent,
    'hello world!',
    'BUG: deferred text_delta chunks lost text across the flush frame',
  );
  assert.strictEqual(
    O.scrollTop,
    bottom(geo),
    'BUG: the chat is not at its bottom after deferred text chunks',
  );
  win.close();
  console.log('  ok - text_delta: panel-opening chunk sync, rest deferred');
}

// --------------------------------------------------------------------
// thinking_delta chunks defer like text chunks; the flushed thinking
// text and the bottom-pinned chat are unchanged.
// --------------------------------------------------------------------

async function testThinkingDeltaStreamParity() {
  const {win, posted} = makePage();
  const O = win.document.getElementById('output');
  const geo = {sh: 3000, ch: 500};
  fakeGeometry(O, geo);
  startRunningTask(win, posted);

  send(win, {type: 'thinking_start'});
  const cnt = O.querySelector('.llm-panel > .think');
  assert.ok(cnt, 'thinking text block missing');
  geo.sh += 300;
  send(win, {type: 'thinking_delta', text: 'pondering '});
  send(win, {type: 'thinking_delta', text: 'deeply'});
  assert.strictEqual(
    cnt.textContent,
    '',
    'thinking chunks must still be buffered before the flush frame',
  );
  await nextFrames(win);
  assert.strictEqual(
    cnt.textContent,
    'pondering deeply',
    'BUG: deferred thinking_delta chunks lost text across the flush frame',
  );
  assert.strictEqual(
    O.scrollTop,
    bottom(geo),
    'BUG: the chat is not at its bottom after deferred thinking chunks',
  );
  win.close();
  console.log('  ok - thinking_delta chunks defer and flush with parity');
}

// --------------------------------------------------------------------
// Synchronous-rAF environments: the flush runs inline and leaves no
// pending handle, so every chunk must keep the original per-event
// synchronous tail.
// --------------------------------------------------------------------

function testSyncRafKeepsPerEventTail() {
  const {win, posted} = makePage({syncRaf: true});
  const O = win.document.getElementById('output');
  fakeGeometry(O, {sh: 3000, ch: 500});
  startRunningTask(win, posted);

  send(win, {type: 'tool_call', name: 'Bash', command: 'make zero'});
  send(win, {type: 'tool_call', name: 'Bash', command: 'make one'});
  send(win, {type: 'tool_call', name: 'Bash', command: 'make two'});
  const panels = O.querySelectorAll('.ev.tc');
  const panel1 = panels[0];
  const panel2 = panels[2];
  panel1.classList.remove('collapsed');
  send(win, {type: 'system_output', text: 'two\n'});
  assert.strictEqual(
    panel2.querySelector('.bash-panel-content').textContent,
    'two\n',
    'BUG: with synchronous rAF the chunk must flush inline',
  );
  assert.ok(
    panel1.classList.contains('collapsed'),
    'BUG: with synchronous rAF the chunk must keep the per-event ' +
      'synchronous tail (older panel collapsed immediately)',
  );
  win.close();
  console.log('  ok - synchronous rAF keeps the per-event tail');
}

// --------------------------------------------------------------------
// Tab switches: a pending sweep belongs to the transcript that left
// the screen — it must neither collapse the new tab's panels nor
// carry its collapse debt over to the new tab's own sweep.
// --------------------------------------------------------------------

async function testTabSwitchDropsPendingSweep() {
  const {win, posted} = makePage();
  const O = win.document.getElementById('output');
  fakeGeometry(O, {sh: 3000, ch: 500});
  const tab1 = startRunningTask(win, posted);
  win._testApi.endLaunch();

  // Tab 1: leave a sweep pending WITH collapse debt (the stream keeps
  // its newest two panels open, so the debt needs three panels).
  send(win, {type: 'tool_call', name: 'Bash', command: 'make zero'});
  send(win, {type: 'tool_call', name: 'Bash', command: 'make one'});
  send(win, {type: 'tool_call', name: 'Bash', command: 'make two'});
  const t1panel1 = O.querySelectorAll('.ev.tc')[0];
  t1panel1.classList.remove('collapsed');
  send(win, {type: 'system_output', text: 'two\n'});
  assert.ok(!t1panel1.classList.contains('collapsed'), 'tail must be pending');

  // Switch tabs before the frame fires, and make tab 2 run a stream
  // of its own.
  win._testApi.createNewTab();
  const tab2 = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: true, tabId: tab2, startTs: Date.now()});
  sendBashStep(win, tab2, 'true');
  sendBashStep(win, tab2, 'false');
  send(win, {type: 'text_delta', text: 'hi ', tabId: tab2});
  send(win, {type: 'text_delta', text: 'there', tabId: tab2});

  await nextFrames(win);
  assert.strictEqual(
    O.querySelector('.llm-panel .txt').textContent,
    'hi there',
    'BUG: tab 2 lost streamed text across the tab switch',
  );

  // A sweep still pending when its own tab leaves the screen must do
  // nothing at all when it fires, whatever transcript is on screen.
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'make three',
    tabId: tab2,
  });
  openToolPanels(O);
  send(win, {type: 'system_output', text: 'three\n', tabId: tab2});
  win._testApi.switchToTab(tab1);
  const t1panels = openToolPanels(O);
  await nextFrames(win);
  assert.ok(
    !t1panels[0].classList.contains('collapsed'),
    'BUG: a sweep left pending by a tab that left the screen folded ' +
      'the transcript on screen',
  );
  win.close();
  console.log('  ok - tab switches drop the pending sweep and its debt');
}

// --------------------------------------------------------------------
// Retargeting: when the FIRST event after a tab switch is already a
// buffered chunk (the restored tab still holds a pending flush), the
// sweep pending for the outgoing tab is cancelled and re-armed for
// this tab — its collapse debt must not leak, and the re-armed sweep
// runs behind this tab's flush.
// --------------------------------------------------------------------

async function testChunkAfterSwitchRetargetsSweep() {
  const {win, posted} = makePage();
  const O = win.document.getElementById('output');
  fakeGeometry(O, {sh: 3000, ch: 500});
  const tab1 = startRunningTask(win, posted);
  win._testApi.endLaunch();

  // Tab 1 gets a bash panel so a later chunk can buffer into it.
  send(win, {type: 'tool_call', name: 'Bash', command: 'make one'});

  // Tab 2 runs its own stream: two tool panels, then an open thoughts
  // panel mid-text.
  win._testApi.createNewTab();
  const tab2 = win._testApi.getActiveTabId();
  send(win, {type: 'status', running: true, tabId: tab2, startTs: Date.now()});
  sendBashStep(win, tab2, 'true');
  sendBashStep(win, tab2, 'false');
  send(win, {type: 'text_delta', text: 'hi ', tabId: tab2});

  // Back on tab 1, leave a sweep pending WITH collapse debt...
  win._testApi.switchToTab(tab1);
  send(win, {type: 'system_output', text: 'one\n', tabId: tab1});

  // ...switch to tab 2, open its panels (a leaked debt would fold the
  // oldest of the three) and make its FIRST event a buffered chunk: the
  // pending sweep is retargeted, dropping tab 1's debt.
  win._testApi.switchToTab(tab2);
  const t2panels = openToolPanels(O);
  send(win, {type: 'text_delta', text: 'there', tabId: tab2});

  await nextFrames(win);
  assert.ok(
    !t2panels[0].classList.contains('collapsed'),
    'BUG: the outgoing tab\u2019s collapse debt leaked into the sweep ' +
      'retargeted to the new tab',
  );
  assert.strictEqual(
    O.querySelector('.llm-panel .txt').textContent,
    'hi there',
    'BUG: the retargeted sweep ran before the flush applied the text',
  );
  win.close();
  console.log('  ok - a chunk right after a tab switch retargets the sweep');
}

// --------------------------------------------------------------------
// Task end while a sweep is pending: the deferred tail must run
// BEFORE the running state flips off — swept after it, the chevron
// pass would fold the finished task's newest panels (which the
// synchronous tail never did) and the collapse debt would be
// dropped.  A non-chunk event must likewise
// settle the pending sweep first, keeping the old tail-per-event
// ordering.
// --------------------------------------------------------------------

async function testTaskEndFlushesPendingSweepWhileRunning() {
  const {win, posted} = makePage();
  const O = win.document.getElementById('output');
  fakeGeometry(O, {sh: 3000, ch: 500});
  const tabId = startRunningTask(win, posted);

  send(win, {type: 'tool_call', name: 'Bash', command: 'make zero'});
  send(win, {type: 'tool_call', name: 'Bash', command: 'make one'});
  send(win, {type: 'tool_call', name: 'Bash', command: 'make two'});
  // Tool panels start folded: open all three by hand.
  const panels = openToolPanels(O);
  send(win, {type: 'system_output', text: 'late output\n'});
  assert.ok(!panels[0].classList.contains('collapsed'), 'tail must defer');

  // The task ends before the sweep's frame fires.
  send(win, {type: 'status', running: false, tabId: tabId});
  assert.ok(
    panels[0].classList.contains('collapsed'),
    'BUG: the pending sweep was not flushed before the running state ' +
      'flipped off, dropping the collapse debt',
  );
  const newestOpen = () =>
    !panels[1].classList.contains('collapsed') &&
    !panels[2].classList.contains('collapsed');
  assert.ok(
    newestOpen(),
    'BUG: sweeping after setRunningState(false) folded the finished ' +
      "task's newest panels, which the synchronous tail never did",
  );
  await nextFrames(win);
  assert.ok(
    newestOpen(),
    'BUG: a straggler sweep folded the newest panels after the task ended',
  );
  assert.ok(
    panels[2]
      .querySelector('.bash-panel-content')
      .textContent.includes('late output'),
    'buffered chunk text must still flush after the task ends',
  );
  win.close();
  console.log('  ok - task end flushes the pending sweep while running');
}

// --------------------------------------------------------------------
// Sweep autoscroll parity: the old per-event tail scrolled EVERY
// scrollable subpanel of the latest event panel, not only the panels
// enclosing the streamed text — a Bash panel's argument body (.tc-b),
// sibling of the output its system_output chunks stream into, must
// still be pinned to its end by the per-frame sweep.
// --------------------------------------------------------------------

async function testSweepScrollsSiblingSubpanels() {
  const {win, posted} = makePage();
  const O = win.document.getElementById('output');
  fakeGeometry(O, {sh: 3000, ch: 500});
  startRunningTask(win, posted);

  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'make',
    description: 'build',
  });
  send(win, {type: 'system_output', text: 'line one\n'});
  const body = O.querySelector('.ev.tc > .tc-b');
  assert.ok(body, 'tool-call body subpanel missing');
  win._geoByClass['tc-b'] = {sh: 800, ch: 100};
  body.scrollTop = 10; // reader left it mid-way; no user lock involved
  send(win, {type: 'system_output', text: 'line two\n'});
  await nextFrames(win);
  assert.strictEqual(
    body.scrollTop,
    700,
    'BUG: the per-frame sweep did not scroll a sibling .tc-b ' +
      'subpanel of the latest event panel to its end',
  );
  // A non-chunk event settles the pending sweep before it is handled:
  // the deferred tail still scrolls the panel its chunk streamed into,
  // not the panel the event appends.
  body.scrollTop = 10;
  send(win, {type: 'system_output', text: 'line three\n'});
  send(win, {type: 'tool_call', name: 'Bash', command: 'make again'});
  assert.strictEqual(
    body.scrollTop,
    700,
    'BUG: a tool_call did not settle the pending sweep first',
  );
  // With no sweep pending the next event runs none: the reader's place
  // in the panel that is about to stop being the latest stays put.
  const again = O.querySelectorAll('.ev.tc > .tc-b')[1];
  assert.ok(again, 'second tool-call body subpanel missing');
  again.scrollTop = 10;
  send(win, {type: 'tool_call', name: 'Bash', command: 'make thrice'});
  assert.strictEqual(
    again.scrollTop,
    10,
    'BUG: an event with no sweep pending ran one on the panel before it',
  );
  win.close();
  console.log('  ok - sweep scrolls sibling subpanels of the latest panel');
}

// --------------------------------------------------------------------
// The sweep reads sizes where they cost the browser nothing.  The
// frame that draws the chunks folds the older panels with them and
// reads no size: read right after the drawing, a size has the browser
// lay the frame out for the script.  The frame after it reads them
// before anything else is drawn: the browser has laid the text out by
// then.  A chunk that comes between the two is drawn after that
// sweep and gets one of its own, and a stream that pauses asks for no
// frame.
// --------------------------------------------------------------------

function testSweepReadsSizesInTheFrameAfterTheDraw() {
  const frames = {};
  const {win, posted} = makePage({frames});
  const O = win.document.getElementById('output');
  fakeGeometry(O, {sh: 3000, ch: 500});
  startRunningTask(win, posted);
  send(win, {type: 'tool_call', name: 'Bash', command: 'make zero'});
  send(win, {type: 'tool_call', name: 'Bash', command: 'make one'});
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'make',
    description: 'build',
  });
  send(win, {type: 'system_output', text: 'line one\n'});
  while (frames.frames.length) frames.run();
  const panels = O.querySelectorAll('.ev.tc');
  const body = panels[2].querySelector(':scope > .tc-b');
  const written = panels[2].querySelector('.bash-panel-content');
  win._geoByClass['tc-b'] = {sh: 800, ch: 100};
  // The reader left the call's own text mid-way, and opened the
  // oldest panel by hand.
  body.scrollTop = 10;
  panels[0].classList.remove('collapsed');

  send(win, {type: 'system_output', text: 'line two\n'});
  frames.run();
  assert.strictEqual(written.textContent, 'line one\nline two\n');
  assert.ok(
    panels[0].classList.contains('collapsed'),
    'the frame that draws the chunk folds the older panel with it',
  );
  assert.strictEqual(
    body.scrollTop,
    10,
    'BUG: the frame that drew the chunk read sizes right after the drawing',
  );

  // The next chunk comes before the next frame: that frame sweeps
  // what the last one drew, then draws.
  send(win, {type: 'system_output', text: 'line three\n'});
  frames.run();
  assert.strictEqual(body.scrollTop, 700, 'the frame after the draw sweeps');
  assert.strictEqual(written.textContent, 'line one\nline two\nline three\n');
  body.scrollTop = 10;
  frames.run();
  assert.strictEqual(
    body.scrollTop,
    700,
    'BUG: a chunk drawn after a sweep got no sweep of its own',
  );

  // Nothing came since: no frame is asked for, and nothing is swept.
  assert.strictEqual(frames.frames.length, 0, 'a paused stream asks no frame');
  win.close();
  console.log('  ok - the sweep reads sizes in the frame after the draw');
}

// --------------------------------------------------------------------
// Transcript replacement (replay) cancels the pending sweep: the
// deferred tail belongs to the outgoing transcript and must neither
// run against the replayed one nor crash.
// --------------------------------------------------------------------

async function testReplayCancelsPendingSweep() {
  const {win, posted} = makePage();
  const O = win.document.getElementById('output');
  fakeGeometry(O, {sh: 3000, ch: 500});
  const tabId = startRunningTask(win, posted);

  send(win, {type: 'tool_call', name: 'Bash', command: 'make one'});
  send(win, {type: 'system_output', text: 'one\n'});

  // Replace the transcript while the sweep (and the flush) are pending.
  // The replayed transcript has three panels, opened by hand, so the
  // outgoing transcript's collapse debt would fold the oldest.
  send(win, {
    type: 'task_events',
    tabId: tabId,
    task: 'replayed task',
    events: ['one', 'two', 'three'].map(n => ({
      type: 'tool_call',
      name: 'Bash',
      command: 'replayed ' + n,
    })),
  });
  const replayed = openToolPanels(O);
  assert.strictEqual(replayed.length, 3, 'replay must replace the transcript');
  // The newest panel's argument body sits where a reader left it: the
  // tail of a sweep that still ran would pin it to its end.
  const body = replayed[2].querySelector(':scope > .tc-b');
  assert.ok(body, 'tool-call body subpanel missing');
  win._geoByClass['tc-b'] = {sh: 800, ch: 100};
  body.scrollTop = 10;
  await nextFrames(win);
  assert.ok(
    !replayed[0].classList.contains('collapsed'),
    'BUG: a sweep deferred for the outgoing transcript ran against ' +
      'the replayed one',
  );
  assert.strictEqual(
    body.scrollTop,
    10,
    'BUG: the cancelled sweep still ran its tail against the replayed ' +
      'transcript',
  );
  assert.ok(
    replayed[0].textContent.includes('replayed'),
    'replayed transcript must stay intact across the dropped sweep',
  );
  win.close();
  console.log('  ok - replay cancels the pending sweep');
}

async function main() {
  await testBashChunkDefersTailSweepReplaysIt();
  await testTextDeltaStreamParity();
  await testThinkingDeltaStreamParity();
  testSyncRafKeepsPerEventTail();
  await testTabSwitchDropsPendingSweep();
  await testChunkAfterSwitchRetargetsSweep();
  await testTaskEndFlushesPendingSweepWhileRunning();
  await testSweepScrollsSiblingSubpanels();
  testSweepReadsSizesInTheFrameAfterTheDraw();
  await testReplayCancelsPendingSweep();
  console.log('streamTailCoalesce: all tests passed');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});

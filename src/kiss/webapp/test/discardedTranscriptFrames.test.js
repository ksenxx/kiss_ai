// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
'use strict';

// End-to-end jsdom test: streamed output is written out once per
// animation frame.  When the transcript that frame writes into is thrown
// away before it runs -- a `clear` of the visible tab, a `task_events`
// replay over it, a `clear` or `showWelcome` of a background tab -- the
// frame must go with it: run later, it would link the detached Bash
// panel, register its spans and ask the daemon about a path of a
// transcript nobody sees.  The message being written goes with it too:
// the observer of its size must not ask for the frame again.
// Runs with: node test/discardedTranscriptFrames.test.js

const assert = require('assert');
const {makePage, send, ofType, queueRaf} = require('./simplify2_harness');

const PATH = '/ws/proj/discarded_report.txt';

/**
 * A chat page with a task running in its tab.  *extraScripts* and
 * *before* are makePage's `extraScripts` and what its `beforeScripts`
 * does once the frames are queued.
 */
function boot({extraScripts, before} = {}) {
  let raf;
  const {win, posted} = makePage({
    extraScripts,
    beforeScripts(w) {
      raf = queueRaf(w);
      if (before) before(w);
    },
  });
  const tabId = win._testApi.getActiveTabId();
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'configData', config: {work_dir: '/ws/proj'}, apiKeys: {}});
  win._testApi.hideWelcome();
  send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
  return {win, posted, raf, tabId};
}

/** Start a Bash call in *tabId* and stream a path into it (unflushed). */
function streamBash(win, tabId) {
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'ls',
    description: 'list',
    tabId,
    ts: Date.now(),
    callId: 1,
  });
  send(win, {type: 'text_delta', text: 'words', tabId});
  send(win, {type: 'system_output', text: 'wrote ' + PATH + '\n', tabId});
}

function asked(posted) {
  return ofType(posted, 'checkPaths').filter(m => m.paths.includes(PATH));
}

function expectNothingAsked(name, win, posted, raf) {
  assert.ok(raf.frames.length === 0, name + ': no frame stays queued');
  raf.run();
  assert.strictEqual(asked(posted).length, 0, name + ': no check is sent');
  assert.strictEqual(
    win._testApi.pendingFileLinkCounts().spans,
    0,
    name + ': no span is registered',
  );
}

function testVisibleClearAndReplay() {
  for (const discard of ['clear', 'task_events']) {
    const {win, posted, raf, tabId} = boot();
    streamBash(win, tabId);
    assert.ok(raf.frames.length > 0, 'setup: frames are pending');
    if (discard === 'clear') send(win, {type: 'clear', tabId});
    else
      send(win, {
        type: 'task_events',
        tabId,
        task: 'other task',
        task_id: 7,
        events: [],
      });
    expectNothingAsked(discard, win, posted, raf);
    win.close();
  }
  console.log('  ok - a visible clear or replay cancels the pending frames');
}

function testBackgroundClearAndWelcome() {
  for (const discard of ['clear', 'showWelcome']) {
    const {win, posted, raf, tabId} = boot();
    win._testApi.createNewTab();
    assert.notStrictEqual(win._testApi.getActiveTabId(), tabId);
    raf.run();
    streamBash(win, tabId);
    assert.ok(raf.frames.length > 0, 'setup: background frames are pending');
    // The tab was never given a task text, so its showWelcome resets it.
    send(win, {type: discard, tabId});
    expectNothingAsked('background ' + discard, win, posted, raf);
    win.close();
  }
  console.log('  ok - a background clear or welcome cancels its frames');
}

// A replay over a hidden tab throws its old transcript away; one that
// fails throws away its own (the old one is put back).
function testBackgroundReplayAndFailedReplay() {
  for (const failing of [false, true]) {
    const {win, posted, raf, tabId} = boot();
    win._testApi.createNewTab();
    raf.run();
    const events = [];
    if (failing) {
      // Its own Bash panel's frame is queued, then a malformed delta
      // makes the replay throw.
      events.push(
        {type: 'tool_call', name: 'Bash', command: 'ls', callId: 1, ts: 1},
        {type: 'system_output', text: 'wrote ' + PATH + '\n'},
        {type: 'text_delta', text: 7},
      );
    } else {
      streamBash(win, tabId);
    }
    send(win, {type: 'task_events', tabId, task: 'other', task_id: 7, events});
    const name = failing ? 'failed background replay' : 'background replay';
    expectNothingAsked(name, win, posted, raf);
    win.close();
  }
  console.log('  ok - a background replay, failed or not, cancels frames');
}

// A chat tab left idle is retired when a new chat opens: its frames go.
function testRetiredTabCancelsItsFrames() {
  const {win, posted, raf, tabId} = boot();
  send(win, {type: 'setTaskText', text: 'used', tabId});
  streamBash(win, tabId);
  send(win, {type: 'status', running: false, tabId});
  win.document.getElementById('new-chat-btn').click();
  assert.ok(
    !win._testApi.openTabs().some(t => t.id === tabId),
    'setup: the idle chat was retired',
  );
  expectNothingAsked('retired tab', win, posted, raf);
  win.close();
  console.log('  ok - a retired tab cancels its frames');
}

// A hidden stream moving on to a new thoughts panel (a tool call) or a
// new answer (a tool result) keeps the words still queued for the old
// one, which stays in the transcript.  They are written at the handoff:
// a frame left queued for the dropped state would outlive a clear (no
// discard reaches that state) and a copy of the transcript made before
// it ran would miss them.
function testHiddenStreamKeepsQueuedWords() {
  const cases = [
    ['.think', [{type: 'thinking_start'}, {type: 'thinking_delta', text: 'interrupted'}, {type: 'tool_call', name: 'Read', path: '/ws/a', callId: 2}]],
    ['.txt', [{type: 'text_delta', text: 'interrupted'}, {type: 'tool_result', name: 'Read', content: 'x', callId: 3}]],
  ];
  for (const [sel, evs] of cases) {
    const {win, raf, tabId} = boot();
    win._testApi.createNewTab();
    const other = win._testApi.getActiveTabId();
    raf.run();
    for (const ev of evs) send(win, Object.assign({tabId, ts: Date.now()}, ev));
    assert.strictEqual(raf.frames.length, 0, sel + ': no frame left queued');
    win._testApi.switchToTab(tabId);
    const texts = Array.from(win.document.querySelectorAll('#output ' + sel), el => el.textContent);
    assert.ok(texts.some(t => t.includes('interrupted')), sel + ' keeps its words: ' + JSON.stringify(texts));
    assert.notStrictEqual(other, tabId);
    win.close();
  }
  console.log('  ok - a hidden stream keeps the words queued for its old panel');
}

/**
 * A ResizeObserver for *w* that the test drives: the list of the
 * observers the page makes, each with its `callback` and the `targets`
 * it observes.
 */
function fakeResizeObservers(w) {
  const observers = [];
  w.ResizeObserver = class {
    constructor(callback) {
      this.callback = callback;
      this.targets = [];
      observers.push(this);
    }
    observe(el) {
      this.targets.push(el);
    }
    disconnect() {
      this.targets = [];
    }
  };
  return observers;
}

// The message being written is observed for its size.  A browser tells
// the observer of an element that left the page its new size, none:
// told that of a message whose transcript was thrown away, the page
// would take it for a new width and ask for the message's frame again.
function testDiscardedMessageIsObservedNoMore() {
  let observers;
  const {win, posted, raf, tabId} = boot({
    extraScripts: ['marked.min.js'],
    before(w) {
      observers = fakeResizeObservers(w);
    },
  });
  send(win, {type: 'text_delta', text: 'First words.', tabId});
  raf.run();
  const message = win.document.querySelector('#output .txt');
  const tell = (width, height) => {
    const told = observers.filter(o => o.targets.includes(message));
    const size = {inlineSize: width, blockSize: height};
    for (const o of told) o.callback([{target: message, borderBoxSize: [size]}]);
    return told.length;
  };
  assert.strictEqual(tell(600, 40), 1, 'setup: the message is observed');
  send(win, {type: 'text_delta', text: '\n\nIt wrote ' + PATH + ' there.', tabId});
  assert.ok(raf.frames.length > 0, 'setup: a frame is pending');
  send(win, {type: 'clear', tabId});
  assert.ok(!win.document.contains(message), 'setup: the transcript was thrown away');
  assert.strictEqual(tell(0, 0), 0, 'the discarded message is observed no more');
  expectNothingAsked('discarded message', win, posted, raf);
  win.close();
  console.log('  ok - a discarded message is observed no more');
}

testVisibleClearAndReplay();
testDiscardedMessageIsObservedNoMore();
testBackgroundClearAndWelcome();
testBackgroundReplayAndFailedReplay();
testRetiredTabCancelsItsFrames();
testHiddenStreamKeepsQueuedWords();
console.log('discardedTranscriptFrames: all passed');

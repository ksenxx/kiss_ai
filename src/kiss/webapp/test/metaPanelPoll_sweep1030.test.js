// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) test for the task-update poll of the desktop remote
// page (media/main.js): every getTaskUpdate may run the daemon's paid
// update agent, so the poll runs only while the task-info panel is on
// screen.  On the desktop page the panel is a pane of its own beside
// the chat and the content pane: a file opened in the content pane
// leaves it on screen, and the poll goes on at its pace, without an
// extra poll for the open.

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  stubRaf,
  fakeIntervals,
  fakeMatchMedia,
  ofType,
} = require('./simplify2_harness');

const POLL_MS = 5000;

function testThePollGoesOnBesideAnOpenFile() {
  let clock;
  const {win, posted} = makePage({
    bodyClass: 'remote-chat',
    extraScripts: ['marked.min.js'],
    beforeScripts(w) {
      clock = fakeIntervals(w);
      stubRaf(w);
      fakeMatchMedia(w, true);
    },
  });
  const polls = () => ofType(posted, 'getTaskUpdate').length;
  send(win, {type: 'configData', config: {work_dir: '/cfg/dir'}, apiKeys: {}});
  send(win, {type: 'status', running: true});
  assert.ok(polls() > 0, 'a running task on the desktop page polls');
  const before = polls();
  send(win, {
    type: 'fileContent',
    name: 'report.md',
    path: '/cfg/dir/report.md',
    content: '# report',
  });
  assert.ok(
    win.document.body.classList.contains('content-pane-open'),
    'the file is shown in the content pane',
  );
  assert.strictEqual(polls(), before, 'the open itself polls nothing');
  clock.tick(POLL_MS);
  assert.strictEqual(polls(), before + 1, 'the panel is on screen: polled');
  clock.tick(POLL_MS * 2);
  assert.strictEqual(polls(), before + 3, 'and polled at the same pace');
  win.close();
  console.log('  ok - the task update is polled beside an open file');
}

console.log('metaPanelPoll_sweep1030');
testThePollGoesOnBesideAnOpenFile();

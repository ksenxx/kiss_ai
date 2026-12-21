// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) test for the task-update poll of the desktop remote
// page (media/main.js): every getTaskUpdate may run the daemon's paid
// update agent, so without compact mode the poll runs only while the
// Task Info line of the running task stands open in the chat.  The
// side panel docked beside the chat asks for nothing.  On the desktop
// page a file opens in the content pane, beside the chat: the open
// line stays on screen, and the poll goes on at its pace, without an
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
  click,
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
  send(win, {type: 'setTaskText', text: 'write the report'});
  send(win, {type: 'clear', chat_id: 'chat-1'});
  const line = win.document.getElementById('task-info');
  const lineOpen = () =>
    line.parentNode.id === 'output' && !line.classList.contains('collapsed');
  assert.strictEqual(
    line.parentNode.id,
    'output',
    'the running task has its Task Info line in the chat',
  );
  clock.tick(POLL_MS);
  assert.strictEqual(
    polls(),
    0,
    'the docked side panel polls nothing while the line is folded',
  );
  click(win, line.querySelector('.tc-h'));
  assert.ok(lineOpen(), 'a click on its header opens the line');
  assert.strictEqual(polls(), 1, 'the open line of a running task polls');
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
  assert.ok(lineOpen(), 'the open line stays in the chat beside the file');
  assert.strictEqual(polls(), before, 'the open itself polls nothing');
  clock.tick(POLL_MS);
  assert.strictEqual(polls(), before + 1, 'the line is on screen: polled');
  clock.tick(POLL_MS * 2);
  assert.strictEqual(polls(), before + 3, 'and polled at the same pace');
  win.close();
  console.log('  ok - the task update is polled beside an open file');
}

console.log('metaPanelPoll_sweep1030');
testThePollGoesOnBesideAnOpenFile();

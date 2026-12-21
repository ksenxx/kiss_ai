// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end tests for the mobile remote webapp's side-panel drawer and
// the Task Info line of the chat (media/chat.html + media/main.js,
// remote mode below 900px):
//
// * the status-bar mirror still fills the #meta-list rows on mobile
//   (the hidden #tab-status-bar keeps updating underneath): they are
//   the rows of the Task Info line of the chat, not of the drawer;
// * switching to the desktop layout (matchMedia flip) closes the
//   drawer state, which the docked panel has no use for;
// * a desktop-sized remote page polls getTaskUpdate for the open Task
//   Info line of the running task; its docked side panel asks for
//   nothing.
//
// The drawer open/close flows, the 5s poll of the open line and the
// refresh button are covered by sidebarChatModeDrawerAndComposer.test.js.

'use strict';

const assert = require('assert');
const {
  makePage: makeHarnessPage,
  send,
  stubRaf,
  fakeIntervals,
  waitFor,
  fakeMatchMedia,
  click,
  byId,
} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {
  POLL_MS,
  drawerOpen,
  pollCount,
  lastPoll,
} = require('./remote_drawer_helpers');

const {test, report} = makeRunner();

function makePage(opts) {
  const {desktopMatches = false} = opts || {};
  let setDesktop;
  let timers;
  const {win, posted} = makeHarnessPage({
    bodyClass: 'remote-chat',
    extraScripts: ['marked.min.js'],
    beforeScripts(win) {
      stubRaf(win);
      setDesktop = fakeMatchMedia(win, desktopMatches);
      timers = fakeIntervals(win);
    },
  });
  return {win, posted, setDesktop, tick: timers.tick};
}

async function main() {
  await test('the Task Info line mirrors the (hidden) status-bar values on mobile', async () => {
    const wv = makePage();
    const win = wv.win;
    send(win, {
      type: 'configData',
      config: {work_dir: '/cfg/dir', max_budget: 42},
      apiKeys: {},
      machine: 'phone-host',
    });
    send(win, {type: 'status', running: true});
    send(win, {type: 'setTaskText', text: 'do something'});
    send(win, {type: 'clear', chat_id: 'chat-1'});
    send(win, {type: 'usage_info', total_tokens: 2000, cost: 0.25});
    const text = id => win.document.getElementById(id).textContent;
    // main.js mirrors the status-bar values into the rows through a
    // MutationObserver, which is delivered as a microtask.
    await waitFor(
      () => text('meta-tokens') === '2.00K' && text('meta-cost') === '$0.25',
      'the line never mirrored the status-bar tokens and cost',
    );
    assert.strictEqual(text('meta-tokens'), '2.00K');
    assert.strictEqual(text('meta-cost'), '$0.25');
    // The machine name sits in the status bar AND in the Machine row.
    assert.strictEqual(text('status-machine'), 'phone-host');
    assert.strictEqual(text('meta-machine'), 'phone-host');
    assert.strictEqual(text('meta-workdir'), '/cfg/dir');
    assert.strictEqual(text('meta-max-budget'), '$42.00');
    // The rows are those of the running task's Task Info line, in the
    // chat: the drawer lists none of them.
    const line = win.document.querySelector('#output > #task-info');
    assert.ok(line, 'the Task Info line stands in the chat');
    for (const id of [
      'meta-tokens',
      'meta-cost',
      'meta-machine',
      'meta-workdir',
      'meta-max-budget',
    ]) {
      assert.ok(line.contains(byId(win, id)), `#${id} is a row of the line`);
      assert.ok(
        !byId(win, 'meta-panel').contains(byId(win, id)),
        `#${id} is no row of the drawer`,
      );
    }
  });

  await test('switching to the desktop layout closes the drawer', () => {
    const wv = makePage();
    const win = wv.win;
    click(win, byId(win, 'meta-drawer-btn'));
    assert.ok(drawerOpen(win));
    wv.setDesktop(true);
    assert.ok(
      win.document.body.classList.contains('remote-desktop'),
      'the desktop class follows the media query',
    );
    assert.ok(!drawerOpen(win), 'desktop docking drops the drawer state');
  });

  await test('desktop remote polls for the open Task Info line, not for the docked panel', () => {
    const wv = makePage({desktopMatches: true});
    const win = wv.win;
    send(win, {
      type: 'configData',
      config: {work_dir: '/cfg/dir', max_budget: 42},
      apiKeys: {},
    });
    send(win, {type: 'status', running: true});
    send(win, {type: 'setTaskText', text: 'do something'});
    send(win, {type: 'clear', chat_id: 'chat-1'});
    wv.tick(POLL_MS);
    assert.strictEqual(
      pollCount(wv),
      0,
      'the docked desktop panel polls nothing for a running task',
    );
    click(win, win.document.querySelector('#output > #task-info > .tc-h'));
    assert.strictEqual(
      pollCount(wv),
      1,
      'the open Task Info line polls with no drawer involved',
    );
    wv.tick(POLL_MS);
    assert.strictEqual(pollCount(wv), 2, 'and keeps polling');
    assert.ok(!('workDir' in lastPoll(wv)));
  });

  report('remoteMetaMobileDrawer');
  process.exit(0);
}

main().catch(e => {
  console.error(e);
  process.exit(1);
});

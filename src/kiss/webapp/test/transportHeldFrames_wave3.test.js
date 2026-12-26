// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

/* global require */

// media/transport.js re-sends the batch it flushed on a reconnect when
// the socket dies before the server's `pong` confirms it.  A frame the
// page posted between that flush and the `pong` (a `submit`, a `stop`,
// a tab close) used to go straight out AND join the batch, so the next
// connection sent it a second time: a prompt the daemon had already
// started ran twice.  Such a frame now waits behind the batch and goes
// out exactly once: after the `pong`, or after the `pong` that confirms
// the batch re-sent on the next connection (wave 4: it never joins the
// re-sent batch, see transportUnconfirmedBatch_wave4.test.js).
//
// The tests every frame of a kind gets
// (transportHeldFramesLoopback_helpers.js) run on the real shim over a
// real WebSocket to a daemon's end on a loopback port, with the timers
// of the page.  The other cases run on the real shim over a fake
// WebSocket whose sockets are born CONNECTING
// (transport_page_helpers.js); their reconnect backoff timers are fired
// by hand.  transportHeldFramesEveryCommand_wave3.test.js checks that
// the frames of transportHeldFrames_helpers.js are one of every command
// of media/api.js.

const assert = require('assert');
const {
  WD,
  makeRunner,
  click,
  showPane,
  toast,
  question,
  questionButton,
  explorerRow,
  runMenuItem,
} = require('./ui_antipattern_harness');
const {makePage, stubRaf, fakeMatchMedia} = require('./simplify2_harness');
const {
  readShimJs,
  installFakeWebSocket,
  openNextSocket,
  frames,
  submitCount,
  settle,
} = require('./transport_page_helpers');
const {
  ONCE_FRAMES,
  BATCHED_GIVEN_UP,
  HELD_GIVEN_UP,
  GIVEN_UP_FRAMES,
  newPage,
  sentTypes,
} = require('./transportHeldFrames_helpers');
const {
  testOnceFrames,
  testGivenUpFrames,
  testHeldGivenUpFrames,
} = require('./transportHeldFramesLoopback_helpers');

// The chat.html pages a test built: the runner closes them when the
// test has ended, so a failed one leaves no page timer running.
const windows = [];
const {test, report} = makeRunner({windows});

/**
 * The daemon's side of a handshake on *sock*: `auth_ok`, then the `pong`
 * of the ping that ended the batch flushed on it, if there was one.
 */
function authenticate(sock) {
  sock.fireOpen();
  sock.fireMessage({type: 'auth_ok'});
  if (sentTypes(sock).includes('ping')) sock.fireMessage({type: 'pong'});
}

/**
 * chat.html with main.js and the tree menus on the real shim, its first
 * socket authenticated.  `sent(type)` is every frame of *type* the
 * daemon was sent so far, over all sockets.
 */
async function newAppPage() {
  const sockets = [];
  const {win} = makePage({
    bodyClass: 'remote-chat',
    extraScripts: ['contentContextMenu.js', 'treeContextMenu.js'],
    beforeScripts(w) {
      stubRaf(w);
      fakeMatchMedia(w, true);
      installFakeWebSocket(w, sockets, {connecting: true});
      w.eval(readShimJs()); // in place of makePage's recording transport
    },
  });
  windows.push(win);
  authenticate(sockets[0]);
  // The shim hands main.js its events once jsdom has ended the page load.
  await settle();
  return {
    win,
    sockets,
    sent: type => sockets.flatMap(frames).filter(f => f.type === type),
  };
}

async function main() {
  await test(
    'a submit posted before the pong goes out once when the socket dies ' +
      'and the batch is re-sent',
    async () => {
      const {window, sockets, timers, transport} = newPage();
      transport.postMessage({type: 'saveConfig', config: {value: 'A'}});
      sockets[0].fireOpen();
      sockets[0].fireMessage({type: 'auth_ok'});
      transport.postMessage({type: 'submit', prompt: 'run once'});
      assert.deepStrictEqual(
        sentTypes(sockets[0]),
        ['saveConfig', 'ping'],
        'the submit waits behind the unconfirmed batch',
      );
      sockets[0].fireClose(); // died before the pong
      const next = openNextSocket(sockets, timers, 0);
      next.fireOpen();
      next.fireMessage({type: 'auth_ok'});
      assert.deepStrictEqual(sentTypes(next), ['saveConfig', 'ping']);
      next.fireMessage({type: 'pong'});
      assert.deepStrictEqual(sentTypes(next), ['saveConfig', 'ping', 'submit']);
      assert.strictEqual(submitCount(sockets), 1, 'the prompt runs once');
      window.close();
    },
  );

  await test(
    'frames held behind the batch go out once, in order, when the pong ' +
      'arrives, and a later reconnect re-sends none of them',
    async () => {
      const {window, sockets, timers, transport} = newPage();
      transport.postMessage({type: 'saveConfig', config: {value: 'A'}});
      sockets[0].fireOpen();
      sockets[0].fireMessage({type: 'auth_ok'});
      transport.postMessage({type: 'submit', prompt: 'first'});
      transport.postMessage({type: 'stop'});
      sockets[0].fireMessage({type: 'pong'});
      assert.deepStrictEqual(sentTypes(sockets[0]), [
        'saveConfig',
        'ping',
        'submit',
        'stop',
      ]);
      // Confirmed: a frame posted now goes straight out.
      transport.postMessage({type: 'getConfig'});
      assert.strictEqual(sentTypes(sockets[0]).at(-1), 'getConfig');
      sockets[0].fireClose();
      const next = openNextSocket(sockets, timers, 0);
      next.fireOpen();
      next.fireMessage({type: 'auth_ok'});
      assert.deepStrictEqual(sentTypes(next), [], 'nothing is owed any more');
      assert.strictEqual(submitCount(sockets), 1);
      window.close();
    },
  );

  await test('with no batch to confirm, a frame posted after auth_ok goes straight out', async () => {
    const {window, sockets, transport} = newPage();
    sockets[0].fireOpen();
    sockets[0].fireMessage({type: 'auth_ok'});
    transport.postMessage({type: 'submit', prompt: 'live'});
    assert.deepStrictEqual(sentTypes(sockets[0]), ['submit']);
    window.close();
  });

  await testOnceFrames(test, ONCE_FRAMES);

  await testGivenUpFrames(test, GIVEN_UP_FRAMES);

  for (const frame of BATCHED_GIVEN_UP) {
    await test(
      `a ${frame.type} main.js has given up on is forgotten wherever it ` +
        'waits: in a batch no pong has confirmed, or held behind one',
      async () => {
        const {window, sockets, timers, transport} = newPage();
        transport.postMessage(frame); // before the handshake: in its batch
        transport.postMessage({type: 'saveConfig', config: {value: 'A'}});
        sockets[0].fireOpen();
        sockets[0].fireMessage({type: 'auth_ok'});
        assert.deepStrictEqual(sentTypes(sockets[0]), [
          frame.type,
          'saveConfig',
          'ping',
        ]);
        transport.postMessage(frame); // held behind the unconfirmed batch
        // A wake-up replaces the dying socket before its onclose fires.
        sockets[0].readyState = window.WebSocket.CLOSING;
        window.dispatchEvent(new window.Event('focus'));
        sockets[1].fireOpen();
        sockets[1].fireMessage({type: 'auth_ok'});
        assert.deepStrictEqual(
          sentTypes(sockets[1]),
          ['saveConfig', 'ping'],
          'the batch again, less the request given up',
        );
        transport.postMessage(frame); // held behind the unconfirmed batch
        sockets[1].fireClose(); // died before the pong
        const third = openNextSocket(sockets, timers, 1);
        third.fireOpen();
        third.fireMessage({type: 'auth_ok'});
        third.fireMessage({type: 'pong'});
        assert.deepStrictEqual(sentTypes(third), ['saveConfig', 'ping']);
        window.close();
      },
    );
  }

  await testHeldGivenUpFrames(test, HELD_GIVEN_UP);

  await test(
    'on the page: an Explorer delete confirmed while the socket is CLOSING ' +
      'is reported as not completed and never reaches the daemon; the ' +
      'retry goes out once and its reply is acted on',
    async () => {
      const {win, sockets, sent} = await newAppPage();
      // Answer the newest listing the page asked for, as the daemon does.
      const listFolder = sock => {
        const asked = sent('listDir').pop();
        sock.fireMessage({
          type: 'dirListing',
          token: asked.token,
          path: asked.path,
          root: asked.path,
          entries: [{name: 'foo.py', path: WD + '/foo.py', isDir: false}],
        });
      };
      sockets[0].fireMessage({type: 'configData', config: {work_dir: WD}});
      showPane(win, 'meta-explorer-tab');
      listFolder(sockets[0]);
      runMenuItem(win, explorerRow(win, WD + '/foo.py'), 'Delete');
      // The question is asked in the entry's own row, not as a
      // notification.
      const deleteQuestion = () => {
        const asked = question(win, 'fs-delete');
        assert.strictEqual(asked.parentNode, explorerRow(win, WD + '/foo.py'));
        assert.strictEqual(toast(win, 'fs-delete'), null);
        return asked;
      };
      // The server began the close handshake; onclose has not fired.
      sockets[0].readyState = win.WebSocket.CLOSING;
      click(win, questionButton(deleteQuestion(), 'Delete'));
      assert.deepStrictEqual(sent('fsAction'), [], 'it waits in the shim');
      sockets[0].fireClose();
      assert.strictEqual(
        toast(win, 'sidebar-action-error').querySelector(
          '.kiss-notification-message',
        ).textContent,
        'The server connection dropped; the pending Explorer/Git action was ' +
          'not completed. Try again once it reconnects.',
      );
      win.dispatchEvent(new win.Event('focus')); // the user is back
      authenticate(sockets[1]);
      listFolder(sockets[1]); // the reconnect lists the tree again
      assert.deepStrictEqual(
        sent('fsAction'),
        [],
        'what the user was told had not been done is not done behind them',
      );
      runMenuItem(win, explorerRow(win, WD + '/foo.py'), 'Delete');
      click(win, questionButton(deleteQuestion(), 'Delete'));
      const retries = sent('fsAction');
      assert.strictEqual(retries.length, 1, 'the retry, once');
      const listed = sent('listDir').length;
      sockets[1].fireMessage({
        type: 'fsResult',
        token: retries[0].token,
        action: 'delete',
        path: WD + '/foo.py',
      });
      assert.ok(
        sent('listDir').length > listed,
        'the reply finds its request: the tree is listed again',
      );
    },
  );

  // Audit 2026-12-13 (W5-3): main.js forgets its unanswered file-link
  // checks at a drop and asks them again on the next connection.  One
  // the shim still held (behind a batch whose pong was lost) went out
  // as well: two checks for the one main.js awaited, so each answer
  // was taken for the check after its own, and a machine's refusal of
  // a later check (it names no path) released nothing.
  for (const lostPong of [false, true]) {
    await test(
      'on the page: the file links whose check an outage swallowed are ' +
        'asked about once on the next connection' +
        (lostPong ? ', also when the one before it died before its pong' : ''),
      async () => {
        const {win, sockets, sent} = await newAppPage();
        const tabId = win._testApi.getActiveTabId();
        let sock = sockets[0];
        // The chat runs on a registered machine: its links are checked there.
        const dirs = {workDir: '/box/work', recentWorkDirs: [], error: ''};
        sock.fireMessage({type: 'tabMachine', tabId, machine: 'box'});
        sock.fireMessage({type: 'machineWorkDirs', machine: 'box', ...dirs});
        const mention = text => {
          sock.fireMessage({type: 'prompt', text, tabId});
          sock.fireMessage({type: 'text_end', tabId});
        };
        const reconnect = () => {
          win.dispatchEvent(new win.Event('online'));
          sock = sockets.at(-1);
          sock.fireOpen();
          sock.fireMessage({type: 'auth_ok'});
        };
        const answer = reply =>
          sock.fireMessage({
            type: 'pathsExist',
            tabId,
            machine: 'box',
            ...reply,
          });
        mention('see reports/doc-a.txt');
        sock.fireClose(); // the answer is lost with the connection
        // A command queued during the outage makes the reconnect's
        // batch: the check asked again waits behind it for the pong.
        win.acquireTransport().postMessage({type: 'getConfig'});
        reconnect();
        if (lostPong) {
          sock.fireClose();
          reconnect();
        }
        sock.fireMessage({type: 'pong'});
        mention('and reports/doc-b.txt');
        assert.deepStrictEqual(
          frames(sock)
            .filter(f => f.type === 'checkPaths')
            .map(f => f.paths),
          [['reports/doc-a.txt'], ['reports/doc-b.txt']],
          'BUG - the check main.js gave up at the drop was sent as well',
        );
        answer({workDir: '/box/work', results: {'reports/doc-a.txt': true}});
        answer({error: 'unreachable'}); // the machine refuses the second
        const asked = sent('checkPaths').length;
        mention('again reports/doc-b.txt');
        assert.strictEqual(
          sent('checkPaths').length,
          asked + 1,
          'BUG - the refused check still stands in for the next one of its path',
        );
        answer({workDir: '/box/work', results: {'reports/doc-b.txt': true}});
        assert.strictEqual(
          win.document.querySelectorAll('#output [data-path]').length,
          3,
          'every mention is a link',
        );
      },
    );
  }

  // Audit 2026-12-21 (P260-8): main.js asks for an awaited replayed
  // picture again at every drop.  The copy the shim still held went out
  // as well, one more for every connection that died before its auth.
  await test(
    'on the page: a replayed picture awaited over repeated failed ' +
      'reconnects is asked for once when the daemon is back',
    async () => {
      const {win, sockets, sent} = await newAppPage();
      const tabId = win._testApi.getActiveTabId();
      sockets[0].fireMessage({
        type: 'task_events',
        tabId,
        task_id: 't1',
        task: 'images',
        events: [
          {type: 'tool_call', name: 'screenshot'},
          {
            type: 'tool_result',
            tool_name: 'screenshot',
            content: 'image',
            images: [{mime: 'image/png', lazy: {taskId: 't1', index: 0}}],
          },
        ],
      });
      assert.strictEqual(sent('getReplayImage').length, 1, 'asked at once');
      sockets[0].fireClose();
      for (let drop = 0; drop < 3; drop++) {
        win.dispatchEvent(new win.Event('online'));
        sockets.at(-1).fireOpen();
        sockets.at(-1).fireClose(); // died before its auth_ok
      }
      win.dispatchEvent(new win.Event('online'));
      authenticate(sockets.at(-1));
      const asked = frames(sockets.at(-1)).filter(
        f => f.type === 'getReplayImage',
      );
      assert.strictEqual(
        asked.length,
        1,
        'BUG - every given-up request of the outages was sent',
      );
    },
  );

  // Audit 2026-12-13 (W6-2): a Stop names no run.  One clicked while
  // the daemon was unreachable travelled in the reconnect's batch, so a
  // connection that died before its pong sent it a second time: to the
  // task started on the tab since the first copy stopped the one the
  // click was for.
  await test(
    'on the page: a Stop clicked while the daemon is unreachable reaches ' +
      'it once, also when the next connection died before its pong',
    async () => {
      const {win, sockets, sent} = await newAppPage();
      const tabId = win._testApi.getActiveTabId();
      const reconnect = () => {
        win.dispatchEvent(new win.Event('online'));
        const sock = sockets.at(-1);
        sock.fireOpen();
        sock.fireMessage({type: 'auth_ok'});
        return sock;
      };
      sockets[0].fireMessage({type: 'status', running: true, tabId});
      sockets[0].fireClose();
      click(win, win.document.getElementById('stop-btn'));
      reconnect().fireClose(); // the daemon would have acted; the pong never came
      reconnect().fireMessage({type: 'pong'});
      assert.deepStrictEqual(
        sent('stop').map(f => f.tabId),
        [tabId],
        'BUG - one click was sent twice: its copy stops the next task of the tab',
      );
    },
  );

  await test(
    'a cron run_now posted while disconnected waits behind the batch with ' +
      'every frame after it, and a lost pong re-sends the batch alone',
    async () => {
      const {window, sockets, timers, transport} = newPage();
      sockets[0].fireOpen();
      sockets[0].fireMessage({type: 'auth_ok'});
      sockets[0].fireClose();
      transport.postMessage({type: 'saveConfig', config: {value: 'A'}});
      transport.postMessage({
        type: 'cronAction',
        action: 'run_now',
        jobId: 'j',
      });
      transport.postMessage({type: 'getCronJobs'}); // keeps its place
      const second = openNextSocket(sockets, timers, 0);
      second.fireOpen();
      second.fireMessage({type: 'auth_ok'});
      assert.deepStrictEqual(sentTypes(second), ['saveConfig', 'ping']);
      second.fireClose(); // died before the pong
      const third = openNextSocket(sockets, timers, 1);
      third.fireOpen();
      third.fireMessage({type: 'auth_ok'});
      assert.deepStrictEqual(sentTypes(third), ['saveConfig', 'ping']);
      third.fireMessage({type: 'pong'});
      assert.deepStrictEqual(sentTypes(third), [
        'saveConfig',
        'ping',
        'cronAction',
        'getCronJobs',
      ]);
      assert.strictEqual(
        sockets.flatMap(frames).filter(f => f.type === 'cronAction').length,
        1,
        'the job runs once',
      );
      window.close();
    },
  );

  report('transportHeldFrames_wave3');
}

main();

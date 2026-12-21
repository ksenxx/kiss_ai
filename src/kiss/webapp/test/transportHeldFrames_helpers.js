// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// What the suites of the frames media/transport.js holds back or gives
// up share (transportHeldFrames_wave3.test.js,
// transportHeldFramesEveryCommand_wave3.test.js): one frame of every
// command of each kind, the page on the real shim, and the tests every
// frame of a kind gets.

const assert = require('assert');
const {
  newAuthDom,
  bootShim,
  installFakeWebSocket,
  installFakeTimers,
  openNextSocket,
  frames,
} = require('./transport_page_helpers');

// One frame of every command a re-sent batch must never carry.  The
// daemon would run the action again (a prompt, an answer, a Stop, which
// names no run: its copy would stop the task started on the tab since
// the one the click was for, a keystroke,
// a browser Back, Forward or New-tab click, a click on the Office
// button, a daemon restart or update,
// a worktree, commit, cron or connector action, a sign-in step, a tunnel
// switched or signed in again, the sign-in that waits there abandoned
// (one another surface started since), a paid
// transcription, task update or model call of KISS Office, a file or
// model usage count, a click on a suggestion), would
// take back the folder or the model another surface picked for the
// chat since, or
// would refuse the second delivery of the very change the first one made (a
// promptlet edit or delete, a custom model added, a skill, an
// extension or a plugin checked and installed, or deleted: the second
// delete would be refused, or take what was added again since; the
// edit of a waiting message, which the agent may have read since).  The
// Explorer and Git actions, a project's save (a
// project created a second time) and what the Machines pane
// asks of a machine (restarted again once it is back up) are once-only
// too; they are among GIVEN_UP_FRAMES below.
const ONCE_FRAMES = [
  {type: 'submit', prompt: 'run once'},
  {type: 'stop', tabId: 'chat-1'},
  {type: 'appendUserMessage', tabId: 'chat-1', prompt: 'steer once'},
  {type: 'editSteerMessage', tabId: 'chat-1', promptIds: ['p-1'], text: 'reworded'},
  {type: 'userAnswer', tabId: 'chat-1', answer: 'yes'},
  {type: 'newChat', tabId: 'chat-2'},
  {type: 'cronAction', action: 'run_now', jobId: 'j'},
  {type: 'appAction', action: 'disconnect', app: 'slack'},
  {type: 'addTrick', text: 'a promptlet'},
  {type: 'editTrick', text: 'a promptlet', newText: 'reworded'},
  {type: 'deleteTrick', text: 'a promptlet'},
  {type: 'saveMyModel', name: 'my-model'},
  {type: 'selectModel', tabId: 'chat-1', model: 'my-model'},
  {type: 'pickWorkDir', tabId: 'chat-1', workDir: '/work/other'},
  {type: 'recordFileUsage', path: 'a.txt'},
  {type: 'recommendationClicked', task: 'Fix the parser', position: 1, shown: 20},
  {type: 'getTaskUpdate', tabId: 'chat-1', refresh: true},
  {type: 'installSkill', id: 'acme/skills/pdf'},
  {type: 'deleteSkill', name: 'pdf', source: 'user'},
  {type: 'installPackage', kind: 'extension', id: 'acme/tools'},
  {type: 'deletePackage', kind: 'plugin', name: 'hookify'},
  {type: 'voiceTranscribe', audio: 'UklGRg=='},
  {type: 'voiceStream', round: 1, audio: 'UklGRg=='},
  {type: 'startCodexLogin'},
  {type: 'setTunnelMode', mode: 'cloudflare'},
  {type: 'startTunnelLogin', provider: 'google', server: 'https://tunnel.example.test', name: ''},
  {type: 'cancelTunnelLogin'},
  {type: 'tunnelLogout'},
  {type: 'openExternal', url: 'https://example.test/'},
  {type: 'openInBrowser', path: 'page.html'},
  {type: 'openWithDefaultApp', path: 'report.docx'},
  {type: 'shareChat', tabId: 'chat-1', html: '<p>chat</p>'},
  {type: 'browserOpen', url: ''},
  {type: 'officeOpen', theme: 'dark'},
  {type: 'connectOpen', theme: 'dark'},
  {type: 'officeAi', op: 'chat', bridge: 'office-1', id: '1', request: {messages: []}},
  {type: 'browserNavigate', tab_id: 'browser-1', action: 'back', url: ''},
  {type: 'browserNavigate', tab_id: 'browser-1', action: 'forward', url: ''},
  {type: 'browserInput', tab_id: 'browser-1', event: {kind: 'key', key: 'a'}},
  {type: 'terminalInput', tab_id: 'terminal-1', data: 'ls\r'},
  {type: 'serverReset'},
  {type: 'runUpdate'},
  {type: 'updateWhenIdle'},
  {type: 'updateModels'},
  {type: 'worktreeAction', action: 'merge', tabId: 'chat-1'},
  {type: 'autocommitAction', tabId: 'chat-1'},
  {type: 'createPrAction', tabId: 'chat-1'},
  {type: 'signinLogin', provider: 'x'},
  {type: 'signinPaste', text: 'code-123'},
  {type: 'signinCancel'},
];

// The requests main.js gives up the moment it hears that the connection
// is gone: a file save ("Save failed: the server connection dropped"),
// whatever the Explorer or the Source Control view awaited a reply to
// ("the pending Explorer/Git action was not completed. Try again once
// it reconnects"), a project's save ("The server connection dropped
// before this save was confirmed") or what the Machines pane asked of
// a machine ("The daemon of this machine went away before it
// answered.": the row is free for another try).  Its reply would find
// no request any more.  The check of a transcript's file links goes
// the same way: main.js asks it again on the next connection, where a
// second one sent from here would shift the answers, which it tells
// apart by their order (the page's own test is in
// transportHeldFrames_wave3.test.js).
const SAVE_FRAME = {
  type: 'saveFile',
  path: 'notes.txt',
  content: 'new text',
  token: 'tab:1',
};
const SHOW_FRAME = {type: 'gitShow', sha: 'abc1234', token: 'show:1'};
const PASTE_FRAME = {
  type: 'fsAction',
  action: 'copy',
  path: '/workspace/a.txt',
  dest: '/workspace',
  token: 'fs:1',
};
const PICK_FRAME = {
  type: 'gitAction',
  action: 'cherryPick',
  sha: 'abc1234',
  token: 'git:1',
};
const PROJECT_FRAME = {
  type: 'saveProject',
  project: {name: 'Paper'},
  requestId: 'project-save-1',
};
const REBOOT_FRAME = {type: 'machineAction', action: 'reboot', name: 'box'};
const CHECK_FRAME = {
  type: 'checkPaths',
  paths: ['notes.txt'],
  workDir: '/workspace',
  tabId: 'chat-1',
};
// Posted while the daemon is unreachable, a file save, a show or a
// file-link check travels in the reconnect's batch; a paste, a
// cherry-pick, a project's save or a machine's restart waits for its
// pong (the daemon would act twice on a re-sent one).
const BATCHED_GIVEN_UP = [SAVE_FRAME, SHOW_FRAME, CHECK_FRAME];
const HELD_GIVEN_UP = [PASTE_FRAME, PICK_FRAME, PROJECT_FRAME, REBOOT_FRAME];
const GIVEN_UP_FRAMES = [...BATCHED_GIVEN_UP, ...HELD_GIVEN_UP];

// Every other command of the page (media/api.js).  A second delivery
// changes nothing: a read, a setting that names its value, a close or a
// delete of what is already gone, an open the daemon re-attaches, a
// Delete or a Force of a message the agent has read meanwhile, a sync
// of the connectors with KISS Connect, which are then in step.  These
// travel in the batch, which is re-sent until a pong confirms it.
const REPLAYABLE = [
  'interruptTool',
  'deleteSteerMessage',
  'forceSteerMessage',
  'openTab',
  'closeTab',
  'resumeSession',
  'ready',
  'getHistory',
  'getAdjacentTask',
  'setFavorite',
  'setChatSummary',
  'setChatFavorite',
  'setPinned',
  'setChatPinned',
  'getTaskTags',
  'setTaskTags',
  'setTaskBudget',
  'deleteTask',
  'deleteChat',
  'getProjects',
  'deleteProject',
  'setProjectPinned',
  'setChatProject',
  'getInputHistory',
  'getSeaCommands',
  'getWelcomeInfo',
  'getModels',
  'getConfig',
  'saveConfig',
  'getMyModels',
  'getClaudeCodeStatus',
  'getClaudeCodeUsage',
  'getCodexStatus',
  'getTunnelStatus',
  'deleteMyModel',
  'setWorkDir',
  'setMachine',
  'getFiles',
  'openFile',
  'stageHtmlView',
  'getReplayImage',
  'getTaskEvents',
  'getTaskTimeline',
  'getCronJobs',
  'getMachines',
  'getMachineLoad',
  'getMachineWorkDirs',
  'getBrandLogos',
  'getAppsStatus',
  'connectSync',
  'getSkills',
  'searchSkills',
  'getPackages',
  'searchPackages',
  'getSpendReport',
  'getRecommendations',
  'listDir',
  'gitStatus',
  'gitLog',
  'shareChatTasks',
  'complete',
  'snoozeUpdate',
  'tipsOptOut',
  'dismissNotice',
  'browserClose',
  'browserViewport',
  'browserFrameAck',
  'terminalOpen',
  'terminalResize',
  'terminalClose',
];

/** A page on the real shim; sockets are born CONNECTING, timers recorded. */
function newPage() {
  const {window} = newAuthDom('https://example.test/');
  const sockets = [];
  installFakeWebSocket(window, sockets, {connecting: true});
  const timers = installFakeTimers(window);
  bootShim(window);
  return {window, sockets, timers, transport: window.acquireTransport()};
}

/** The frame types one socket carried after its auth frame. */
function sentTypes(sock) {
  return frames(sock)
    .slice(1)
    .map(f => f.type);
}

/**
 * Post *frame* while the socket is CLOSING (the server began the close
 * handshake; onclose has not fired, so main.js has not heard of the
 * drop), let the next connection die before its pong and the third get
 * one.  Return the frame types each socket carried (the third's before
 * and after its pong) and every frame of *frame*'s type that went out.
 */
function postWhileClosing(frame) {
  const {window, sockets, timers, transport} = newPage();
  sockets[0].fireOpen();
  sockets[0].fireMessage({type: 'auth_ok'});
  sockets[0].readyState = window.WebSocket.CLOSING;
  transport.postMessage(frame);
  sockets[0].fireClose();
  const second = openNextSocket(sockets, timers, 0);
  second.fireOpen();
  second.fireMessage({type: 'auth_ok'});
  second.fireClose(); // the daemon would have acted; the pong never came
  const third = openNextSocket(sockets, timers, 1);
  third.fireOpen();
  third.fireMessage({type: 'auth_ok'});
  const beforePong = sentTypes(third);
  third.fireMessage({type: 'pong'});
  window.close();
  return {
    closing: sentTypes(sockets[0]),
    second: sentTypes(second),
    beforePong,
    third: sentTypes(third),
    sent: sockets.flatMap(frames).filter(f => f.type === frame.type),
  };
}

/**
 * One test per frame of `list`, each a command a re-sent batch must
 * never carry.
 */
async function testOnceFrames(test, list) {
  for (const frame of list) {
    await test(
      `${frame.type}${frame.action ? ':' + frame.action : ''} posted while ` +
        'the socket is CLOSING (main.js has not heard of the drop yet) ' +
        'never joins a re-sent batch: it goes out once, after a pong',
      async () => {
        assert.deepStrictEqual(postWhileClosing(frame), {
          closing: [],
          second: ['ping'], // not in the batch: the ping alone asks for the pong
          beforePong: ['ping'],
          third: ['ping', frame.type],
          sent: [frame], // one user action is one command, as posted
        });
      },
    );
  }
}

/**
 * One test per frame of `list`, each a request main.js gives up when
 * it hears that the connection is gone.
 */
async function testGivenUpFrames(test, list) {
  for (const frame of list) {
    await test(
      `${frame.type} still queued when main.js hears that the connection ` +
        'is gone (it gives the request up there and then) is never sent; ' +
        'the one the user makes once it is back is delivered, once',
      async () => {
        const {window, sockets, timers, transport} = newPage();
        const told = [];
        window.addEventListener('message', e => {
          if (e.data.type === 'daemonStatus') told.push(e.data.connected);
        });
        sockets[0].fireOpen();
        sockets[0].fireMessage({type: 'auth_ok'});
        sockets[0].readyState = window.WebSocket.CLOSING;
        transport.postMessage(frame); // main.js has not heard of the drop
        sockets[0].fireClose();
        assert.deepStrictEqual(told, [true, false]);
        const second = openNextSocket(sockets, timers, 0);
        second.fireOpen();
        second.fireMessage({type: 'auth_ok'});
        assert.deepStrictEqual(sentTypes(second), [], 'it was given up');
        transport.postMessage(frame); // the user asks again
        assert.deepStrictEqual(
          sockets.flatMap(frames).filter(f => f.type === frame.type),
          [frame],
          'the one request main.js still awaits',
        );
        window.close();
      },
    );
  }
}

/**
 * One test per frame of `list`, each a request main.js gives up that
 * waits for its pong when it is posted while the daemon is unreachable.
 */
async function testHeldGivenUpFrames(test, list) {
  for (const frame of list) {
    await test(
      `${frame.type} posted under the reconnecting banner goes out once, ` +
        'after the pong of the next connection; when that connection dies ' +
        'before its pong main.js gives the request up, and so does the shim',
      async () => {
        const {window, sockets, timers, transport} = newPage();
        sockets[0].fireOpen();
        sockets[0].fireMessage({type: 'auth_ok'});
        sockets[0].fireClose(); // main.js hears of the drop: the banner
        transport.postMessage(frame);
        const second = openNextSocket(sockets, timers, 0);
        second.fireOpen();
        second.fireMessage({type: 'auth_ok'});
        assert.deepStrictEqual(sentTypes(second), ['ping'], 'held back');
        second.fireMessage({type: 'pong'});
        assert.deepStrictEqual(sentTypes(second), ['ping', frame.type]);
        // The same again, but this time the pong never comes.
        second.fireClose();
        transport.postMessage(frame);
        const third = openNextSocket(sockets, timers, 1);
        third.fireOpen();
        third.fireMessage({type: 'auth_ok'});
        assert.deepStrictEqual(sentTypes(third), ['ping'], 'held back');
        third.fireClose(); // main.js: "not completed. Try again ..."
        const fourth = openNextSocket(sockets, timers, 2);
        fourth.fireOpen();
        fourth.fireMessage({type: 'auth_ok'});
        assert.deepStrictEqual(sentTypes(fourth), [], 'nothing is owed');
        assert.deepStrictEqual(
          sockets.flatMap(frames).filter(f => f.type === frame.type),
          [frame],
          'the one a pong let through',
        );
        window.close();
      },
    );
  }
}

module.exports = {
  ONCE_FRAMES,
  BATCHED_GIVEN_UP,
  HELD_GIVEN_UP,
  GIVEN_UP_FRAMES,
  REPLAYABLE,
  newPage,
  sentTypes,
  testOnceFrames,
  testGivenUpFrames,
  testHeldGivenUpFrames,
};

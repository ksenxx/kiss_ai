// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// What the suites of the frames media/transport.js holds back or gives
// up share (transportHeldFrames_wave3.test.js,
// transportHeldFramesEveryCommand_wave3.test.js): one frame of every
// command of each kind, and the page on the real shim over a fake
// WebSocket.  The tests every frame of a kind gets run over a real
// one: they are in transportHeldFramesLoopback_helpers.js.

const {bootShim, connectingPage, frames} = require('./transport_page_helpers');

// One frame of every command a re-sent batch must never carry.  The
// daemon would run the action again (a prompt, an answer, a Stop, which
// names no run: its copy would stop the task started on the tab since
// the one the click was for, a keystroke,
// a browser Back, Forward or New-tab click, a daemon restart or update,
// a worktree, commit, cron or connector action, a sign-in step, a tunnel
// switched or signed in again, the sign-in that waits there abandoned
// (one another surface started since), a paid
// transcription, task update or model call of KISS Office, a file or
// model usage count, a click on a suggestion), would
// take back the folder or the model another surface picked for the
// chat since, or
// would refuse the second delivery of the very change the first one made (a
// promptlet edit or delete, a custom model added or deleted, a skill, an
// extension or a plugin checked and installed, or deleted: the second
// delete would be refused, or take what was added again since; the
// edit of a waiting message, which the agent may have read since).  The
// Explorer and Git actions, a project's save (a
// project created a second time), what the Machines pane
// asks of a machine (restarted again once it is back up), a press
// on a tile of KISS Office (a second tab of the app) and a sync with
// Google (refused while the first one runs) are once-only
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
  {type: 'deleteMyModel', name: 'my-model'},
  {type: 'selectModel', tabId: 'chat-1', model: 'my-model'},
  {type: 'pickWorkDir', tabId: 'chat-1', workDir: '/work/other'},
  {type: 'setWorkDir', workDir: '/work/other', machine: 'box', token: 'workdir:1'},
  {type: 'recordFileUsage', path: 'a.txt'},
  {type: 'recommendationClicked', task: 'Fix the parser', position: 1, shown: 20},
  {type: 'recommendationSeen', task: 'Fix the parser'},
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
// transportHeldFrames_wave3.test.js).  So does the app of KISS Office
// a tile asked for: main.js forgets at a drop which apps it asked for
// and asks again at the next press, and one sent from here would reach
// the daemon beside it, which opens one app at a time for a page.  And
// so does a sync with Google: main.js answers at a drop every sync it
// asked for, as lost, and one sent from here would run behind the
// user, whose next press would be refused while it does.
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
const OFFICE_FRAME = {type: 'officeOpen', app: 'doc', theme: 'dark'};
const GOOGLE_FRAME = {type: 'googleSync', app: 'drive'};
const CHECK_FRAME = {
  type: 'checkPaths',
  paths: ['notes.txt'],
  workDir: '/workspace',
  tabId: 'chat-1',
};
// A lazy panel's events and a replayed picture, which main.js asks for
// again under a new token at every drop.
const EVENTS_FRAME = {
  type: 'getTaskEvents',
  taskId: 't1',
  tabId: 'chat-1',
  token: 'lazy-1',
};
const IMAGE_FRAME = {
  type: 'getReplayImage',
  taskId: 't1',
  index: 0,
  tabId: 'chat-1',
  token: 'rimg-1',
};
// The edits of a task's tags and budget, whose row main.js frees at
// the drop for another try.
const TAGS_FRAME = {type: 'setTaskTags', taskId: 't1', tags: ['bug']};
const BUDGET_FRAME = {type: 'setTaskBudget', taskId: 't1', maxBudget: 5};
// Posted while the daemon is unreachable, a file save, a show, a
// file-link check or a lazy read travels in the reconnect's batch; a paste, a
// cherry-pick, a project's save, a machine's restart, an app of
// KISS Office or a sync with Google waits for its pong (the daemon
// would act twice on a re-sent one).
const BATCHED_GIVEN_UP = [
  SAVE_FRAME,
  SHOW_FRAME,
  CHECK_FRAME,
  EVENTS_FRAME,
  IMAGE_FRAME,
  TAGS_FRAME,
  BUDGET_FRAME,
];
const HELD_GIVEN_UP = [
  PASTE_FRAME,
  PICK_FRAME,
  PROJECT_FRAME,
  REBOOT_FRAME,
  OFFICE_FRAME,
  GOOGLE_FRAME,
];
const GIVEN_UP_FRAMES = [...BATCHED_GIVEN_UP, ...HELD_GIVEN_UP];

// Every other command of the page (media/api.js).  A second delivery
// changes nothing: a read, a setting that names its value, a close or a
// delete of what is already gone, an open the daemon re-attaches, a
// Delete or a Force of a message the agent has read meanwhile, a sync
// of the connectors with KISS Connect, which are then in step, the
// documents the page made of the user's Google files, noted once
// more, a file of an Office of old converted once more (main.js sends
// that command on the live connection alone, askOfficeConvert, and
// drops the answer of a conversion it gave up at a drop).  These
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
  'setMachine',
  'getFiles',
  'openFile',
  'stageHtmlView',
  'getTaskTimeline',
  'getCronJobs',
  'getMachines',
  'getMachineLoad',
  'getMachineWorkDirs',
  'getBrandLogos',
  'getAppsStatus',
  'connectSync',
  'googleSyncNote',
  'officeConvert',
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
  const page = connectingPage();
  bootShim(page.window);
  return {...page, transport: page.window.acquireTransport()};
}

/** The frame types one socket carried after its auth frame. */
function sentTypes(sock) {
  return frames(sock)
    .slice(1)
    .map(f => f.type);
}

module.exports = {
  ONCE_FRAMES,
  BATCHED_GIVEN_UP,
  HELD_GIVEN_UP,
  GIVEN_UP_FRAMES,
  REPLAYABLE,
  newPage,
  sentTypes,
};

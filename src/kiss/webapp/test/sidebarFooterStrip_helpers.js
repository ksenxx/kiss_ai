// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// What the suites of the strip under the sections of the task-info
// panel share (sidebarFooterStrip*.test.js): the buttons of the strip,
// the tiles of that panel's Apps tab, the rows over the Chats list and
// the page.

'use strict';

const {
  makePage,
  byId,
  openChat,
  stubRaf,
  stubDesktop,
  stubMonaco,
  installXtermStub,
} = require('./simplify2_harness');

// The buttons of the strip (#meta-footer), left to right: each by its
// id, a font button, which has none, by its step.
const STRIP_BUTTONS = [
  'app-refresh-btn',
  'theme-btn',
  'contrast-btn',
  'theme-auto-btn',
  'font-step -1',
  'font-step 1',
];
// The tiles of the Apps grid (#meta-launcher) of a release, as the
// grid shows them: the free apps by the name under the icon, then the
// features of the enterprise version by name.  Each by its id, that
// name and, for a feature of the enterprise version, the name the
// notice calls it by.
const APP_TILES = [
  ['browser-btn', 'Browser', undefined],
  ['connectors-app-btn', 'Connectors', undefined],
  ['explorer-app-btn', 'Explorer', undefined],
  ['extensions-app-btn', 'Extensions', undefined],
  ['machines-app-btn', 'Machines', undefined],
  ['plugins-app-btn', 'Plugins', undefined],
  ['schedule-app-btn', 'Schedule', undefined],
  ['skills-app-btn', 'Skills', undefined],
  ['source-control-app-btn', 'Source Control', undefined],
  ['spend-app-btn', 'Spend', undefined],
  ['terminal-btn', 'Terminal', undefined],
  ['simpleapp-btn', 'Baby TV', 'Baby TV'],
  ['calendar-btn', 'Calendar', 'KISS Calendar'],
  ['chat-btn', 'Chat', 'KISS Chat'],
  ['connect-btn', 'Connect', 'KISS Connect'],
  ['documents-btn', 'Documents', 'KISS Documents'],
  ['drive-btn', 'Drive', 'KISS Drive'],
  ['meetings-btn', 'Meetings', 'KISS Meetings'],
  ['presentations-btn', 'Presentations', 'KISS Presentations'],
  ['sdlc-btn', 'SDLC', 'SDLC'],
  ['spreadsheets-btn', 'Spreadsheets', 'KISS Spreadsheets'],
];
// The seven of them that are apps of KISS Office, which each says in
// `data-suite`, as the grid shows them.
const OFFICE_TILES = [
  'calendar-btn',
  'chat-btn',
  'documents-btn',
  'drive-btn',
  'meetings-btn',
  'presentations-btn',
  'spreadsheets-btn',
];
// The rows over the Chats list, in document order.
const CHATS_ROWS = ['new-chat-row', 'projects-row', 'settings-row'];

// The pages made so far, for a suite's runner to close.
const windows = [];

/**
 * A remote chat page showing one idle chat, over the harness's xterm
 * and Monaco stand-ins (`xterm`, `editors`: what each was given).
 * `desktop` docks the two panels; `fontSize` is the saved text size;
 * `virtualConsole` receives the page's jsdom errors; `userAgent` is
 * the browser the page takes itself to run in; `placeholders` fills
 * further `{{NAME}}` slots of chat.html, as the server does.
 */
function makeStripPage({
  desktop = false,
  fontSize,
  virtualConsole,
  userAgent,
  placeholders,
} = {}) {
  const made = {};
  const page = makePage({
    bodyClass: 'remote-chat',
    placeholders: placeholders,
    virtualConsole: virtualConsole,
    userAgent: userAgent,
    extraScripts: [
      'terminalTab.js',
      'contentContextMenu.js',
      'treeContextMenu.js',
    ],
    beforeScripts: win => {
      stubRaf(win);
      made.xterm = installXtermStub(win);
      made.editors = stubMonaco(win);
      if (desktop) stubDesktop(win);
      if (fontSize) win.localStorage.setItem('kissRemoteFontSize', fontSize);
    },
  });
  windows.push(page.win);
  openChat(page.win);
  return Object.assign(page, made);
}

/** The buttons of the strip `id`, in document order. */
function stripButtons(win, id) {
  return Array.from(byId(win, id).querySelectorAll('button'));
}

/** What STRIP_BUTTONS calls the strip button `btn`. */
function buttonName(btn) {
  return btn.id || 'font-step ' + btn.dataset.fontStep;
}

module.exports = {
  STRIP_BUTTONS,
  APP_TILES,
  OFFICE_TILES,
  CHATS_ROWS,
  windows,
  makeStripPage,
  stripButtons,
  buttonName,
};

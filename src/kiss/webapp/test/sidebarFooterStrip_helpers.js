// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// What the suites of the strip under the Chats list and the one under
// the task-info panel share (sidebarFooterStrip*.test.js): the buttons
// of the two strips, the tiles of the task-info panel's Apps tab, the
// rows over the Chats list and the page.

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

// The buttons of the two strips, left to right: each by its id, a font
// button, which has none, by its step.
const CHATS_STRIP = [
  'theme-btn',
  'contrast-btn',
  'theme-auto-btn',
  'font-step -1',
  'font-step 1',
];
const INFO_STRIP = ['autocommit-btn', 'create-pr-btn'];
// The tiles of the Apps tab (#meta-launcher) and the rows over the
// Chats list, in document order.
const APP_TILES = ['terminal-btn', 'browser-btn', 'office-btn'];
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

/** What CHATS_STRIP and INFO_STRIP call the strip button `btn`. */
function buttonName(btn) {
  return btn.id || 'font-step ' + btn.dataset.fontStep;
}

module.exports = {
  CHATS_STRIP,
  INFO_STRIP,
  APP_TILES,
  CHATS_ROWS,
  windows,
  makeStripPage,
  stripButtons,
  buttonName,
};

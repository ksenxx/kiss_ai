// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) tests, driving the real chat.html + api.js +
// terminalTab.js + main.js, for the strip under the sections of the
// task-info panel (#meta-footer), the tiles of that panel's Apps section,
// the repository lines of the composer's "..." menu and the rows over
// the Chats list:
// * the strip holds the button that reloads the app (the reload
//   itself: refreshButtons.test.js), the three appearance buttons and
//   the two text size buttons, and no name, whatever the daemon says
//   of its user; the theme button says what a press switches to, the
//   contrast and auto buttons are pressed while on;
// * the strip ends the task-info panel and the Chats list ends the
//   Chats panel, which has no strip (Git commit and Create pull
//   request are lines of the "..." menu); Terminal, Browser, Documents,
//   Presentations, Spreadsheets and Meetings
//   are tiles of the Apps section, an icon over its name each;
// * "+ New", Projects and Settings are the rows over the Chats list;
//   "+ New" opens a new chat as the composer's New chat button does,
//   Settings opens the settings sheet and closes it again;
// * a button, tile or row leaves the drawer that would cover what it
//   opens (Terminal, Browser and Git commit the task-info drawer,
//   "+ New" and Settings the Chats drawer), while a docked desktop
//   panel stays and the theme button, which opens nothing, leaves its
//   drawer open; closing the Settings sheet hands the focus to the row
//   that opened it, or to the drawer's toggle when the row went off
//   screen with its drawer, as the Explorer's folder picker does when
//   it closes after the task-info drawer that shows the app;
// * the two font buttons move the size of all text 1px at a time from
//   10px to 20px, remembered in localStorage, and the Monaco editors
//   and the terminals take it;
// * a rendered Markdown preview is built at that size and is told
//   every later one (jsdom does not load the preview's document:
//   tests/webapp/test_sidebar_footer_strip.py shows its text resize).

'use strict';

const assert = require('assert');
const {VirtualConsole} = require('jsdom');
const {
  send,
  click,
  byId,
  ofType,
  plain,
  settle,
} = require('./simplify2_harness');
const {
  makeRunner,
  openExplorer,
  runMenuItem,
  click: pointerClick,
} = require('./ui_antipattern_harness');
const {rootRows} = require('./workdir_helpers');
const {
  STRIP_BUTTONS,
  APP_TILES,
  CHATS_ROWS,
  windows,
  makeStripPage,
  stripButtons,
  buttonName,
} = require('./sidebarFooterStrip_helpers');

const PHONE_UA =
  'Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) Mobile/15E148';

const {test, report} = makeRunner({windows});

/** The button of the strip that moves the text size by `step` px. */
function fontButton(win, step) {
  return win.document.querySelector('[data-font-step="' + step + '"]');
}

/** Assert the strip button `btn` is an icon button that says what it
 * does: to a screen reader (its name) and on hover (its tooltip). */
function assertNamed(btn) {
  const name = buttonName(btn);
  assert.ok(btn.classList.contains('sidebar-tool-btn'), name);
  assert.ok(btn.querySelector('svg'), name + ' shows an icon');
  assert.ok(btn.getAttribute('aria-label'), name + ' has a name');
  assert.ok(btn.dataset.tooltip, name + ' has a tooltip');
}

/** Click a button as a pointer does: it takes the focus first, and the
 * click says it is a pointer's, at which the page takes the focus off
 * a toolbar button again. */
function press(win, btn) {
  btn.focus();
  pointerClick(win, btn);
}

/** The text size the page shows, as the root's `--theme-font-size`. */
function rootSize(win) {
  const root = win.document.documentElement;
  return root.style.getPropertyValue('--theme-font-size');
}

/** Open a file in a content tab of the chat `a1` (a Monaco editor,
 * or the preview of a `.md` file). */
async function openFile(win, name) {
  send(win, {
    type: 'fileContent',
    path: '/ws/' + name,
    name: name,
    content: 'text',
    version: 'v1',
    tabId: 'a1',
  });
  await settle();
}

async function main() {
  await test('the strip: refresh, appearance, text size', async () => {
    const errors = [];
    const virtualConsole = new VirtualConsole();
    virtualConsole.on('jsdomError', err => errors.push(String(err)));
    const {win} = makeStripPage({virtualConsole});
    const body = win.document.body;
    const footer = byId(win, 'meta-footer');
    const theme = byId(win, 'theme-btn');
    const contrast = byId(win, 'contrast-btn');
    const auto = byId(win, 'theme-auto-btn');
    // A daemon may say who its user is: the strip shows its buttons
    // and nothing else, the refresh button first and the appearance
    // group, which holds the others, after it.
    send(win, {type: 'configData', config: {}, apiKeys: {}, user: 'alice'});
    assert.strictEqual(footer.textContent.trim(), '');
    assert.deepStrictEqual(
      Array.from(footer.children, part => part.getAttribute('aria-label')),
      ['Refresh the app', 'Appearance'],
    );
    assert.strictEqual(footer.lastElementChild.getAttribute('role'), 'group');
    assert.deepStrictEqual(
      stripButtons(win, 'meta-footer').map(buttonName),
      STRIP_BUTTONS,
    );
    stripButtons(win, 'meta-footer').forEach(assertNamed);

    // The theme button names the palette a press switches to, under
    // that palette's icon (a moon while light, a sun while dark).
    for (let i = 0; i < 2; i++) {
      const light = body.classList.contains('light-theme');
      const icon = theme.innerHTML;
      const name = light ? 'Dark mode' : 'Light mode';
      assert.strictEqual(theme.getAttribute('aria-label'), name);
      assert.strictEqual(theme.dataset.tooltip, name);
      click(win, theme);
      assert.strictEqual(body.classList.contains('light-theme'), !light);
      assert.strictEqual(
        win.localStorage.getItem('kissRemoteTheme'),
        light ? 'dark' : 'light',
      );
      assert.notStrictEqual(theme.innerHTML, icon, 'sun and moon swap');
    }

    // The contrast button keeps its name and is pressed while on.
    assert.strictEqual(contrast.getAttribute('aria-pressed'), 'false');
    click(win, contrast);
    assert.ok(body.classList.contains('high-contrast'));
    assert.strictEqual(contrast.getAttribute('aria-pressed'), 'true');
    assert.strictEqual(contrast.dataset.tooltip, 'High contrast');
    click(win, contrast);
    assert.ok(!body.classList.contains('high-contrast'));
    assert.strictEqual(contrast.getAttribute('aria-pressed'), 'false');

    // Auto mode is pressed while on; a manual pick leaves it.
    assert.strictEqual(auto.getAttribute('aria-pressed'), 'false');
    click(win, auto);
    assert.strictEqual(win.localStorage.getItem('kissRemoteTheme'), 'auto');
    assert.strictEqual(auto.getAttribute('aria-pressed'), 'true');
    click(win, theme);
    assert.strictEqual(auto.getAttribute('aria-pressed'), 'false');
    stripButtons(win, 'meta-footer').forEach(assertNamed);

    win.close();
    await settle();
    assert.deepStrictEqual(errors, []);
  });

  await test('a button leaves the drawer that would cover what it opens', async () => {
    const {win, posted, xterm} = makeStripPage();
    const info = byId(win, 'meta-panel');
    const sheet = byId(win, 'settings-panel');
    // The Apps section shows tiles, each an icon over the app's
    // name and named for a screen reader and on hover: the free apps
    // by that name, then the features of the enterprise version by
    // theirs.  What a press of one of those does is in
    // sidebarFooterStripViewButtons.test.js.
    const tiles = stripButtons(win, 'meta-launcher');
    const shown = tiles.map(tile => [
      buttonName(tile),
      tile.querySelector('.launcher-tile-name').textContent,
    ]);
    const free = APP_TILES.filter(tile => !tile[2]).map(([id, name]) => [id, name]);
    assert.deepStrictEqual(shown.slice(0, free.length), free);
    // (Which tiles come after the free ones differs between a release
    // and the page of the enterprise version.)
    const others = shown.slice(free.length).map(([, name]) => name);
    assert.ok(others.length > 0);
    assert.deepStrictEqual(
      others,
      others.slice().sort((a, b) => a.localeCompare(b, 'en', {sensitivity: 'base'})),
    );
    for (const tile of tiles) {
      assert.ok(tile.classList.contains('launcher-tile'), tile.id);
      assert.ok(tile.querySelector('svg[aria-hidden="true"]'), tile.id);
      assert.ok(tile.getAttribute('aria-label'), tile.id + ' has a name');
      assert.ok(tile.dataset.tooltip, tile.id + ' has a tooltip');
    }
    const launcher = byId(win, 'meta-launcher-section');
    assert.ok(launcher.contains(byId(win, 'meta-launcher')));
    assert.ok(!launcher.hidden && !launcher.classList.contains('collapsed'));
    assert.strictEqual(win.document.getElementById('settings-btn'), null);
    // The strip ends the task-info panel.  The Chats panel has none:
    // under its list is only the bar a dragged chat is dropped on to
    // leave its project, hidden until such a chat is dragged.
    assert.strictEqual(info.lastElementChild, byId(win, 'meta-footer'));
    assert.strictEqual(
      byId(win, 'sidebar').querySelector('.sidebar-tool-btn'),
      null,
    );
    const dropBar = byId(win, 'history-list').nextElementSibling;
    assert.ok(dropBar.hidden && !dropBar.nextElementSibling);
    /** Click the button `id` of the open task-info drawer. */
    const clickInInfoDrawer = id => {
      if (!info.classList.contains('open')) {
        click(win, byId(win, 'meta-drawer-btn'));
      }
      assert.ok(info.classList.contains('open'), 'the drawer is open');
      click(win, byId(win, id));
    };

    // (The request names the chat's machine; the handler's fallback for
    // a page without a chat tab is unreachable: a page always has one.)
    clickInInfoDrawer('browser-btn');
    assert.ok(!info.classList.contains('open'), 'Browser closed it');
    assert.deepStrictEqual(plain(ofType(posted, 'browserOpen')), [
      {type: 'browserOpen', url: ''},
    ]);

    clickInInfoDrawer('theme-btn');
    assert.ok(info.classList.contains('open'), 'the theme button leaves it');

    clickInInfoDrawer('terminal-btn');
    assert.ok(!info.classList.contains('open'), 'Terminal closed it');
    await settle();
    assert.strictEqual(xterm.terminals.length, 1);
    assert.strictEqual(ofType(posted, 'terminalOpen').length, 1);

    // The "..." menu's repository lines: a commit reports in the
    // transcript, which the drawer would cover; a pull request reports
    // in a toast, which shows over the drawer.
    win._testApi.switchToTab('a1');
    click(win, byId(win, 'meta-drawer-btn'));
    assert.ok(info.classList.contains('open'), 'the drawer is open');
    click(win, byId(win, 'more-btn'));
    click(win, byId(win, 'create-pr-btn'));
    assert.ok(info.classList.contains('open'), 'Create PR leaves it open');
    assert.strictEqual(ofType(posted, 'createPrAction').length, 1);
    click(win, byId(win, 'more-btn'));
    click(win, byId(win, 'autocommit-btn'));
    assert.ok(!info.classList.contains('open'), 'Git commit closed it');
    assert.strictEqual(ofType(posted, 'autocommitAction').length, 1);

    // Settings, a row of the Chats drawer, leaves that drawer.  The row
    // goes off screen with it, so closing the sheet hands the focus to
    // the drawer's toggle.
    const chats = byId(win, 'sidebar');
    const settings = byId(win, 'settings-row');
    click(win, byId(win, 'menu-btn'));
    assert.ok(chats.classList.contains('open'), 'the Chats drawer is open');
    const asked = ofType(posted, 'getConfig').length;
    press(win, settings);
    assert.ok(!chats.classList.contains('open'), 'Settings closed it');
    assert.ok(sheet.classList.contains('open'), 'the sheet is open');
    assert.strictEqual(settings.getAttribute('aria-expanded'), 'true');
    assert.strictEqual(ofType(posted, 'getConfig').length, asked + 1);
    press(win, byId(win, 'settings-panel-close'));
    assert.ok(!sheet.classList.contains('open'));
    assert.strictEqual(settings.getAttribute('aria-expanded'), 'false');
    assert.strictEqual(win.document.activeElement, byId(win, 'menu-btn'));
    // The drawer open again while the sheet shows: the row closes the
    // sheet and leaves the drawer, whose toggle gets the focus that
    // was on the row.
    press(win, settings);
    click(win, byId(win, 'menu-btn'));
    press(win, settings);
    assert.ok(!sheet.classList.contains('open'), 'the row toggles the sheet');
    assert.ok(!chats.classList.contains('open'), 'and leaves the drawer');
    assert.strictEqual(win.document.activeElement, byId(win, 'menu-btn'));
  });

  await test('a phone has no drawer toggle: the closed sheet focuses the bubble', async () => {
    const {win} = makeStripPage({userAgent: PHONE_UA});
    assert.ok(win.document.body.classList.contains('remote-mobile'));
    // A phone shows the chats by a swipe; the toggle stands in for it
    // here (the stylesheet hides it on a phone).
    click(win, byId(win, 'menu-btn'));
    assert.ok(byId(win, 'sidebar').classList.contains('open'));
    press(win, byId(win, 'settings-row'));
    assert.ok(!byId(win, 'sidebar').classList.contains('open'));
    press(win, byId(win, 'settings-panel-close'));
    assert.strictEqual(win.document.activeElement, byId(win, 'input-drawer-btn'));
  });

  await test("the Explorer's folder picker closes after its drawer: the focus goes to the drawer's toggle, on a phone to the bubble", async () => {
    // The Explorer app opens in the Apps section of the task-info
    // drawer, which stays open for it.  "Add Folder to Explorer..."
    // opens the folder picker there, for the Explorer row it was
    // picked on, and adds a folder typed into it once the daemon has
    // listed it.  Git commit closed the drawer meanwhile and, pressed
    // with a pointer, left the focus on the page.  The row is out of
    // reach then: the focus goes to the drawer's toggle or, on a
    // phone, which shows none (the toggle stands in for its swipe
    // here), to the bubble.
    for (const [userAgent, standIn] of [
      [undefined, 'meta-drawer-btn'],
      [PHONE_UA, 'input-drawer-btn'],
    ]) {
      const {win, posted} = makeStripPage({userAgent});
      const info = byId(win, 'meta-panel');
      click(win, byId(win, 'meta-drawer-btn'));
      openExplorer(win, posted, []);
      assert.ok(!info.hasAttribute('inert'), 'the app shows in the drawer');
      runMenuItem(win, rootRows(win)[0], 'Add Folder to Explorer...');
      const dialog = byId(win, 'folder-picker');
      const app = byId(win, 'explorer-app');
      assert.ok(info.contains(app) && !app.hidden, 'the app is in the drawer');
      assert.ok(app.contains(dialog) && !dialog.hidden, 'open in Explorer');
      dialog.querySelector('.folder-picker-input').value = '/data/other';
      click(win, dialog.querySelector('.folder-picker-select'));
      const asked = ofType(posted, 'listDir').pop();
      assert.strictEqual(asked.path, '/data/other', 'the daemon lists it');
      press(win, byId(win, 'autocommit-btn'));
      assert.ok(info.hasAttribute('inert'), 'the drawer is out of reach');
      assert.strictEqual(win.document.activeElement, win.document.body);
      send(win, {
        type: 'dirListing',
        token: asked.token,
        path: asked.path,
        root: asked.path,
        entries: [],
      });
      assert.ok(dialog.hidden, 'the dialog closed');
      assert.strictEqual(rootRows(win).length, 2, 'the folder is added');
      assert.strictEqual(win.document.activeElement, byId(win, standIn));
    }
  });

  await test('"+ New", Projects and Settings are the rows over the Chats list', async () => {
    const {win} = makeStripPage();
    const rows = Array.from(win.document.querySelectorAll('.sidebar-nav-row'));
    assert.deepStrictEqual(rows.map(row => row.id), CHATS_ROWS);
    // One after the other, from the panel's first row to the search
    // row: the Tab key reaches them in that order.
    assert.strictEqual(rows[0].previousElementSibling, null);
    assert.strictEqual(rows[0].nextElementSibling, rows[1]);
    assert.strictEqual(rows[1].nextElementSibling, rows[2]);
    const search = rows[2].nextElementSibling;
    assert.ok(search.classList.contains('history-search-row'));
    // Each is a native button: an icon and its name.
    assert.deepStrictEqual(
      rows.map(row => row.textContent.trim()),
      ['New', 'Projects', 'Settings'],
    );
    for (const row of rows) {
      assert.strictEqual(row.tagName, 'BUTTON', row.id);
      assert.ok(row.querySelector('svg[aria-hidden="true"]'), row.id);
    }
    assert.strictEqual(rows[0].getAttribute('aria-label'), 'New chat');
    assert.strictEqual(rows[0].dataset.tooltip, 'New chat');
    assert.strictEqual(rows[2].getAttribute('aria-controls'), 'settings-panel');
    assert.strictEqual(rows[2].getAttribute('aria-expanded'), 'false');
  });

  await test('"+ New" opens a new chat as the composer\'s New chat button does, in front of its drawer', async () => {
    /** What a click on the control `id` leaves of a page whose Chats
     * drawer is open over a used chat. */
    const outcome = id => {
      const {win} = makeStripPage();
      const chats = byId(win, 'sidebar');
      click(win, byId(win, 'menu-btn'));
      assert.ok(chats.classList.contains('open'), 'the drawer is open');
      const before = Array.from(win._testApi.openTabs()).map(tab => tab.id);
      click(win, byId(win, id));
      const after = Array.from(win._testApi.openTabs()).map(tab => tab.id);
      return {
        opened: after.filter(tabId => !before.includes(tabId)).length,
        onScreen: !before.includes(win._testApi.getActiveTabId()),
        focus: win.document.activeElement.id,
        drawerOpen: chats.classList.contains('open'),
      };
    };
    const newChat = {opened: 1, onScreen: true, focus: 'task-input'};
    assert.deepStrictEqual(
      outcome('new-chat-btn'),
      Object.assign({drawerOpen: true}, newChat),
    );
    assert.deepStrictEqual(
      outcome('new-chat-row'),
      Object.assign({drawerOpen: false}, newChat),
    );

    // On a phone the new chat's textbox unfolds and takes the focus.
    const {win} = makeStripPage({userAgent: PHONE_UA});
    const fold = byId(win, 'input-drawer-btn');
    assert.strictEqual(fold.getAttribute('aria-expanded'), 'false');
    click(win, byId(win, 'menu-btn'));
    click(win, byId(win, 'new-chat-row'));
    assert.ok(!byId(win, 'sidebar').classList.contains('open'));
    assert.strictEqual(fold.getAttribute('aria-expanded'), 'true');
    assert.strictEqual(win.document.activeElement, byId(win, 'task-input'));
  });

  await test('the docked desktop panels stay open', async () => {
    const {win, posted, xterm} = makeStripPage({desktop: true});
    const body = win.document.body;
    const info = byId(win, 'meta-panel');
    const settings = byId(win, 'settings-row');
    assert.ok(body.classList.contains('remote-desktop'));
    const docked = info.classList.contains('open');
    click(win, byId(win, 'browser-btn'));
    assert.strictEqual(ofType(posted, 'browserOpen').length, 1);
    click(win, byId(win, 'terminal-btn'));
    await settle();
    assert.strictEqual(xterm.terminals.length, 1);
    win._testApi.switchToTab('a1');
    click(win, byId(win, 'autocommit-btn'));
    assert.strictEqual(ofType(posted, 'autocommitAction').length, 1);
    assert.strictEqual(info.classList.contains('open'), docked, 'unchanged');
    // The content tabs stand beside the panel, its strip in reach.
    assert.ok(body.classList.contains('content-pane-open'));
    assert.ok(!info.hasAttribute('inert'), 'the panel is in reach');
    // Settings is a row of the Chats panel, docked too: it stays.
    const chats = byId(win, 'sidebar');
    press(win, settings);
    assert.ok(byId(win, 'settings-panel').classList.contains('open'));
    assert.ok(chats.classList.contains('open'), 'the Chats panel stays');
    assert.strictEqual(info.classList.contains('open'), docked, 'unchanged');
    // Closing the sheet hands the focus back to the row that opened it,
    press(win, byId(win, 'settings-panel-close'));
    assert.strictEqual(win.document.activeElement, settings);
    // also when a file opened beside the panels meanwhile.
    press(win, settings);
    await openFile(win, 'notes.txt');
    assert.ok(chats.classList.contains('open'), 'the Chats panel stays');
    press(win, byId(win, 'settings-panel-close'));
    assert.strictEqual(win.document.activeElement, settings);
  });

  await test('the font buttons resize all text from 10px to 20px', async () => {
    const {win, xterm, editors} = makeStripPage();
    const dec = fontButton(win, -1);
    const inc = fontButton(win, 1);
    const step = (btn, times) => {
      for (let i = 0; i < times; i++) click(win, btn);
    };
    assert.strictEqual(rootSize(win), '13px');
    assert.ok(!dec.disabled && !inc.disabled);
    await openFile(win, 'a.txt');
    assert.strictEqual(editors[0].opts.fontSize, undefined, "Monaco's default");

    // A terminal still loading xterm starts at the size picked meanwhile.
    click(win, byId(win, 'terminal-btn'));
    click(win, inc);
    await settle();
    const term = xterm.terminals[0];
    assert.strictEqual(term.options.fontSize, 14);
    assert.strictEqual(rootSize(win), '14px');
    assert.strictEqual(win.localStorage.getItem('kissRemoteFontSize'), '14');
    assert.strictEqual(editors[0].opts.fontSize, 15, 'the open editor follows');

    // A terminal on screen is refitted to its new cell size; a hidden
    // one is when it is shown again.
    const fits = xterm.fits.length;
    click(win, inc);
    assert.strictEqual(term.options.fontSize, 15);
    assert.strictEqual(xterm.fits.length, fits + 1);
    win._testApi.switchToTab('a1');
    click(win, dec);
    assert.strictEqual(term.options.fontSize, 14);
    assert.strictEqual(xterm.fits.length, fits + 1);

    step(inc, 6);
    assert.strictEqual(rootSize(win), '20px');
    assert.ok(inc.disabled && !dec.disabled, 'no step above 20px');
    step(dec, 10);
    assert.strictEqual(rootSize(win), '10px');
    assert.ok(dec.disabled && !inc.disabled, 'no step below 10px');
    assert.strictEqual(editors[0].opts.fontSize, 11);
    step(inc, 3);
    assert.strictEqual(editors[0].opts.fontSize, undefined, 'default again');

    // The size comes back on the next load, for what opens there too.
    step(inc, 3);
    const saved = win.localStorage.getItem('kissRemoteFontSize');
    assert.strictEqual(saved, '16');
    const again = makeStripPage({fontSize: saved});
    assert.strictEqual(rootSize(again.win), '16px');
    await openFile(again.win, 'b.txt');
    assert.strictEqual(again.editors[0].opts.fontSize, 17);
    click(again.win, byId(again.win, 'terminal-btn'));
    await settle();
    assert.strictEqual(again.xterm.terminals[0].options.fontSize, 16);
    // A terminal view made without a size has xterm's 13px.
    const view = again.win.TerminalTabView.create('plain', {send: () => {}, sendLive: () => true});
    view.setVisible(true);
    await settle();
    assert.strictEqual(again.xterm.terminals[1].options.fontSize, 13);

    for (const bad of ['9', '21', '13.5', 'large']) {
      const page = makeStripPage({fontSize: bad});
      assert.strictEqual(rootSize(page.win), '13px', bad + ' is no size');
    }
  });

  await test('a Markdown preview is told the text size', async () => {
    const {win} = makeStripPage({fontSize: '14'});
    const inc = fontButton(win, 1);
    openFile(win, 'notes.md');
    const frame = win.document.querySelector('iframe.content-html-frame');
    // The document is built at the size of the moment: the browser's
    // 16px moved by as many px as the text is from its 13px.
    assert.ok(frame.srcdoc.includes('<style>html{font-size:106.25%}'));
    const told = [];
    frame.contentWindow.addEventListener('message', e => {
      if (e.data.kissFontSize) told.push(e.data.kissFontSize);
    });
    // A size picked while the document loads reaches it once it has
    // loaded, and so does every size picked later.
    click(win, inc);
    await new Promise(resolve => frame.addEventListener('load', resolve));
    await settle();
    assert.deepStrictEqual(told, ['112.5%', '112.5%'], 'the click, the load');
    click(win, fontButton(win, -1));
    await settle();
    assert.deepStrictEqual(told.slice(2), ['106.25%']);
  });

  report('sidebarFooterStrip');
}

main();

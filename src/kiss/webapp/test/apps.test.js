// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The launcher and the windows of the apps listed in apps.json, which
// open in the Apps section in the place of the grid, on wide and narrow
// pages, with the real expansion controller.
'use strict';

const assert = require('assert');
const path = require('path');
const {APP_SCRIPTS, mediaPath} = require('./mediaFiles');
const {
  byId,
  click,
  makeLaunchedPage,
  ofType,
  openChat,
  send,
} = require('./simplify2_harness');

// Each *App.js in the manifest defines the app in its folder.  Use the
// manifest, not just the registry: a missing definition must fail the test.
const APP_IDS = APP_SCRIPTS.filter(name => name.endsWith('App.js')).map(name =>
  path.basename(path.dirname(mediaPath(name))).replaceAll('_', '-'),
);
const LABELS = {
  explorer: 'Explorer',
  'source-control': 'Source Control',
  machines: 'Machines',
  skills: 'Skills',
  extensions: 'Extensions',
  plugins: 'Plugins',
  connectors: 'Connectors',
  schedule: 'Schedule',
  spend: 'Spend',
};

/**
 * A tile as the server writes one for another view of the daemon,
 * put into the Apps grid before the page's scripts run: its name is
 * its text, with no line of its own under a drawing.
 */
function addViewTile(win) {
  const tile = win.document.createElement('button');
  tile.id = 'view-btn';
  tile.className = 'launcher-tile';
  tile.textContent = 'Other view';
  byId(win, 'meta-launcher').prepend(tile);
}

/** Start a chat with either a docked sidebar or a drawer. */
function appPage(desktop) {
  const page = makeLaunchedPage({
    bodyClass: desktop ? 'remote-chat remote-desktop' : 'remote-chat',
    extraScripts: ['machinesPane.js', 'panelExpand.js'],
    sourceUrl: {'appKit.js': 'apps-kit.js', 'main.js': 'apps-main.js'},
    beforeScripts: addViewTile,
  });
  send(page.win, {type: 'daemonStatus', connected: true});
  openChat(page.win);
  assert.notStrictEqual(page.win.getComputedStyle(byId(page.win, 'app')).display, 'none');
  return page;
}

/** Check the two sections and each app's icon, label and parked window. */
function testLauncher() {
  const {win} = appPage(true);
  try {
    const doc = win.document;
    assert.deepStrictEqual(
      Array.from(doc.querySelectorAll('#meta-panel .meta-section'), section => [
        section.id,
        section.dataset.share,
        section.hidden,
      ]),
      [
        ['meta-launcher-section', '3', false],
        ['meta-recommendations', '1', false],
      ],
    );
    const grid = byId(win, 'meta-launcher');
    const host = byId(win, 'meta-app-host');
    assert.ok(host.hidden && !grid.hidden);
    assert.ok(byId(win, 'meta-app-back').hidden);
    assert.deepStrictEqual(APP_IDS, Object.keys(LABELS));
    assert.deepStrictEqual(
      Array.from(win.KissApps.list(), app => app.id),
      APP_IDS,
    );
    // The icons stand by the name under them, whatever its case, not
    // in the order of definition, and each is a free app's.
    const tiles = grid.querySelectorAll('button.launcher-tile.kapp-tile');
    assert.deepStrictEqual(
      Array.from(tiles, tile => [tile.dataset.app, 'free' in tile.dataset]),
      [
        'connectors',
        'explorer',
        'extensions',
        'machines',
        'plugins',
        'schedule',
        'skills',
        'source-control',
        'spend',
      ].map(id => [id, true]),
    );
    // The free apps, the page's own Terminal and Browser among them,
    // come before the tiles of the enterprise version.
    const all = Array.from(grid.querySelectorAll('.launcher-tile'));
    const free = all.filter(tile => 'free' in tile.dataset);
    assert.deepStrictEqual(all.slice(0, free.length), free);
    assert.deepStrictEqual(
      [free[0].id, free[free.length - 1].id, all.length > free.length],
      ['browser-btn', 'terminal-btn', true],
    );
    // A tile that is its name alone stands by that name among the
    // others' (it was the grid's first in the page's HTML).
    const names = all
      .slice(free.length)
      .map(tile => (tile.querySelector('.launcher-tile-name') || tile).textContent);
    assert.ok(names.includes('Other view'));
    assert.deepStrictEqual(
      names,
      names.slice().sort((a, b) => a.localeCompare(b, 'en', {sensitivity: 'base'})),
    );
    for (const id of APP_IDS) {
      const app = win.KissApps.get(id);
      const tile = grid.querySelector(`#${id}-app-btn`);
      assert.strictEqual(app.tile, tile);
      assert.ok(tile.querySelector('svg path[d]'), `${id} has a drawing`);
      assert.strictEqual(
        tile.querySelector('.launcher-tile-name').textContent,
        LABELS[id],
      );
      assert.strictEqual(tile.getAttribute('aria-label'), 'Open ' + LABELS[id]);
      assert.strictEqual(win.KissApps.appOf(tile), undefined);
      assert.strictEqual(app.window, host.querySelector(`:scope > #${id}-app`));
      assert.ok(app.window.hidden);
      const body = app.window.querySelector('.kapp-main');
      assert.strictEqual(win.KissApps.appOf(body), app);
    }
  } finally {
    win.close();
  }
}

// What the Apps section shows while no app is open, in the place an
// open app's window and its back button take.
const GRID_PARTS = ['meta-launcher-search', 'meta-launcher-status', 'meta-launcher'];

/**
 * Click an icon and check that its window, alone, has the place of
 * the grid in the Apps section under the back button, which has the
 * keyboard, and that no tab of the content window was opened for it.
 */
function showApp(win, id) {
  const {tile, window} = win.KissApps.get(id);
  const host = byId(win, 'meta-app-host');
  const back = byId(win, 'meta-app-back');
  click(win, tile.querySelector('svg'));
  assert.ok(!host.hidden && !back.hidden);
  assert.deepStrictEqual(
    Array.from(host.children).filter(app => !app.hidden),
    [window],
  );
  for (const part of GRID_PARTS) assert.ok(byId(win, part).hidden, part);
  assert.strictEqual(win.document.activeElement, back);
  assert.strictEqual(back.textContent, 'Apps');
  assert.strictEqual(back.getAttribute('aria-label'), 'Back to the apps');
  assert.strictEqual(
    window.querySelector('.kapp-title').textContent,
    id === 'connectors' ? 'Connectors (legacy)' : LABELS[id],
  );
  // The window has the section's share of the panel's height.
  assert.strictEqual(host.style.flex, '3 1 0px');
  assert.strictEqual(win.document.querySelectorAll('.chat-tab.content').length, 0);
  assert.strictEqual(byId(win, 'content-tab-list').children.length, 0);
  return window;
}

/**
 * Press the back button of the open app `id` and check that the grid
 * has its place again, and the app's icon the keyboard.
 */
function goBack(win, id) {
  click(win, byId(win, 'meta-app-back'));
  assert.ok(byId(win, 'meta-app-host').hidden);
  assert.ok(byId(win, 'meta-app-back').hidden);
  for (const part of GRID_PARTS) assert.ok(!byId(win, part).hidden, part);
  assert.ok(Array.from(win.KissApps.list()).every(app => app.window.hidden));
  assert.strictEqual(byId(win, 'meta-launcher').style.flex, '3 1 0px');
  assert.strictEqual(win.document.activeElement, byId(win, id + '-app-btn'));
}

/**
 * Every app opens in the Apps section of a docked panel, where no
 * opening fills the window, and the back button brings the grid back.
 */
function testAppsOpenInThePanel() {
  const {win} = appPage(true);
  try {
    for (const id of APP_IDS) {
      showApp(win, id);
      assert.strictEqual(win.PanelExpand.expanded(), null);
      goBack(win, id);
    }

    // The second press of a double click on an icon is not a press on
    // what the app put under the pointer; the press after it is.  The
    // grid that comes back is scrolled as far as it was: a browser
    // forgets that of a box that is off the page, as this test does.
    const grid = byId(win, 'meta-launcher');
    grid.scrollTop = 40;
    const refresh = showApp(win, 'explorer').querySelector('#explorer-refresh');
    grid.scrollTop = 0;
    let presses = 0;
    refresh.addEventListener('click', () => presses++);
    const press = (type, detail) => {
      const e = new win.MouseEvent(type, {bubbles: true, cancelable: true, detail});
      refresh.dispatchEvent(e);
      return e.defaultPrevented;
    };
    assert.deepStrictEqual(
      ['mousedown', 'click', 'dblclick'].map(type => press(type, 2)),
      [true, true, true],
    );
    assert.strictEqual(presses, 0);
    assert.ok(!press('mousedown', 1) && !press('click', 1) && !press('click', 2));
    assert.strictEqual(presses, 2);
    goBack(win, 'explorer');
    assert.strictEqual(grid.scrollTop, 40);

    // An example of the Machines app goes into the chat's box, and
    // the app stays open in the panel.
    const machines = showApp(win, 'machines');
    machines.querySelector('.machines-example button').click();
    assert.strictEqual(byId(win, 'task-input').value, '/machine add user@host');
    assert.ok(!machines.hidden);
    assert.strictEqual(win.PanelExpand.expanded(), null);
  } finally {
    win.close();
  }
}

/**
 * On a narrow page an app opens in the drawer, which stays open; an
 * app in a drawer that is shut is not on screen and asks for nothing
 * until the drawer opens again.
 */
function testAppDrawer() {
  const {win, posted} = appPage(false);
  try {
    const panel = byId(win, 'meta-panel');
    click(win, byId(win, 'meta-drawer-btn'));
    for (const id of APP_IDS) {
      showApp(win, id);
      assert.ok(panel.classList.contains('open'));
      goBack(win, id);
    }
    showApp(win, 'explorer');
    const {token, path} = ofType(posted, 'listDir').at(-1);
    send(win, {type: 'dirListing', token, path, root: path, entries: []});
    click(win, byId(win, 'meta-close'));
    assert.ok(!panel.classList.contains('open'));
    // Task news may have changed the folder: the Explorer in the shut
    // drawer lists it again when the drawer opens, not before.
    const asked = ofType(posted, 'listDir').length;
    send(win, {type: 'tasks_updated'});
    assert.strictEqual(ofType(posted, 'listDir').length, asked);
    click(win, byId(win, 'meta-drawer-btn'));
    assert.ok(!win.KissApps.get('explorer').window.hidden);
    assert.strictEqual(ofType(posted, 'listDir').length, asked + 1);
  } finally {
    win.close();
  }
}

/** The badge changes in place and the kit's refresh tool reloads Explorer. */
function testBadgeAndRefresh() {
  const {win, posted} = appPage(true);
  try {
    const tile = byId(win, 'source-control-app-btn');
    const badge = tile.querySelector('.kapp-badge');
    win.KissApps.setBadge('source-control', '12');
    assert.ok(!badge.hidden);
    assert.strictEqual(badge.textContent, '12');
    win.KissApps.setBadge('source-control', '');
    assert.ok(badge.hidden);
    assert.strictEqual(badge.textContent, '');

    const view = showApp(win, 'explorer');
    const refresh = view.querySelector('.kapp-tools button#explorer-refresh');
    assert.ok(refresh.querySelector('svg path[d]'));
    assert.strictEqual(refresh.getAttribute('aria-label'), 'Refresh explorer');
    assert.strictEqual(refresh.dataset.tooltip, 'Refresh explorer');
    const requests = ofType(posted, 'listDir');
    const {token, path} = requests.at(-1);
    send(win, {type: 'dirListing', token, path, root: path, entries: []});
    refresh.click();
    const reloaded = ofType(posted, 'listDir');
    assert.strictEqual(reloaded.length, requests.length + 1);
    assert.strictEqual(reloaded.at(-1).path, path);
    // The same directory keeps its token on an in-place reload. The
    // new reply, not a new token, is what must reach the Explorer.
    send(win, {
      type: 'dirListing',
      token: reloaded.at(-1).token,
      path,
      root: path,
      entries: [{name: 'new.txt', path: path + '/new.txt', isDir: false}],
    });
    const row = view.querySelector('.explorer-row.is-file');
    assert.ok(row.textContent.includes('new.txt'));
  } finally {
    win.close();
  }
}

testLauncher();
testAppsOpenInThePanel();
testAppDrawer();
testBadgeAndRefresh();
console.log('apps.test.js: all 4 tests passed');

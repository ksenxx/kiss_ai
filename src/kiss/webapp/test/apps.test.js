// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The launcher, the windows of the apps listed in apps.json and their
// content tabs on wide and narrow pages, with the real expansion controller.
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
  waitFor,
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

/** Start a chat with either a docked sidebar or a drawer. */
function appPage(desktop) {
  const page = makeLaunchedPage({
    bodyClass: desktop ? 'remote-chat remote-desktop' : 'remote-chat',
    extraScripts: ['machinesPane.js', 'panelExpand.js'],
    sourceUrl: {'appKit.js': 'apps-kit.js', 'main.js': 'apps-main.js'},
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
    const dock = byId(win, 'app-dock');
    assert.ok(dock.hidden);
    assert.deepStrictEqual(APP_IDS, Object.keys(LABELS));
    assert.deepStrictEqual(
      Array.from(win.KissApps.list(), app => app.id),
      APP_IDS,
    );
    const tiles = grid.querySelectorAll('button.launcher-tile.kapp-tile');
    assert.deepStrictEqual(Array.from(tiles, tile => tile.dataset.app), APP_IDS);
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
      assert.strictEqual(app.window, dock.querySelector(`#${id}-app`));
      const body = app.window.querySelector('.kapp-main');
      assert.strictEqual(win.KissApps.appOf(body), app);
    }
  } finally {
    win.close();
  }
}

/** Click an icon and check that its visible window belongs to the active tab. */
async function showApp(win, id, count) {
  const pane = byId(win, 'content-pane');
  const tabList = byId(win, 'content-tab-list');
  const {tile, window} = win.KissApps.get(id);
  click(win, tile.querySelector('svg'));
  await waitFor(
    () => pane.contains(window) && window.parentElement.style.display !== 'none',
    `${id} window did not come forward`,
  );
  const view = window.parentElement;
  const tab = tabList.querySelector('.chat-tab.active');
  assert.ok(view.classList.contains('kapp-tab-view'));
  assert.strictEqual(tab.dataset.tabId, view.dataset.tabId);
  assert.strictEqual(
    tab.querySelector('.kapp-tab-icon svg').innerHTML,
    tile.querySelector('svg').innerHTML,
  );
  const title = id === 'connectors' ? 'Connectors (legacy)' : LABELS[id];
  assert.strictEqual(tab.querySelector('.chat-tab-label').textContent, title);
  assert.strictEqual(tabList.querySelectorAll('.chat-tab').length, count);
  assert.strictEqual(pane.querySelectorAll('.kapp-tab-view').length, count);
  assert.ok(tile.classList.contains('kapp-open'));
  assert.strictEqual(win.PanelExpand.expanded(), null);
  return view;
}

/** Switch away before the second click so a duplicate or a no-op both fail. */
async function testAppTabs() {
  const {win} = appPage(true);
  try {
    const dock = byId(win, 'app-dock');
    const pane = byId(win, 'content-pane');
    const list = byId(win, 'content-tab-list');
    const expansions = [];
    pane.addEventListener('kiss-panel-expand', e =>
      expansions.push(e.detail.expanded),
    );
    const views = new Map();
    for (const id of APP_IDS) {
      views.set(id, await showApp(win, id, views.size + 1));
      assert.ok(!dock.contains(byId(win, id + '-app')));
    }
    for (const id of APP_IDS) {
      assert.strictEqual(await showApp(win, id, views.size), views.get(id));
    }
    assert.deepStrictEqual(expansions, [], 'opening never expands the pane');

    // Only pressing the pane's own control should put it in full screen.
    const expand = pane.querySelector('#content-tab-bar .kiss-expand-btn');
    expand.click();
    assert.strictEqual(win.PanelExpand.expanded(), pane);
    expand.click();
    // An example of the Machines app goes into the chat's box: the pane
    // that fills the window gives the window back to the box.
    await showApp(win, 'machines', views.size);
    expand.click();
    assert.strictEqual(win.PanelExpand.expanded(), pane);
    win.KissApps.get('machines')
      .window.querySelector('.machines-example button')
      .click();
    assert.strictEqual(win.PanelExpand.expanded(), null);
    assert.strictEqual(byId(win, 'task-input').value, '/machine add user@host');
    assert.deepStrictEqual(expansions, [true, false, true, false]);
    for (const [id, view] of views) {
      const {tile, window} = win.KissApps.get(id);
      const tab = list.querySelector(`[data-tab-id="${view.dataset.tabId}"]`);
      tab.querySelector('.chat-tab-close').click();
      await waitFor(() => window.parentElement === dock, `${id} did not dock`);
      assert.ok(!view.isConnected);
      assert.ok(!tile.classList.contains('kapp-open'));
    }
    assert.strictEqual(list.querySelectorAll('.chat-tab').length, 0);
  } finally {
    win.close();
  }
}

/** On narrow pages the drawer closes and the app uses the shared tab strip. */
function testAppDrawer() {
  const {win} = appPage(false);
  try {
    const panel = byId(win, 'meta-panel');
    const strip = byId(win, 'tab-list');
    for (const id of APP_IDS) {
      click(win, byId(win, 'meta-drawer-btn'));
      assert.ok(panel.classList.contains('open'));
      click(win, byId(win, id + '-app-btn'));
      assert.ok(!panel.classList.contains('open'));
      const view = byId(win, id + '-app').closest('.kapp-tab-view');
      assert.ok(byId(win, 'content-pane').contains(view));
      assert.notStrictEqual(view.style.display, 'none');
      const tab = strip.querySelector('.chat-tab.active');
      assert.strictEqual(tab.dataset.tabId, view.dataset.tabId);
      assert.strictEqual(win.PanelExpand.expanded(), null);
      tab.querySelector('.chat-tab-close').click();
      assert.ok(byId(win, 'app-dock').contains(byId(win, id + '-app')));
    }
  } finally {
    win.close();
  }
}

/** The badge changes in place and the kit's refresh tool reloads Explorer. */
async function testBadgeAndRefresh() {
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

    const view = await showApp(win, 'explorer', 1);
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

async function main() {
  testLauncher();
  await testAppTabs();
  testAppDrawer();
  await testBadgeAndRefresh();
  console.log('apps.test.js: all 4 tests passed');
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});

// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) test, driving the real chat.html + api.js +
// terminalTab.js + main.js, of the Apps tab of the task-info panel
// (#meta-launcher) in a release: after Terminal and Browser it holds
// the tiles of the four features that only the enterprise version has
// (Office, Connect, SDLC, Baby TV), each an icon over its name like
// the two before them.  A press of one says in a notice that the
// feature is of the enterprise version and where to ask, and does
// nothing else: no message to the daemon, no tab, no frame, and the
// drawer the tile is in stays open under the notice.  The enterprise
// version has the working tiles in their place.

'use strict';

const assert = require('assert');
const {click, byId, plain} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {
  windows,
  makeStripPage,
  stripButtons,
} = require('./sidebarFooterStrip_helpers');

const {test, report} = makeRunner({windows});

// The tiles of the Apps tab, in order: the id, the name under the icon
// and, for a tile of a feature of the enterprise version, the name the
// notice calls the feature by.
const TILES = [
  ['terminal-btn', 'Terminal', undefined],
  ['browser-btn', 'Browser', undefined],
  ['office-btn', 'Office', 'KISS Office'],
  ['connect-btn', 'Connect', 'KISS Connect'],
  ['sdlc-btn', 'SDLC', 'SDLC'],
  ['simpleapp-btn', 'Baby TV', 'Baby TV'],
];

async function main() {
  await test('a release shows the tiles of the enterprise features, which say so when pressed', async () => {
    const {win, posted} = makeStripPage();
    const doc = win.document;
    const info = byId(win, 'meta-panel');
    const tiles = stripButtons(win, 'meta-launcher');
    assert.deepStrictEqual(
      tiles.map(tile => [
        tile.id,
        tile.querySelector('.launcher-tile-name').textContent,
        tile.dataset.enterprise,
      ]),
      TILES,
    );
    // An icon of the others' size over the name, named for a screen
    // reader and on hover; none leaves the page for another view.
    for (const tile of tiles) {
      const icon = tile.querySelector('svg[aria-hidden="true"]');
      assert.ok(tile.classList.contains('launcher-tile'), tile.id);
      assert.strictEqual(icon.getAttribute('width'), '32', tile.id);
      assert.strictEqual(icon.getAttribute('stroke'), 'currentColor', tile.id);
      assert.ok(tile.getAttribute('aria-label'), tile.id + ' has a name');
      assert.ok(tile.dataset.tooltip, tile.id + ' has a tooltip');
      assert.strictEqual(tile.dataset.href, undefined, tile.id);
    }

    click(win, byId(win, 'meta-drawer-btn'));
    assert.ok(info.classList.contains('open'), 'the drawer is open');
    const sent = posted.length;
    const tabs = win._testApi.openTabs().length;
    for (const [id, , feature] of TILES.slice(2)) {
      click(win, byId(win, id));
      // One notice, the last tile's: information that stays until it
      // is dismissed, for its address to be copied.
      const shown = Array.from(doc.querySelectorAll('.kiss-notification'));
      assert.deepStrictEqual(
        shown.map(notice => [
          notice.dataset.notificationId,
          notice.className,
          notice.dataset.notificationSticky,
          notice.querySelector('.kiss-notification-message').textContent,
        ]),
        [
          [
            'enterprise-feature',
            'kiss-notification kiss-notification-info',
            'true',
            feature +
              ' is available in the enterprise version of KISS Sorcar.' +
              ' For details, contact kisssorcar@gmail.com.',
          ],
        ],
      );
      assert.deepStrictEqual(plain(posted.slice(sent)), [], id);
      assert.strictEqual(win._testApi.openTabs().length, tabs, id);
      assert.strictEqual(doc.querySelector('iframe'), null, id);
      assert.ok(info.classList.contains('open'), id + ' leaves the drawer');
    }
  });

  report('sidebarFooterStripViewButtons');
}

main();

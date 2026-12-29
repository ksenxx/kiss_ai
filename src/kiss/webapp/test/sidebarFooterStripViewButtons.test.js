// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) test, driving the real chat.html + api.js +
// terminalTab.js + main.js, of the Apps grid (#meta-launcher) in a
// release.  The free apps come first and the enterprise features
// after them, each part by name; the seven apps of KISS Office are
// tiles of the grid like the others and say which suite they are of
// (data-suite).  Each tile has a distinct icon over its name.
// Pressing an enterprise tile says in a notice that the feature is of
// the enterprise version and where to ask, and does nothing else: no
// message to the daemon, no tab, no frame, and the drawer the tile is
// in stays open under the notice.  The enterprise version has the
// working tiles in their place.

'use strict';

const assert = require('assert');
const {click, byId, plain} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {
  APP_TILES,
  OFFICE_TILES,
  windows,
  makeStripPage,
  stripButtons,
} = require('./sidebarFooterStrip_helpers');

const {test, report} = makeRunner({windows});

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
      APP_TILES,
    );
    // The free apps come first; the tiles after them are the
    // enterprise version's, every one of them.
    assert.deepStrictEqual(
      tiles.map(tile => 'free' in tile.dataset),
      APP_TILES.map(([, , feature]) => !feature),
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
    const drawn = tiles.map(tile => tile.querySelector('svg').innerHTML);
    assert.strictEqual(new Set(drawn).size, tiles.length, 'each its own icon');
    // The seven apps of KISS Office say that they are of that suite,
    // which the search reads; no other tile is of a suite, and every
    // tile is a child of the grid itself, for the grid to order.
    assert.deepStrictEqual(
      tiles.filter(tile => tile.dataset.suite).map(tile => [tile.id, tile.dataset.suite]),
      OFFICE_TILES.map(id => [id, 'KISS Office']),
    );
    assert.deepStrictEqual(
      Array.from(byId(win, 'meta-launcher').children, tile => tile.id),
      APP_TILES.map(([id]) => id),
    );

    click(win, byId(win, 'meta-drawer-btn'));
    assert.ok(info.classList.contains('open'), 'the drawer is open');
    const sent = posted.length;
    const tabs = win._testApi.openTabs().length;
    for (const [id, , feature] of APP_TILES.filter(tile => tile[2])) {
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

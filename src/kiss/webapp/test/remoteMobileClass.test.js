// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The body.remote-mobile class (main.js) and a phone without the
// composer's drawer buttons:
//
// * A phone (mobile user agent) marks <body> `remote-mobile`, which
//   remote-codex.css uses to drop the composer's chats and side-panel
//   buttons; a desktop browser never gets the class.
// * A phone is shown no notice about swiping: the screen switcher
//   (#phone-nav, see mobileCards.test.js) is the map of its cards.  That
//   holds on the phone layout from the start and for a phone that
//   starts wide and narrows later.
// * Closing the side panel's drawer hands the focus to the chat
//   bubble (#input-drawer-btn) on a phone, whose toggle is hidden,
//   and back to the toggle in a desktop browser.
// * The chats' drawer takes the focus when it comes, as the side
//   panel's does, also from the side panel's when that one makes way
//   for it, and hands it back the same way.

'use strict';

const assert = require('assert');
const {
  makePage,
  waitFor,
  sleep,
  fakeMatchMedia,
} = require('./simplify2_harness');
const {swipe} = require('./subagent_tab_helpers');

const PHONE_UA =
  'Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1';
const DESKTOP_UA =
  'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36';

/**
 * A chat page under the given user agent and window width.
 *
 * @param {{ua: string, desktop: boolean}} opts `desktop`: whether the
 *   window is as wide as the desktop layout.
 * @returns {{win: object, setDesktop: Function}}
 *   `setDesktop(bool)` flips the (min-width: 900px) media query.
 */
function phonePage(opts) {
  let setDesktop;
  const {win} = makePage({
    userAgent: opts.ua,
    extraScripts: ['mobileSwipe.js'],
    beforeScripts(w) {
      Object.defineProperty(w.navigator, 'userAgentData', {
        value: undefined,
        configurable: true,
      });
      setDesktop = fakeMatchMedia(w, opts.desktop);
    },
  });
  return {win, setDesktop};
}

/** The notices on the page, once it has had the time to show one. */
async function notices(win) {
  await sleep(50);
  return Array.from(win.document.querySelectorAll('.kiss-notification')).map(
    n => n.textContent.trim(),
  );
}

async function runTests() {
  {
    // A phone on the phone layout: the class, the screen switcher, and
    // no notice.
    const {win} = phonePage({ua: PHONE_UA, desktop: false});
    try {
      assert.ok(win.document.body.classList.contains('remote-mobile'));
      assert.ok(win.document.getElementById('phone-nav'));
      assert.deepStrictEqual(await notices(win), []);
    } finally {
      win.close();
    }
  }

  {
    // A phone that starts wide and narrows: no notice then either.
    const {win, setDesktop} = phonePage({ua: PHONE_UA, desktop: true});
    try {
      assert.ok(win.document.body.classList.contains('remote-mobile'));
      setDesktop(false);
      assert.deepStrictEqual(await notices(win), []);
    } finally {
      win.close();
    }
  }

  {
    // Closing the side panel's drawer on a phone, with a swipe (its
    // close button is hidden there): the toggle is hidden too, so focus
    // goes to the visible chat bubble instead.
    const {win, setDesktop} = phonePage({ua: PHONE_UA, desktop: false});
    try {
      const doc = win.document;
      doc.getElementById('meta-drawer-btn').click();
      await waitFor(
        () => doc.getElementById('meta-panel').classList.contains('open'),
        'drawer opens',
      );
      // The open drawer has the focus, and says what it is.
      assert.strictEqual(doc.activeElement.id, 'meta-panel');
      assert.strictEqual(
        doc.activeElement.getAttribute('aria-label'),
        'Side panel',
      );
      swipe(win, doc.getElementById('meta-panel'), 100, 300);
      await waitFor(
        () => !doc.getElementById('meta-panel').classList.contains('open'),
        'drawer closes',
      );
      assert.strictEqual(doc.activeElement.id, 'input-drawer-btn');
      // The chats' card takes the focus itself when it comes, from
      // the side panel that makes way for it too, hands it to the
      // same button, and can hold it no longer...
      const chats = doc.getElementById('sidebar');
      doc.getElementById('meta-drawer-btn').click();
      doc.getElementById('menu-btn').click();
      assert.strictEqual(doc.activeElement, chats);
      doc.getElementById('menu-btn').click();
      assert.strictEqual(doc.activeElement.id, 'input-drawer-btn');
      assert.ok(!chats.hasAttribute('tabindex'));
      // ...nor once the phone is turned to its wide side, which docks
      // the card.
      doc.getElementById('menu-btn').click();
      assert.strictEqual(doc.activeElement, chats);
      setDesktop(true);
      assert.strictEqual(doc.activeElement.id, 'input-drawer-btn');
      assert.ok(!chats.hasAttribute('tabindex'));
    } finally {
      win.close();
    }
  }

  {
    // A desktop browser, which cannot swipe, keeps the drawer's close
    // button: it has the focus in the open drawer, says what it is,
    // and closing with it hands focus back to the toggle.
    const {win} = phonePage({ua: DESKTOP_UA, desktop: false});
    try {
      const doc = win.document;
      doc.getElementById('meta-drawer-btn').click();
      await waitFor(
        () => doc.getElementById('meta-panel').classList.contains('open'),
        'drawer opens',
      );
      assert.strictEqual(doc.activeElement.id, 'meta-close');
      assert.strictEqual(
        doc.activeElement.getAttribute('aria-label'),
        'Close side panel',
      );
      doc.getElementById('meta-close').click();
      await waitFor(
        () => !doc.getElementById('meta-panel').classList.contains('open'),
        'drawer closes',
      );
      assert.strictEqual(doc.activeElement.id, 'meta-drawer-btn');
      // The chats' drawer likewise, from the side panel's too: the
      // focus is on its close button and goes back to its toggle,
      // unless it left the drawer before that.
      doc.getElementById('meta-drawer-btn').click();
      doc.getElementById('menu-btn').click();
      assert.strictEqual(doc.activeElement.id, 'sidebar-close');
      doc.getElementById('sidebar-close').click();
      assert.strictEqual(doc.activeElement.id, 'menu-btn');
      doc.getElementById('menu-btn').click();
      doc.getElementById('send-btn').focus();
      doc.getElementById('sidebar-close').click();
      assert.strictEqual(doc.activeElement.id, 'send-btn');
    } finally {
      win.close();
    }
  }

  {
    // A desktop browser at phone width: no class.
    const {win} = phonePage({ua: DESKTOP_UA, desktop: false});
    try {
      assert.ok(!win.document.body.classList.contains('remote-mobile'));
    } finally {
      win.close();
    }
  }
}

runTests().then(
  () => {
    console.log('\nAll tests passed');
    process.exit(0);
  },
  err => {
    console.error('FAIL:', err && err.stack ? err.stack : err);
    process.exit(1);
  },
);

// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// The welcome screen greets with the brand installed on the machine
// the chat's tasks run on.  The page as served carries its own
// daemon's brand; a registered machine names its brand (product name,
// tagline, the version of its two logos) in its row of the daemon's
// `machines` report, and the page fetches the machine's logos
// (`getBrandLogos`, answered by `brandLogos` with two data: URLs) the
// first time its welcome screen is on screen, unless the machine holds
// the very pictures of this daemon.  What a real second daemon reports
// is checked by src/kiss/tests/server/test_machine_brand.py.

const assert = require('assert');
const harness = require('./simplify2_harness');
const {send, click, ofType, pickMachine} = harness;

const OWN = {
  title: 'Welcome to KISS Sorcar',
  tagline: 'Your SI assistant. Ask me anything!',
  logo: '/media/welcome-logo.png?v=1',
  logoDark: '/media/welcome-logo-dark.png?v=2',
};
const LOOP = {
  productName: 'Seamless Loop',
  tagline: "SeamlessLabs' AI assistant. Ask me anything!",
  logos: 'loop-pictures',
};
const LOOP_LOGOS = {
  logo: 'data:image/png;base64,TElHSFQ=',
  logoDark: 'data:image/png;base64,REFSSw==',
};

/**
 * A page of the daemon on "laptop", whose logos have version
 * "own-pictures"; its main.js is named for the coverage gate
 * (welcomeBrand.coverage.js).
 */
function makePage() {
  const made = harness.makePage({
    sourceUrl: 'welcomebrand-main.js',
    placeholders: {
      PRODUCT_NAME: 'KISS Sorcar',
      TAGLINE: OWN.tagline,
      WELCOME_LOGO_SRC: OWN.logo,
      WELCOME_LOGO_DARK_SRC: OWN.logoDark,
    },
    beforeScripts: win => {
      harness.loadMainCss(win);
      win.__BRAND__ = {productName: 'KISS Sorcar', logos: 'own-pictures'};
    },
  });
  send(made.win, {type: 'configData', config: {}, machine: 'laptop'});
  return made;
}

/** The daemon's `machines` report: this laptop and "box" with `box` on top of its row. */
function machines(win, box) {
  send(win, {
    type: 'machines',
    checkedAt: 1,
    machines: [
      {name: 'laptop', local: true, status: 'reachable'},
      {name: 'box', status: 'reachable', ...box},
    ],
  });
}

/** The fetches of a machine's logos the page posted (as objects of this realm). */
function asked(posted) {
  return JSON.parse(JSON.stringify(ofType(posted, 'getBrandLogos')));
}

/** What the welcome screen shows. */
function greeting(win) {
  const doc = win.document;
  const welcome = doc.getElementById('welcome');
  const hidden = img => win.getComputedStyle(img).visibility === 'hidden';
  const logo = doc.getElementById('welcome-logo');
  const logoDark = doc.getElementById('welcome-logo-dark');
  assert.strictEqual(hidden(logo), hidden(logoDark), 'both pictures or none');
  return {
    title: welcome.querySelector('h2').textContent,
    tagline: welcome.querySelector('p').textContent,
    logo: hidden(logo) ? null : logo.getAttribute('src'),
    logoDark: hidden(logoDark) ? null : logoDark.getAttribute('src'),
  };
}

const LOOP_GREETING = {title: 'Welcome to Seamless Loop', tagline: LOOP.tagline};

function testAChatOnAMachineGreetsWithItsBrand() {
  const {win, posted} = makePage();
  machines(win, {brand: LOOP});
  // The chat on screen runs on this machine: its daemon's brand.
  assert.deepStrictEqual(greeting(win), OWN);
  assert.deepStrictEqual(asked(posted), []);

  // Picked onto "box": its name and tagline at once, its pictures
  // asked for, and none shown until they are here (not this daemon's
  // under another brand's name).
  pickMachine(win, 'box');
  assert.deepStrictEqual(greeting(win), {...LOOP_GREETING, logo: null, logoDark: null});
  assert.deepStrictEqual(asked(posted), [
    {type: 'getBrandLogos', machine: 'box'},
  ]);
  // Asked once: the daemon's next report repaints, and asks nothing.
  machines(win, {brand: LOOP});
  assert.strictEqual(asked(posted).length, 1);
  send(win, {type: 'brandLogos', machine: 'box', ...LOOP_LOGOS});
  assert.deepStrictEqual(greeting(win), {...LOOP_GREETING, ...LOOP_LOGOS});

  // Back on this machine, this daemon's brand; on "box" again, its
  // brand with the pictures the page holds.
  pickMachine(win, '');
  assert.deepStrictEqual(greeting(win), OWN);
  pickMachine(win, 'box');
  assert.deepStrictEqual(greeting(win), {...LOOP_GREETING, ...LOOP_LOGOS});
  assert.strictEqual(asked(posted).length, 1);

  // The brand of "box" is replaced (an installer ran there): the new
  // name at once, the new pictures fetched.
  const next = {productName: 'Loop Two', tagline: 'Second.', logos: 'loop-pictures-2'};
  machines(win, {brand: next});
  assert.deepStrictEqual(greeting(win), {
    title: 'Welcome to Loop Two', tagline: 'Second.', logo: null, logoDark: null,
  });
  assert.strictEqual(asked(posted).length, 2);
  const newer = {logo: 'data:image/png;base64,TkVX', logoDark: 'data:image/png;base64,TkVXRA=='};
  send(win, {type: 'brandLogos', machine: 'box', ...newer});
  assert.deepStrictEqual(greeting(win), {
    title: 'Welcome to Loop Two', tagline: 'Second.', ...newer,
  });
  win.close();
  console.log('  ok - a chat on a machine greets with the brand installed there');
}

function testAMachineWithTheSamePicturesOrNoBrand() {
  const {win, posted} = makePage();
  // Another name over the pictures this daemon serves: nothing to fetch.
  machines(win, {brand: {productName: 'Twin', tagline: 'Same art.', logos: 'own-pictures'}});
  pickMachine(win, 'box');
  assert.deepStrictEqual(greeting(win), {
    title: 'Welcome to Twin', tagline: 'Same art.', logo: OWN.logo, logoDark: OWN.logoDark,
  });
  assert.deepStrictEqual(asked(posted), []);
  win.close();

  // A daemon from before brands were reported names none: its chats
  // are greeted as this daemon's.
  const fresh = makePage();
  machines(fresh.win, {});
  pickMachine(fresh.win, 'box');
  assert.deepStrictEqual(greeting(fresh.win), OWN);
  assert.deepStrictEqual(asked(fresh.posted), []);
  fresh.win.close();
  console.log('  ok - same pictures: no fetch; no brand named: this daemon\u2019s');
}

function testPicturesAreFetchedForAWelcomeScreenOnScreen() {
  const {win, posted} = makePage();
  // A chat of "box" shows a task when the brand of "box" becomes
  // known: it has no welcome screen, so its pictures are not fetched.
  machines(win, {});
  pickMachine(win, 'box');
  harness.startTask(win, posted, 'Fix the login bug');
  // The daemon binds the chat to the machine its task runs on.
  send(win, {
    type: 'tabMachine',
    tabId: win._testApi.getActiveTabId(),
    machine: 'box',
  });
  assert.strictEqual(win.document.getElementById('welcome'), null, 'taken off the page');
  machines(win, {brand: LOOP});
  assert.deepStrictEqual(asked(posted), []);
  // A new chat opens on the machine of the chat it is asked from, the
  // one the header's drop-down shows, and shows the welcome screen:
  // fetched now.
  send(win, {type: 'status', running: false});
  click(win, win.document.getElementById('new-chat-btn'));
  assert.deepStrictEqual(greeting(win), {...LOOP_GREETING, logo: null, logoDark: null});
  assert.strictEqual(asked(posted).length, 1);
  // The user moves to this machine before the pictures arrive: this
  // daemon's stay on screen, and the ones of "box" are kept for it.
  pickMachine(win, '');
  send(win, {type: 'brandLogos', machine: 'box', ...LOOP_LOGOS});
  assert.deepStrictEqual(greeting(win), OWN);
  pickMachine(win, 'box');
  assert.deepStrictEqual(greeting(win), {...LOOP_GREETING, ...LOOP_LOGOS});
  assert.strictEqual(asked(posted).length, 1);
  win.close();
  console.log('  ok - a welcome screen on screen fetches; kept pictures are reused');
}

function testARefusedFetchIsAskedAgain() {
  const {win, posted} = makePage();
  machines(win, {brand: LOOP});
  pickMachine(win, 'box');
  // The machine went away between its ping and the fetch: no picture.
  send(win, {type: 'brandLogos', machine: 'box', error: 'unreachable'});
  assert.deepStrictEqual(greeting(win), {...LOOP_GREETING, logo: null, logoDark: null});
  assert.strictEqual(asked(posted).length, 1, 'not asked in a loop');
  // Down in the next report (its row names no brand then): not asked.
  send(win, {
    type: 'machines',
    checkedAt: 2,
    machines: [
      {name: 'laptop', local: true, status: 'reachable'},
      {name: 'box', status: 'unreachable', error: 'timed out'},
    ],
  });
  assert.strictEqual(asked(posted).length, 1);
  assert.deepStrictEqual(greeting(win), {...LOOP_GREETING, logo: null, logoDark: null});
  // Back up: asked again, and shown.
  machines(win, {brand: LOOP});
  assert.strictEqual(asked(posted).length, 2);
  send(win, {type: 'brandLogos', machine: 'box', ...LOOP_LOGOS});
  assert.deepStrictEqual(greeting(win), {...LOOP_GREETING, ...LOOP_LOGOS});
  win.close();
  console.log('  ok - a refused fetch is asked again once the machine answers');
}

function testAFetchLostWithItsConnectionIsAskedAgain() {
  // W3 audit 2026-12-13: the answer to a fetch that went out on a
  // connection that died never comes.  The pictures stayed "on their
  // way" for ever, and the welcome screen of the machine without any.
  const {win, posted} = makePage();
  // The daemon goes away and comes back, the transport still owing it
  // *unconfirmed*; its `ready` fan-out reports the machines again.
  const reconnect = unconfirmed => {
    send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
    send(win, {type: 'daemonStatus', connected: true, unconfirmed});
    machines(win, {brand: LOOP});
  };
  machines(win, {brand: LOOP});
  pickMachine(win, 'box');
  assert.strictEqual(asked(posted).length, 1);
  // A fetch the transport has yet to send (posted as the socket was
  // closing) is answered on the new connection: not asked twice.
  reconnect([{type: 'getBrandLogos', machine: 'box'}]);
  assert.strictEqual(asked(posted).length, 1);
  // One that went out before the drop is not: asked again, and shown
  // (an entry that is no command is passed over, as everywhere).
  reconnect([null, {type: 'ready'}, {type: 'getBrandLogos', machine: 'other'}]);
  assert.strictEqual(asked(posted).length, 2, 'BUG - awaited for ever');
  send(win, {type: 'brandLogos', machine: 'box', ...LOOP_LOGOS});
  assert.deepStrictEqual(greeting(win), {...LOOP_GREETING, ...LOOP_LOGOS});
  // The pictures that came are kept through the next outage.
  reconnect();
  assert.strictEqual(asked(posted).length, 2);
  assert.deepStrictEqual(greeting(win), {...LOOP_GREETING, ...LOOP_LOGOS});
  win.close();
  console.log('  ok - a fetch lost with its connection is asked again; one still owed or answered is not');
}

function main() {
  testAChatOnAMachineGreetsWithItsBrand();
  testAMachineWithTheSamePicturesOrNoBrand();
  testPicturesAreFetchedForAWelcomeScreenOnScreen();
  testARefusedFetchIsAskedAgain();
  testAFetchLostWithItsConnectionIsAskedAgain();
  console.log('welcomeBrand: all tests passed');
}

main();

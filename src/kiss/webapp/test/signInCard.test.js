// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The card of a sign-in that waits for its user (media/signInCard.js,
// window.SignInCard): the real module with the real panelCopy.js in a
// jsdom page, built as a host builds it (Settings > "Access my machine
// from the Internet", settingsTunnel.test.js) and used as its user
// does.
//
// * the page to open is a link to the page that carries the code, to
//   the page itself when the sign-in names no such page, and plain
//   text when its address is not an https one; what the daemon sent is
//   text, never markup;
// * each of the two copy buttons says what it copies, puts it on the
//   clipboard and shows that it did;
// * with an expiry the card counts down every second, to 0:00 and no
//   further, in a timer that assistive technology does not read out,
//   and stops counting once the card has left the page; without one
//   it counts nothing;
// * a sign-in at Google's device page also links to Google's page that
//   adds an account to the browser first;
// * Cancel calls its host.
//
// test/signInCard.coverage.js requires that this suite runs every
// byte of the module.

/* global require, console, process, __dirname */

'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {JSDOM} = require('jsdom');
const {click, fakeIntervals, sleep, stubClipboard} = require('./simplify2_harness');

const MEDIA = path.join(__dirname, '..', 'media');
const PROMPT = {
  url: 'https://idp.example.com/activate',
  completeUrl: 'https://idp.example.com/activate?user_code=WDJB-MJHT',
  code: 'WDJB-MJHT',
};
const NOW_MS = 1_700_000_000_000;

/**
 * A page with panelCopy.js and signInCard.js, a clipboard that records
 * what is written, a manual interval clock and a clock that reads
 * `page.now`.
 */
function newPage() {
  const win = new JSDOM('<!DOCTYPE html><body></body>', {
    runScripts: 'outside-only',
    url: 'https://localhost/',
  }).window;
  const page = {win, now: NOW_MS, copied: stubClipboard(win).writes};
  win.Date.now = () => page.now;
  page.clock = fakeIntervals(win);
  win.eval(fs.readFileSync(path.join(MEDIA, 'panelCopy.js'), 'utf8'));
  win.eval(
    fs.readFileSync(path.join(MEDIA, 'signInCard.js'), 'utf8') +
      '\n//# sourceURL=sign-in-card.js',
  );
  return page;
}

/** Build the card of `prompt` and put it on the page, as a host does. */
function show(page, prompt, onCancel) {
  const card = page.win.SignInCard.build(prompt, onCancel || (() => {}));
  page.win.document.body.append(card);
  return card;
}

/** The text of the card's parts, in their order. */
function texts(card) {
  return Array.from(card.children, node => node.textContent);
}

function testPageAndCode() {
  const page = newPage();
  const card = show(page, PROMPT);
  assert.deepStrictEqual(texts(card), [
    '1. Open this page',
    'https://idp.example.com/activate',
    '2. Enter this code there',
    'WDJB-MJHT',
    'Waiting for your approval\u2026Cancel',
  ]);
  const link = card.querySelector('.sign-in-card-url');
  assert.deepStrictEqual(
    [link.tagName, link.href, link.target, link.rel],
    ['A', PROMPT.completeUrl, '_blank', 'noopener noreferrer'],
  );
  // The browser opens it, not the page's link handler (main.js).
  assert.ok(link.hasAttribute('data-native-link'));
  assert.strictEqual(card.querySelector('.sign-in-card-add-account'), null, 'not Google');
  const code = card.querySelector('.sign-in-card-code');
  assert.deepStrictEqual([code.tagName, code.textContent], ['CODE', 'WDJB-MJHT']);

  // No page that carries the code: the link opens the page itself.
  const bare = show(page, {url: PROMPT.url, code: PROMPT.code});
  assert.strictEqual(bare.querySelector('a').href, PROMPT.url);

  // Only an https address is a link, and what was sent stays text.
  const odd = show(page, {url: 'javascript:alert(1)', code: '<b>x</b>', completeUrl: ''});
  const plain = odd.querySelector('.sign-in-card-url');
  assert.deepStrictEqual([plain.tagName, plain.textContent], ['SPAN', 'javascript:alert(1)']);
  assert.strictEqual(odd.querySelector('a, b'), null);
  assert.strictEqual(odd.querySelector('code').textContent, '<b>x</b>');

  // An https address that is no address names no provider.
  const broken = show(page, {url: 'https://', code: 'X'});
  assert.strictEqual(broken.querySelector('.sign-in-card-add-account'), null);
  page.win.close();
  console.log('  ok - the page is a link only when https, to the page with the code; all of it text');
}

function testGoogleAddAccount() {
  const page = newPage();
  const card = show(page, {url: 'https://www.google.com/device', code: 'HKW-FPW-RRDD'});
  const line = card.querySelector('.sign-in-card-add-account');
  assert.strictEqual(
    line.textContent,
    'Signing in with an account this browser does not have yet? Add it first, then open the page above.',
  );
  const add = line.querySelector('a');
  assert.deepStrictEqual(
    [add.href, add.target, add.rel, add.hasAttribute('data-native-link')],
    [
      'https://accounts.google.com/AddSession?continue=https%3A%2F%2Fwww.google.com%2Fdevice',
      '_blank',
      'noopener noreferrer',
      true,
    ],
  );
  // It stands after the code and before the wait and Cancel.
  assert.strictEqual(card.lastElementChild.previousElementSibling, line);
  page.win.close();
  console.log('  ok - a Google sign-in links to the page that adds an account first');
}

async function testCopyButtons() {
  const page = newPage();
  const card = show(page, PROMPT);
  const [copyPage, copyCode] = card.querySelectorAll('.sign-in-card-copy');
  assert.deepStrictEqual(
    [copyPage, copyCode].map(btn => [btn.type, btn.title, btn.getAttribute('aria-label')]),
    [
      ['button', 'Copy the address of the sign-in page', 'Copy the address of the sign-in page'],
      ['button', 'Copy the code', 'Copy the code'],
    ],
  );
  assert.ok(copyPage.querySelector('svg') && copyCode.querySelector('svg'), 'each has its glyph');

  // The address copied is the one the link opens; the code, the code.
  click(page.win, copyPage);
  await sleep(0);
  click(page.win, copyCode);
  await sleep(0);
  assert.deepStrictEqual(page.copied, [PROMPT.completeUrl, 'WDJB-MJHT']);
  assert.deepStrictEqual(
    [copyPage, copyCode].map(btn => [btn.classList.contains('copied'), btn.title]),
    [[true, 'Copied'], [true, 'Copied']],
  );

  // A page that is no link is copied as it stands.
  const odd = show(page, {url: 'http://idp.example.com/a', code: 'X', completeUrl: ''});
  click(page.win, odd.querySelector('.sign-in-card-copy'));
  await sleep(0);
  assert.strictEqual(page.copied[2], 'http://idp.example.com/a');
  page.win.close();
  console.log('  ok - the copy buttons copy the page the link opens and the code, and say so');
}

function testCountdown() {
  const page = newPage();
  const {clock} = page;
  const card = show(page, {...PROMPT, expiresAt: NOW_MS + 600_000});
  const expiry = card.querySelector('.sign-in-card-expiry');
  const tick = () => {
    page.now += 1000;
    clock.tick(1000);
    return expiry.textContent;
  };
  assert.deepStrictEqual(
    [expiry.textContent, expiry.getAttribute('role'), clock.intervals.map(iv => iv.ms)],
    ['The code expires in 10:00', 'timer', [1000]],
  );
  assert.strictEqual(tick(), 'The code expires in 9:59');
  page.now = NOW_MS + 594_400; // part of a second counts as a whole one
  assert.strictEqual(tick(), 'The code expires in 0:05');
  page.now = NOW_MS + 599_000;
  assert.strictEqual(tick(), 'The code expires in 0:00');
  assert.strictEqual(tick(), 'The code expires in 0:00', 'never below nothing');

  // Taken off the page, the card stops counting by itself.
  card.remove();
  assert.strictEqual(tick(), 'The code expires in 0:00');
  assert.strictEqual(clock.intervals.length, 0);

  // A sign-in that names no expiry counts down to none.
  const open = show(page, PROMPT);
  assert.deepStrictEqual(
    [open.querySelector('.sign-in-card-expiry'), clock.intervals.length],
    [null, 0],
  );
  page.win.close();
  console.log('  ok - the card counts down to its expiry and stops once it is off the page');
}

function testCancel() {
  const page = newPage();
  let cancelled = 0;
  const card = show(page, PROMPT, () => cancelled++);
  const cancel = card.querySelector('.sign-in-card-cancel');
  assert.deepStrictEqual([cancel.tagName, cancel.type, cancel.textContent], ['BUTTON', 'button', 'Cancel']);
  click(page.win, cancel);
  assert.strictEqual(cancelled, 1);
  page.win.close();
  console.log('  ok - Cancel calls the host of the card');
}

async function main() {
  testPageAndCode();
  testGoogleAddAccount();
  await testCopyButtons();
  testCountdown();
  testCancel();
  console.log('signInCard.test.js: all passed');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});

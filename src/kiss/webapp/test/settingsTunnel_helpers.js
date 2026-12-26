/**
 * What the JSDOM suites of the settings sheet's "Access my machine from
 * the Internet" subpanel share (settingsTunnel.test.js,
 * settingsTunnelSubpanel.test.js): the statuses a daemon sends, the
 * page whose main.js the coverage gate finds by its name, and how the
 * user presses and picks in the subpanel.
 */

'use strict';

const assert = require('assert');
const {VirtualConsole} = require('jsdom');
const {makePage, fakeIntervals, lastMsg, click, byId, plain} = require('./simplify2_harness');
const {openSettings} = require('./settings_helpers');

const POLL_MS = 2000;
const MODES = [
  {id: 'cloudflare', label: 'Free Cloudflare tunnel'},
  {id: 'cloudflare-named', label: 'Cloudflare tunnel', token: true},
  {id: 'tailscale', label: 'Tailscale Funnel', unavailable: 'tailscale is not installed'},
  {id: 'kiss-relay', label: 'KISS tunnel server', server: true},
];
// A server that runs without a tunnel: nobody is signed in, and no
// sign-in is asked for.
const STATUS = {type: 'tunnelStatus', modes: MODES, mode: 'cloudflare', locked: '',
  url: 'https://abc.trycloudflare.com', server: 'https://tunnel.example.com', name: '',
  providers: ['google', 'okta'], account: '', provider: '', signInRequired: false,
  tokenSet: false, tunnelUrl: '', login: '', loginError: ''};
const SIGNED_OUT = {...STATUS, url: '', signInRequired: true};
const SIGNED_IN = {...STATUS, account: 'me@example.com', provider: 'google', name: 'laptop'};
const PROMPT = {type: 'tunnelLogin', url: 'https://tunnel.example.com/device', code: 'ABCD-EFGH',
  completeUrl: 'https://tunnel.example.com/device?user_code=ABCD-EFGH'};

/** The last message of `type` the page posted, as a value of this realm. */
function last(posted, type) {
  return plain(lastMsg(posted, type));
}

/**
 * A booted page whose main.js the coverage gate finds by its name,
 * with the script of the sign-in card. jsdom cannot open a popup.
 * Count its diagnostics so a test can tell when the page tried.
 */
function newPage(opts) {
  const blockedTabs = [];
  const virtualConsole = new VirtualConsole().forwardTo(console, {jsdomErrors: 'none'});
  virtualConsole.on('jsdomError', err => {
    if (err.type === 'not-implemented' && /open\(\)/.test(err.message)) blockedTabs.push(err);
    else throw err;
  });
  const page = makePage({virtualConsole, ...opts, extraScripts: ['signInCard.js'],
    sourceUrl: 'tunnelsettings-main.js'});
  return {...page, blockedTabs};
}

/** Whether `id` is on show: neither it nor a box around it is hidden. */
function onShow(win, id) {
  return !byId(win, id).closest('[hidden]');
}

/**
 * Press the button `id` as the user does: it has to be on show and
 * enabled, which a click dispatched on a hidden button does not ask.
 */
function press(win, id) {
  assert.ok(onShow(win, id) && !byId(win, id).disabled, id + ' can be pressed');
  click(win, byId(win, id));
}

/** How the subpanel stands: [unfolded, aria-expanded, its header folds nothing]. */
function panelState(win) {
  const toggle = byId(win, 'internet-access-toggle');
  return [!byId(win, 'internet-access-body').hidden, toggle.getAttribute('aria-expanded'),
    toggle.getAttribute('aria-disabled')];
}

/** A page with Settings open and the subpanel unfolded. */
function openTunnelPanel() {
  const page = newPage();
  openSettings(page.win);
  click(page.win, byId(page.win, 'internet-access-toggle'));
  return page;
}

/** Pick `id` in the tunneling-mode dropdown, as the user does. */
function pickMode(win, id) {
  const select = byId(win, 'cfg-tunnel-mode');
  select.value = id;
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/**
 * Replace the booted page's interval timers with the harness's manual
 * clock; `polls()` counts the armed tunnel polls.
 */
function installClock(win) {
  const clock = fakeIntervals(win);
  clock.polls = () => clock.intervals.filter(iv => iv.ms === POLL_MS).length;
  return clock;
}

module.exports = {
  POLL_MS,
  MODES,
  STATUS,
  SIGNED_OUT,
  SIGNED_IN,
  PROMPT,
  last,
  newPage,
  onShow,
  press,
  panelState,
  openTunnelPanel,
  pickMode,
  installClock,
};

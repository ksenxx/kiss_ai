/**
 * JSDOM tests for the settings sheet's "Access my machine from the
 * Internet" subpanel.
 *
 * The subpanel starts collapsed just before the Voice and Speech
 * subpanel and holds the sign-in, the tunneling mode with the fields
 * of the mode selected, the URLs and the remote password.  Opening
 * the sheet asks the daemon for `getTunnelStatus` and the
 * `tunnelStatus` reply paints the controls.  While nobody is signed
 * in (`signInRequired`) the subpanel
 * is held open and shows the Google and Okta sign-in buttons alone,
 * or, for a daemon that knows the free Cloudflare tunnel without a
 * sign-in (its status says `passwordOnly`), asks for the one or the
 * other: the sign-in, or "Use the free Cloudflare tunnel with the
 * remote password" (`setTunnelMode` with `passwordOnly`), which once
 * on is shown with its Stop (`tunnelLogout`) and holds nothing open;
 * signed in, it shows the account with a Sign out button
 * (`tunnelLogout`) and the modes, and the two buttons in no mode: the
 * fields of the tunnel-server mode end with "Use this server and
 * name", which signs the account in again with its provider.  A
 * machine with no account shows the two buttons with that mode, which
 * they turn on.  The dropdown sends `setTunnelMode` at once (a mode
 * that needs a sign-in or a token waits for it; "Use this tunnel"
 * sends the token); a sign-in button sends `startTunnelLogin` and
 * paints the `tunnelLogin` reply: the page and the code on a card
 * (signInCard.js, whose own behaviour is in signInCard.test.js), with
 * the sign-in buttons disabled until the sign-in is over or the
 * card's Cancel sends `cancelTunnelLogin`.  The status is then polled
 * every 2 s until the tunnel is up (or the sheet closes, or 5 minutes
 * pass and no code is on show).
 * The tunnel controls never travel in `saveConfig`.  The subpanel
 * order is pinned in appearanceMenuAndMachineSettings.test.js;
 * settingsTunnelSubpanel.test.js covers where the subpanel sits, its
 * header, the order of what it holds, the remote password and the URL
 * block; settingsTunnel.coverage.js requires every line of the
 * subpanel's code in main.js to run in the two suites.
 */

'use strict';

const assert = require('assert');
const {
  send,
  ofType,
  click,
  byId,
  pickMachine,
  loadMainCss,
  plain,
} = require('./simplify2_harness');
const {
  openSettings,
  closeSettings,
  typeInto,
  MACHINES,
} = require('./settings_helpers');
const {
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
} = require('./settingsTunnel_helpers');

/** [disabled, aria-disabled] of each of `buttons`. */
function disabledStates(buttons) {
  return buttons.map(btn => [btn.disabled, btn.getAttribute('aria-disabled')]);
}

function testStatusPaintsTheControls() {
  const {win, posted} = openTunnelPanel();
  loadMainCss(win);
  const controls = byId(win, 'tunnel-controls');
  const select = byId(win, 'cfg-tunnel-mode');
  const note = byId(win, 'tunnel-mode-note');
  const fields = byId(win, 'tunnel-server-fields');
  const line = byId(win, 'tunnel-login-status');
  const displayed = id => win.getComputedStyle(byId(win, id)).display !== 'none';
  assert.deepStrictEqual(last(posted, 'getTunnelStatus'), {type: 'getTunnelStatus', generation: 1},
    'opening the sheet asks this daemon, the question numbered as a poll\'s is');
  assert.strictEqual(controls.hidden, true, 'no controls before the daemon answers');
  assert.deepStrictEqual([select.options.length, byId(win, 'cfg-tunnel-server').value], [0, ''],
    'the page has no mode and no server address of its own');

  // Cloudflare in force, nobody signed in.
  send(win, STATUS);
  assert.strictEqual(controls.hidden, false);
  assert.deepStrictEqual(Array.from(select.options, o => [o.value, o.textContent, o.disabled]), [
    ['cloudflare', 'Free Cloudflare tunnel', false],
    ['cloudflare-named', 'Cloudflare tunnel', false],
    ['tailscale', 'Tailscale Funnel (tailscale is not installed)', true],
    ['kiss-relay', 'KISS tunnel server', false],
  ]);
  assert.deepStrictEqual([select.value, select.disabled, note.hidden, fields.hidden],
    ['cloudflare', false, true, true]);
  // No sign-in is asked for and nobody is signed in: the dropdown
  // alone, as before, and the subpanel folds.
  assert.deepStrictEqual(['tunnel-sign-in-note', 'tunnel-account-row', 'tunnel-login-row',
    'tunnel-token-fields', 'cfg-tunnel-mode'].map(displayed), [false, false, false, false, true]);
  assert.strictEqual(panelState(win)[2], null);
  assert.strictEqual(byId(win, 'tunnel-machine-url').hidden, true, "this daemon's URLs are #remote-url's");
  const option = select.options[0];
  send(win, {...STATUS});
  assert.strictEqual(select.options[0], option, 'an unchanged list of modes is not rebuilt');

  // Signed in: the Google and Okta buttons are on show in no mode, and
  // "Use this server and name" only with the fields of the server mode.
  for (const mode of MODES) {
    send(win, {...SIGNED_IN, mode: mode.id});
    assert.strictEqual(displayed('tunnel-login-row'), false, mode.id);
    assert.strictEqual(onShow(win, 'tunnel-server-apply'), !!mode.server);
  }
  // The server mode, the last of them, is in force: its fields with
  // their button, which names no provider, and who signed in.
  const apply = byId(win, 'tunnel-server-apply');
  assert.deepStrictEqual([select.value, note.hidden, fields.hidden], ['kiss-relay', true, false]);
  assert.strictEqual(byId(win, 'cfg-tunnel-server').value, 'https://tunnel.example.com');
  assert.strictEqual(byId(win, 'cfg-tunnel-name').value, 'laptop');
  assert.ok(fields.contains(apply), 'the button is one of the server fields');
  assert.strictEqual(apply.textContent, 'Use this server and name');
  assert.strictEqual(apply.querySelector('.brand-logo'), null);
  assert.ok(displayed('tunnel-account-row') && displayed('tunnel-logout'));
  assert.strictEqual(byId(win, 'tunnel-account').textContent, 'Signed in as me@example.com');
  assert.strictEqual(byId(win, 'tunnel-logout').textContent, 'Sign out');
  assert.strictEqual(displayed('tunnel-login-status'), false);

  // Nobody signed in, the server mode in force: the hint, the two
  // buttons that turn the mode on, and no line under them.
  send(win, {...STATUS, mode: 'kiss-relay'});
  assert.strictEqual(note.textContent, 'Sign in to turn this mode on.');
  assert.strictEqual(note.classList.contains('config-field-note-error'), false);
  const login = ['tunnel-login-row', 'tunnel-login-google', 'tunnel-login-okta'];
  assert.deepStrictEqual(login.map(displayed), [true, true, true]);
  assert.strictEqual(displayed('tunnel-server-apply-row'), false);
  assert.deepStrictEqual([displayed('tunnel-account-row'), byId(win, 'tunnel-account').textContent,
    displayed('tunnel-login-status')], [false, '', false]);

  // Only the providers listed get a button.
  send(win, {...STATUS, mode: 'kiss-relay', providers: ['okta']});
  assert.deepStrictEqual(login.map(displayed), [true, false, true]);

  // The last sign-in failed.
  send(win, {...STATUS, mode: 'kiss-relay', loginError: 'The sign-in expired.'});
  assert.strictEqual(line.textContent, 'The sign-in expired.');
  assert.ok(line.classList.contains('tunnel-login-error') && displayed('tunnel-login-status'));

  // A locked mode: the dropdown is disabled, the reason under it.
  send(win, {...STATUS, locked: 'The environment fixes the mode.'});
  assert.strictEqual(select.disabled, true);
  assert.deepStrictEqual([note.hidden, note.textContent], [false, 'The environment fixes the mode.']);

  // A daemon that lists one mode and nothing else; the mode in force
  // is not one of them.
  send(win, {type: 'tunnelStatus', modes: [MODES[0]], mode: 'off'});
  assert.deepStrictEqual([select.options.length, select.value, fields.hidden], [1, '', true]);
  assert.strictEqual(byId(win, 'cfg-tunnel-server').value, '');
  assert.strictEqual(displayed('tunnel-login-google'), false);

  // What the daemon sends is text, never markup.
  send(win, {...STATUS, modes: [{id: 'x', label: '<b>x</b>', server: true}], mode: 'x',
    locked: '<i>locked</i>', account: '<u>me</u>'});
  assert.strictEqual(select.options[0].textContent, '<b>x</b>');
  assert.strictEqual(note.textContent, '<i>locked</i>');
  assert.strictEqual(byId(win, 'tunnel-account').textContent, 'Signed in as <u>me</u>');
  assert.strictEqual(controls.querySelector('b, i, u'), null);

  // An older daemon's refusal lists no modes: the controls go, the
  // password box stays, and nothing is notified.
  send(win, {type: 'tunnelStatus', error: 'Unknown command: getTunnelStatus'});
  assert.strictEqual(controls.hidden, true);
  assert.ok(displayed('cfg-remote-password') && !byId(win, 'cfg-remote-password').disabled);
  assert.strictEqual(win.document.querySelector('.kiss-notification'), null);
  win.close();
  console.log('  ok - a tunnelStatus paints the controls, with no Google or Okta button for an account');
}

function testModeDropdown() {
  const {win, posted} = openTunnelPanel();
  const clock = installClock(win);
  const select = byId(win, 'cfg-tunnel-mode');
  const note = byId(win, 'tunnel-mode-note');
  const fields = byId(win, 'tunnel-server-fields');
  const sent = () => plain(ofType(posted, 'setTunnelMode'));
  send(win, STATUS);

  // A mode that needs a sign-in, nobody signed in: nothing is sent,
  // and later statuses leave the pick in the dropdown.
  pickMode(win, 'kiss-relay');
  assert.strictEqual(sent().length, 0);
  assert.deepStrictEqual([fields.hidden, note.textContent], [false, 'Sign in to turn this mode on.']);
  assert.strictEqual(clock.polls(), 0);
  send(win, STATUS);
  assert.deepStrictEqual([select.value, fields.hidden], ['kiss-relay', false]);
  // Any other pick is sent at once and its tunnel polled for, the
  // mode in force included: the daemon restarts nothing for it.
  pickMode(win, 'cloudflare');
  assert.deepStrictEqual(sent(), [{type: 'setTunnelMode', mode: 'cloudflare', generation: 2}],
    'numbered as a poll\'s question is');
  assert.deepStrictEqual([fields.hidden, note.hidden, clock.polls()], [true, true, 1]);
  // The pick is over once its mode is in force.
  pickMode(win, 'kiss-relay');
  send(win, {...SIGNED_IN, mode: 'kiss-relay'});
  send(win, SIGNED_IN);
  assert.strictEqual(select.value, 'cloudflare');

  // Signed in: the server mode is sent too; a status that was on its
  // way does not snap the dropdown back.
  pickMode(win, 'kiss-relay');
  assert.deepStrictEqual(sent()[1], {type: 'setTunnelMode', mode: 'kiss-relay', generation: 3});
  assert.strictEqual(clock.polls(), 1, 'one poll at a time');
  send(win, SIGNED_IN);
  assert.strictEqual(select.value, 'kiss-relay');
  send(win, {...SIGNED_IN, mode: 'kiss-relay', url: ''});
  assert.strictEqual(select.value, 'kiss-relay');

  // A refusal: the mode in force is back, with the reason until the
  // next pick.
  pickMode(win, 'cloudflare');
  assert.strictEqual(sent().length, 3);
  send(win, {...SIGNED_IN, mode: 'kiss-relay', error: 'cloudflared is not installed'});
  assert.strictEqual(select.value, 'kiss-relay');
  assert.strictEqual(note.textContent, 'cloudflared is not installed');
  assert.ok(note.classList.contains('config-field-note-error'));
  send(win, {...SIGNED_IN, mode: 'kiss-relay'});
  assert.strictEqual(note.textContent, 'cloudflared is not installed', 'a poll keeps the reason');
  pickMode(win, 'cloudflare');
  assert.strictEqual(note.hidden, true);

  // Closing the sheet forgets a pick, and saves nothing: the dropdown
  // is no field of the form.
  send(win, STATUS);
  pickMode(win, 'kiss-relay');
  closeSettings(win);
  assert.strictEqual(ofType(posted, 'saveConfig').length, 0);
  openSettings(win);
  send(win, STATUS);
  assert.strictEqual(select.value, 'cloudflare');
  win.close();
  console.log('  ok - the dropdown sends the mode at once, or waits for the sign-in');
}

const BROWSER_LOGIN = {type: 'tunnelLogin',
  browserUrl: 'https://relay.example.com/v1/login/browser?ticket=google-1'};

function testBrowserSignIn() {
  const {win, posted, blockedTabs} = openTunnelPanel();
  win.name = 'kiss-app-window';
  const clock = installClock(win);
  const line = byId(win, 'tunnel-login-status');
  const opened = () => ofType(posted, 'openExternal').map(m => m.url);
  send(win, SIGNED_OUT);
  send(win, BROWSER_LOGIN);
  press(win, 'tunnel-login-google');
  assert.deepStrictEqual(opened(), [], 'only a reply to a click may open a browser');
  send(win, BROWSER_LOGIN);
  assert.deepStrictEqual(opened(), [BROWSER_LOGIN.browserUrl]);
  const link = line.querySelector('a');
  assert.strictEqual(link.textContent, 'Open sign-in page');
  assert.doesNotMatch(line.textContent, /code|https:|undefined/i);
  assert.ok(byId(win, 'tunnel-login-okta').disabled);
  clock.tick(POLL_MS);
  send(win, {...SIGNED_OUT, login: 'pending'});
  send(win, BROWSER_LOGIN);
  assert.strictEqual(line.querySelector('a'), link, 'a poll keeps the fallback in place');
  click(win, line.querySelector('.sign-in-card-cancel'));
  send(win, BROWSER_LOGIN);
  assert.strictEqual(line.hidden, true);
  assert.deepStrictEqual(opened(), [BROWSER_LOGIN.browserUrl], 'no second launch on replay');

  press(win, 'tunnel-login-okta');
  send(win, {...BROWSER_LOGIN, browserUrl: 'javascript:alert(1)'});
  assert.ok(line.classList.contains('tunnel-login-error'));
  assert.strictEqual(line.querySelector('a'), null);
  press(win, 'tunnel-login-okta');
  send(win, {...BROWSER_LOGIN, generation: 2});
  assert.ok(/^Starting/.test(line.textContent), 'a stale reply cannot open an earlier login');
  const okta = 'https://relay.example.com/v1/login/browser?ticket=okta-2';
  send(win, {...BROWSER_LOGIN, generation: 3, browserUrl: okta});
  clock.tick(POLL_MS);
  send(win, {...SIGNED_IN, provider: 'okta'});
  assert.deepStrictEqual([line.hidden, clock.polls()], [true, 0]);
  assert.deepStrictEqual(opened(), [BROWSER_LOGIN.browserUrl, okta]);

  pickMode(win, 'kiss-relay');
  press(win, 'tunnel-server-apply');
  closeSettings(win);
  send(win, BROWSER_LOGIN);
  assert.strictEqual(opened().length, 2, 'a closed sheet cannot launch a browser');
  assert.strictEqual(blockedTabs.length, 0, 'the app does not also open a tab');
  win.close();
  console.log('  ok - the app opens the default browser once per live sign-in');
}

function testSignIn() {
  const {win, posted} = openTunnelPanel();
  const clock = installClock(win);
  const google = byId(win, 'tunnel-login-google');
  const okta = byId(win, 'tunnel-login-okta');
  const apply = byId(win, 'tunnel-server-apply');
  const line = byId(win, 'tunnel-login-status');
  const nameBox = byId(win, 'cfg-tunnel-name');
  send(win, STATUS);
  pickMode(win, 'kiss-relay');

  // The button sends the trimmed boxes; both buttons wait for the reply.
  typeInto(win, 'cfg-tunnel-server', '  https://my.example.com ');
  typeInto(win, 'cfg-tunnel-name', ' typed ');
  press(win, 'tunnel-login-google');
  assert.deepStrictEqual(last(posted, 'startTunnelLogin'), {type: 'startTunnelLogin',
    provider: 'google', generation: 1, server: 'https://my.example.com', name: 'typed'});
  assert.deepStrictEqual(disabledStates([google, okta]), [[true, 'true'], [true, 'true']]);
  assert.ok(/^Starting/.test(line.textContent));
  // A status meanwhile repaints neither the wait nor the typed boxes.
  send(win, {...STATUS, name: 'stored'});
  assert.deepStrictEqual([google.disabled, nameBox.value], [true, ' typed ']);
  assert.strictEqual(clock.polls(), 0, 'no poll before the daemon answers');

  // The card under the buttons, brought into sight: the page to open
  // (the link carries the code) and the code; the daemon names no
  // expiry, so the card counts down to none.  Both buttons stay
  // disabled while it is on show.
  const scrolled = [];
  line.scrollIntoView = opts => scrolled.push(opts);
  send(win, PROMPT);
  const card = line.querySelector('.sign-in-card');
  assert.deepStrictEqual(disabledStates([google, okta]), [[true, 'true'], [true, 'true']]);
  assert.deepStrictEqual([line.hidden, plain(scrolled)], [false, [{block: 'nearest'}]]);
  const link = card.querySelector('a.sign-in-card-url');
  assert.deepStrictEqual([link.href, link.target, link.rel, link.textContent],
    [PROMPT.completeUrl, '_blank', 'noopener noreferrer', PROMPT.url]);
  assert.strictEqual(card.querySelector('code').textContent, 'ABCD-EFGH');
  assert.strictEqual(card.querySelector('.sign-in-card-expiry'), null);
  assert.strictEqual(clock.polls(), 1, 'the code starts the poll');

  // Cancel: the daemon is told, the card goes and both buttons work
  // again, whatever a status that was on its way still says.
  clock.tick(POLL_MS);
  send(win, {...STATUS, login: 'pending'});
  assert.strictEqual(line.querySelector('.sign-in-card'), card, 'a poll leaves the card alone');
  assert.strictEqual(scrolled.length, 1, 'and scrolls nothing');
  click(win, card.querySelector('.sign-in-card-cancel'));
  assert.deepStrictEqual(last(posted, 'cancelTunnelLogin'), {type: 'cancelTunnelLogin'});
  send(win, {...STATUS, login: 'pending'});
  assert.deepStrictEqual([line.hidden, line.childNodes.length], [true, 0]);
  assert.deepStrictEqual(disabledStates([google, okta]), [[false, 'false'], [false, 'false']]);
  send(win, STATUS);

  // Approved: who signed in, and the boxes take what the daemon stored.
  press(win, 'tunnel-login-okta');
  assert.strictEqual(last(posted, 'startTunnelLogin').provider, 'okta');
  send(win, PROMPT);
  clock.tick(POLL_MS);
  send(win, {...SIGNED_IN, mode: 'kiss-relay', name: 'granted', url: ''});
  assert.deepStrictEqual([line.hidden, byId(win, 'tunnel-account').textContent],
    [true, 'Signed in as me@example.com']);
  assert.strictEqual(nameBox.value, 'granted');

  // Signed in, the two buttons are gone and "Use this server and name"
  // signs the account in again, with its provider and the trimmed
  // boxes; it waits for the reply.  Without a page that carries the
  // code, the link opens the page itself.
  assert.strictEqual(onShow(win, 'tunnel-login-row'), false);
  typeInto(win, 'cfg-tunnel-name', ' renamed ');
  press(win, 'tunnel-server-apply');
  assert.deepStrictEqual(last(posted, 'startTunnelLogin'), {type: 'startTunnelLogin',
    provider: 'google', generation: 3, server: 'https://tunnel.example.com', name: 'renamed'});
  assert.ok(apply.disabled && /^Starting/.test(line.textContent));
  send(win, {...PROMPT, completeUrl: ''});
  assert.strictEqual(line.querySelector('a').href, PROMPT.url);
  assert.deepStrictEqual(disabledStates([apply]), [[true, 'true']], 'it waits for the approval too');
  // The sign-in failed (it expired at the tunnel server): its reason
  // replaces the card, the button works again, typed text stays.
  typeInto(win, 'cfg-tunnel-name', 'again');
  clock.tick(POLL_MS);
  send(win, {...SIGNED_IN, mode: 'kiss-relay', loginError: 'The sign-in expired.'});
  assert.strictEqual(line.textContent, 'The sign-in expired.');
  assert.deepStrictEqual(disabledStates([apply]), [[false, 'false']]);
  assert.strictEqual(nameBox.value, 'again');

  // Only an https page becomes a link, and the reply is text.
  press(win, 'tunnel-server-apply');
  send(win, {type: 'tunnelLogin', url: 'javascript:alert(1)', code: '<b>code</b>', completeUrl: ''});
  assert.deepStrictEqual(
    [line.querySelector('.sign-in-card-url').textContent, line.querySelector('code').textContent],
    ['javascript:alert(1)', '<b>code</b>']);
  assert.strictEqual(line.querySelector('a, b'), null);
  // The first status of its poll no longer names the earlier failure:
  // the card stays as it is, the focus on its button, nothing scrolled.
  const retried = line.querySelector('.sign-in-card');
  const copy = retried.querySelector('.sign-in-card-copy');
  copy.focus();
  const scrolls = scrolled.length;
  clock.tick(POLL_MS);
  send(win, {...SIGNED_IN, mode: 'kiss-relay', login: 'pending'});
  assert.deepStrictEqual(
    [line.querySelector('.sign-in-card') === retried, win.document.activeElement === copy,
      scrolled.length],
    [true, true, scrolls]);
  click(win, line.querySelector('.sign-in-card-cancel'));

  // The sign-in could not start: the reason, the button works again.
  press(win, 'tunnel-server-apply');
  send(win, {type: 'tunnelLogin', error: 'The server refused the name.'});
  assert.strictEqual(line.textContent, 'The server refused the name.');
  assert.ok(line.classList.contains('tunnel-login-error'));
  assert.deepStrictEqual([apply.disabled, line.querySelector('a')], [false, null]);
  clock.tick(POLL_MS);
  send(win, {...SIGNED_IN, mode: 'kiss-relay'});
  assert.strictEqual(line.textContent, 'The server refused the name.', 'a status keeps the reason');
  win.close();
  console.log("  ok - a sign-in sends the boxes and paints both replies; an account's uses its provider");
}

function testSignedOutHoldsTheSubpanelOpen() {
  const {win, posted} = newPage();
  loadMainCss(win);
  const clock = installClock(win);
  const toggle = byId(win, 'internet-access-toggle');
  const google = byId(win, 'tunnel-login-google');
  const okta = byId(win, 'tunnel-login-okta');
  const line = byId(win, 'tunnel-login-status');
  const shown = ids => ids.map(id => onShow(win, id));
  openSettings(win);
  assert.deepStrictEqual(panelState(win), [false, 'false', null], 'folded until the daemon answers');

  // Nobody is signed in: the subpanel unfolds and its header, which
  // says so, folds nothing.
  send(win, SIGNED_OUT);
  assert.deepStrictEqual(panelState(win), [true, 'true', 'true']);
  click(win, toggle);
  assert.deepStrictEqual(panelState(win), [true, 'true', 'true'], 'the header does not fold it');
  assert.strictEqual(win.getComputedStyle(toggle).cursor, 'default');

  // The note and the two sign-in buttons; no mode, no account.  The
  // remote password stays.
  assert.deepStrictEqual(shown(['tunnel-sign-in-note', 'tunnel-login-row', 'tunnel-login-google',
    'tunnel-login-okta', 'cfg-remote-password']), [true, true, true, true, true]);
  assert.deepStrictEqual(shown(['cfg-tunnel-mode', 'tunnel-mode-note', 'tunnel-token-fields',
    'tunnel-server-fields', 'tunnel-account-row', 'tunnel-login-status']),
    [false, false, false, false, false, false]);
  assert.strictEqual(win.getComputedStyle(byId(win, 'tunnel-account-row')).display, 'none');
  assert.ok(/^Sign in to reach this machine from the Internet/
    .test(byId(win, 'tunnel-sign-in-note').textContent));

  // Each button names its provider in text and shows its logo, which
  // is the page's own drawing and is hidden from assistive technology.
  assert.deepStrictEqual([google.textContent, okta.textContent],
    ['Sign in with Google', 'Sign in with Okta']);
  const fills = btn => {
    const logo = btn.querySelector('svg.brand-logo');
    assert.strictEqual(logo.getAttribute('aria-hidden'), 'true');
    const symbol = win.document.querySelector(logo.querySelector('use').getAttribute('href'));
    return [symbol.id, Array.from(symbol.querySelectorAll('path'), p => p.getAttribute('fill'))];
  };
  assert.deepStrictEqual(fills(google),
    ['brand-logo-google', ['#4285F4', '#34A853', '#FBBC05', '#EA4335']]);
  assert.deepStrictEqual(fills(okta), ['brand-logo-okta', ['#007DC1']]);
  assert.strictEqual(win.document.querySelector('#brand-logos image, #brand-logos [href]'), null,
    'the logos fetch nothing');

  // The sign-in is the machine's to place: no server, no name, though
  // the status names a server.
  press(win, 'tunnel-login-okta');
  assert.deepStrictEqual(last(posted, 'startTunnelLogin'),
    {type: 'startTunnelLogin', provider: 'okta', generation: 1, server: '', name: ''});
  send(win, PROMPT);
  assert.deepStrictEqual([onShow(win, 'tunnel-login-status'), line.querySelector('code').textContent],
    [true, 'ABCD-EFGH']);

  // A reopened sheet is unfolded at once, before its machine answers.
  closeSettings(win);
  openSettings(win);
  assert.deepStrictEqual(panelState(win), [true, 'true', 'true']);
  assert.strictEqual(byId(win, 'tunnel-controls').hidden, true);

  // Approved: the account with its Sign out and the modes, the free
  // Cloudflare tunnel in force; the subpanel stays open under the
  // user's eyes, and its header folds it again.
  send(win, SIGNED_OUT);
  press(win, 'tunnel-login-google');
  send(win, PROMPT);
  clock.tick(POLL_MS);
  send(win, {...SIGNED_IN, url: ''});
  assert.deepStrictEqual(panelState(win), [true, 'true', null]);
  assert.deepStrictEqual(shown(['tunnel-account-row', 'tunnel-logout', 'cfg-tunnel-mode',
    'tunnel-sign-in-note', 'tunnel-login-row', 'tunnel-login-status']),
    [true, true, true, false, false, false]);
  assert.deepStrictEqual([byId(win, 'tunnel-account').textContent, byId(win, 'cfg-tunnel-mode').value],
    ['Signed in as me@example.com', 'cloudflare']);
  click(win, toggle);
  assert.deepStrictEqual(panelState(win), [false, 'false', null]);
  click(win, toggle);
  closeSettings(win);
  openSettings(win);
  assert.deepStrictEqual(panelState(win), [false, 'false', null], 'signed in, a sheet opens folded');

  // A machine that stops answering is not known to want a sign-in.
  send(win, SIGNED_OUT);
  send(win, {type: 'tunnelStatus', error: 'Unknown command: getTunnelStatus'});
  assert.deepStrictEqual([panelState(win)[2], byId(win, 'tunnel-controls').hidden], [null, true]);
  win.close();
  console.log('  ok - signed out: the subpanel is held open with the two sign-in buttons alone');
}

function testFreeTunnelOnThePasswordAlone() {
  const {win, posted} = newPage();
  loadMainCss(win);
  const shown = ids => ids.map(id => onShow(win, id));
  const box = byId(win, 'cfg-remote-password');
  const error = byId(win, 'tunnel-free-error');
  const stopError = byId(win, 'tunnel-free-stop-error');
  // What a daemon that knows the free tunnel without a sign-in says
  // while nobody is signed in: that nothing publishes the machine, or
  // that this tunnel does.
  const ASKS = {...SIGNED_OUT, passwordOnly: false};
  const FREE = {...SIGNED_OUT, passwordOnly: true, url: 'https://quick.trycloudflare.com'};
  const asking = ['tunnel-ask-note', 'tunnel-free-use', 'tunnel-login-google', 'tunnel-login-okta'];
  const running = ['tunnel-free-on-row', 'tunnel-free-stop', 'tunnel-free-on-note'];
  const never = ['tunnel-sign-in-note', 'cfg-tunnel-mode', 'tunnel-account-row'];
  openSettings(win);

  // Nobody is signed in: the sheet asks for the one or the other, and
  // is held open as for a sign-in.  The remote password is under both.
  send(win, ASKS);
  assert.deepStrictEqual(panelState(win), [true, 'true', 'true']);
  assert.deepStrictEqual(shown([...asking, 'cfg-remote-password']), [true, true, true, true, true]);
  assert.deepStrictEqual(shown([...running, ...never, 'tunnel-free-error', 'tunnel-free-stop-error']),
    [false, false, false, false, false, false, false, false]);
  assert.strictEqual(byId(win, 'tunnel-ask-note').textContent,
    'Sign in to the KISS tunnel server with Google or Okta, or set the remote password below ' +
    'and use the free Cloudflare tunnel. Nothing is published until you do one or the other.');
  assert.strictEqual(byId(win, 'tunnel-free-use').textContent,
    'Use the free Cloudflare tunnel with the remote password');

  // Without a password there is nothing to be reached with: nothing
  // is sent, and the line under the button says why.
  assert.strictEqual(box.value, '');
  press(win, 'tunnel-free-use');
  assert.deepStrictEqual([ofType(posted, 'setTunnelMode').length, onShow(win, 'tunnel-free-error'),
    error.textContent], [0, true, 'Type a remote password first.']);

  // The password typed is the one meant: it is saved first, as closing
  // the sheet would save it, and then the tunnel is asked for, to be
  // reached with that password and no other (`remotePassword`: the
  // daemon turns the tunnel on only when it is the one it has stored).
  box.value = ' correct horse ';
  box.dispatchEvent(new win.Event('input', {bubbles: true}));
  press(win, 'tunnel-free-use');
  assert.deepStrictEqual(
    posted.map(m => m.type).filter(type => ['saveConfig', 'setTunnelMode'].includes(type)),
    ['saveConfig', 'setTunnelMode']);
  assert.strictEqual(last(posted, 'saveConfig').config.remote_password, 'correct horse');
  const asked = last(posted, 'setTunnelMode');
  assert.deepStrictEqual(asked,
    {type: 'setTunnelMode', mode: 'cloudflare', passwordOnly: true, remotePassword: 'correct horse',
      generation: asked.generation});
  assert.ok(asked.generation > 0, 'its answer is awaited as a mode change is');
  assert.strictEqual(onShow(win, 'tunnel-free-error'), false, 'the reason goes with the next try');

  // The daemon's refusal is said under the button: the note of the
  // modes, which says it to an account, is hidden with them.
  const fixed = 'The KISS_TUNNEL_PROVIDER environment variable sets the tunneling mode.';
  const reads = ofType(posted, 'getConfig').length;
  send(win, {...ASKS, generation: asked.generation, error: fixed});
  assert.deepStrictEqual([onShow(win, 'tunnel-free-error'), error.textContent, onShow(win, 'tunnel-mode-note')],
    [true, fixed, false]);
  // The choice may have been refused for the password in the box (the
  // machine has another one stored): the settings are read again, and
  // the box then shows the one that is stored.
  assert.strictEqual(ofType(posted, 'getConfig').length, reads + 1);

  // A sign-in that waits holds this button with the two that start one.
  press(win, 'tunnel-login-google');
  assert.deepStrictEqual(disabledStates([byId(win, 'tunnel-free-use'), byId(win, 'tunnel-login-okta')]),
    disabledStates([byId(win, 'tunnel-login-google'), byId(win, 'tunnel-login-google')]));
  assert.strictEqual(byId(win, 'tunnel-free-use').disabled, true);
  assert.strictEqual(onShow(win, 'tunnel-free-error'), false);
  closeSettings(win);
  openSettings(win);
  send(win, ASKS);

  // Turned on: the sheet says what publishes the machine, with its
  // Stop, and keeps the sign-in buttons, which every other mode takes.
  // Nothing waits for a sign-in any more: the header folds the
  // subpanel again.
  press(win, 'tunnel-free-use');
  send(win, {...FREE, url: '', generation: last(posted, 'setTunnelMode').generation});
  assert.deepStrictEqual(shown([...running, 'tunnel-login-google', 'tunnel-login-okta']),
    [true, true, true, true, true]);
  assert.deepStrictEqual(
    shown([...never, 'tunnel-ask-note', 'tunnel-free-use', 'tunnel-free-error', 'tunnel-free-stop-error']),
    [false, false, false, false, false, false, false]);
  assert.deepStrictEqual(
    [byId(win, 'tunnel-free-on').textContent, byId(win, 'tunnel-free-stop').textContent,
      byId(win, 'tunnel-free-on-note').textContent],
    ['Free Cloudflare tunnel, reached with the remote password', 'Stop',
      'Sign in to the KISS tunnel server with Google or Okta to use another tunneling mode.']);
  assert.deepStrictEqual(panelState(win), [true, 'true', null]);
  send(win, FREE);
  click(win, byId(win, 'internet-access-toggle'));
  assert.deepStrictEqual(panelState(win), [false, 'false', null]);
  closeSettings(win);
  openSettings(win);
  assert.deepStrictEqual(panelState(win), [false, 'false', null], 'its sheet opens folded');
  send(win, FREE);
  click(win, byId(win, 'internet-access-toggle'));

  // Stop is the sign-out's command.  A daemon that could not stop the
  // tunnel says why, and the sheet says it under the row of the tunnel
  // that still runs: the note of the modes and the line under the
  // other button, which say a refusal elsewhere, are hidden here.
  press(win, 'tunnel-free-stop');
  assert.deepStrictEqual(plain(ofType(posted, 'tunnelLogout')).map(m => m.type), ['tunnelLogout']);
  const kept = 'Could not sign out: [Errno 28] No space left on device';
  send(win, {...FREE, generation: last(posted, 'tunnelLogout').generation, error: kept});
  assert.deepStrictEqual(
    [onShow(win, 'tunnel-free-stop-error'), stopError.textContent, stopError.getAttribute('aria-live'),
      byId(win, 'tunnel-free-stop').getAttribute('aria-describedby')],
    [true, kept, 'polite', 'tunnel-free-stop-error']);
  assert.deepStrictEqual(shown([...running, 'tunnel-free-error', 'tunnel-mode-note']),
    [true, true, true, false, false]);

  // The reason goes with the next try, whose answer asks again.
  press(win, 'tunnel-free-stop');
  assert.deepStrictEqual([ofType(posted, 'tunnelLogout').length, onShow(win, 'tunnel-free-stop-error'),
    stopError.textContent], [2, false, '']);
  send(win, {...ASKS, generation: last(posted, 'tunnelLogout').generation});
  assert.deepStrictEqual(shown([...asking, ...running, 'tunnel-free-stop-error']),
    [true, true, true, true, false, false, false, false]);
  assert.deepStrictEqual(panelState(win), [true, 'true', 'true']);
  win.close();
  console.log('  ok - signed out, a daemon that knows it is asked for a sign-in or the free tunnel ' +
    'on the password alone');
}

// "Use the free Cloudflare tunnel with the remote password" saves what
// was edited in the sheet until then as turning to the rest of the page
// saves it: once, without the boxes of an open custom-model edit, and
// with the daemon's next values shown.  A password typed since the
// sheet opened goes with that save; one that was not is saved by
// nothing, as no field is that was not edited (the sheet may be older
// than a change made elsewhere).  Either way the mode is asked for with
// the password in the box, without waiting for the save's answer (the
// daemon takes the two in the order sent, and turns the tunnel on for
// the password it was asked with alone); a save it could not make is
// answered with the settings as they stand, and the box then shows the
// password that is stored, not the one typed.
function testFreeTunnelSavesTheEditsOnce() {
  const {win, posted} = newPage();
  const STORED = {max_budget: 100, custom_endpoint: 'https://one.example/v1', custom_api_key: '',
    custom_headers: '', remote_password: 'pw-one'};
  const ASKS = {...SIGNED_OUT, passwordOnly: false};
  const saves = () => plain(ofType(posted, 'saveConfig')).map(m => JSON.stringify(m.config));
  const box = byId(win, 'cfg-remote-password');
  const open = () => {
    openSettings(win);
    send(win, {type: 'configData', config: STORED, apiKeys: {}});
    send(win, ASKS);
  };

  // Saved with the press, the edits are not sent again by the close.
  open();
  typeInto(win, 'cfg-max-budget', '7');
  typeInto(win, 'cfg-remote-password', 'pw-two');
  press(win, 'tunnel-free-use');
  assert.deepStrictEqual(saves(), ['{"max_budget":7,"remote_password":"pw-two"}']);
  assert.deepStrictEqual(
    posted.map(m => m.type).filter(type => ['saveConfig', 'setTunnelMode'].includes(type)),
    ['saveConfig', 'setTunnelMode']);
  assert.strictEqual(last(posted, 'setTunnelMode').remotePassword, 'pw-two');
  closeSettings(win);
  assert.strictEqual(saves().length, 1, 'the close saves nothing twice');

  // The daemon could not make the save: its answer shows what is
  // stored, and the close does not send the refused password again.
  open();
  typeInto(win, 'cfg-remote-password', 'pw-three');
  press(win, 'tunnel-free-use');
  assert.deepStrictEqual(saves().slice(1), ['{"remote_password":"pw-three"}']);
  send(win, {type: 'configData', config: STORED, apiKeys: {}});
  assert.strictEqual(box.value, 'pw-one', 'the password in the box is the one stored');
  closeSettings(win);
  assert.strictEqual(saves().length, 2);

  // A password that was not typed since the sheet opened is not saved
  // (it would undo one changed elsewhere since the sheet read it): the
  // tunnel is asked for with it, and the daemon says whether it is the
  // one stored.
  open();
  press(win, 'tunnel-free-use');
  assert.deepStrictEqual(saves().slice(2), []);
  assert.strictEqual(last(posted, 'setTunnelMode').remotePassword, 'pw-one');
  closeSettings(win);
  assert.strictEqual(saves().length, 2);

  // The boxes of an open custom-model edit hold that model's endpoint,
  // key and headers, which are no settings: they are not saved with
  // the password, and wait for the edit to end.
  open();
  send(win, {type: 'myModelsData',
    models: [{name: 'mine', endpoint: 'https://m.example/v1', apiKey: 'k', headers: ''}]});
  win.document.querySelector('.custom-model-edit-btn').click();
  typeInto(win, 'cfg-custom-endpoint', 'https://draft.example/v1');
  typeInto(win, 'cfg-remote-password', 'pw-four');
  press(win, 'tunnel-free-use');
  assert.deepStrictEqual(saves().slice(2), ['{"remote_password":"pw-four"}']);
  byId(win, 'custom-model-cancel-btn').click();
  closeSettings(win);
  assert.strictEqual(saves().length, 3, 'the draft of the cancelled edit is saved by nothing');
  win.close();
  console.log('  ok - the free tunnel\'s button saves what was edited once, as a leave of the sheet does');
}

// The sheet of a registered machine: the save and the choice travel to
// the machine one after the other.  A save that the machine did not
// take (it did not answer in time) leaves it the password it had, and
// the machine turns no tunnel on for a password it was not given: the
// sheet says so under the button and reads the machine's settings
// again, so that the box shows the password the machine has, unless
// another was typed since.  The next press asks for the tunnel with
// the password the box then shows, and saves it only if it was typed.
function testFreeTunnelOfAMachineIsForThePasswordItTook() {
  const {win, posted} = newPage();
  loadMainCss(win);
  send(win, {type: 'configData', config: {}, machine: 'laptop'});
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  win._testApi.createNewTab();
  pickMachine(win, 'gpu-box');
  openSettings(win);
  const fromGpu = ev => ({...ev, forwarded: true, machine: 'gpu-box'});
  const ASKS = {...SIGNED_OUT, passwordOnly: false};
  const box = byId(win, 'cfg-remote-password');
  const error = byId(win, 'tunnel-free-error');
  const saved = () => plain(ofType(posted, 'saveConfig')).map(m => [m.machine, m.config]);
  send(win, fromGpu({type: 'configData', config: {remote_password: 'pw-old'}, apiKeys: {}}));
  send(win, fromGpu(ASKS));
  assert.strictEqual(box.value, 'pw-old');
  typeInto(win, 'cfg-remote-password', 'pw-new');
  press(win, 'tunnel-free-use');
  assert.deepStrictEqual(saved(), [['gpu-box', {remote_password: 'pw-new'}]]);
  const asked = last(posted, 'setTunnelMode');
  assert.deepStrictEqual(asked,
    {type: 'setTunnelMode', mode: 'cloudflare', passwordOnly: true, remotePassword: 'pw-new',
      generation: asked.generation, machine: 'gpu-box'});

  // The machine did not take the save, and says of the tunnel what
  // its daemon says of a password it does not have.
  const refusal = 'The free Cloudflare tunnel was not turned on: the remote password could not ' +
    'be saved, or was changed meanwhile. Check the password and try again.';
  const reads = () => plain(ofType(posted, 'getConfig')).map(m => m.machine);
  const before = reads().length;
  send(win, fromGpu({type: 'configData', error: 'gpu-box did not answer in 30 s'}));
  send(win, fromGpu({...ASKS, generation: asked.generation, error: refusal}));
  assert.deepStrictEqual(
    [onShow(win, 'tunnel-free-error'), error.textContent, onShow(win, 'tunnel-free-on-row'), box.value],
    [true, refusal, false, 'pw-new']);
  // The machine's settings are read again: the box takes the password
  // the machine has, which is the one a tunnel would be reached with.
  assert.deepStrictEqual(reads().slice(before), ['gpu-box']);
  send(win, fromGpu({type: 'configData', config: {remote_password: 'pw-old'}, apiKeys: {}}));
  assert.strictEqual(box.value, 'pw-old');

  // The next press saves nothing (nothing was typed since): the tunnel
  // is asked for with the password the box shows, which the machine has.
  press(win, 'tunnel-free-use');
  assert.strictEqual(saved().length, 1);
  const again = last(posted, 'setTunnelMode');
  assert.deepStrictEqual([again.remotePassword, again.machine, again.generation > asked.generation],
    ['pw-old', 'gpu-box', true]);
  send(win, fromGpu({...ASKS, passwordOnly: true, url: 'https://quick.trycloudflare.com',
    generation: again.generation}));
  assert.deepStrictEqual(
    [onShow(win, 'tunnel-free-on-row'), onShow(win, 'tunnel-free-error'), box.value],
    [true, false, 'pw-old']);
  assert.strictEqual(reads().length, before + 1, 'a choice that was taken reads nothing again');

  // A password typed after a refusal is the user's: the settings read
  // again do not replace it, and the next press saves it.
  press(win, 'tunnel-free-stop');
  send(win, fromGpu({...ASKS, generation: last(posted, 'tunnelLogout').generation}));
  typeInto(win, 'cfg-remote-password', 'pw-next');
  press(win, 'tunnel-free-use');
  const third = last(posted, 'setTunnelMode');
  send(win, fromGpu({type: 'configData', error: 'gpu-box did not answer in 30 s'}));
  send(win, fromGpu({...ASKS, generation: third.generation, error: refusal}));
  typeInto(win, 'cfg-remote-password', 'pw-last');
  send(win, fromGpu({type: 'configData', config: {remote_password: 'pw-old'}, apiKeys: {}}));
  assert.strictEqual(box.value, 'pw-last');
  press(win, 'tunnel-free-use');
  assert.deepStrictEqual(saved().slice(1),
    [['gpu-box', {remote_password: 'pw-next'}], ['gpu-box', {remote_password: 'pw-last'}]]);
  assert.strictEqual(last(posted, 'setTunnelMode').remotePassword, 'pw-last');

  // A machine that did not answer the choice refused nothing: its
  // settings are not asked for, which it would not answer either.
  const unread = reads().length;
  send(win, fromGpu({type: 'tunnelStatus', error: 'machine unreachable',
    generation: last(posted, 'setTunnelMode').generation}));
  assert.strictEqual(reads().length, unread);
  closeSettings(win);
  assert.strictEqual(saved().length, 3, 'the close saves nothing more');
  win.close();
  console.log('  ok - a machine that did not take the password is not published: the box then ' +
    'shows the password it has');
}

function testSignOut() {
  const {win, posted} = openTunnelPanel();
  const note = byId(win, 'tunnel-mode-note');
  send(win, SIGNED_IN);
  pickMode(win, 'kiss-relay');
  send(win, {...SIGNED_IN, error: 'frpc is not installed'});
  assert.strictEqual(note.textContent, 'frpc is not installed');

  // The button asks the machine to forget its sign-in; the reason of
  // the refused pick goes with it.
  click(win, byId(win, 'tunnel-logout'));
  assert.deepStrictEqual(plain(ofType(posted, 'tunnelLogout')).map(m => m.type), ['tunnelLogout']);
  assert.strictEqual(note.hidden, true);

  // The machine's answer: nobody is signed in, the sign-in is all
  // there is and the subpanel is held open.
  send(win, SIGNED_OUT);
  assert.deepStrictEqual(panelState(win), [true, 'true', 'true']);
  assert.deepStrictEqual(['tunnel-account-row', 'cfg-tunnel-mode', 'tunnel-login-google']
    .map(id => onShow(win, id)), [false, false, true]);
  closeSettings(win);
  assert.strictEqual(ofType(posted, 'saveConfig').length, 0);
  win.close();
  console.log('  ok - Sign out sends tunnelLogout and the sign-in is asked for again');
}

function testOwnCloudflareTunnel() {
  const {win, posted} = openTunnelPanel();
  const clock = installClock(win);
  const select = byId(win, 'cfg-tunnel-mode');
  const note = byId(win, 'tunnel-mode-note');
  const tokenBox = byId(win, 'cfg-tunnel-token');
  const urlBox = byId(win, 'cfg-tunnel-url');
  const apply = byId(win, 'tunnel-token-apply');
  const sent = () => plain(ofType(posted, 'setTunnelMode'));
  send(win, SIGNED_IN);
  assert.strictEqual(onShow(win, 'tunnel-token-fields'), false);

  // No token is stored: the pick waits for the button.
  pickMode(win, 'cloudflare-named');
  assert.deepStrictEqual([sent().length, clock.polls()], [0, 0]);
  assert.deepStrictEqual([onShow(win, 'tunnel-token-fields'), onShow(win, 'tunnel-server-fields'),
    onShow(win, 'tunnel-login-row')], [true, false, false]);
  assert.strictEqual(note.textContent,
    'Enter the tunnel\u2019s token, then press \u201cUse this tunnel\u201d.');
  assert.deepStrictEqual([tokenBox.type, tokenBox.placeholder, urlBox.value, apply.textContent],
    ['password', "Paste the tunnel's token", '', 'Use this tunnel']);

  // The button sends the mode with the trimmed boxes; the token does
  // not stay in the page.
  typeInto(win, 'cfg-tunnel-token', ' tok-123 ');
  typeInto(win, 'cfg-tunnel-url', ' https://kiss.example.com ');
  click(win, apply);
  assert.deepStrictEqual(sent(), [{type: 'setTunnelMode', mode: 'cloudflare-named',
    generation: 2, token: 'tok-123', url: 'https://kiss.example.com'}]);
  assert.deepStrictEqual([tokenBox.value, clock.polls()], ['', 1]);
  send(win, {...SIGNED_IN, mode: 'cloudflare-named', tokenSet: true,
    tunnelUrl: 'https://kiss.example.com', url: 'https://kiss.example.com'});
  assert.deepStrictEqual([select.value, note.hidden, tokenBox.placeholder],
    ['cloudflare-named', true, 'A token is stored; enter another to replace it']);

  // The daemon refuses the mode without a token: the mode in force is
  // back, with the reason.
  send(win, SIGNED_IN);
  pickMode(win, 'cloudflare-named');
  click(win, apply);
  assert.deepStrictEqual(sent()[1], {type: 'setTunnelMode', mode: 'cloudflare-named',
    generation: 3, token: '', url: 'https://kiss.example.com'});
  send(win, {...SIGNED_IN, error: "Enter the tunnel's token first."});
  assert.deepStrictEqual([select.value, note.textContent, onShow(win, 'tunnel-token-fields')],
    ['cloudflare', "Enter the tunnel's token first.", false]);
  assert.ok(note.classList.contains('config-field-note-error'));

  // Typing in the two boxes is no edit of the form.
  typeInto(win, 'cfg-tunnel-token', 'typed');
  closeSettings(win);
  assert.strictEqual(ofType(posted, 'saveConfig').length, 0);

  // A token is stored: the address is prefilled and the pick switches
  // at once.
  openSettings(win);
  send(win, {...SIGNED_IN, tokenSet: true, tunnelUrl: 'https://kiss.example.com'});
  assert.strictEqual(urlBox.value, 'https://kiss.example.com');
  pickMode(win, 'cloudflare-named');
  assert.deepStrictEqual(last(posted, 'setTunnelMode'),
    {type: 'setTunnelMode', mode: 'cloudflare-named', generation: 5});
  assert.strictEqual(note.hidden, true);
  win.close();
  console.log('  ok - a Cloudflare tunnel of the user\'s own: the token and the address go with the button');
}

function testPoll() {
  const {win, posted} = openTunnelPanel();
  const clock = installClock(win);
  const asked = () => ofType(posted, 'getTunnelStatus').length;
  const apply = byId(win, 'tunnel-server-apply');
  const line = byId(win, 'tunnel-login-status');
  send(win, SIGNED_IN);
  assert.strictEqual(clock.polls(), 0, 'a status alone starts no poll');

  // One poll at a time; each tick asks; a status that was on its way
  // when the poll started ends neither the poll nor the sign-in.
  pickMode(win, 'kiss-relay');
  press(win, 'tunnel-server-apply');
  send(win, PROMPT);
  assert.strictEqual(clock.polls(), 1);
  send(win, SIGNED_IN);
  assert.deepStrictEqual([clock.polls(), !!line.querySelector('code')], [1, true]);
  let before = asked();
  clock.tick(POLL_MS);
  assert.strictEqual(asked(), before + 1);
  // Its own answers: a sign-in that waits, then a tunnel that is not
  // up yet, keep it going; the tunnel's URL ends it.
  send(win, {...SIGNED_IN, login: 'pending'});
  send(win, {...SIGNED_IN, mode: 'kiss-relay', url: ''});
  assert.strictEqual(clock.polls(), 1);
  send(win, {...SIGNED_IN, mode: 'kiss-relay'});
  assert.strictEqual(clock.polls(), 0);

  // A hidden page and an absent daemon ask nothing; the outage also
  // ends the wait of a sign-in button.
  press(win, 'tunnel-server-apply');
  send(win, PROMPT);
  Object.defineProperty(win.document, 'hidden', {value: true, configurable: true});
  before = asked();
  clock.tick(POLL_MS);
  assert.strictEqual(asked(), before, 'a hidden page asks nothing');
  Object.defineProperty(win.document, 'hidden', {value: false, configurable: true});
  click(win, line.querySelector('.sign-in-card-cancel'));
  press(win, 'tunnel-server-apply');
  assert.strictEqual(apply.disabled, true);
  send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
  assert.strictEqual(apply.disabled, false, 'the outage ends the wait');
  clock.tick(POLL_MS);
  assert.deepStrictEqual([asked(), clock.polls()], [before, 1]);
  send(win, {type: 'daemonStatus', connected: true});
  clock.tick(POLL_MS);
  assert.strictEqual(asked(), before + 1, 'the poll asks again once the daemon is back');

  // Five minutes after the last action the poll gives up, unasked.
  const realNow = win.Date.now;
  win.Date.now = () => realNow() + 6 * 60 * 1000;
  before = asked();
  clock.tick(POLL_MS);
  assert.deepStrictEqual([asked(), clock.polls()], [before, 0]);
  win.Date.now = realNow;

  // A sign-in whose code is on show is watched past the five minutes,
  // until its own answer says that it is over; then the poll gives up.
  press(win, 'tunnel-server-apply');
  send(win, PROMPT);
  win.Date.now = () => realNow() + 6 * 60 * 1000;
  before = asked();
  clock.tick(POLL_MS);
  assert.deepStrictEqual([asked(), clock.polls()], [before + 1, 1]);
  send(win, {...SIGNED_IN, mode: 'kiss-relay', url: '', loginError: 'The sign-in expired.'});
  assert.deepStrictEqual([line.textContent, apply.disabled], ['The sign-in expired.', false]);
  clock.tick(POLL_MS);
  assert.deepStrictEqual([asked(), clock.polls()], [before + 1, 0]);
  win.Date.now = realNow;

  // A status that was on its way when the poll started is none of the
  // poll's answers, however late it comes.  The daemon's statuses
  // repeat the number of the question they answer (0: none of a
  // poll's): the answer to the Cancel of one sign-in, or to a question
  // of its poll, that comes once the code of the next is on show and
  // its poll has asked ends neither that sign-in nor its poll.
  const shown = () => [!!line.querySelector('code'), apply.disabled, clock.polls()];
  press(win, 'tunnel-server-apply');
  send(win, PROMPT);
  clock.tick(POLL_MS);
  const earlier = last(posted, 'getTunnelStatus').generation;
  click(win, line.querySelector('.sign-in-card-cancel'));
  press(win, 'tunnel-server-apply');
  send(win, PROMPT);
  clock.tick(POLL_MS);
  assert.strictEqual(last(posted, 'getTunnelStatus').generation, earlier + 1);
  for (const generation of [0, earlier]) {
    send(win, {...SIGNED_IN, generation});
    assert.deepStrictEqual(shown(), [true, true, 1],
      'BUG: a status from before the sign-in ended it (' + generation + ')');
  }
  // The answer to its own question does.  The poll is over: an answer
  // to an earlier question (or the same once more) that comes after
  // it says how things stood, and no later one would put the sheet
  // right, so the account on show stays; a newer answer is taken.
  send(win, {...SIGNED_IN, mode: 'kiss-relay', generation: earlier + 1});
  assert.deepStrictEqual(shown(), [false, false, 0]);
  const account = () => byId(win, 'tunnel-account').textContent;
  for (const generation of [earlier, earlier + 1]) {
    send(win, {...SIGNED_OUT, login: 'pending', generation});
    assert.strictEqual(account(), 'Signed in as me@example.com',
      'BUG: an older answer undid the newer one (' + generation + ')');
  }
  send(win, {...SIGNED_OUT, generation: earlier + 2});
  assert.strictEqual(account(), '');

  // A Sign out supersedes the questions put before it: the answer to
  // one of them that comes after the sign-out's own says how things
  // stood, and no poll is left to put the sheet right.
  send(win, {...SIGNED_IN, mode: 'kiss-relay'});
  press(win, 'tunnel-server-apply');
  send(win, PROMPT);
  for (let i = 0; i < 3; i++) clock.tick(POLL_MS);
  const late = last(posted, 'getTunnelStatus').generation;
  send(win, {...SIGNED_IN, mode: 'kiss-relay', generation: late - 1});
  assert.deepStrictEqual([account(), clock.polls()], ['Signed in as me@example.com', 0]);
  click(win, byId(win, 'tunnel-logout'));
  assert.strictEqual(last(posted, 'tunnelLogout').type, 'tunnelLogout');
  send(win, {...SIGNED_OUT, generation: 0});
  send(win, {...SIGNED_IN, mode: 'kiss-relay', generation: late});
  assert.strictEqual(account(), '', 'BUG: an answer from before the Sign out undid it');

  // Closing the sheet ends the poll, and a code answered after it
  // starts none.
  send(win, SIGNED_IN);
  pickMode(win, 'kiss-relay');
  assert.strictEqual(clock.polls(), 1);
  press(win, 'tunnel-server-apply');
  closeSettings(win);
  assert.strictEqual(clock.polls(), 0);
  send(win, PROMPT);
  assert.strictEqual(clock.polls(), 0);
  win.close();
  console.log('  ok - the status is polled until the tunnel is up: five minutes, or as long as a code is on show');
}

function testMachineSheet() {
  const {win, posted, blockedTabs} = newPage();
  loadMainCss(win);
  const clock = installClock(win);
  send(win, {type: 'configData', config: {}, machine: 'laptop'});
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  win._testApi.createNewTab();
  pickMachine(win, 'gpu-box');
  openSettings(win);
  click(win, byId(win, 'internet-access-toggle'));
  const controls = byId(win, 'tunnel-controls');
  const machineUrl = byId(win, 'tunnel-machine-url');
  const line = byId(win, 'tunnel-login-status');
  const fromGpu = ev => ({...ev, forwarded: true, machine: 'gpu-box'});
  // gpu-box's status with its tunnel at `url`: its account signed in
  // with Okta.
  const signedIn = url => fromGpu({...SIGNED_IN, provider: 'okta', url});
  assert.strictEqual(last(posted, 'getTunnelStatus').machine, 'gpu-box');

  // Only gpu-box's replies are the sheet's.
  send(win, STATUS);
  send(win, {...STATUS, forwarded: true, machine: 'other'});
  assert.strictEqual(controls.hidden, true);
  send(win, signedIn('https://gpu.tunnel.example.com'));
  assert.strictEqual(controls.hidden, false);

  // Its public URL is shown where this daemon's URLs are hidden.
  assert.strictEqual(win.getComputedStyle(byId(win, 'remote-url')).display, 'none');
  assert.strictEqual(machineUrl.hidden, false);
  assert.strictEqual(machineUrl.querySelector('a').href, 'https://gpu.tunnel.example.com/');
  const bar = machineUrl.firstChild;
  send(win, signedIn('https://gpu.tunnel.example.com'));
  assert.strictEqual(machineUrl.firstChild, bar, 'an unchanged URL is not rebuilt');
  send(win, signedIn('javascript:alert(1)'));
  assert.deepStrictEqual([machineUrl.textContent, machineUrl.querySelector('a')],
    ['javascript:alert(1)', null]);
  send(win, signedIn(''));
  assert.deepStrictEqual([machineUrl.hidden, machineUrl.childNodes.length], [true, 0]);

  // Its commands name it, the poll's included; its account signs in
  // again with its own provider.
  pickMode(win, 'kiss-relay');
  assert.deepStrictEqual(last(posted, 'setTunnelMode'),
    {type: 'setTunnelMode', mode: 'kiss-relay', generation: 2, machine: 'gpu-box'});
  press(win, 'tunnel-server-apply');
  assert.deepStrictEqual(last(posted, 'startTunnelLogin'), {type: 'startTunnelLogin',
    provider: 'okta', generation: 1, server: 'https://tunnel.example.com', name: 'laptop',
    machine: 'gpu-box'});
  send(win, PROMPT);
  send(win, {...PROMPT, forwarded: true, machine: 'other'});
  assert.ok(/^Starting/.test(line.textContent), "another machine's code is not the sheet's");
  send(win, fromGpu(PROMPT));
  assert.strictEqual(line.querySelector('code').textContent, 'ABCD-EFGH');
  const before = ofType(posted, 'getTunnelStatus').length;
  clock.tick(POLL_MS);
  assert.strictEqual(ofType(posted, 'getTunnelStatus').length, before + 1);
  assert.strictEqual(last(posted, 'getTunnelStatus').machine, 'gpu-box');
  click(win, line.querySelector('.sign-in-card-cancel'));
  assert.deepStrictEqual(last(posted, 'cancelTunnelLogin'),
    {type: 'cancelTunnelLogin', machine: 'gpu-box'});

  // Here the page is an ordinary browser (jsdom blocks the new tab).
  // A forwarded browser sign-in still belongs to this user's browser.
  const beforeClick = blockedTabs.length;
  press(win, 'tunnel-server-apply');
  assert.strictEqual(blockedTabs.length, beforeClick + 1, 'reserve a tab during the click');
  send(win, BROWSER_LOGIN);
  assert.strictEqual(line.querySelector('a'), null);
  send(win, fromGpu(BROWSER_LOGIN));
  assert.strictEqual(line.querySelector('a').href, BROWSER_LOGIN.browserUrl);
  assert.strictEqual(ofType(posted, 'openExternal').length, 0);
  assert.strictEqual(blockedTabs.length, beforeClick + 1, 'no second popup on reply');
  click(win, line.querySelector('.sign-in-card-cancel'));

  // A standalone app requests a browser from the local daemon, not gpu-box.
  win.name = 'kiss-app-window';
  press(win, 'tunnel-server-apply');
  const browserUrl = 'https://relay.example.com/v1/login/browser?ticket=remote';
  send(win, fromGpu({type: 'tunnelLogin', browserUrl}));
  assert.deepStrictEqual(last(posted, 'openExternal'), {type: 'openExternal', url: browserUrl});
  click(win, line.querySelector('.sign-in-card-cancel'));
  win.name = '';

  // gpu-box does not answer: no controls, and no notification.
  send(win, fromGpu({type: 'tunnelStatus', error: 'machine unreachable'}));
  assert.strictEqual(controls.hidden, true);
  assert.strictEqual(win.document.querySelector('.kiss-notification'), null);

  // A machine that stops answering while the code of a sign-in is on
  // show hides the card, which no status then ends.  The sign-in is
  // watched past the five minutes still, but not past the quarter of
  // an hour that its tunnel server keeps it open: the poll ends, and
  // the machine that is back shows no card of that sign-in.
  const unreachable = fromGpu({type: 'tunnelStatus', error: 'machine unreachable'});
  const asked = () => ofType(posted, 'getTunnelStatus').length;
  const realNow = win.Date.now;
  send(win, signedIn(''));
  press(win, 'tunnel-server-apply');
  send(win, fromGpu(PROMPT));
  send(win, unreachable);
  assert.deepStrictEqual([controls.hidden, clock.polls()], [true, 1]);
  for (const [minutes, asks, polls] of [[6, 1, 1], [17, 0, 0]]) {
    win.Date.now = () => realNow() + minutes * 60 * 1000;
    const from = asked();
    clock.tick(POLL_MS);
    send(win, unreachable);
    assert.deepStrictEqual([asked() - from, clock.polls()], [asks, polls],
      'BUG: ' + minutes + ' minutes after the code, the machine is still asked');
  }
  win.Date.now = realNow;
  send(win, signedIn(''));
  assert.deepStrictEqual([line.querySelector('code'), clock.polls()], [null, 0]);

  // Its Sign out names it, and its sheet is held open once nobody is
  // signed in there.
  send(win, signedIn('https://gpu.tunnel.example.com'));
  click(win, byId(win, 'tunnel-logout'));
  assert.deepStrictEqual(Object.keys(last(posted, 'tunnelLogout')).sort(),
    ['generation', 'machine', 'type']);
  assert.strictEqual(last(posted, 'tunnelLogout').machine, 'gpu-box');
  send(win, fromGpu(SIGNED_OUT));
  assert.deepStrictEqual(panelState(win), [true, 'true', 'true']);

  // The sheet turns to this daemon: the poll ends, and this daemon is
  // asked, whose URLs are back in #remote-url and whose sheet folds.
  send(win, signedIn('https://gpu.tunnel.example.com'));
  send(win, fromGpu(SIGNED_OUT));
  typeInto(win, 'cfg-tunnel-token', 'token-of-gpu-box');
  pickMachine(win, '');
  assert.strictEqual(byId(win, 'cfg-tunnel-token').value, '',
    "a token typed for gpu-box is not this daemon's");
  assert.strictEqual(panelState(win)[2], null);
  assert.strictEqual(clock.polls(), 0);
  const {generation: numbered, ...reread} = last(posted, 'getTunnelStatus');
  assert.deepStrictEqual(reread, {type: 'getTunnelStatus'});
  assert.ok(numbered > 0, 'the read has its number');
  assert.deepStrictEqual([controls.hidden, machineUrl.hidden], [true, true]);
  send(win, fromGpu(STATUS));
  assert.strictEqual(controls.hidden, true, "a late reply of gpu-box is not this daemon's");
  send(win, STATUS);
  assert.deepStrictEqual([controls.hidden, machineUrl.hidden], [false, true]);
  win.close();
  console.log("  ok - a machine's sheet: its commands, its replies and its public URL");
}

function testServerAndNameBoxesAreNotFormFields() {
  const {win, posted} = openTunnelPanel();
  const serverBox = byId(win, 'cfg-tunnel-server');
  const nameBox = byId(win, 'cfg-tunnel-name');
  send(win, {...STATUS, mode: 'kiss-relay', server: 'https://a.example.com', name: 'stored'});
  assert.deepStrictEqual([serverBox.value, nameBox.value], ['https://a.example.com', 'stored']);

  // A box the user typed in keeps its text; the other follows the status.
  typeInto(win, 'cfg-tunnel-name', 'mine');
  send(win, {...STATUS, mode: 'kiss-relay', server: 'https://b.example.com', name: 'stored'});
  assert.deepStrictEqual([serverBox.value, nameBox.value], ['https://b.example.com', 'mine']);

  // Typing in them is no edit of the form: closing saves nothing, and
  // a save of the form carries neither.
  typeInto(win, 'cfg-tunnel-server', 'https://c.example.com');
  closeSettings(win);
  assert.strictEqual(ofType(posted, 'saveConfig').length, 0);
  openSettings(win);
  send(win, {...STATUS, mode: 'kiss-relay', server: 'https://a.example.com', name: 'stored'});
  assert.deepStrictEqual([serverBox.value, nameBox.value], ['https://a.example.com', 'stored'],
    'a reopened sheet shows the stored values again');
  typeInto(win, 'cfg-tunnel-name', 'mine');
  typeInto(win, 'cfg-remote-password', 'pw');
  closeSettings(win);
  const saved = last(posted, 'saveConfig');
  assert.deepStrictEqual([saved.config, saved.apiKeys], [{remote_password: 'pw'}, {}]);
  win.close();
  console.log('  ok - the server and name boxes are prefilled and never saved with the form');
}

function testPageThatCameThroughTheTunnelIsWarned() {
  // The page's own address is the tunnel's: a change cuts it off.
  const {win} = newPage({url: STATUS.url + '/'});
  send(win, {type: 'configData', config: {}, machine: 'laptop'});
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  openSettings(win);
  const note = byId(win, 'tunnel-cut-note');
  assert.strictEqual(note.hidden, true, 'nothing is said before the daemon answers');
  send(win, STATUS);
  assert.strictEqual(note.hidden, false);
  assert.ok(/cuts it off/.test(note.textContent));
  // No tunnel, or another one: the page came another way.
  send(win, {...STATUS, url: ''});
  assert.strictEqual(note.hidden, true);
  send(win, {...STATUS, url: 'https://laptop.tunnel.example.com'});
  assert.strictEqual(note.hidden, true);
  send(win, {type: 'tunnelStatus', modes: [MODES[0]], mode: 'cloudflare'});
  assert.strictEqual(note.hidden, true, 'a status without a URL field');
  // A registered machine's tunnel is not this page's way in.
  closeSettings(win);
  win._testApi.createNewTab();
  pickMachine(win, 'gpu-box');
  openSettings(win);
  send(win, {...STATUS, forwarded: true, machine: 'gpu-box'});
  assert.deepStrictEqual([byId(win, 'tunnel-controls').hidden, note.hidden], [false, true]);
  win.close();

  // The page of every other scenario is on localhost: no warning.
  const local = openTunnelPanel();
  send(local.win, STATUS);
  assert.strictEqual(byId(local.win, 'tunnel-cut-note').hidden, true);
  local.win.close();
  console.log('  ok - a page that came through the tunnel is told a change cuts it off');
}

/**
 * The answers of actions a newer one replaced, as the daemon sends them:
 * each repeats the number its command carried (0 for none).
 */
function testRepliesOfReplacedActions() {
  const {win, posted} = openTunnelPanel();
  const clock = installClock(win);
  const select = byId(win, 'cfg-tunnel-mode');
  const note = byId(win, 'tunnel-mode-note');
  const line = byId(win, 'tunnel-login-status');
  const echo = type => last(posted, type).generation || 0;
  send(win, SIGNED_IN);

  // "Use this tunnel" with no token, then another pick: the refusal of
  // the first comes last and is dropped; a poll's URL, the mode's the
  // pick replaces, ends no poll while the pick's answer is on its way.
  pickMode(win, 'cloudflare-named');
  click(win, byId(win, 'tunnel-token-apply'));
  const refused = echo('setTunnelMode');
  pickMode(win, 'kiss-relay');
  const picked = echo('setTunnelMode');
  clock.tick(POLL_MS);
  send(win, {...SIGNED_IN, generation: echo('getTunnelStatus')});
  assert.deepStrictEqual([select.value, clock.polls()], ['kiss-relay', 1]);
  send(win, {...SIGNED_IN, generation: refused, error: "Enter the tunnel's token first."});
  assert.deepStrictEqual([select.value, note.textContent], ['kiss-relay', ''],
    'BUG: an older pick\'s refusal undid the newer pick');
  send(win, {...SIGNED_IN, mode: 'kiss-relay', generation: picked});
  clock.tick(POLL_MS);
  send(win, {...SIGNED_IN, mode: 'kiss-relay', generation: echo('getTunnelStatus')});
  assert.deepStrictEqual([select.value, clock.polls()], ['kiss-relay', 0]);
  // The newest pick's refusal is shown.
  pickMode(win, 'cloudflare');
  const reads = ofType(posted, 'getConfig').length;
  send(win, {...SIGNED_IN, mode: 'kiss-relay', generation: echo('setTunnelMode'),
    error: 'cloudflared is not installed'});
  assert.deepStrictEqual([select.value, note.textContent],
    ['kiss-relay', 'cloudflared is not installed']);
  // A mode picked from the list names no password: its refusal says
  // nothing of the one in the box, and the settings are not read again.
  assert.strictEqual(ofType(posted, 'getConfig').length, reads);

  // A sign-in left behind by closing the sheet, then a new one: the
  // first one's cancellation, coming after the new code, is dropped.
  press(win, 'tunnel-server-apply');
  const replaced = echo('startTunnelLogin');
  closeSettings(win);
  openSettings(win);
  click(win, byId(win, 'internet-access-toggle'));
  send(win, {...SIGNED_IN, mode: 'kiss-relay'});
  press(win, 'tunnel-server-apply');
  send(win, {...PROMPT, generation: echo('startTunnelLogin')});
  send(win, {type: 'tunnelLogin', generation: replaced, error: 'The sign-in was cancelled.'});
  assert.ok(line.querySelector('.sign-in-card'), 'BUG: a replaced sign-in took the card');
  assert.ok(byId(win, 'tunnel-server-apply').disabled);

  // Approved: the boxes the sign-in sent take what the daemon stored,
  // a box typed in since keeps its text, and so does the address box.
  click(win, line.querySelector('.sign-in-card-cancel'));
  typeInto(win, 'cfg-tunnel-url', 'https://typed.example.com');
  typeInto(win, 'cfg-tunnel-name', 'name-a');
  press(win, 'tunnel-server-apply');
  send(win, {...PROMPT, generation: echo('startTunnelLogin')});
  typeInto(win, 'cfg-tunnel-name', 'name-b');
  clock.tick(POLL_MS);
  send(win, {...SIGNED_IN, mode: 'kiss-relay', name: 'name-a', server: 'https://granted.example.com',
    tunnelUrl: 'https://stored.example.com', generation: echo('getTunnelStatus')});
  assert.deepStrictEqual(['cfg-tunnel-name', 'cfg-tunnel-server', 'cfg-tunnel-url'].map(
    id => byId(win, id).value), ['name-b', 'https://granted.example.com', 'https://typed.example.com'],
  'BUG: the approval reverted text typed after the sign-in was sent');
  win.close();
  console.log('  ok - the late answers of replaced picks and sign-ins change nothing');
}

/**
 * Press Apply and return the generation of the one new sign-in it
 * starts; Apply waits for it.
 */
function applySignIn(win, posted) {
  const signIns = () => posted.filter(m => m.type === 'startTunnelLogin');
  const before = signIns().length;
  const newest = Math.max(0, ...signIns().map(m => m.generation));
  press(win, 'tunnel-server-apply');
  const sent = signIns().slice(before);
  assert.strictEqual(sent.length, 1, 'Apply starts one sign-in');
  assert.ok(sent[0].generation > newest, 'the sign-in is numbered anew');
  assert.ok(
    byId(win, 'tunnel-server-apply').disabled,
    'Apply waits for the sign-in',
  );
  return sent[0].generation;
}

/**
 * A sign-out, a reopened sheet and a mode's answer retire what was on
 * its way before them: a poll put before the mode was in force, the
 * mode's answer after a sign-out, a sign-in's code or cancellation.
 */
function testWhatASignOutOrAModeAnswerRetires() {
  const {win, posted} = openTunnelPanel();
  const clock = installClock(win);
  const select = byId(win, 'cfg-tunnel-mode');
  const line = byId(win, 'tunnel-login-status');
  const echo = type => last(posted, type).generation || 0;
  send(win, SIGNED_IN);

  // A poll put before the mode's answer reads the mode it replaces:
  // coming after that answer, it is dropped, and the poll goes on.
  pickMode(win, 'kiss-relay');
  const picked = echo('setTunnelMode');
  clock.tick(POLL_MS);
  const early = echo('getTunnelStatus');
  send(win, {...SIGNED_IN, mode: 'kiss-relay', url: '', generation: picked});
  send(win, {...SIGNED_IN, generation: early});
  assert.deepStrictEqual([select.value, clock.polls()], ['kiss-relay', 1],
    'BUG: a poll put before the mode was in force undid it');
  clock.tick(POLL_MS);
  send(win, {...SIGNED_IN, mode: 'kiss-relay', url: 'https://laptop.example.com',
    generation: echo('getTunnelStatus')});
  assert.strictEqual(clock.polls(), 0);

  // A sign-out while a mode change is on its way: the change's answer,
  // coming after the sign-out's, does not sign the sheet in again.
  // A poll that ticks between the sign-out and its answer read the
  // sheet signed in: it comes last and changes nothing, and the poll
  // goes on.
  pickMode(win, 'cloudflare');
  const pending = echo('setTunnelMode');
  press(win, 'tunnel-logout');
  const signedOut = echo('tunnelLogout');
  clock.tick(POLL_MS);
  const stale = echo('getTunnelStatus');
  send(win, {...SIGNED_OUT, mode: 'kiss-relay', generation: signedOut});
  send(win, {...SIGNED_IN, generation: pending});
  send(win, {...SIGNED_IN, generation: stale});
  assert.ok(onShow(win, 'tunnel-login-google'), 'BUG: a pre-sign-out answer signed the sheet in');
  assert.strictEqual(clock.polls(), 1, 'BUG: a pre-sign-out poll stopped the poll');

  // Signed out, the sign-in leaves the server and name to the machine:
  // its approval keeps a name typed and never sent.
  typeInto(win, 'cfg-tunnel-name', 'typed-name');
  press(win, 'tunnel-login-google');
  assert.strictEqual(last(posted, 'startTunnelLogin').name, '');
  send(win, {...PROMPT, generation: echo('startTunnelLogin')});
  clock.tick(POLL_MS);
  send(win, {...SIGNED_IN, mode: 'kiss-relay', generation: echo('getTunnelStatus')});
  assert.strictEqual(byId(win, 'cfg-tunnel-name').value, 'typed-name',
    'BUG: the approval replaced a name the sign-in never sent');

  // A sign-out before the sign-in's code comes: the buttons work again,
  // and the sign-in's late cancellation says nothing.
  const abandoned = applySignIn(win, posted);
  press(win, 'tunnel-logout');
  send(win, {...SIGNED_OUT, generation: echo('tunnelLogout')});
  assert.ok(!line.textContent.includes('Starting the sign-in'), line.textContent);
  assert.ok(!byId(win, 'tunnel-login-google').disabled, 'BUG: Google waits for a retired sign-in');
  send(win, {type: 'tunnelLogin', generation: abandoned, error: 'The sign-in was cancelled.'});
  assert.ok(!line.textContent.includes('cancelled'), 'BUG: a retired sign-in painted its error');

  // Nor does the code of a sign-in the closed sheet left behind come
  // back on the sheet opened again.
  send(win, {...SIGNED_IN, mode: 'kiss-relay'});
  const left = applySignIn(win, posted);
  closeSettings(win);
  openSettings(win);
  click(win, byId(win, 'internet-access-toggle'));
  send(win, {...SIGNED_IN, mode: 'kiss-relay'});
  send(win, {...PROMPT, generation: left});
  assert.ok(!line.querySelector('.sign-in-card'), 'BUG: a left sign-in took the card');
  assert.ok(!byId(win, 'tunnel-server-apply').disabled);
  win.close();
  console.log('  ok - a sign-out, a reopened sheet and a mode answer retire what came before them');
}

function main() {
  testStatusPaintsTheControls();
  testRepliesOfReplacedActions();
  testWhatASignOutOrAModeAnswerRetires();
  testModeDropdown();
  testBrowserSignIn();
  testSignIn();
  testSignedOutHoldsTheSubpanelOpen();
  testFreeTunnelOnThePasswordAlone();
  testFreeTunnelSavesTheEditsOnce();
  testFreeTunnelOfAMachineIsForThePasswordItTook();
  testSignOut();
  testOwnCloudflareTunnel();
  testPoll();
  testMachineSheet();
  testServerAndNameBoxesAreNotFormFields();
  testPageThatCameThroughTheTunnelIsWarned();
  console.log('settingsTunnel: all tests passed');
}

main();

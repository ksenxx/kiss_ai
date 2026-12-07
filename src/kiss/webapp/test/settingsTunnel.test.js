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
 * is held open and shows the Google and Okta sign-in buttons alone;
 * signed in, it shows the account with a Sign out button
 * (`tunnelLogout`) and the modes, and the two buttons in no mode: the
 * fields of the tunnel-server mode end with "Use this server and
 * name", which signs the account in again with its provider.  A
 * machine with no account shows the two buttons with that mode, which
 * they turn on.  The dropdown sends `setTunnelMode` at once (a mode
 * that needs a sign-in or a token waits for it; "Use this tunnel"
 * sends the token); a sign-in button sends `startTunnelLogin` and
 * paints the `tunnelLogin` reply; the status is then polled every 2 s
 * until the tunnel is up (or the sheet closes, or 5 minutes pass).
 * The tunnel controls never travel in `saveConfig`.  The owner of a
 * machine that is signed in also has "People who can sign in": the
 * addresses of `tunnelStatus.allowedUsers`, which Add and a row's
 * confirmed trash button change with `setAllowedUsers` (the whole new
 * list).  A guest, a user the owner let sign in (`isOwner` false),
 * sees who the owner is and none of the controls, nor the remote
 * password.  The subpanel
 * order is pinned in appearanceMenuAndMachineSettings.test.js;
 * settingsTunnel.coverage.js requires every line of the subpanel's
 * code in main.js to run here.
 */

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  fakeIntervals,
  lastMsg,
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
// What a daemon that knows the allowed users adds to a status: for the
// owner's page with the people it lets sign in, for a guest's without.
// The older daemon of the statuses above says neither.
const OWNER = {...SIGNED_IN, isOwner: true, allowedUsers: ['b@y.org', 'c@z.org']};
const GUEST = {...SIGNED_IN, isOwner: false, allowedUsers: ['b@y.org', 'c@z.org']};
const PROMPT = {type: 'tunnelLogin', url: 'https://tunnel.example.com/device', code: 'ABCD-EFGH',
  completeUrl: 'https://tunnel.example.com/device?user_code=ABCD-EFGH'};
const FOLLOWING = 4; // Node.DOCUMENT_POSITION_FOLLOWING

/** The last message of `type` the page posted, as a value of this realm. */
function last(posted, type) {
  return plain(lastMsg(posted, type));
}

/** A booted page whose main.js the coverage gate finds by its name. */
function newPage(opts) {
  return makePage({...opts, sourceUrl: 'tunnelsettings-main.js'});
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

function testSubpanelHoldsThePasswordAndTheUrls() {
  const {win, posted} = newPage();
  openSettings(win);
  const toggle = byId(win, 'internet-access-toggle');
  const body = byId(win, 'internet-access-body');
  assert.strictEqual(toggle.textContent.trim(), 'Access my machine from the Internet');
  assert.strictEqual(toggle.getAttribute('aria-controls'), 'internet-access-body');
  // It sits with the other subpanels, under the form's fields and
  // buttons, right before Voice and Speech.
  assert.ok(
    byId(win, 'cfg-update-models-btn').compareDocumentPosition(toggle) & FOLLOWING,
    "the subpanel follows the form's fields and buttons",
  );
  assert.strictEqual(
    toggle.parentElement.nextElementSibling,
    byId(win, 'voice-speech-toggle').parentElement,
    'Voice and Speech is the subpanel right after it',
  );

  // Collapsed on every open; its header folds and unfolds it.
  const folded = () => [body.hidden, toggle.getAttribute('aria-expanded'),
    toggle.classList.contains('expanded')];
  assert.deepStrictEqual(folded(), [true, 'false', false]);
  click(win, toggle);
  assert.deepStrictEqual(folded(), [false, 'true', true]);
  click(win, toggle);
  assert.deepStrictEqual(folded(), [true, 'false', false]);
  click(win, toggle);
  closeSettings(win);
  openSettings(win);
  assert.deepStrictEqual(folded(), [true, 'false', false], 'a reopened sheet starts collapsed');

  // The sign-in note, the account, the note for a guest, mode + note,
  // the fields of a mode (the server's end with the button for the
  // boxes above it), the sign-in buttons, the URLs, the password, then
  // the people who can sign in: in that order.
  const ids = ['tunnel-sign-in-note', 'tunnel-account-row', 'tunnel-guest-note', 'cfg-tunnel-mode',
    'tunnel-mode-note', 'tunnel-token-fields', 'tunnel-server-fields', 'cfg-tunnel-name',
    'tunnel-server-apply', 'tunnel-login-row', 'tunnel-login-status', 'remote-url',
    'tunnel-machine-url', 'cfg-remote-password', 'cfg-remote-password-note', 'allowed-users-label',
    'allowed-users-list', 'allowed-users-new', 'allowed-users-add', 'allowed-users-error',
    'allowed-users-note'];
  ids.forEach((id, i) => {
    assert.ok(body.contains(byId(win, id)), id + ' is in the subpanel');
    if (i > 0) {
      assert.ok(
        byId(win, ids[i - 1]).compareDocumentPosition(byId(win, id)) & FOLLOWING,
        id + ' follows ' + ids[i - 1],
      );
    }
  });

  // The moved password box loads, reveals and saves as before.
  send(win, {type: 'configData', config: {remote_password: 'pw-1'}});
  assert.strictEqual(byId(win, 'cfg-remote-password').value, 'pw-1');
  assert.ok(body.contains(byId(win, 'cfg-remote-password-toggle')));
  // Its note says what a change does and does not end: the devices
  // that got in with the password, not the people who signed in with
  // an account of their own.
  assert.ok(new RegExp('you sign in with your own Google or Okta account gets this password ' +
    'automatically.*signs out every device that got in with it.*people you let sign in with ' +
    'their own account stay signed in until you remove them')
    .test(byId(win, 'cfg-remote-password-note').textContent));
  typeInto(win, 'cfg-remote-password', 'pw-2');
  closeSettings(win);
  assert.deepStrictEqual(last(posted, 'saveConfig').config, {remote_password: 'pw-2'});

  // The moved URL block follows the daemon's remote_url events: the
  // URL of the mode switched to replaces the one before.
  const urls = () => Array.from(body.querySelectorAll('#remote-url .remote-url-link'), a => a.href);
  send(win, {type: 'remote_url', url: 'https://abc.trycloudflare.com',
    loopbackUrl: 'https://127.0.0.1:8787'});
  assert.deepStrictEqual(urls(), ['https://abc.trycloudflare.com/', 'https://127.0.0.1:8787/']);
  send(win, {type: 'remote_url', url: 'https://laptop.tunnel.example.com',
    loopbackUrl: 'https://127.0.0.1:8787'});
  assert.deepStrictEqual(urls(), ['https://laptop.tunnel.example.com/', 'https://127.0.0.1:8787/']);
  win.close();
  console.log('  ok - the subpanel: title, toggle, the password box and the URL block');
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
  assert.deepStrictEqual(last(posted, 'getTunnelStatus'), {type: 'getTunnelStatus'},
    'opening the sheet asks this daemon');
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
  assert.deepStrictEqual(sent(), [{type: 'setTunnelMode', mode: 'cloudflare'}]);
  assert.deepStrictEqual([fields.hidden, note.hidden, clock.polls()], [true, true, 1]);
  // The pick is over once its mode is in force.
  pickMode(win, 'kiss-relay');
  send(win, {...SIGNED_IN, mode: 'kiss-relay'});
  send(win, SIGNED_IN);
  assert.strictEqual(select.value, 'cloudflare');

  // Signed in: the server mode is sent too; a status that was on its
  // way does not snap the dropdown back.
  pickMode(win, 'kiss-relay');
  assert.deepStrictEqual(sent()[1], {type: 'setTunnelMode', mode: 'kiss-relay'});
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
    provider: 'google', server: 'https://my.example.com', name: 'typed'});
  assert.deepStrictEqual([google.disabled, okta.disabled], [true, true]);
  assert.ok(/^Starting/.test(line.textContent));
  // A status meanwhile repaints neither the wait nor the typed boxes.
  send(win, {...STATUS, name: 'stored'});
  assert.deepStrictEqual([google.disabled, nameBox.value], [true, ' typed ']);
  assert.strictEqual(clock.polls(), 0, 'no poll before the daemon answers');

  // The page to open and the code; the link carries the code.
  send(win, PROMPT);
  assert.deepStrictEqual([google.disabled, okta.disabled], [false, false]);
  assert.strictEqual(line.textContent,
    'Open https://tunnel.example.com/device and enter the code ABCD-EFGH');
  const link = line.querySelector('a');
  assert.deepStrictEqual([link.href, link.target, link.rel, link.textContent],
    [PROMPT.completeUrl, '_blank', 'noopener noreferrer', PROMPT.url]);
  assert.strictEqual(line.querySelector('code').textContent, 'ABCD-EFGH');
  assert.strictEqual(clock.polls(), 1, 'the code starts the poll');

  // Approved: who signed in, and the boxes take what the daemon stored.
  clock.tick(POLL_MS);
  send(win, {...STATUS, login: 'pending'});
  assert.strictEqual(line.querySelector('a'), link, 'a poll leaves the link and the code alone');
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
    provider: 'google', server: 'https://tunnel.example.com', name: 'renamed'});
  assert.ok(apply.disabled && /^Starting/.test(line.textContent));
  send(win, {...PROMPT, completeUrl: ''});
  assert.strictEqual(line.querySelector('a').href, PROMPT.url);
  assert.strictEqual(apply.disabled, false);
  // The sign-in failed: its reason replaces the code, typed text stays.
  typeInto(win, 'cfg-tunnel-name', 'again');
  clock.tick(POLL_MS);
  send(win, {...SIGNED_IN, mode: 'kiss-relay', loginError: 'The sign-in expired.'});
  assert.strictEqual(line.textContent, 'The sign-in expired.');
  assert.strictEqual(nameBox.value, 'again');

  // Only an https page becomes a link, and the reply is text.
  press(win, 'tunnel-server-apply');
  send(win, {type: 'tunnelLogin', url: 'javascript:alert(1)', code: '<b>code</b>', completeUrl: ''});
  assert.strictEqual(line.textContent, 'Open javascript:alert(1) and enter the code <b>code</b>');
  assert.strictEqual(line.querySelector('a, b'), null);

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
    {type: 'startTunnelLogin', provider: 'okta', server: '', name: ''});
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
  assert.deepStrictEqual(plain(ofType(posted, 'tunnelLogout')), [{type: 'tunnelLogout'}]);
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
    token: 'tok-123', url: 'https://kiss.example.com'}]);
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
    token: '', url: 'https://kiss.example.com'});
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
    {type: 'setTunnelMode', mode: 'cloudflare-named'});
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
  console.log('  ok - the status is polled until the tunnel is up, for five minutes at most');
}

function testMachineSheet() {
  const {win, posted} = newPage();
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
    {type: 'setTunnelMode', mode: 'kiss-relay', machine: 'gpu-box'});
  press(win, 'tunnel-server-apply');
  assert.deepStrictEqual(last(posted, 'startTunnelLogin'), {type: 'startTunnelLogin',
    provider: 'okta', server: 'https://tunnel.example.com', name: 'laptop', machine: 'gpu-box'});
  send(win, PROMPT);
  send(win, {...PROMPT, forwarded: true, machine: 'other'});
  assert.ok(/^Starting/.test(line.textContent), "another machine's code is not the sheet's");
  send(win, fromGpu(PROMPT));
  assert.strictEqual(line.querySelector('code').textContent, 'ABCD-EFGH');
  const before = ofType(posted, 'getTunnelStatus').length;
  clock.tick(POLL_MS);
  assert.strictEqual(ofType(posted, 'getTunnelStatus').length, before + 1);
  assert.strictEqual(last(posted, 'getTunnelStatus').machine, 'gpu-box');

  // gpu-box does not answer: no controls, and no notification.
  send(win, fromGpu({type: 'tunnelStatus', error: 'machine unreachable'}));
  assert.strictEqual(controls.hidden, true);
  assert.strictEqual(win.document.querySelector('.kiss-notification'), null);

  // Its Sign out names it, and its sheet is held open once nobody is
  // signed in there.
  send(win, signedIn('https://gpu.tunnel.example.com'));
  click(win, byId(win, 'tunnel-logout'));
  assert.deepStrictEqual(last(posted, 'tunnelLogout'), {type: 'tunnelLogout', machine: 'gpu-box'});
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
  assert.deepStrictEqual(last(posted, 'getTunnelStatus'), {type: 'getTunnelStatus'});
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

/** The addresses "People who can sign in" lists, top to bottom. */
function listedPeople(win) {
  return Array.from(win.document.querySelectorAll('#allowed-users-list .allowed-user-email'),
    span => span.textContent);
}

/** The row of `email` in "People who can sign in". */
function personRow(win, email) {
  const rows = Array.from(win.document.querySelectorAll('#allowed-users-list .allowed-user'));
  return rows.find(row => row.querySelector('.allowed-user-email').textContent === email);
}

/** Whether each button of "People who can sign in" is disabled. */
function peopleButtonsDisabled(win) {
  return Array.from(byId(win, 'allowed-users').querySelectorAll('button'), btn => btn.disabled);
}

/** Press `key` in the box that adds a person. */
function pressKeyInPeopleBox(win, key) {
  const event = new win.KeyboardEvent('keydown', {key, bubbles: true, cancelable: true});
  byId(win, 'allowed-users-new').dispatchEvent(event);
  return event;
}

function testPeopleWhoCanSignIn() {
  const {win, posted} = openTunnelPanel();
  loadMainCss(win);
  const box = byId(win, 'allowed-users-new');
  const error = byId(win, 'allowed-users-error');
  const sent = () => plain(ofType(posted, 'setAllowedUsers'));

  // On show only to the owner of a machine that is signed in to the
  // tunnel server: not before a status, not on a machine nobody is
  // signed in on, not for a daemon older than the list.
  assert.strictEqual(onShow(win, 'allowed-users'), false, 'not before the daemon answers');
  for (const status of [STATUS, SIGNED_IN, {...SIGNED_OUT, isOwner: true, allowedUsers: []}]) {
    send(win, status);
    assert.strictEqual(onShow(win, 'allowed-users'), false);
  }
  send(win, {...OWNER, allowedUsers: []});
  assert.strictEqual(onShow(win, 'allowed-users'), true);
  assert.strictEqual(byId(win, 'allowed-users-label').textContent, 'People who can sign in');
  assert.strictEqual(byId(win, 'allowed-users-list').getAttribute('aria-labelledby'),
    'allowed-users-label');
  assert.strictEqual(win.getComputedStyle(byId(win, 'allowed-users-list')).display, 'none',
    'an empty list takes no room');
  assert.strictEqual(byId(win, 'allowed-users-note').textContent,
    'They sign in with their own Google or Okta account. Each of them gets their own chats, ' +
    'settings, keys and connected apps and sees nothing of yours unless you share it. The ' +
    'programs they start run confined to their own folders. Removing someone ends their ' +
    'sessions.');
  assert.deepStrictEqual([error.hidden, error.getAttribute('aria-live')], [true, 'polite']);

  // A row per address, with a trash button that names it.  A status
  // with the same list (a poll's) leaves the rows alone.
  send(win, OWNER);
  assert.deepStrictEqual(listedPeople(win), ['b@y.org', 'c@z.org']);
  assert.notStrictEqual(win.getComputedStyle(byId(win, 'allowed-users-list')).display, 'none');
  const rowOfB = personRow(win, 'b@y.org');
  assert.strictEqual(rowOfB.querySelector('.sidebar-item-delete').getAttribute('aria-label'),
    'Remove b@y.org');
  send(win, OWNER);
  assert.strictEqual(personRow(win, 'b@y.org'), rowOfB, 'an unchanged list is not rebuilt');

  // What is no address, or is listed already, stays in the box with
  // the reason under it; an empty box does nothing; nor does a key
  // other than Enter.
  press(win, 'allowed-users-add');
  assert.deepStrictEqual([sent(), error.hidden], [[], true]);
  typeInto(win, 'allowed-users-new', 'not an address');
  press(win, 'allowed-users-add');
  assert.deepStrictEqual([sent(), error.hidden, error.textContent, box.value],
    [[], false, 'That is not an e-mail address.', 'not an address']);
  for (const bad of ['b@y', 'b@@y.org', '@y.org', 'b@.org', 'b@y..org']) {
    typeInto(win, 'allowed-users-new', bad);
    press(win, 'allowed-users-add');
    assert.strictEqual(error.textContent, 'That is not an e-mail address.', bad);
  }
  typeInto(win, 'allowed-users-new', ' B@Y.org ');
  press(win, 'allowed-users-add');
  assert.deepStrictEqual([sent(), error.textContent, box.value],
    [[], 'That address is on the list already.', ' B@Y.org ']);
  typeInto(win, 'allowed-users-new', 'New@Y.org');
  assert.strictEqual(pressKeyInPeopleBox(win, 'a').defaultPrevented, false);
  assert.deepStrictEqual(sent(), []);

  // Add sends the whole new list, the address lower-cased, and empties
  // the box.  Until the daemon answers no button of the list can be
  // pressed and Enter adds nothing: the next change starts from the
  // list this one made.
  press(win, 'allowed-users-add');
  assert.deepStrictEqual(sent(),
    [{type: 'setAllowedUsers', emails: ['b@y.org', 'c@z.org', 'new@y.org']}]);
  assert.deepStrictEqual([box.value, error.hidden, box.disabled], ['', true, false]);
  assert.ok(peopleButtonsDisabled(win).every(Boolean), 'the buttons wait for the answer');
  typeInto(win, 'allowed-users-new', 'next@y.org');
  assert.strictEqual(pressKeyInPeopleBox(win, 'Enter').defaultPrevented, true);
  assert.deepStrictEqual([sent().length, box.value], [1, 'next@y.org']);

  // The answer is the status with the list as stored: the new row is
  // there, the buttons work again and Enter adds the address typed.
  send(win, {...OWNER, allowedUsers: ['b@y.org', 'c@z.org', 'new@y.org']});
  assert.deepStrictEqual(listedPeople(win), ['b@y.org', 'c@z.org', 'new@y.org']);
  assert.ok(!peopleButtonsDisabled(win).some(Boolean));
  pressKeyInPeopleBox(win, 'Enter');
  assert.deepStrictEqual(sent()[1],
    {type: 'setAllowedUsers', emails: ['b@y.org', 'c@z.org', 'new@y.org', 'next@y.org']});

  // The daemon refuses a change with an error: its reason goes under
  // the list, which is as it was, and the buttons work again.  An error
  // that names another command is not the answer.
  send(win, {type: 'error', text: 'no such promptlet', command: 'editTrick'});
  assert.deepStrictEqual([error.hidden, peopleButtonsDisabled(win).every(Boolean)], [true, true]);
  send(win, {type: 'error', text: 'At most 100 users can be allowed.'});
  assert.deepStrictEqual([error.hidden, error.textContent],
    [false, 'At most 100 users can be allowed.']);
  assert.ok(!peopleButtonsDisabled(win).some(Boolean));
  assert.deepStrictEqual(listedPeople(win), ['b@y.org', 'c@z.org', 'new@y.org']);
  // An error while no change waits is none of the list's.
  send(win, {...OWNER, allowedUsers: ['b@y.org', 'c@z.org', 'new@y.org']});
  typeInto(win, 'allowed-users-new', 'next@y.org');
  press(win, 'allowed-users-add');
  send(win, {...OWNER, allowedUsers: ['b@y.org', 'c@z.org', 'new@y.org', 'next@y.org']});
  assert.strictEqual(error.hidden, true, 'a change that went through clears the reason');
  send(win, {type: 'error', text: 'the update failed'});
  assert.strictEqual(error.hidden, true);

  // A row's trash button asks first; Cancel keeps the address and
  // Delete sends the list without it.
  const rowOfC = personRow(win, 'c@z.org');
  click(win, rowOfC.querySelector('.sidebar-item-delete'));
  assert.strictEqual(sent().length, 3, 'the trash button alone removes nobody');
  click(win, rowOfC.querySelector('.sidebar-confirm-no'));
  assert.strictEqual(sent().length, 3);
  click(win, rowOfC.querySelector('.sidebar-item-delete'));
  click(win, rowOfC.querySelector('.sidebar-confirm-yes'));
  assert.deepStrictEqual(sent()[3],
    {type: 'setAllowedUsers', emails: ['b@y.org', 'new@y.org', 'next@y.org']});
  assert.ok(peopleButtonsDisabled(win).every(Boolean));

  // The daemon went away before it answered: no answer will come, and
  // the buttons work again.
  send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
  assert.ok(!peopleButtonsDisabled(win).some(Boolean));
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {...OWNER, allowedUsers: ['b@y.org', 'new@y.org', 'next@y.org']});
  assert.deepStrictEqual(listedPeople(win), ['b@y.org', 'new@y.org', 'next@y.org']);

  // The list is no field of the form, and a reopened sheet starts
  // with an empty box, no reason and buttons that work.
  typeInto(win, 'allowed-users-new', 'typed@y.org');
  press(win, 'allowed-users-add');
  typeInto(win, 'allowed-users-new', 'not an address');
  send(win, {type: 'error', text: 'The settings could not be written.'});
  closeSettings(win);
  assert.strictEqual(ofType(posted, 'saveConfig').length, 0);
  openSettings(win);
  assert.deepStrictEqual([box.value, onShow(win, 'allowed-users')], ['', false]);
  send(win, OWNER);
  assert.deepStrictEqual([error.hidden, peopleButtonsDisabled(win).some(Boolean)], [true, false]);
  win.close();

  // A machine's sheet: the list is that machine's, and so is the change.
  const gpu = newPage();
  send(gpu.win, {type: 'configData', config: {}, machine: 'laptop'});
  send(gpu.win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  gpu.win._testApi.createNewTab();
  pickMachine(gpu.win, 'gpu-box');
  openSettings(gpu.win);
  click(gpu.win, byId(gpu.win, 'internet-access-toggle'));
  send(gpu.win, {...OWNER, forwarded: true, machine: 'gpu-box'});
  assert.deepStrictEqual(listedPeople(gpu.win), ['b@y.org', 'c@z.org']);
  const gpuRow = personRow(gpu.win, 'b@y.org');
  click(gpu.win, gpuRow.querySelector('.sidebar-item-delete'));
  click(gpu.win, gpuRow.querySelector('.sidebar-confirm-yes'));
  assert.deepStrictEqual(last(gpu.posted, 'setAllowedUsers'),
    {type: 'setAllowedUsers', emails: ['c@z.org'], machine: 'gpu-box'});
  gpu.win.close();
  console.log('  ok - People who can sign in: the owner adds and removes addresses, one change at a time');
}

function testGuestSeesNoControls() {
  const {win, posted} = openTunnelPanel();
  loadMainCss(win);
  const displayed = id => win.getComputedStyle(byId(win, id)).display !== 'none';
  const shown = ids => ids.map(id => onShow(win, id));
  const OWNERS = ['tunnel-logout', 'cfg-tunnel-mode', 'tunnel-server-apply', 'tunnel-login-row',
    'tunnel-sign-in-note', 'remote-password-row', 'cfg-remote-password-note', 'allowed-users'];

  // A guest's own config carries no password, and its status says it
  // is not the owner: the page names the owner and says why it has
  // none of the controls.
  send(win, {type: 'configData', config: {remote_password: ''}});
  send(win, GUEST);
  assert.deepStrictEqual(shown(['tunnel-controls', 'tunnel-account-row', 'tunnel-guest-note']),
    [true, true, true]);
  assert.strictEqual(byId(win, 'tunnel-account').textContent,
    'The owner of this machine is me@example.com');
  assert.strictEqual(byId(win, 'tunnel-guest-note').textContent,
    'Only the owner can change how this machine is reached and who can sign in.');
  assert.deepStrictEqual(shown(OWNERS), OWNERS.map(() => false));
  assert.deepStrictEqual(['remote-password-row', 'tunnel-logout'].map(displayed), [false, false],
    'hidden wins over the display of a field and of a button');

  // With no password box to edit, a guest's sheet saves none: the
  // daemon would refuse a save that carries one.
  closeSettings(win);
  assert.strictEqual(ofType(posted, 'saveConfig').length, 0);
  openSettings(win);
  click(win, byId(win, 'internet-access-toggle'));

  // On a machine nobody is signed in on, a guest is offered no
  // sign-in, and its subpanel folds as every other does.
  send(win, {...SIGNED_OUT, isOwner: false, allowedUsers: []});
  assert.deepStrictEqual(shown(['tunnel-account-row', 'tunnel-guest-note']), [false, true]);
  assert.deepStrictEqual(shown(OWNERS), OWNERS.map(() => false));
  assert.strictEqual(panelState(win)[2], null, 'the subpanel is not held open');
  click(win, byId(win, 'internet-access-toggle'));
  assert.strictEqual(panelState(win)[0], false);
  click(win, byId(win, 'internet-access-toggle'));

  // The owner's page, and the page of a daemon older than the list,
  // have the controls and the password; neither has the note.
  send(win, OWNER);
  assert.strictEqual(byId(win, 'tunnel-account').textContent, 'Signed in as me@example.com');
  assert.deepStrictEqual(shown(['tunnel-guest-note', 'tunnel-logout', 'cfg-tunnel-mode',
    'remote-password-row', 'cfg-remote-password-note', 'allowed-users']),
  [false, true, true, true, true, true]);
  send(win, SIGNED_IN);
  assert.deepStrictEqual(shown(['tunnel-guest-note', 'tunnel-logout', 'cfg-tunnel-mode',
    'remote-password-row', 'cfg-remote-password-note', 'allowed-users']),
  [false, true, true, true, true, false]);

  // A guest's status again, then a sheet that knows no status (its
  // machine does not answer): the password box is back.
  send(win, GUEST);
  assert.strictEqual(onShow(win, 'remote-password-row'), false);
  send(win, {type: 'tunnelStatus', error: 'unreachable'});
  assert.deepStrictEqual(shown(['tunnel-controls', 'remote-password-row']), [false, true]);
  win.close();
  console.log('  ok - a guest sees who the owner is and none of the controls, nor the password');
}

function main() {
  testSubpanelHoldsThePasswordAndTheUrls();
  testStatusPaintsTheControls();
  testModeDropdown();
  testSignIn();
  testSignedOutHoldsTheSubpanelOpen();
  testSignOut();
  testOwnCloudflareTunnel();
  testPoll();
  testMachineSheet();
  testServerAndNameBoxesAreNotFormFields();
  testPageThatCameThroughTheTunnelIsWarned();
  testPeopleWhoCanSignIn();
  testGuestSeesNoControls();
  console.log('settingsTunnel: all tests passed');
}

main();

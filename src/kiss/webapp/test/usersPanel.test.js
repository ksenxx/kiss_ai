// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end tests for the right sidebar's Users subpanel, the chat
// tabs it opens and the user a prompt names: the code of media/main.js
// fenced `userspanel-coverage`.  The real chat.html, api.js and main.js
// run in jsdom over a recording transport, with the real chat view
// (media/userChat.js and its two helper scripts) in the tabs.  The
// tests send the daemon's events as the daemon sends them (`users`,
// the `userChat…` replies and events, `prompt`) and read the commands
// the page posts.
//
// * the page asks who can sign in (getUsers) once per connection; the
//   subpanel is always there;
// * a row per user: presence, address, "(you)", the owner's mark and
//   the unread count; a row opens the chat when the machine is signed
//   in to the tunnel server, the page's own row a notepad, else one
//   line says what chatting needs;
// * the users of every registered machine that answers are listed
//   too, one row per address, with the machines each is of; whoever
//   else this page's user has a chat with is listed after them;
// * the header's refresh button asks this machine and every machine
//   that answers again, and turns until each has answered;
// * the owner of the machine the chat header shows has a + that opens
//   a form in place, which lets one more address sign in there;
// * the unread counts come from userChatConversations and follow the
//   userChatEvents;
// * a chat is an editor tab per user around window.UserChatView: the
//   view gets every `userChat…` and `users` event, hears when its tab
//   is on show and when it is not, opens again after a reconnect and is
//   disposed of with its tab;
// * a prompt names its sender while several users have signed in, and
//   a saved page names nobody.

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  click,
  ofType,
  stubRaf,
  stubDesktop,
  loadRemoteCss,
  readyTabId,
  pickMachine,
  typeInto,
} = require('./simplify2_harness');
const {makeRunner, keyboardClick, key} = require('./ui_antipattern_harness');

// This page's user (the machine's owner unless a test says otherwise)
// and two more who signed in.
const ANN = 'ann@example.org';
const BOB = 'bob@example.org';
const CAT = 'cat@example.org';
const DAN = 'dan@example.org';
const EVE = 'eve@example.org';

// What the subpanel says while nobody can chat: with users listed,
// and with none.
const CHAT_NEEDS = 'Chat needs a sign-in to the KISS Tunnel Server in Settings.';
const ALL_NEEDS =
  'Chat and adding users need a sign-in to the KISS Tunnel Server in Settings.';

// Why a daemon refuses one more user (server/users.py).
const FULL = 'At most 100 users can be allowed.';

// This daemon's machine and two it has registered: one that answers,
// which the daemon labels by its host name, and one that is down.
const MACHINES = {
  type: 'machines',
  machines: [
    {name: 'laptop', local: true, status: 'reachable'},
    {name: 'vm', label: 'vm-32', local: false, status: 'reachable'},
    {name: 'attic', local: false, status: 'unreachable'},
  ],
};

const CHAT_VIEW_SCRIPTS = ['userChatEmoji.js', 'userChatFormat.js', 'userChat.js'];

const windows = [];
const {test: runTest, report} = makeRunner({windows});
// The `error` events of the exceptions a page left uncaught: one thrown
// in a listener never reaches the test that caused it.
const pageErrors = [];

/** Run a test (makeRunner); an exception a page left uncaught fails it. */
function test(name, fn) {
  return runTest(name, () => {
    fn();
    const uncaught = pageErrors.splice(0).map(e => e.message);
    assert.deepStrictEqual(uncaught, [], 'the page left an exception uncaught');
  });
}

/**
 * Boot a connected chat page.  `desktop` (default true) is the split
 * layout, where a content tab shows beside the chat; false is the
 * phone's, where it replaces the chat.  `chatView: false` leaves the
 * chat view's scripts out, as when the browser could not fetch them.
 * `css` styles the page as served, for computed styles.
 */
function makePage(opts) {
  const {desktop = true, chatView = true, css = false} = opts || {};
  const page = makeChatPage({
    bodyClass: 'remote-chat',
    extraScripts: ['marked.min.js'].concat(chatView ? CHAT_VIEW_SCRIPTS : []),
    sourceUrl: 'userspanel-main.js',
    beforeScripts(win) {
      stubRaf(win);
      stubDesktop(win, desktop);
      win.addEventListener('error', e => pageErrors.push(e));
    },
  });
  windows.push(page.win);
  if (css) loadRemoteCss(page.win, true);
  send(page.win, {type: 'daemonStatus', connected: true});
  return page;
}

/** deepStrictEqual across realms: jsdom objects have foreign prototypes. */
function eq(actual, expected, message) {
  assert.deepStrictEqual(JSON.parse(JSON.stringify(actual)), expected, message);
}

function el(win, id) {
  return win.document.getElementById(id);
}

/** A user as the `users` event lists one. */
function user(email, online, owner) {
  return {email, owner: owner === true, online, lastLogin: 1764800000};
}

/**
 * The daemon's `users` event: Ann (this page's user, the owner) and
 * Bob online, Cat offline, the machine signed in to the tunnel server.
 */
function usersEvent(over) {
  return Object.assign(
    {
      type: 'users',
      me: ANN,
      isOwner: true,
      chat: true,
      users: [user(ANN, true, true), user(BOB, true), user(CAT, false)],
    },
    over,
  );
}

/** A message as the tunnel server stores one. */
function message(id, sender, text, conversation = 7) {
  return {
    id,
    conversation,
    sender,
    ts: 1764800000000 + id,
    text,
    thread: 0,
    replies: 0,
    last_reply: 0,
    edited: 0,
    deleted: 0,
    client_id: '',
    files: [],
    reactions: [],
    previews: [],
  };
}

/** A `userChatEvent` of conversation 7, the one of Ann and Bob. */
function chatEvent(kind, fields) {
  return Object.assign(
    {type: 'userChatEvent', conversation: 7, members: [ANN, BOB], kind},
    fields,
  );
}

/** The daemon's answer to the userChatOpen of the chat with `peer`. */
function opened(peer, conversation, messages) {
  return {
    type: 'userChatOpened',
    peer,
    conversation,
    members: [ANN, peer],
    messages,
    more: false,
    read: {},
    limits: {fileBytes: 26214400, textChars: 16000, filesPerMessage: 10},
  };
}

/**
 * The answer of the registered machine `machine` to the getUsers or
 * addAllowedUser this daemon forwarded: on that machine the daemon's
 * connection is the owner's (Ann).  The answer to an addAllowedUser
 * names its address (`email`), as this daemon's own does, and a
 * refusal says why (`error`).
 */
function machineUsers(machine, users, over) {
  return Object.assign(
    {
      type: 'users',
      forwarded: true,
      machine,
      me: ANN,
      isOwner: true,
      chat: true,
      users,
    },
    over,
  );
}

/** The Users row of `email`. */
function row(win, email) {
  return Array.from(el(win, 'meta-users-list').children).find(
    r => r.dataset.email === email,
  );
}

/** What a Users row shows, part by part (null: the part is not there). */
function rowFacts(r) {
  const line = r.firstElementChild;
  const text = cls => {
    const part = line.querySelector('.' + cls);
    return part ? part.textContent : null;
  };
  const dot = line.querySelector('.user-presence');
  return {
    email: r.dataset.email,
    presence: dot.getAttribute('aria-label'),
    filled: dot.classList.contains('online'),
    name: text('sidebar-panel-name'),
    you: text('user-you'),
    badge: text('sidebar-panel-badge'),
    unread: text('user-unread'),
    canChat: r.classList.contains('can-chat'),
    line: line.tagName,
  };
}

/** The facts of every Users row, in order. */
function allRows(win) {
  return Array.from(el(win, 'meta-users-list').children).map(rowFacts);
}

/** The machines the row of `email` names, in order ([]: it names none). */
function machinesOf(win, email) {
  return Array.from(row(win, email).querySelectorAll('.user-machine')).map(
    m => m.textContent,
  );
}

/** The header's +, which adds a user. */
function addButton(win) {
  return el(win, 'meta-users-add');
}

/**
 * The form the + opened, part by part: the label over its box, what
 * the box holds, whether it waits for the daemon's answer (the box
 * and Add are disabled) and the reason it gives (null: none).  Null
 * when no form is open.
 */
function addForm(win) {
  const form = el(win, 'meta-users-add-form');
  if (!form) return null;
  const box = form.elements.email;
  const error = form.querySelector('.user-add-error');
  return {
    label: form.querySelector('.sidebar-inline-form-label').textContent,
    value: box.value,
    waiting: box.disabled && form.querySelector('[type=submit]').disabled,
    error: error.hidden ? null : error.textContent,
  };
}

/** Type `address` into the open form's box and press Add. */
function addUser(win, address) {
  const form = el(win, 'meta-users-add-form');
  typeInto(win, form.elements.email, address);
  form.querySelector('[type=submit]').click();
}

/** The unread count the row of `email` shows (null: none). */
function unread(win, email) {
  return rowFacts(row(win, email)).unread;
}

/**
 * The unread messages of all the users, as the section's header counts
 * them for when it is folded (null: it counts none).
 */
function unreadTotal(win) {
  const total = el(win, 'meta-users-unread');
  return total.hidden ? null : total.textContent;
}

/** The titles of the open content tabs, in tab order. */
function contentTabTitles(win) {
  return win._testApi
    .openTabs()
    .filter(t => t.isContentTab)
    .map(t => t.title);
}

/** The open tab of the chat with `peer` (undefined: none). */
function chatTab(win, peer) {
  return win._testApi.openTabs().find(t => t.isContentTab && t.title === peer);
}

/** The chat view in the tab of the chat with `peer`. */
function viewOf(win, peer) {
  return win.document.querySelector(
    '.user-chat-tab-view[data-tab-id="' + chatTab(win, peer).id + '"] > .uc-view',
  );
}

/** The texts of the messages the view of the chat with `peer` lists. */
function listed(win, peer) {
  return Array.from(viewOf(win, peer).querySelectorAll('.uc-main .uc-row')).map(
    r => r.querySelector('.uc-text').textContent,
  );
}

/** The ids the page's views marked read (userChatRead), in order. */
function marksRead(posted) {
  return ofType(posted, 'userChatRead').map(m => m.message);
}

/** The peers of the userChatOpen commands the page posted, in order. */
function opens(posted) {
  return ofType(posted, 'userChatOpen').map(m => m.peer);
}

/** Drop the connection and bring it back. */
function reconnect(win) {
  send(win, {type: 'daemonStatus', connected: false});
  send(win, {type: 'daemonStatus', connected: true});
}

function main() {
  test('the page asks who can sign in once per connection; the subpanel is always there, with a line that says what it needs while nobody is listed', () => {
    const {win, posted} = makePage();
    const section = el(win, 'meta-users');
    const shown = () => ({
      section: !section.hidden,
      rows: allRows(win).map(r => r.email),
      status: el(win, 'meta-users-status').textContent,
      several: win.document.body.classList.contains('several-users'),
      add: !addButton(win).hidden,
    });
    const NOBODY = {section: true, rows: [], status: ALL_NEEDS, several: false, add: false};
    eq(ofType(posted, 'getUsers'), [{type: 'getUsers'}]);
    assert.strictEqual(
      section.querySelector('.meta-section-toggle').textContent,
      'Users',
    );
    eq(shown(), {...NOBODY, status: ''}, 'there before the answer');
    // A password-protected transport announces `connected` twice per
    // connection (on auth_required and on auth_ok).
    send(win, {type: 'daemonStatus', connected: true});
    assert.strictEqual(ofType(posted, 'getUsers').length, 1);
    // Nobody signed in (a page on the machine itself).
    send(win, {type: 'users', me: '', isOwner: true, chat: false, users: []});
    eq(shown(), NOBODY);
    eq(ofType(posted, 'userChatList'), [], 'no counts to ask for');
    // The owner alone has a row, and nobody else to name on a prompt.
    send(win, usersEvent({users: [user(ANN, true, true)]}));
    eq(shown(), {section: true, rows: [ANN], status: '', several: false, add: true});
    eq(ofType(posted, 'userChatList'), [{type: 'userChatList'}]);
    // An event that lists nothing is nobody.
    send(win, {type: 'users'});
    eq(shown(), NOBODY);
    // A new connection asks again.
    reconnect(win);
    assert.strictEqual(ofType(posted, 'getUsers').length, 2);
  });

  test('a row for each user with presence, "(you)" and the owner mark; every row opens a chat', () => {
    const {win} = makePage();
    send(win, usersEvent());
    assert.strictEqual(el(win, 'meta-users').hidden, false);
    assert.ok(win.document.body.classList.contains('several-users'));
    assert.strictEqual(el(win, 'meta-users-status').textContent, '');
    const NO_MARKS = {you: null, badge: null, unread: null};
    eq(allRows(win), [
      {
        ...NO_MARKS,
        email: ANN,
        presence: 'online',
        filled: true,
        name: ANN,
        you: '(you)',
        badge: 'owner',
        canChat: true,
        line: 'BUTTON',
      },
      {
        ...NO_MARKS,
        email: BOB,
        presence: 'online',
        filled: true,
        name: BOB,
        canChat: true,
        line: 'BUTTON',
      },
      {
        ...NO_MARKS,
        email: CAT,
        presence: 'offline',
        filled: false,
        name: CAT,
        canChat: true,
        line: 'BUTTON',
      },
    ]);
    // The tooltip has the address in full, which the row may cut short.
    assert.strictEqual(row(win, BOB).dataset.tooltip, 'Chat with ' + BOB);
    assert.strictEqual(row(win, BOB).firstElementChild.type, 'button');
    // The page's own row opens the notepad.
    assert.strictEqual(row(win, ANN).dataset.tooltip, 'Notes to yourself');
    // Users of one machine: no row names a machine.
    eq(machinesOf(win, ANN), []);
    // On Bob's page "(you)" is his; the owner is still Ann, whom he can
    // chat with.
    send(win, usersEvent({me: BOB, isOwner: false}));
    eq(
      allRows(win).map(r => [r.email, r.you, r.badge, r.canChat]),
      [
        [ANN, null, 'owner', true],
        [BOB, '(you)', null, true],
        [CAT, null, null, true],
      ],
    );
    assert.strictEqual(row(win, BOB).dataset.tooltip, 'Notes to yourself');
    assert.strictEqual(row(win, ANN).dataset.tooltip, 'Chat with ' + ANN);
    // Down to one user that user's row stays, and no prompt names
    // its sender.
    send(win, usersEvent({users: [user(ANN, true, true)]}));
    assert.strictEqual(el(win, 'meta-users').hidden, false);
    eq(
      allRows(win).map(r => r.email),
      [ANN],
    );
    assert.ok(!win.document.body.classList.contains('several-users'));
  });

  test('without a sign-in to the tunnel server no row opens a chat and one line says what chatting needs', () => {
    const {win, posted} = makePage();
    send(win, usersEvent({chat: false}));
    assert.strictEqual(el(win, 'meta-users-status').textContent, CHAT_NEEDS);
    eq(
      allRows(win).map(r => [r.email, r.canChat, r.line]),
      [
        [ANN, false, 'DIV'],
        [BOB, false, 'DIV'],
        [CAT, false, 'DIV'],
      ],
    );
    assert.strictEqual(row(win, BOB).dataset.tooltip, BOB);
    assert.strictEqual(row(win, ANN).dataset.tooltip, ANN);
    click(win, row(win, BOB).querySelector('.sidebar-panel-name'));
    click(win, row(win, ANN));
    eq(contentTabTitles(win), []);
    eq(opens(posted), []);
    eq(ofType(posted, 'userChatList'), [], 'nothing can be unread');
    // The machine signs in: the line goes, the rows can be clicked
    // and the counts are asked for.
    send(win, usersEvent());
    assert.strictEqual(el(win, 'meta-users-status').textContent, '');
    eq(
      allRows(win).map(r => r.canChat),
      [true, true, true],
    );
    eq(ofType(posted, 'userChatList'), [{type: 'userChatList'}]);
  });

  test('the own row opens the notepad: a tab titled "Notes" whose chat nobody else is in', () => {
    const {win, posted} = makePage();
    // The owner alone has it already.
    send(win, usersEvent({users: [user(ANN, true, true)]}));
    click(win, row(win, ANN));
    eq(ofType(posted, 'userChatOpen'), [{type: 'userChatOpen', peer: ANN}]);
    eq(contentTabTitles(win), ['Notes']);
    const entry = win.document.querySelector(
      '#content-tab-list .chat-tab[data-tab-id="' + chatTab(win, 'Notes').id + '"]',
    );
    assert.strictEqual(entry.querySelector('.chat-tab-label').textContent, 'Notes');
    assert.strictEqual(
      entry.querySelector('.content-tab-icon').textContent,
      '\uD83D\uDCDD',
    );
    // The view was made for a user alone: it names the notepad and
    // shows nobody's presence.
    const view = viewOf(win, 'Notes');
    assert.strictEqual(view.querySelector('.uc-peer').textContent, 'Notes');
    assert.strictEqual(
      view.querySelector('.uc-status').textContent,
      'Only you can read them',
    );
    assert.strictEqual(view.querySelector('.uc-dot').hidden, true);
    send(win, {
      ...opened(ANN, 5, [message(501, ANN, 'buy milk', 5)]),
      members: [ANN],
    });
    eq(listed(win, 'Notes'), ['buy milk']);
    // A note written on another device, while the notepad is out of
    // sight, is the user's own: the row counts nothing.
    click(win, el(win, 'content-pane-hide'));
    send(win, {
      type: 'userChatEvent',
      conversation: 5,
      members: [ANN],
      kind: 'message',
      message: message(502, ANN, 'call Kim', 5),
    });
    send(win, {
      type: 'userChatConversations',
      conversations: [{conversation: 5, peer: ANN, unread: 0, last: null}],
    });
    assert.strictEqual(unread(win, ANN), null);
    click(win, el(win, 'content-pane-show'));
    eq(listed(win, 'Notes'), ['buy milk', 'call Kim']);
    // A second click shows the same tab.
    click(win, row(win, ANN));
    eq(contentTabTitles(win), ['Notes']);
    eq(opens(posted), [ANN]);
  });

  test('the + of the owner opens a form in place: Add or Enter sends the address, and the answer closes the form or says why not', () => {
    const {win, posted} = makePage();
    const doc = win.document;
    const add = addButton(win);
    const adds = () => ofType(posted, 'addAllowedUser');
    const box = () => el(win, 'meta-users-add-form').elements.email;
    const LABEL = 'E-mail address of the new user of this machine';
    // Not for a guest, nor on a machine that is not signed in to the
    // tunnel server (it lists no owner).
    send(win, usersEvent({me: BOB, isOwner: false}));
    assert.strictEqual(add.hidden, true);
    send(win, {type: 'users', me: '', isOwner: true, chat: false, users: []});
    assert.strictEqual(add.hidden, true);
    send(win, usersEvent());
    assert.strictEqual(add.hidden, false);
    assert.strictEqual(add.getAttribute('aria-expanded'), 'false');
    assert.strictEqual(addForm(win), null);
    // The form opens over the rows, with the keyboard in its box.
    click(win, add);
    const form = el(win, 'meta-users-add-form');
    assert.strictEqual(form.nextElementSibling, el(win, 'meta-users-list'));
    assert.strictEqual(add.getAttribute('aria-expanded'), 'true');
    assert.strictEqual(doc.activeElement, box());
    assert.strictEqual(box().type, 'email');
    eq(addForm(win), {label: LABEL, value: '', waiting: false, error: null});
    assert.ok(
      form.textContent.includes(
        'They sign in with their own Google or Okta account and get their own chats, ' +
          'settings, keys and connected apps on this machine. They see nothing of yours ' +
          'unless you share it, and the programs they start run confined to their own folders.',
      ),
      'the form says what the new user gets and what they do not see',
    );
    // What is no address stays in the box, with the reason under it.
    typeInto(win, box(), 'dan at example');
    key(win, box(), 'Enter');
    eq(addForm(win), {
      label: LABEL,
      value: 'dan at example',
      waiting: false,
      error: 'That is not an e-mail address.',
    });
    eq(adds(), []);
    // Add sends the address, in lower case; the form waits for the
    // answer, through a change of somebody's presence too.
    addUser(win, 'Dan@Example.org');
    eq(adds(), [{type: 'addAllowedUser', email: DAN}]);
    eq(addForm(win), {label: LABEL, value: 'Dan@Example.org', waiting: true, error: null});
    send(win, usersEvent({users: [user(ANN, true, true), user(BOB, false), user(CAT, false)]}));
    assert.strictEqual(addForm(win).waiting, true);
    // Nor is the refusal of another address its answer: that of an
    // add whose form was closed before the daemon answered.
    send(win, usersEvent({email: 'eve@example.org', error: FULL}));
    eq([addForm(win).waiting, addForm(win).error], [true, null]);
    // The daemon refuses the address: its `users` event names it and
    // says why.  The form says so and can be sent again; the users
    // are as they were.
    send(win, usersEvent({email: DAN, error: FULL}));
    eq(addForm(win), {
      label: LABEL,
      value: 'Dan@Example.org',
      waiting: false,
      error: FULL,
    });
    assert.strictEqual(doc.activeElement, box());
    eq(
      allRows(win).map(r => r.email),
      [ANN, BOB, CAT],
    );
    // Sent again, the daemon answers with the users, the new one among
    // them: the form closes, the row is there, the keyboard is on the +.
    form.querySelector('[type=submit]').click();
    assert.strictEqual(adds().length, 2);
    send(
      win,
      usersEvent({
        email: DAN,
        users: [
          user(ANN, true, true),
          user(BOB, false),
          user(CAT, false),
          {email: DAN, owner: false, online: false, lastLogin: 0},
        ],
      }),
    );
    assert.strictEqual(addForm(win), null);
    assert.strictEqual(add.getAttribute('aria-expanded'), 'false');
    assert.strictEqual(doc.activeElement, add);
    assert.strictEqual(rowFacts(row(win, DAN)).presence, 'offline');
    // Escape closes the form, as Cancel and a second press of the + do.
    click(win, add);
    typeInto(win, box(), 'eve@example.org');
    key(win, box(), 'Escape');
    assert.strictEqual(addForm(win), null);
    assert.strictEqual(doc.activeElement, add);
    click(win, add);
    assert.strictEqual(addForm(win).value, '', 'a new form each time');
    el(win, 'meta-users-add-form').querySelector('[data-inline-cancel]').click();
    assert.strictEqual(addForm(win), null);
    // Nothing has the keyboard when the + closes it: the + takes it.
    click(win, add);
    box().blur();
    click(win, add);
    assert.strictEqual(addForm(win), null);
    assert.strictEqual(doc.activeElement, add);
    assert.strictEqual(adds().length, 2, 'none of that sent anything');
    // On a folded section the + unfolds it, as a click on its header
    // does, with a new form open.  A form left open under the fold is
    // brought back with what was typed, and gets the keyboard.
    const section = el(win, 'meta-users');
    const fold = section.querySelector('.meta-section-toggle');
    const folded = () => section.classList.contains('collapsed');
    click(win, fold);
    assert.strictEqual(folded(), true);
    click(win, add);
    assert.strictEqual(folded(), false);
    assert.strictEqual(doc.activeElement, box());
    typeInto(win, box(), 'eve@example.org');
    click(win, fold);
    box().blur();
    click(win, add);
    assert.strictEqual(folded(), false);
    assert.strictEqual(addForm(win).value, 'eve@example.org');
    assert.strictEqual(doc.activeElement, box());
    click(win, add);
    assert.strictEqual(addForm(win), null);
    // What is typed survives a repaint of the rows.
    click(win, add);
    typeInto(win, box(), 'eve@example.org');
    send(win, usersEvent());
    assert.strictEqual(addForm(win).value, 'eve@example.org');
    // The connection drops while the form waits: the answer may never
    // come, so the form can be sent again.
    const resend = () =>
      el(win, 'meta-users-add-form').querySelector('[type=submit]').click();
    resend();
    assert.strictEqual(addForm(win).waiting, true);
    send(win, {type: 'daemonStatus', connected: false});
    eq(addForm(win), {
      label: LABEL,
      value: 'eve@example.org',
      waiting: false,
      error: 'The connection dropped. Try again when it is back.',
    });
    // While the daemon is away nothing is sent, and the form says so
    // instead of waiting for an answer; once it is back, Add sends.
    resend();
    assert.strictEqual(adds().length, 3);
    eq(
      [addForm(win).waiting, addForm(win).error],
      [false, 'Not connected. Try again when the connection is back.'],
    );
    send(win, {type: 'daemonStatus', connected: true});
    resend();
    assert.strictEqual(adds().length, 4);
    eq([addForm(win).waiting, addForm(win).error], [true, null]);
    // The user stops being the owner: the + goes and its form with
    // it; the keyboard stays where it is.
    el(win, 'task-input').focus();
    send(win, usersEvent({me: BOB, isOwner: false}));
    assert.strictEqual(add.hidden, true);
    assert.strictEqual(addForm(win), null);
    assert.strictEqual(doc.activeElement, el(win, 'task-input'));
  });

  test('the users of every registered machine that answers are listed too: one row per address, which names its machines', () => {
    const {win, posted} = makePage();
    const asked = () =>
      ofType(posted, 'getUsers')
        .filter(m => m.machine)
        .map(m => m.machine);
    const emails = () => allRows(win).map(r => r.email);
    const onVm = dan => [user(BOB, false, true), user(ANN, false), user(DAN, dan)];
    // An answer that comes before the daemon said which machines
    // answer is nobody's.
    send(win, machineUsers('vm', onVm(true)));
    eq(emails(), []);
    // The daemon names its machines: the ones that answer are asked.
    send(win, MACHINES);
    eq(asked(), ['vm']);
    send(win, usersEvent());
    eq(emails(), [ANN, BOB, CAT]);
    eq(machinesOf(win, ANN), [], 'the users of one machine name none');
    // On vm Bob is the owner, and Ann and Dan can sign in.  The row of
    // an address has what is true of it on some machine; "(you)" is
    // this daemon's to say, whoever its connection is on vm.
    send(win, machineUsers('vm', onVm(true), {me: BOB}));
    eq(
      allRows(win).map(r => [r.email, r.you, r.badge, r.presence]),
      [
        [ANN, '(you)', 'owner', 'online'],
        [BOB, null, 'owner', 'online'],
        [CAT, null, null, 'offline'],
        [DAN, null, null, 'online'],
      ],
    );
    eq(
      [ANN, BOB, CAT, DAN].map(email => machinesOf(win, email)),
      [['laptop', 'vm-32'], ['laptop', 'vm-32'], ['laptop'], ['vm-32']],
    );
    // Eve has a chat with Ann and no machine lists her (she uses a
    // machine of the account that is not registered here): her row,
    // the last, names no machine.
    send(win, {
      type: 'userChatConversations',
      conversations: [{conversation: 9, peer: EVE, unread: 0, last: null}],
    });
    eq(emails(), [ANN, BOB, CAT, DAN, EVE]);
    assert.strictEqual(row(win, EVE).querySelector('.user-machines'), null);
    send(win, {type: 'userChatConversations', conversations: []});
    eq(emails(), [ANN, BOB, CAT, DAN]);
    // Dan, a user of the other machine, can be chatted with from here;
    // the chat's header follows what that machine says of him.
    click(win, row(win, DAN));
    eq(opens(posted), [DAN]);
    const status = () => viewOf(win, DAN).querySelector('.uc-status').textContent;
    assert.strictEqual(status(), 'Online');
    // Every `machines` reply (the subpanels' poll) has the machine
    // asked again; an answer that changes nothing replaces no row.
    const before = row(win, DAN);
    send(win, MACHINES);
    eq(asked(), ['vm', 'vm']);
    send(win, machineUsers('vm', onVm(true), {me: BOB}));
    assert.strictEqual(row(win, DAN), before);
    send(win, machineUsers('vm', onVm(false), {me: BOB}));
    assert.notStrictEqual(row(win, DAN), before);
    assert.strictEqual(rowFacts(row(win, DAN)).presence, 'offline');
    assert.strictEqual(status(), 'Offline');
    // The answer of a machine the daemon does not list as answering is
    // dropped.
    send(win, machineUsers('attic', [user(EVE, true)]));
    eq(emails(), [ANN, BOB, CAT, DAN]);
    // A machine that does not answer the question once keeps the
    // users it told before: no row goes, and none is replaced.
    const stays = row(win, DAN);
    send(win, machineUsers('vm', [], {error: 'vm did not answer.'}));
    eq(emails(), [ANN, BOB, CAT, DAN]);
    assert.strictEqual(row(win, DAN), stays);
    // The machine goes down: it is asked no more and its users go.
    // With one machine left no row names a machine.
    const down = {
      type: 'machines',
      machines: MACHINES.machines.map(m =>
        m.name === 'vm' ? {...m, status: 'unreachable'} : m,
      ),
    };
    send(win, down);
    assert.strictEqual(asked().length, 2);
    eq(emails(), [ANN, BOB, CAT]);
    eq(machinesOf(win, ANN), []);
    // A reply that drops no machine replaces no row.
    const kept = row(win, BOB);
    send(win, down);
    assert.strictEqual(row(win, BOB), kept);
  });

  test('the refresh button asks this machine and every machine that answers again, and turns until each has answered', () => {
    const {win, posted} = makePage();
    const refresh = el(win, 'meta-users-refresh');
    const asked = () => ofType(posted, 'getUsers').map(m => m.machine || '');
    const lists = () => ofType(posted, 'userChatList').length;
    const emails = () => allRows(win).map(r => r.email);
    // Whether the button turns; it is disabled exactly while it does.
    const turning = () => {
      assert.strictEqual(refresh.disabled, refresh.classList.contains('spinning'));
      return refresh.disabled;
    };
    // The header's last button, after the +.
    assert.strictEqual(refresh.getAttribute('aria-label'), 'Refresh users');
    assert.strictEqual(refresh.title, 'Reload the users');
    assert.strictEqual(refresh.previousElementSibling, addButton(win));
    assert.strictEqual(refresh.nextElementSibling, null);
    send(win, usersEvent());
    eq(asked(), ['']);
    assert.strictEqual(lists(), 1);
    // Before the daemon said which machines answer, a click asks this
    // one alone.  The button turns, and cannot be pressed again, until
    // the answer, which has the unread counts asked for again.
    refresh.click();
    eq(asked(), ['', '']);
    assert.strictEqual(turning(), true);
    refresh.click();
    assert.strictEqual(asked().length, 2);
    send(win, usersEvent({users: [user(ANN, true, true), user(BOB, false)]}));
    assert.strictEqual(turning(), false);
    assert.strictEqual(lists(), 2);
    eq(emails(), [ANN, BOB]);
    // With registered machines a click asks every one that answers
    // too (not the one that is down), and the button turns until each
    // has answered: a machine that does not tell its users has.
    send(win, MACHINES);
    send(win, machineUsers('vm', [user(DAN, true)]));
    eq(asked(), ['', '', 'vm']);
    refresh.click();
    eq(asked(), ['', '', 'vm', '', 'vm']);
    send(win, usersEvent());
    assert.strictEqual(turning(), true);
    send(win, machineUsers('vm', [], {error: 'vm did not answer.'}));
    assert.strictEqual(turning(), false);
    eq(emails(), [ANN, BOB, CAT, DAN]);
    // In a folded header the button works as well, and leaves the
    // section folded.
    const section = el(win, 'meta-users');
    click(win, section.querySelector('.meta-section-toggle'));
    refresh.click();
    assert.strictEqual(asked().length, 7);
    assert.ok(section.classList.contains('collapsed'));
    // The answer of a machine that went away meanwhile is dropped,
    // and is an answer all the same.
    send(win, usersEvent());
    send(win, {
      type: 'machines',
      machines: MACHINES.machines.filter(m => m.name !== 'vm'),
    });
    assert.strictEqual(turning(), true);
    send(win, machineUsers('vm', [user(DAN, true)]));
    assert.strictEqual(turning(), false);
    eq(emails(), [ANN, BOB, CAT]);
    // The connection drops: no answer will come, and the button
    // stops.  While the daemon is away a click asks nothing; the
    // reconnect asks by itself.
    refresh.click();
    assert.strictEqual(turning(), true);
    send(win, {type: 'daemonStatus', connected: false});
    assert.strictEqual(turning(), false);
    refresh.click();
    assert.strictEqual(turning(), false);
    assert.strictEqual(asked().length, 8);
    send(win, {type: 'daemonStatus', connected: true});
    assert.strictEqual(asked().length, 9);
  });

  test('the + is for the owner of the machine the chat header shows, and its form adds the user there', () => {
    const {win, posted} = makePage();
    const add = addButton(win);
    const EVE = 'eve@example.org';
    const emails = () => allRows(win).map(r => r.email);
    // Nobody is signed in on this machine.
    const nobodyHere = {type: 'users', me: '', isOwner: true, chat: false, users: []};
    send(win, MACHINES);
    // The header picks vm, whose users are not known yet: no +.
    pickMachine(win, 'vm');
    assert.strictEqual(add.hidden, true);
    // vm is signed in to the tunnel server, and the daemon's
    // connection there is its owner's.  Its users are listed, but
    // nobody can chat from this machine.
    send(win, machineUsers('vm', [user(ANN, true, true), user(DAN, false)]));
    eq(
      allRows(win).map(r => [r.email, r.canChat]),
      [
        [ANN, false],
        [DAN, false],
      ],
    );
    assert.strictEqual(el(win, 'meta-users-status').textContent, CHAT_NEEDS);
    assert.strictEqual(add.hidden, false);
    send(win, nobodyHere);
    eq(machinesOf(win, DAN), ['vm-32']);
    // The form names the machine and sends the address there.
    click(win, add);
    assert.strictEqual(
      addForm(win).label,
      'E-mail address of the new user of vm-32',
    );
    addUser(win, EVE);
    eq(ofType(posted, 'addAllowedUser'), [
      {type: 'addAllowedUser', email: EVE, machine: 'vm'},
    ]);
    // Neither this machine's users nor its own refusal of the address
    // is the answer the form waits for.
    send(win, nobodyHere);
    send(win, {...nobodyHere, email: EVE, error: FULL});
    eq([addForm(win).waiting, addForm(win).error], [true, null]);
    // vm does not answer the add, as this daemon then says in vm's
    // place, without users: the form says so, vm's users are as they
    // were and the + is still there.  Sent again, vm takes the address.
    const noAnswer = {me: '', isOwner: false, chat: false, email: EVE};
    send(win, machineUsers('vm', [], {...noAnswer, error: 'vm did not answer.'}));
    eq([addForm(win).waiting, addForm(win).error], [false, 'vm did not answer.']);
    eq(emails(), [ANN, DAN], "vm's users are as they were");
    assert.strictEqual(add.hidden, false);
    el(win, 'meta-users-add-form').querySelector('[type=submit]').click();
    const withEve = [user(ANN, true, true), user(DAN, false), user(EVE, false)];
    send(win, machineUsers('vm', withEve, {email: EVE}));
    assert.strictEqual(addForm(win), null);
    eq(emails(), [ANN, DAN, EVE]);
    // The form is closed before vm answers its add: vm's refusal is
    // nobody's any more, and vm's users stay listed.
    click(win, add);
    addUser(win, 'fay@example.org');
    el(win, 'meta-users-add-form').querySelector('[data-inline-cancel]').click();
    send(win, machineUsers('vm', withEve, {email: 'fay@example.org', error: FULL}));
    assert.strictEqual(addForm(win), null);
    eq(emails(), [ANN, DAN, EVE]);
    // The header goes back to this machine: a form opened for vm
    // closes, and the + goes, for this machine lists no owner.
    click(win, add);
    assert.notStrictEqual(addForm(win), null);
    pickMachine(win, '');
    assert.strictEqual(addForm(win), null);
    assert.strictEqual(add.hidden, true);
  });

  test('the unread counts come from userChatConversations and follow the chat events', () => {
    const {win, posted} = makePage();
    const asked = () => ofType(posted, 'userChatList').length;
    send(win, usersEvent());
    assert.strictEqual(asked(), 1, 'asked when the users can chat');
    assert.strictEqual(unreadTotal(win), null, 'nothing known to be unread');
    // Somebody's presence changed: the counts are kept, not asked again.
    send(win, usersEvent());
    assert.strictEqual(asked(), 1);
    send(win, {
      type: 'userChatConversations',
      conversations: [
        {conversation: 7, peer: BOB, unread: 2, last: message(102, BOB, 'two')},
        {conversation: 8, peer: CAT, unread: 0, last: null},
      ],
    });
    eq([unread(win, ANN), unread(win, BOB), unread(win, CAT)], [null, '2', null]);
    assert.strictEqual(
      row(win, BOB).querySelector('.user-unread').getAttribute('aria-label'),
      '2 unread',
    );
    // The header counts them all, beside its title, for when the
    // section is folded.
    assert.strictEqual(unreadTotal(win), '2');
    assert.strictEqual(
      el(win, 'meta-users-unread').getAttribute('aria-label'),
      '2 unread',
    );
    assert.strictEqual(
      el(win, 'meta-users').querySelector('.meta-section-toggle').textContent,
      'Users',
    );
    // A message of Bob, whose chat is not on show, is one more; Cat's
    // first is her row's first.
    send(win, chatEvent('message', {message: message(103, BOB, 'three')}));
    send(win, {
      type: 'userChatEvent',
      conversation: 8,
      members: [ANN, CAT],
      kind: 'message',
      message: message(201, CAT, 'hello', 8),
    });
    eq([unread(win, BOB), unread(win, CAT)], ['3', '1']);
    assert.strictEqual(unreadTotal(win), '4');
    // What this user wrote on another device is not unread, nor is a
    // change to a message.
    send(win, chatEvent('message', {message: message(104, ANN, 'mine')}));
    for (const kind of ['edit', 'delete', 'react'])
      send(win, chatEvent(kind, {message: message(103, BOB, 'three!')}));
    eq([unread(win, BOB), unread(win, CAT)], ['3', '1']);
    // Bob read: his mark, not this user's counts.
    send(win, chatEvent('read', {read: {user: BOB, message: 104}}));
    assert.strictEqual(asked(), 1);
    // This user read, here or on another device: the counts are asked
    // for again, and the answer is all there is.  Dan, whom no machine
    // lists, has a chat with Ann: he has a row, the last, that counts
    // what he wrote and opens the chat with him.
    send(win, chatEvent('read', {read: {user: ANN, message: 103}}));
    assert.strictEqual(asked(), 2);
    send(win, {
      type: 'userChatConversations',
      conversations: [
        {conversation: 8, peer: CAT, unread: 1, last: null},
        {conversation: 9, peer: DAN, unread: 5, last: null},
      ],
    });
    eq([unread(win, BOB), unread(win, CAT)], [null, '1']);
    eq(allRows(win).map(r => r.email), [ANN, BOB, CAT, DAN]);
    eq(rowFacts(row(win, DAN)), {
      email: DAN,
      presence: 'offline',
      filled: false,
      name: DAN,
      you: null,
      badge: null,
      unread: '5',
      canChat: true,
      line: 'BUTTON',
    });
    assert.strictEqual(unreadTotal(win), '6');
    click(win, row(win, DAN));
    eq(opens(posted), [DAN]);
    eq(contentTabTitles(win), [DAN]);
    // The daemon may have missed events.
    send(win, {type: 'userChatResync'});
    assert.strictEqual(asked(), 3);
    // An answer without a list counts nothing, and Dan's row goes with
    // his chat.  The first message of Eve, whom no machine lists
    // either, makes her row.
    send(win, {type: 'userChatConversations'});
    eq([unread(win, BOB), unread(win, CAT)], [null, null]);
    assert.strictEqual(unreadTotal(win), null);
    eq(allRows(win).map(r => r.email), [ANN, BOB, CAT]);
    send(win, {
      type: 'userChatEvent',
      conversation: 10,
      members: [ANN, EVE],
      kind: 'message',
      message: message(301, EVE, 'hello from afar', 10),
    });
    eq(allRows(win).map(r => r.email), [ANN, BOB, CAT, EVE]);
    eq([unread(win, EVE), unreadTotal(win)], ['1', '1']);
    send(win, {type: 'userChatConversations'});
    // Signed out of the tunnel server nothing is unread and nothing is
    // asked; signed in again the counts are asked for.
    send(win, chatEvent('message', {message: message(105, BOB, 'five')}));
    assert.strictEqual(unread(win, BOB), '1');
    assert.strictEqual(unreadTotal(win), '1');
    send(win, {
      type: 'userChatConversations',
      conversations: [
        {conversation: 7, peer: BOB, unread: 1, last: null},
        {conversation: 10, peer: EVE, unread: 0, last: null},
      ],
    });
    eq(allRows(win).map(r => r.email), [ANN, BOB, CAT, EVE]);
    send(win, usersEvent({chat: false}));
    assert.strictEqual(unread(win, BOB), null);
    assert.strictEqual(unreadTotal(win), null);
    // Without chat there is no chat to list Eve for.
    eq(allRows(win).map(r => r.email), [ANN, BOB, CAT]);
    send(win, chatEvent('message', {message: message(106, BOB, 'six')}));
    assert.strictEqual(unread(win, BOB), null);
    send(win, {type: 'userChatResync'});
    send(win, chatEvent('read', {read: {user: ANN, message: 106}}));
    assert.strictEqual(asked(), 3);
    send(win, usersEvent());
    assert.strictEqual(asked(), 4);
  });

  test('the row that has the keyboard keeps it across a repaint; Enter on it opens the chat', () => {
    const {win, posted} = makePage();
    const doc = win.document;
    send(win, usersEvent());
    const before = row(win, CAT).firstElementChild;
    before.focus();
    // Cat comes online: the rows are built anew.
    send(
      win,
      usersEvent({users: [user(ANN, true, true), user(BOB, true), user(CAT, true)]}),
    );
    const after = row(win, CAT).firstElementChild;
    assert.notStrictEqual(after, before);
    assert.strictEqual(doc.activeElement, after);
    assert.strictEqual(rowFacts(row(win, CAT)).presence, 'online');
    // Enter or Space on the line, a button, is its click.
    keyboardClick(win, after);
    eq(opens(posted), [CAT]);
    eq(contentTabTitles(win), [CAT]);
    // A row that left the list hands the keyboard to nobody.
    row(win, CAT).firstElementChild.focus();
    send(win, usersEvent({users: [user(ANN, true, true), user(BOB, true)]}));
    assert.strictEqual(doc.activeElement, doc.body);
  });

  test('a click on a user opens the chat in an editor tab titled with the address; a second click shows that tab', () => {
    const {win, posted} = makePage();
    const doc = win.document;
    send(win, usersEvent());
    // Anywhere in the row.
    click(win, row(win, BOB).querySelector('.sidebar-panel-name'));
    eq(ofType(posted, 'userChatOpen'), [{type: 'userChatOpen', peer: BOB}]);
    eq(contentTabTitles(win), [BOB]);
    const stripEntry = peer =>
      doc.querySelector(
        '#content-tab-list .chat-tab[data-tab-id="' + chatTab(win, peer).id + '"]',
      );
    const entry = stripEntry(BOB);
    assert.strictEqual(entry.querySelector('.chat-tab-label').textContent, BOB);
    assert.strictEqual(
      entry.querySelector('.content-tab-icon').textContent,
      '\uD83D\uDCAC',
    );
    assert.ok(entry.classList.contains('active'), 'the tab is on show');
    // The view was made for this user and that peer, online as the row
    // said: what Ann wrote is marked hers.
    const view = viewOf(win, BOB);
    assert.strictEqual(view.querySelector('.uc-peer').textContent, BOB);
    assert.strictEqual(view.querySelector('.uc-status').textContent, 'Online');
    send(
      win,
      opened(BOB, 7, [message(101, ANN, 'hello Bob'), message(102, BOB, 'hello Ann')]),
    );
    eq(listed(win, BOB), ['hello Bob', 'hello Ann']);
    eq(
      Array.from(view.querySelectorAll('.uc-main .uc-row')).map(r =>
        r.classList.contains('uc-own'),
      ),
      [true, false],
    );
    // Cat, who is offline, gets a tab of her own.
    click(win, row(win, CAT));
    eq(contentTabTitles(win), [BOB, CAT]);
    eq(opens(posted), [BOB, CAT]);
    assert.strictEqual(
      viewOf(win, CAT).querySelector('.uc-status').textContent,
      'Offline',
    );
    assert.ok(stripEntry(CAT).classList.contains('active'));
    // Bob again: his tab comes back on show, as it was.
    click(win, row(win, BOB));
    eq(contentTabTitles(win), [BOB, CAT]);
    eq(opens(posted), [BOB, CAT], 'no second conversation is opened');
    assert.ok(stripEntry(BOB).classList.contains('active'));
    assert.strictEqual(viewOf(win, BOB), view);
  });

  test('every chat event and every users event reaches every open chat; a chat shows what is its own', () => {
    const {win} = makePage();
    send(win, usersEvent());
    click(win, row(win, BOB));
    click(win, row(win, CAT));
    const loading = peer => !viewOf(win, peer).querySelector('.uc-blank').hidden;
    eq([loading(BOB), loading(CAT)], [true, true]);
    send(win, opened(BOB, 7, [message(101, BOB, 'hello Ann')]));
    eq([loading(BOB), loading(CAT)], [false, true]);
    send(win, opened(CAT, 8, []));
    eq([loading(BOB), loading(CAT)], [false, false]);
    send(win, chatEvent('message', {message: message(102, BOB, 'are you there?')}));
    eq(listed(win, BOB), ['hello Ann', 'are you there?']);
    eq(listed(win, CAT), []);
    // Bob leaves and Cat comes: each header follows its own user.
    const status = peer => viewOf(win, peer).querySelector('.uc-status').textContent;
    eq([status(BOB), status(CAT)], ['Online', 'Offline']);
    send(
      win,
      usersEvent({users: [user(ANN, true, true), user(BOB, false), user(CAT, true)]}),
    );
    eq([status(BOB), status(CAT)], ['Offline', 'Online']);
    eq(contentTabTitles(win), [BOB, CAT], 'the chats stay open');
  });

  test('desktop: a chat hears when another tab or the fold hides it and when it is back on show', () => {
    const {win, posted} = makePage();
    const doc = win.document;
    send(win, usersEvent());
    click(win, row(win, BOB));
    // On show, the view reads what comes: the row counts nothing.
    send(win, opened(BOB, 7, [message(101, BOB, 'one')]));
    eq(marksRead(posted), [101]);
    assert.strictEqual(unread(win, BOB), null);
    // Cat's chat takes the pane.
    click(win, row(win, CAT));
    send(win, chatEvent('message', {message: message(102, BOB, 'two')}));
    eq(marksRead(posted), [101], 'a hidden chat reads nothing');
    assert.strictEqual(unread(win, BOB), '1');
    // Back on show it reads the message; the daemon's read mark has
    // the count asked for again.
    click(win, row(win, BOB));
    eq(marksRead(posted), [101, 102]);
    const asked = ofType(posted, 'userChatList').length;
    send(win, chatEvent('read', {read: {user: ANN, message: 102}}));
    assert.strictEqual(ofType(posted, 'userChatList').length, asked + 1);
    send(win, {
      type: 'userChatConversations',
      conversations: [{conversation: 7, peer: BOB, unread: 0, last: null}],
    });
    assert.strictEqual(unread(win, BOB), null);
    // The content pane folded away hides the chat too.
    click(win, el(win, 'content-pane-hide'));
    assert.ok(doc.body.classList.contains('content-pane-folded'));
    send(win, chatEvent('message', {message: message(103, BOB, 'three')}));
    eq(marksRead(posted), [101, 102]);
    assert.strictEqual(unread(win, BOB), '1');
    click(win, el(win, 'content-pane-show'));
    eq(marksRead(posted), [101, 102, 103]);
    // A message that comes while the chat is on show is read at once
    // and adds nothing to the row.
    send(win, chatEvent('message', {message: message(104, BOB, 'four')}));
    eq(marksRead(posted), [101, 102, 103, 104]);
    assert.strictEqual(unread(win, BOB), '1');
  });

  test('phone: a chat is hidden while the chat with the agent is on screen', () => {
    const {win, posted} = makePage({desktop: false});
    send(win, usersEvent());
    const agentChat = win._testApi.getActiveTabId();
    // The Users subpanel is in the drawer of the task info, which
    // covers the page: a tap on a row closes it, and the chat shows.
    const drawer = el(win, 'meta-panel');
    click(win, el(win, 'meta-drawer-btn'));
    assert.ok(drawer.classList.contains('open'));
    click(win, row(win, BOB));
    assert.ok(!drawer.classList.contains('open'));
    assert.strictEqual(win._testApi.getActiveTabId(), chatTab(win, BOB).id);
    send(win, opened(BOB, 7, [message(101, BOB, 'one')]));
    eq(marksRead(posted), [101]);
    win._testApi.switchToTab(agentChat);
    send(win, chatEvent('message', {message: message(102, BOB, 'two')}));
    eq(marksRead(posted), [101]);
    assert.strictEqual(unread(win, BOB), '1');
    click(win, row(win, BOB));
    assert.strictEqual(win._testApi.getActiveTabId(), chatTab(win, BOB).id);
    eq(marksRead(posted), [101, 102]);
    eq(opens(posted), [BOB]);
  });

  test('after a reconnect every chat opens its conversation again and the users and counts are asked for again', () => {
    const {win, posted} = makePage();
    send(win, usersEvent());
    click(win, row(win, BOB));
    click(win, row(win, CAT));
    send(win, opened(BOB, 7, [message(101, BOB, 'one')]));
    eq(opens(posted), [BOB, CAT]);
    reconnect(win);
    eq(opens(posted), [BOB, CAT, BOB, CAT]);
    assert.strictEqual(ofType(posted, 'getUsers').length, 2);
    assert.strictEqual(ofType(posted, 'userChatList').length, 1);
    send(win, usersEvent());
    assert.strictEqual(ofType(posted, 'userChatList').length, 2);
    // What the chat had loaded stays on screen until the answer.
    eq(listed(win, BOB), ['one']);
    eq(contentTabTitles(win), [BOB, CAT]);
  });

  test('closing the tab disposes of its chat; the next click opens a new one', () => {
    const {win, posted} = makePage();
    const doc = win.document;
    const unreachable = {
      type: 'userChatError',
      peer: BOB,
      code: 'unavailable',
      text: 'The tunnel server cannot be reached.',
    };
    const tryAgain = () => doc.querySelector('.uc-view button[data-act="reopen"]');
    send(win, usersEvent());
    click(win, row(win, BOB));
    // The open failed: the view's "Try again" opens once more.
    send(win, unreachable);
    click(win, tryAgain());
    eq(opens(posted), [BOB, BOB]);
    send(win, unreachable);
    const button = tryAgain();
    const view = viewOf(win, BOB);
    click(
      win,
      doc.querySelector(
        '.chat-tab[data-tab-id="' + chatTab(win, BOB).id + '"] .chat-tab-close',
      ),
    );
    eq(contentTabTitles(win), []);
    assert.ok(!doc.contains(view), 'the view left the page');
    // The view no longer listens: its button is dead.
    click(win, button);
    eq(opens(posted), [BOB, BOB]);
    // Events of the chats find no view, and the rows still count.
    send(win, opened(BOB, 7, [message(101, BOB, 'one')]));
    send(win, chatEvent('message', {message: message(102, BOB, 'two')}));
    assert.strictEqual(unread(win, BOB), '1');
    click(win, row(win, BOB));
    eq(opens(posted), [BOB, BOB, BOB]);
    assert.notStrictEqual(viewOf(win, BOB), view);
  });

  test('a browser that signs in as another user loses the chats and the unread counts of the first', () => {
    const {win, posted} = makePage();
    const asked = () => ofType(posted, 'userChatList').length;
    send(win, usersEvent());
    send(win, {
      type: 'userChatConversations',
      conversations: [{conversation: 8, peer: CAT, unread: 7, last: null}],
    });
    assert.strictEqual(unread(win, CAT), '7');
    click(win, row(win, BOB));
    eq(contentTabTitles(win), [BOB]);
    // The same browser, now Cat's: Ann's chat with Bob is not hers to read.
    send(win, usersEvent({me: CAT, isOwner: false}));
    eq(contentTabTitles(win), []);
    assert.strictEqual(win.document.querySelector('.uc-view'), null);
    assert.strictEqual(rowFacts(row(win, CAT)).you, '(you)');
    // Nor are Ann's unread messages Cat's: hers are asked for.
    eq([unread(win, ANN), unread(win, BOB), unread(win, CAT)], [null, null, null]);
    assert.strictEqual(unreadTotal(win), null);
    assert.strictEqual(asked(), 2);
    // Cat's own chat with Bob is a new one, made for her.
    click(win, row(win, BOB));
    eq(opens(posted), [BOB, BOB]);
    send(win, opened(BOB, 9, [message(301, CAT, 'hello from Cat', 9)]));
    assert.ok(
      viewOf(win, BOB).querySelector('.uc-main .uc-row').classList.contains('uc-own'),
    );
  });

  test('without the chat view script a click on a user does nothing', () => {
    const {win, posted} = makePage({chatView: false});
    assert.strictEqual(win.UserChatView, undefined);
    send(win, usersEvent());
    assert.strictEqual(rowFacts(row(win, BOB)).canChat, true);
    click(win, row(win, BOB));
    eq(contentTabTitles(win), []);
    eq(opens(posted), []);
    // The rows still count what comes.
    send(win, chatEvent('message', {message: message(101, BOB, 'one')}));
    assert.strictEqual(unread(win, BOB), '1');
  });

  test('a prompt and an answer name who sent them, shown while several users have signed in', () => {
    const {win, posted} = makePage({css: true});
    const tabId = readyTabId(posted);
    const output = el(win, 'output');
    send(win, {type: 'task_events', events: [], task: 'the task', tabId});
    send(win, {type: 'status', running: true, tabId});
    send(win, {type: 'prompt', text: 'the task', user: BOB, tabId});
    // A message typed into the running task, by somebody else.
    send(win, {
      type: 'prompt',
      steer: true,
      text: 'and its tests',
      user: CAT,
      promptIds: ['p1'],
      tabId,
    });
    // One that names nobody: an older daemon's, or a local page's.
    send(win, {type: 'prompt', steer: true, text: 'be quick', promptIds: ['p2'], tabId});
    // The agent's question, answered by a third user.
    send(win, {
      type: 'tool_call',
      name: 'ask_user_question',
      extras: {question: 'Which branch?'},
      callId: 41,
      tabId,
    });
    send(win, {
      type: 'tool_result',
      tool_name: 'ask_user_question',
      content: 'main',
      user: ANN,
      tabId,
    });
    const labels = () => Array.from(output.querySelectorAll('.prompt-user'));
    eq(
      labels().map(l => [l.parentElement.className.split(' ')[0], l.textContent]),
      [
        ['prompt-h', BOB],
        ['task-panel-h', CAT],
        ['task-panel-h', ANN],
      ],
    );
    assert.ok(labels()[2].closest('.tc-question-answer'), 'on the Response');
    // After the title, before the folded panel's preview of the text.
    const header = output.querySelector('.ev.prompt .prompt-h');
    eq(
      Array.from(header.childNodes).map(n => n.textContent),
      ['Prompt', BOB, 'the task'],
    );
    assert.ok(labels()[0].nextElementSibling.classList.contains('collapse-preview'));
    const displays = () => labels().map(l => win.getComputedStyle(l).display);
    eq(displays(), ['none', 'none', 'none'], 'a lone user is told nothing new');
    send(win, usersEvent({chat: false}));
    eq(displays(), ['block', 'block', 'block']);
    send(win, usersEvent({users: [user(ANN, true, true)]}));
    eq(displays(), ['none', 'none', 'none']);
  });

  test("a question or the end of a task brings its chat in front of the user who started it, not of another user", () => {
    // The chat of a running task is left for a new chat, where this
    // page's user (Ann) sends a task and touches nothing more; then
    // the first task asks a question, or ends.  `settings` are those
    // of the first task, when the page was told any.
    function chatOnShowAfter(settings, news, me = ANN) {
      const {win, posted} = makePage();
      send(win, usersEvent({me}));
      const first = readyTabId(posted);
      send(win, {type: 'task_events', events: [], task: 'first task', tabId: first});
      send(win, {type: 'status', running: true, tabId: first});
      if (settings) send(win, {type: 'task_settings', settings, tabId: first});
      click(win, el(win, 'new-chat-btn'));
      el(win, 'task-input').value = 'second task';
      click(win, el(win, 'send-btn'));
      assert.ok(!el(win, 'output').textContent.includes('first task'), 'the new chat is on show');
      send(win, Object.assign({tabId: first}, news));
      return el(win, 'output').textContent.includes('first task') ? 'first' : 'second';
    }
    const question = {type: 'askUser', question: 'Which branch?', questionId: 'q1'};
    const end = {type: 'task_done'};
    for (const news of [question, end]) {
      const what = news.type + ' of ';
      eq(chatOnShowAfter({task_id: 5, user: BOB}, news), 'second', what + "Bob's task");
      eq(chatOnShowAfter({task_id: 5, user: ANN}, news), 'first', what + "Ann's own task");
      eq(chatOnShowAfter({task_id: 5}, news), 'first', what + 'a task that names no user');
      eq(chatOnShowAfter(null, news), 'first', what + 'a task the page has no settings of');
      eq(
        chatOnShowAfter({task_id: 5, user: BOB}, news, ''),
        'first',
        what + "Bob's task, on a page that does not know its user",
      );
    }
  });

  test('a saved page names nobody: neither the prompts on screen nor the stored ones keep their user', () => {
    const {win, posted} = makePage();
    const tabId = readyTabId(posted);
    send(win, usersEvent());
    send(win, {type: 'clear', chat_id: 'chat-abc', tabId});
    send(win, {type: 'setTaskText', text: 'live task', tabId});
    send(win, {
      type: 'task_settings',
      settings: {task_id: 'task-live', chat_id: 'chat-abc', user: BOB},
      tabId,
      taskId: 'task-live',
    });
    send(win, {type: 'status', running: true, tabId});
    send(win, {type: 'prompt', text: 'live task', user: BOB, tabId});
    send(win, {
      type: 'prompt',
      steer: true,
      text: 'live message',
      user: CAT,
      promptIds: ['p1'],
      tabId,
    });
    click(win, el(win, 'share-btn'));
    const request = ofType(posted, 'shareChatTasks').pop();
    send(win, {
      type: 'share_tasks',
      tabId: request.tabId,
      chatId: request.chatId,
      truncated: false,
      tasks: [
        {
          task: 'stored task',
          task_id: 'task-done',
          events: [
            {type: 'prompt', text: 'stored task', user: CAT},
            {
              type: 'prompt',
              steer: true,
              text: 'stored message',
              user: BOB,
              promptIds: ['p0'],
            },
            {type: 'result', text: 'done', success: true},
          ],
          metrics: null,
        },
        {task: 'live task', task_id: 'task-live', events: []},
      ],
    });
    const html = ofType(posted, 'shareChat').pop().html;
    for (const text of ['stored task', 'stored message', 'live task', 'live message'])
      assert.ok(html.includes(text), text + ' is on the saved page');
    for (const name of [BOB, CAT, 'prompt-user'])
      assert.ok(!html.includes(name), name + ' is not');
    // The page on screen still names them.
    assert.strictEqual(el(win, 'output').querySelectorAll('.prompt-user').length, 2);
  });

  report('usersPanel');
}

main();

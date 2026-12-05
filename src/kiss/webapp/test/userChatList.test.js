// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// E2E tests for the message list of the user chat's view
// (media/userChat.js): what the row of a message shows (who wrote it
// and when, its text, its link previews, its reactions, its thread,
// the state of an unsent message, the buttons of its bar), which
// messages share a name and what lines stand between them, which rows
// are laid out again when something changes, the keys that work on a
// row, the top of the list and the page before it, how a list follows
// its end, and "Mark unread".  The real modules run in a jsdom page
// (userChat_helpers.js), driven through UserChatView.create, the
// view's `event`, `shown`, `hidden` and `dispose`, and the DOM.
//
// jsdom lays nothing out.  Where a test is about scrolling, the list
// gets its sizes from `sizeList`; jsdom keeps whatever scrollTop an
// element is given, so a list that is at its end has the height of
// its content there.

const assert = require('assert');
const {
  ME,
  PEER,
  CONVERSATION,
  T0,
  makePage,
  openChat,
  check,
  flush,
  advance,
  layout,
  resize,
  dispatch,
  setDocumentHidden,
  message,
  opened,
  chatEvent,
  history,
  press,
  key,
  type,
  take,
  rows,
  texts,
  rowOf,
  button,
  serveFile,
} = require('./userChat_helpers');

const MINUTE = 60000;
const DAY = 24 * 60 * MINUTE;

/** The command that tells the daemon how far the user has read. */
function readUpTo(id) {
  return {type: 'userChatRead', conversation: CONVERSATION, message: id};
}

/** The command that asks for a page: the messages before `before`. */
function pageBefore(before, thread) {
  return {
    type: 'userChatHistory',
    conversation: CONVERSATION,
    before,
    thread: thread || 0,
  };
}

/**
 * A chat that shows `messages` (in the order of their ids), all of
 * them read, with the commands of its opening taken.
 */
function chatWith(page, messages, fields) {
  const last = messages[messages.length - 1];
  const read = {[ME]: last ? last.id : 0};
  const chat = openChat(page, Object.assign({messages, read}, fields));
  take(chat);
  return chat;
}

/** A reply to the message of id `root`. */
function reply(id, root, fields) {
  return message(id, Object.assign({thread: root}, fields));
}

/**
 * Open the thread of `root`, a message of the main list, and answer
 * as the daemon does: the root, then `replies`.  The view reports
 * the replies as read; that command is taken here.
 */
function openThread(chat, root, replies, fields) {
  press(chat.page, button(rowOf(chat, root.id), 'thread'));
  const messages = [root].concat(replies);
  chat.view.event(history(Object.assign({thread: root.id, messages}, fields)));
  check(chat.page);
  take(chat);
}

/** What stands over the first message of a pane. */
function topOf(chat, pane) {
  return chat[pane || 'main'].list.firstElementChild;
}

/**
 * What a pane's list shows under its top line, top to bottom: a line
 * between the messages as `-- label --`, a message as `name: text`,
 * and as `…: text` one that goes under the name of the one before it.
 */
function outline(chat, pane) {
  const list = chat[pane || 'main'].list;
  return Array.from(list.children)
    .filter(node => node !== topOf(chat, pane))
    .map(node => {
      if (node.classList.contains('uc-divider')) {
        return '-- ' + node.textContent + ' --';
      }
      const name = node.classList.contains('uc-grouped')
        ? '…'
        : node.querySelector('.uc-sender').textContent;
      return name + ': ' + node.querySelector('.uc-body').textContent;
    });
}

/** The buttons of a row's bar, in order: the act and the name of each. */
function bar(row) {
  return Array.from(
    row.querySelectorAll('.uc-bar button'),
    b => b.dataset.act + ': ' + b.getAttribute('aria-label'),
  );
}

/** The elements a part of a row holds: `part` is files, previews, ... */
function partOf(row, part) {
  return Array.from(row.querySelector('.uc-' + part).children);
}

/** The classes of an element, sorted. */
function classesOf(node) {
  return Array.from(node.classList).sort();
}

/** Which row of a pane the Tab key reaches: the tabindex of each row. */
function tabStops(chat, pane) {
  return rows(chat, pane).map(row => row.getAttribute('tabindex'));
}

/** The messages of the peer of ids `from` to `to`. */
function messagesFrom(from, to) {
  const list = [];
  for (let id = from; id <= to; id++) list.push(message(id));
  return list;
}

/**
 * Give a pane's list the sizes of a browser's layout: every row is
 * 100 pixels tall and 300 pixels of the list are on screen.  (The
 * harness's `layout` gives sizes that stay; this height grows with
 * the rows.)
 */
function sizeList(chat, pane) {
  const {scroll, list} = chat[pane];
  Object.defineProperty(scroll, 'scrollHeight', {
    get: () => 100 * list.querySelectorAll('.uc-row').length,
    configurable: true,
  });
  layout(scroll, {clientHeight: 300});
}

/**
 * A chat like `chatWith` whose main list has its sizes (`sizeList`)
 * before its messages come, so it is at its end when they are shown.
 */
function sizedChatWith(page, messages, fields) {
  const chat = openChat(page, {opened: false});
  const read = {[ME]: messages[messages.length - 1].id};
  sizeList(chat, 'main');
  chat.view.event(opened(Object.assign({messages, read}, fields)));
  check(page);
  take(chat);
  return chat;
}

/** The user scrolls a pane's list until `top` pixels are above the screen. */
function scrollTo(chat, pane, top) {
  const scroll = chat[pane].scroll;
  scroll.scrollTop = top;
  dispatch(chat.page, scroll, new chat.page.win.Event('scroll'));
}

/** A file that is shown as a card with a download button. */
function pdf(id) {
  return {
    id,
    name: 'plan.pdf',
    type: 'application/pdf',
    size: 1024,
    meta: {},
  };
}

// ---- A row ------------------------------------------------------------------

function testRowShowsWhoWroteWhatAndWhen() {
  const page = makePage();
  const F = page.win.UserChatFormat;
  const chat = chatWith(page, [
    message(1, {text: 'see *this*, @me'}),
    message(2, {sender: ME, text: 'ok'}),
  ]);
  const [theirs, mine] = rows(chat);
  const ts = message(1).ts;
  assert.strictEqual(theirs.getAttribute('role'), 'article');
  const avatar = theirs.querySelector('.uc-avatar');
  assert.strictEqual(avatar.textContent, 'K');
  assert.strictEqual(avatar.getAttribute('aria-hidden'), 'true');
  const sender = theirs.querySelector('.uc-sender');
  assert.strictEqual(sender.textContent, 'kim');
  assert.strictEqual(sender.title, PEER);
  const time = theirs.querySelector('time.uc-time');
  assert.strictEqual(time.textContent, F.time(ts));
  assert.strictEqual(time.title, F.stamp(ts));
  assert.strictEqual(time.getAttribute('datetime'), '2026-12-03T20:01:00.000Z');
  // A message under another one's name shows its time beside it instead.
  assert.strictEqual(
    theirs.querySelector('.uc-gutter-time').textContent,
    F.time(ts),
  );
  // The text is laid out as a message's, for the reader this page is of.
  const body = theirs.querySelector('.uc-body');
  assert.strictEqual(body.textContent, 'see this, @me');
  assert.strictEqual(body.querySelector('strong').textContent, 'this');
  assert.strictEqual(body.querySelector('.uc-mention-own').title, ME);
  assert.ok(!theirs.classList.contains('uc-own'));

  assert.ok(mine.classList.contains('uc-own'));
  assert.strictEqual(mine.querySelector('.uc-avatar').textContent, 'M');
  assert.strictEqual(mine.querySelector('.uc-sender').textContent, 'me');
  assert.strictEqual(mine.querySelector('.uc-sender').title, ME);
  assert.strictEqual(mine.querySelector('.uc-body').textContent, 'ok');
}

function testEditedMessageSaysSo() {
  const page = makePage();
  const F = page.win.UserChatFormat;
  const edited = T0 - MINUTE;
  const chat = chatWith(page, [
    message(1),
    message(2, {text: 'one\n\ntwo', edited}),
    message(3, {text: '```\nx = 1\n```', edited}),
    message(4, {text: '', files: [pdf(9)], edited}),
    message(5, {text: ' ', edited}),
  ]);
  const bodies = rows(chat).map(row => row.querySelector('.uc-body'));
  const marks = bodies.map(body => body.querySelector('.uc-edited'));
  assert.strictEqual(marks[0], null);

  // After the last words of the text, on their line.
  const [one, two] = bodies[1].querySelectorAll('p');
  assert.strictEqual(one.textContent, 'one');
  assert.strictEqual(two.textContent, 'two (edited)');
  assert.strictEqual(marks[1].parentNode, two);
  assert.strictEqual(marks[1].textContent, '(edited)');
  assert.strictEqual(marks[1].title, 'Edited ' + F.stamp(edited));

  // Under a text that ends in a block of code, not inside the code.
  const text = bodies[2].querySelector('.uc-text');
  assert.strictEqual(text.querySelector('pre').textContent, 'x = 1');
  assert.strictEqual(marks[2].parentNode, text);
  assert.strictEqual(text.lastElementChild, marks[2]);

  // Alone under a message that has only files.
  assert.deepStrictEqual(Array.from(bodies[3].childNodes), [marks[3]]);

  // A text of blanks shows nothing, but that it was edited.
  assert.strictEqual(bodies[4].textContent, ' (edited)');
}

function testDeletedMessageLeavesATombstone() {
  const page = makePage();
  const whole = message(2, {
    sender: ME,
    text: 'oops',
    edited: T0 - MINUTE,
    files: [pdf(9)],
    reactions: [{emoji: '🎉', users: [PEER]}],
    previews: [{url: 'https://example.org/', title: 'Example'}],
  });
  const chat = chatWith(page, [
    message(1, {text: '', deleted: T0 - MINUTE}),
    whole,
  ]);
  const [gone, row] = rows(chat);
  assert.ok(gone.classList.contains('uc-deleted'));
  assert.strictEqual(
    gone.querySelector('.uc-body .uc-tombstone').textContent,
    'This message was deleted.',
  );
  assert.deepStrictEqual(bar(gone), []);

  // A message that is deleted while it is shown keeps its row, its
  // sender and its time, and nothing else.
  assert.ok(!row.classList.contains('uc-deleted'));
  for (const part of ['files', 'previews', 'reactions', 'bar']) {
    assert.notStrictEqual(partOf(row, part).length, 0, part);
  }
  chat.view.event(
    chatEvent(
      'delete',
      message(2, {sender: ME, text: '', edited: T0 - MINUTE, deleted: T0}),
    ),
  );
  assert.deepStrictEqual(rows(chat), [gone, row]);
  assert.ok(row.classList.contains('uc-deleted'));
  assert.strictEqual(
    row.querySelector('.uc-body').textContent,
    'This message was deleted.',
  );
  for (const part of ['files', 'previews', 'reactions', 'state', 'bar']) {
    assert.deepStrictEqual(partOf(row, part), [], part);
  }
  assert.strictEqual(row.querySelector('.uc-sender').textContent, 'me');
  assert.strictEqual(
    row.querySelector('.uc-time').getAttribute('datetime'),
    '2026-12-03T20:02:00.000Z',
  );
}

// ---- Names and lines --------------------------------------------------------

function testMessagesOfOneSenderShareAName() {
  const page = makePage();
  const t = T0 - 30 * MINUTE;
  const mine = {sender: ME};
  const chat = chatWith(page, [
    message(1, {text: 'late', ts: Date.UTC(2026, 11, 2, 23, 59)}),
    // Two minutes later, on another day.
    message(2, {text: 'early', ts: Date.UTC(2026, 11, 3, 0, 1)}),
    message(3, {text: 'a', ts: t}),
    // A millisecond less than five minutes later, and exactly five.
    message(4, {text: 'b', ts: t + 5 * MINUTE - 1}),
    message(5, {text: 'c', ts: t + 10 * MINUTE - 1}),
    message(6, {text: 'd', ts: t + 11 * MINUTE, ...mine}),
    message(7, {text: 'e', ts: t + 12 * MINUTE, ...mine}),
    message(8, {text: '', ts: t + 13 * MINUTE, ...mine, deleted: T0}),
    message(9, {text: 'g', ts: t + 14 * MINUTE, ...mine}),
    message(10, {text: 'h', ts: t + 15 * MINUTE, ...mine}),
  ]);
  assert.deepStrictEqual(outline(chat), [
    '-- Yesterday --',
    'kim: late',
    '-- Today --',
    'kim: early',
    'kim: a',
    '…: b',
    'kim: c',
    'me: d',
    '…: e',
    'me: This message was deleted.',
    'me: g',
    '…: h',
  ]);

  // The message under a name that is deleted stands alone from then
  // on, and so does the one after it, whose row is not laid out again.
  const after = rowOf(chat, 7).querySelector('.uc-text');
  chat.view.event(
    chatEvent(
      'delete',
      message(6, {text: '', ts: t + 11 * MINUTE, ...mine, deleted: T0}),
    ),
  );
  assert.deepStrictEqual(outline(chat).slice(7, 9), [
    'me: This message was deleted.',
    'me: e',
  ]);
  assert.strictEqual(rowOf(chat, 7).querySelector('.uc-text'), after);
}

function testDateLinesStandBetweenTheDays() {
  const page = makePage();
  const F = page.win.UserChatFormat;
  const times = [T0 - 400 * DAY, T0 - 3 * DAY, T0 - DAY, T0 - DAY + MINUTE, T0];
  const chat = chatWith(
    page,
    times.map((ts, n) => message(n + 1, {ts})),
  );
  const lastYear = F.day(times[0], T0);
  const thisWeek = F.day(times[1], T0);
  assert.notStrictEqual(lastYear, thisWeek);
  assert.deepStrictEqual(outline(chat), [
    `-- ${lastYear} --`,
    'kim: message 1',
    `-- ${thisWeek} --`,
    'kim: message 2',
    '-- Yesterday --',
    'kim: message 3',
    '…: message 4',
    '-- Today --',
    'kim: message 5',
  ]);
  for (const line of chat.main.list.querySelectorAll('.uc-divider')) {
    assert.strictEqual(line.className, 'uc-divider');
    assert.strictEqual(line.getAttribute('role'), 'separator');
  }

  // Midnight passes with nothing coming in: the days are called what
  // they are now.
  advance(page, 4 * 60 * MINUTE);
  assert.deepStrictEqual(outline(chat).slice(4), [
    `-- ${F.day(times[2], page.now)} --`,
    'kim: message 3',
    '…: message 4',
    '-- Yesterday --',
    'kim: message 5',
  ]);
  assert.notStrictEqual(F.day(times[2], page.now), 'Yesterday');
  // The next message that comes in is today's, until the midnight
  // after this one.
  const latest = () => outline(chat).slice(-2);
  const now = (id, text) =>
    chatEvent('message', message(id, {ts: page.now - MINUTE, text}));
  chat.view.event(now(6, 'morning'));
  assert.deepStrictEqual(latest(), ['-- Today --', 'kim: morning']);
  advance(page, DAY);
  assert.deepStrictEqual(latest(), ['-- Yesterday --', 'kim: morning']);

  // A clock that is late for a midnight (the machine slept: the time
  // is moved here and no timer runs) is caught up with when the view
  // is shown again, and when the page is.
  chat.view.event(now(7, 'noon'));
  assert.deepStrictEqual(latest(), ['-- Today --', 'kim: noon']);
  page.now += DAY;
  chat.view.hidden();
  chat.view.shown();
  assert.deepStrictEqual(latest(), ['-- Yesterday --', 'kim: noon']);
  page.now += DAY;
  setDocumentHidden(page, true);
  setDocumentHidden(page, false);
  const noon = F.day(page.now - 2 * DAY, page.now);
  assert.deepStrictEqual(latest(), [`-- ${noon} --`, 'kim: noon']);
  assert.notStrictEqual(noon, 'Yesterday');
}

function testNewLineStandsOverTheFirstUnreadMessage() {
  // Where the user had read up to is in the answer to the open.
  const page = makePage();
  const messages = [message(1), message(2), message(3), message(4)];
  const chat = openChat(page, {messages, read: {[ME]: 2, [PEER]: 4}});
  // The message under the line shows its name, as the first of a group.
  assert.deepStrictEqual(outline(chat), [
    '-- Today --',
    'kim: message 1',
    '…: message 2',
    '-- New --',
    'kim: message 3',
    '…: message 4',
  ]);
  const line = chat.main.list.querySelector('.uc-new');
  assert.strictEqual(line.className, 'uc-divider uc-new');
  assert.strictEqual(line.getAttribute('role'), 'separator');

  // What the user wrote elsewhere is not new to the user.
  const own = openChat(makePage(), {
    messages: [message(1), message(2, {sender: ME}), message(3), message(4)],
    read: {[ME]: 1},
  });
  assert.deepStrictEqual(outline(own), [
    '-- Today --',
    'kim: message 1',
    'me: message 2',
    '-- New --',
    'kim: message 3',
    '…: message 4',
  ]);

  // Nothing is new when all of the peer's messages were read...
  const read = openChat(makePage(), {
    messages: [message(1), message(2), message(3, {sender: ME})],
    read: {[ME]: 2},
  });
  assert.strictEqual(read.main.list.querySelector('.uc-new'), null);
  // ...and all of them are when the user never read any.
  const never = openChat(makePage(), {messages});
  assert.deepStrictEqual(outline(never).slice(0, 3), [
    '-- Today --',
    '-- New --',
    'kim: message 1',
  ]);
}

function testThreadPaneCountsTheReplies() {
  const page = makePage();
  const root = message(10, {
    text: 'root',
    replies: 2,
    last_reply: message(12).ts,
  });
  const chat = chatWith(page, [message(9, {text: 'lonely'}), root]);
  press(page, button(rowOf(chat, 10), 'thread'));
  assert.deepStrictEqual(take(chat), [pageBefore(0, 10)]);
  // Until the replies are here the root stands over the place of theirs.
  assert.strictEqual(topOf(chat, 'thread').textContent, 'Loading the replies…');
  assert.deepStrictEqual(outline(chat, 'thread'), [
    '-- Today --',
    'kim: root',
    '-- 2 replies --',
  ]);
  chat.view.event(
    history({
      thread: 10,
      messages: [
        root,
        reply(11, 10, {text: 'first'}),
        reply(12, 10, {text: 'second'}),
      ],
    }),
  );
  // The thread has no line for where it starts: the root is its start.
  assert.strictEqual(topOf(chat, 'thread').textContent, '');
  // The first reply does not go under the root's name; the next one of
  // the same sender goes under the first's.
  assert.deepStrictEqual(outline(chat, 'thread'), [
    '-- Today --',
    'kim: root',
    '-- 2 replies --',
    'kim: first',
    '…: second',
  ]);
  const count = chat.thread.list.querySelectorAll('.uc-divider')[1];
  assert.strictEqual(count.className, 'uc-divider');
  assert.strictEqual(count.getAttribute('role'), 'separator');

  // A reply that comes in is counted when the event of its root,
  // which follows its own, says so.
  chat.view.event(
    chatEvent('message', reply(13, 10, {sender: ME, text: 'third'})),
  );
  chat.view.event(
    chatEvent('edit', Object.assign({}, root, {replies: 3, rev: 2})),
  );
  assert.deepStrictEqual(outline(chat, 'thread').slice(2), [
    '-- 3 replies --',
    'kim: first',
    '…: second',
    'me: third',
  ]);

  // A message without replies has no such line, until its first reply.
  const lonely = message(9, {text: 'lonely'});
  openThread(chat, lonely, []);
  assert.deepStrictEqual(outline(chat, 'thread'), [
    '-- Today --',
    'kim: lonely',
  ]);
  chat.view.event(chatEvent('message', reply(14, 9, {text: 'not any more'})));
  chat.view.event(
    chatEvent('edit', Object.assign({}, lonely, {replies: 1, rev: 2})),
  );
  assert.deepStrictEqual(outline(chat, 'thread'), [
    '-- Today --',
    'kim: lonely',
    '-- 1 reply --',
    'kim: not any more',
  ]);
}

// ---- What a row holds under its text ----------------------------------------

function testLinkPreviewsStandUnderTheMessage() {
  const page = makePage();
  const previews = [
    {
      url: 'https://example.org/a?b=1&c=2',
      title: 'A title',
      description: 'What it says',
      site: 'Example',
    },
    {url: 'HTTP://EXAMPLE.ORG/CAPS', title: '', description: '', site: ''},
    {url: 'ftp://example.org/a', title: 'A file', description: '', site: 'FTP'},
    {url: '', title: 'No address', description: 'Only words', site: ''},
  ];
  const chat = chatWith(page, [message(1, {previews}), message(2)]);
  const cards = partOf(rowOf(chat, 1), 'previews');
  // Each card: what its parts are and say (the peer's have no button).
  assert.deepStrictEqual(
    cards.map(card =>
      Array.from(
        card.children,
        part => part.className + ': ' + part.textContent,
      ),
    ),
    [
      [
        'uc-preview-site: Example',
        'uc-preview-title: A title',
        'uc-preview-text: What it says',
      ],
      // Without a title the address is the title.
      ['uc-preview-title: HTTP://EXAMPLE.ORG/CAPS'],
      ['uc-preview-site: FTP', 'uc-preview-title: A file'],
      ['uc-preview-title: No address', 'uc-preview-text: Only words'],
    ],
  );
  // The title opens the page in another tab, when it is a web page.
  const titles = cards.map(card => card.querySelector('.uc-preview-title'));
  assert.deepStrictEqual(
    titles.map(title => title.tagName),
    ['A', 'A', 'DIV', 'DIV'],
  );
  for (const n of [0, 1]) {
    assert.strictEqual(titles[n].getAttribute('href'), previews[n].url);
    assert.strictEqual(titles[n].getAttribute('target'), '_blank');
    assert.strictEqual(titles[n].getAttribute('rel'), 'noopener noreferrer');
  }
  assert.strictEqual(chat.main.list.querySelectorAll('[href]').length, 2);
  assert.deepStrictEqual(partOf(rowOf(chat, 2), 'previews'), []);
}

function testPreviewOfAHostileAddressIsNotALink() {
  const page = makePage();
  const markup = '<img src=x onerror=alert(1)>';
  const addresses = [
    'javascript:alert(1)',
    'JavaScript://example.org/%0Aalert(1)',
    'javascript:alert("https://example.org/")',
    'data:text/html,<script>alert(1)</script>',
    ' https://example.org/',
  ];
  const previews = addresses.map((url, n) => ({
    url,
    title: n ? 'Click ' + markup : '',
    description: markup,
    site: markup,
  }));
  const chat = chatWith(page, [message(1, {sender: ME, previews})]);
  const cards = partOf(rowOf(chat, 1), 'previews');
  assert.strictEqual(cards.length, 5);
  cards.forEach((card, n) => {
    const title = card.querySelector('.uc-preview-title');
    assert.strictEqual(title.tagName, 'DIV', addresses[n]);
    assert.strictEqual(title.textContent, n ? 'Click ' + markup : addresses[n]);
    assert.strictEqual(
      card.querySelector('.uc-preview-site').textContent,
      markup,
    );
    assert.strictEqual(
      card.querySelector('.uc-preview-text').textContent,
      markup,
    );
  });
  // Nothing of it is a link, a picture or a script of the page.
  assert.strictEqual(
    chat.main.list.querySelector('a, [href], img, script'),
    null,
  );
}

function testSenderCanRemoveAPreview() {
  const page = makePage();
  const previews = ['One', 'Two', 'Three'].map(title => ({
    url: 'https://example.org/' + title,
    title,
    description: '',
    site: '',
  }));
  const chat = chatWith(page, [
    message(1, {previews}),
    message(2, {sender: ME, previews}),
  ]);
  // Only the sender has the buttons, one a card.
  assert.strictEqual(button(rowOf(chat, 1), 'unpreview'), null);
  const mine = rowOf(chat, 2);
  const removes = partOf(mine, 'previews').map(card =>
    card.querySelector('button'),
  );
  for (const remove of removes) {
    assert.strictEqual(
      remove.getAttribute('aria-label'),
      'Remove this preview',
    );
    assert.strictEqual(remove.title, 'Remove this preview');
    assert.ok(remove.querySelector('svg'));
  }
  const titles = () =>
    partOf(mine, 'previews').map(
      card => card.querySelector('.uc-preview-title').textContent,
    );
  // The card goes at once, and the daemon is told which ones stay.
  press(page, removes[1]);
  assert.deepStrictEqual(titles(), ['One', 'Three']);
  assert.deepStrictEqual(take(chat), [
    {
      type: 'userChatEdit',
      conversation: CONVERSATION,
      message: 2,
      previews: [previews[0], previews[2]],
    },
  ]);
  // Then the first of the two that are left, then the last.  The text
  // of the message is as it was.
  press(page, button(mine, 'unpreview'));
  assert.deepStrictEqual(titles(), ['Three']);
  press(page, button(mine, 'unpreview'));
  assert.deepStrictEqual(titles(), []);
  assert.deepStrictEqual(
    take(chat).map(cmd => cmd.previews),
    [[previews[2]], []],
  );
  assert.deepStrictEqual(texts(chat), ['message 1', 'message 2']);
}

function testReactionsAreCountedAndNamed() {
  const page = makePage();
  const E = page.win.UserChatEmoji;
  // An emoji the table has no name for: a thumb of another skin.
  const toned = '👍🏽';
  assert.strictEqual(E.nameOf(toned), '');
  const reactions = [
    {emoji: '🎉', users: [PEER, ME]},
    {emoji: '👍', users: [PEER]},
    {emoji: toned, users: [ME]},
  ];
  const chat = chatWith(page, [message(1, {reactions}), message(2)]);
  const row = rowOf(chat, 1);
  const pills = partOf(row, 'reactions');
  const add = pills.pop();
  assert.deepStrictEqual(
    pills.map(pill => [
      pill.querySelector('.uc-reaction-emoji').textContent,
      pill.querySelector('.uc-reaction-count').textContent,
      pill.getAttribute('aria-pressed'),
      pill.title,
    ]),
    [
      ['🎉', '2', 'true', 'kim, me reacted with :tada:'],
      ['👍', '1', 'false', `kim reacted with :${E.nameOf('👍')}:`],
      [toned, '1', 'true', `me reacted with ${toned}`],
    ],
  );
  for (const pill of pills) {
    assert.strictEqual(pill.tagName, 'BUTTON');
    assert.strictEqual(pill.getAttribute('aria-label'), pill.title);
  }
  // After the pills, a button to add one.
  assert.ok(add.classList.contains('uc-reaction-add'));
  assert.strictEqual(add.getAttribute('aria-label'), 'Add a reaction');
  assert.strictEqual(add.title, 'Add a reaction');
  assert.ok(add.querySelector('svg'));

  // None of it for a message nobody reacted to, or no longer.
  assert.deepStrictEqual(partOf(rowOf(chat, 2), 'reactions'), []);
  chat.view.event(chatEvent('react', message(1)));
  assert.deepStrictEqual(partOf(row, 'reactions'), []);
}

function testThreadIsSummedUpUnderItsRoot() {
  const page = makePage();
  const F = page.win.UserChatFormat;
  const early = T0 - 5 * MINUTE;
  const late = T0 - 2 * MINUTE;
  const one = message(1, {replies: 1, last_reply: early});
  const chat = chatWith(page, [
    one,
    message(2, {replies: 3, last_reply: late}),
    message(3),
    // The thread of a deleted message is still there.
    message(4, {text: '', deleted: T0, replies: 2, last_reply: late}),
  ]);
  const summary = id => {
    const link = rowOf(chat, id).querySelector('.uc-summary button');
    return link && Array.from(link.childNodes, node => node.textContent);
  };
  assert.notStrictEqual(F.time(early), F.time(late));
  assert.deepStrictEqual(summary(1), [
    '1 reply',
    'Last reply ' + F.time(early),
  ]);
  assert.deepStrictEqual(summary(2), [
    '3 replies',
    'Last reply ' + F.time(late),
  ]);
  assert.strictEqual(summary(3), null);
  assert.deepStrictEqual(summary(4), [
    '2 replies',
    'Last reply ' + F.time(late),
  ]);

  // The summary opens the thread, where the root does not show it again.
  press(page, rowOf(chat, 1).querySelector('.uc-summary button'));
  assert.deepStrictEqual(take(chat), [pageBefore(0, 1)]);
  assert.strictEqual(chat.thread.el.hidden, false);
  chat.view.event(
    history({thread: 1, messages: [one, reply(5, 1, {ts: early})]}),
  );
  for (const row of rows(chat, 'thread')) {
    assert.deepStrictEqual(partOf(row, 'summary'), []);
  }
  // A reply comes in, and after it the event of its root: it is
  // counted, and it is the last one now.
  const two = {replies: 2, last_reply: late, rev: 2};
  chat.view.event(chatEvent('message', reply(6, 1, {ts: late})));
  chat.view.event(chatEvent('edit', Object.assign({}, one, two)));
  assert.deepStrictEqual(summary(1), [
    '2 replies',
    'Last reply ' + F.time(late),
  ]);
  assert.deepStrictEqual(partOf(rowOf(chat, 1, 'thread'), 'summary'), []);
}

function testSummaryNamesTheDayOfALastReplyBeforeToday() {
  const page = makePage();
  const F = page.win.UserChatFormat;
  const [old, eve, today] = [T0 - 3 * DAY, T0 - DAY, T0 - MINUTE];
  const root = message(3, {replies: 1, last_reply: today});
  const chat = chatWith(page, [
    message(1, {ts: old - MINUTE, replies: 1, last_reply: old}),
    message(2, {ts: eve - MINUTE, replies: 2, last_reply: eve}),
    root,
  ]);
  const last = id => rowOf(chat, id).querySelector('.uc-thread-last');
  const said = () => [1, 2, 3].map(id => last(id).textContent);
  // The day is called what the date lines of the list call it.
  assert.deepStrictEqual(said(), [
    `Last reply ${F.day(old, T0)} at ${F.time(old)}`,
    'Last reply Yesterday at ' + F.time(eve),
    'Last reply ' + F.time(today),
  ]);
  // The date and the time in full are there for the pointer.
  assert.deepStrictEqual(
    [1, 2, 3].map(id => last(id).title),
    [old, eve, today].map(F.stamp),
  );
  // A message comes in the same day: no summary is made again.
  const made = [1, 2, 3].map(last);
  chat.view.event(chatEvent('message', message(4)));
  assert.deepStrictEqual([1, 2, 3].map(last), made);

  // Midnight passes with nothing coming in: each day is called what
  // it is now, in the thread that is open too, and the focus stays on
  // the summary it is on.
  openThread(chat, root, [reply(9, 3, {ts: today})]);
  assert.strictEqual(outline(chat, 'thread')[0], '-- Today --');
  last(3).parentNode.focus();
  advance(page, 4 * 60 * MINUTE);
  assert.deepStrictEqual(said(), [
    `Last reply ${F.day(old, page.now)} at ${F.time(old)}`,
    `Last reply ${F.day(eve, page.now)} at ${F.time(eve)}`,
    'Last reply Yesterday at ' + F.time(today),
  ]);
  assert.notStrictEqual(F.day(eve, page.now), 'Yesterday');
  assert.strictEqual(outline(chat, 'thread')[0], '-- Yesterday --');
  assert.strictEqual(page.doc.activeElement, last(3).parentNode);

  // A clock that is late for the next midnight, and the main list is
  // laid out alone before the view is shown again: the thread is
  // caught up with too.
  page.now += DAY;
  press(page, button(rowOf(chat, 2), 'unread'));
  chat.view.hidden();
  chat.view.shown();
  const day = F.day(root.ts, page.now);
  assert.strictEqual(outline(chat, 'thread')[0], `-- ${day} --`);
}

function testUnsentMessageShowsItsState() {
  const page = makePage();
  const chat = chatWith(page, [message(59, {sender: ME})]);
  type(page, chat.main.input, 'hello');
  key(page, chat.main.input, 'Enter');
  const send = take(chat).pop();
  assert.strictEqual(send.type, 'userChatSend');
  // It goes under the name of the user's message of a minute before.
  const unsent = rows(chat)[1];
  assert.deepStrictEqual(classesOf(unsent), [
    'uc-grouped',
    'uc-own',
    'uc-row',
    'uc-unsent',
  ]);
  assert.strictEqual(unsent.querySelector('.uc-body').textContent, 'hello');
  assert.deepStrictEqual(
    partOf(unsent, 'state').map(
      node => node.className + ': ' + node.textContent,
    ),
    ['uc-sending: Sending…'],
  );
  assert.deepStrictEqual(bar(unsent), []);

  // The daemon could not send it: why, and what can be done about it.
  chat.view.event({
    type: 'userChatError',
    text: 'The chat server cannot be reached.',
    code: 'unavailable',
    conversation: CONVERSATION,
    clientId: send.clientId,
  });
  assert.strictEqual(rows(chat)[1], unsent);
  assert.deepStrictEqual(classesOf(unsent), [
    'uc-failed',
    'uc-grouped',
    'uc-own',
    'uc-row',
    'uc-unsent',
  ]);
  const [why, again, drop] = partOf(unsent, 'state');
  assert.strictEqual(
    why.textContent,
    'Not sent. The chat server cannot be reached.',
  );
  assert.strictEqual(why.getAttribute('role'), 'alert');
  assert.strictEqual(
    again.tagName + ': ' + again.textContent,
    'BUTTON: Try again',
  );
  assert.strictEqual(drop.tagName + ': ' + drop.textContent, 'BUTTON: Delete');
  assert.strictEqual(partOf(unsent, 'state').length, 3);
  assert.strictEqual(unsent.querySelector('.uc-body').textContent, 'hello');
  assert.deepStrictEqual(bar(unsent), []);

  // "Delete" takes its row out of the list.  The Tab key stopped at
  // that row: now it stops at the newest message that is left.
  drop.focus();
  assert.deepStrictEqual(tabStops(chat), ['-1', '0']);
  press(page, drop);
  assert.strictEqual(unsent.isConnected, false);
  assert.deepStrictEqual(texts(chat), ['message 59']);
  assert.deepStrictEqual(tabStops(chat), ['0']);
  assert.strictEqual(page.doc.activeElement, chat.main.input);
  assert.deepStrictEqual(take(chat), []);
  // The user went to no row of the list: Tab stops at the next
  // message that comes in.
  chat.view.event(chatEvent('message', message(60)));
  assert.deepStrictEqual(tabStops(chat), ['-1', '0']);
}

function testBarHasTheButtonsOfItsMessage() {
  const page = makePage();
  const root = message(1, {text: 'theirs', replies: 2, last_reply: T0});
  const chat = chatWith(page, [
    root,
    message(2, {sender: ME, text: 'mine'}),
    message(3, {text: '', files: [pdf(31)]}),
    message(4, {sender: ME, text: '', files: [pdf(32)]}),
    message(5, {text: '', deleted: T0}),
  ]);
  const react = 'pick: Add a reaction';
  const thread = 'thread: Reply in thread';
  const words = ['quote: Quote in a reply', 'copy: Copy the text'];
  const unread = 'unread: Mark unread from here';
  const own = ['edit: Edit', 'delete: Delete'];
  // The last button opens a menu of those after the first ones, which
  // a narrow view does not show: a bar that has none of them has no
  // such button.
  const more = 'more: More actions';
  assert.deepStrictEqual(rows(chat).map(bar), [
    [react, thread, ...words, unread, more],
    [react, thread, ...words, unread, ...own, more],
    // Without text there is nothing to quote or to copy.
    [react, thread, unread, more],
    [react, thread, unread, ...own, more],
    [],
  ]);
  const toolbar = rowOf(chat, 1).querySelector('.uc-bar');
  assert.strictEqual(toolbar.getAttribute('role'), 'toolbar');
  assert.strictEqual(toolbar.getAttribute('aria-label'), 'Message actions');
  // The bar stands in a rail of its row.  The stylesheet moves the
  // bar of a row at the list's upper edge down that rail instead of
  // letting the list cut it off, which only a browser shows: nothing
  // is laid out here.
  assert.strictEqual(toolbar.parentNode.className, 'uc-rail');
  assert.strictEqual(toolbar.parentNode.parentNode, rowOf(chat, 1));

  // In the thread pane there is no thread to open and no place to
  // mark as unread.
  openThread(chat, root, [
    reply(6, 1, {sender: ME, text: 'mine too'}),
    reply(7, 1, {text: '', files: [pdf(33)]}),
  ]);
  assert.deepStrictEqual(rows(chat, 'thread').map(bar), [
    [react, ...words, more],
    [react, ...words, ...own, more],
    [react],
  ]);
  // Every button is drawn, and named for the pointer too.
  const buttons = chat.view.el.querySelectorAll('.uc-bar button');
  assert.strictEqual(buttons.length, 35);
  for (const b of buttons) {
    assert.strictEqual(b.title, b.getAttribute('aria-label'));
    assert.ok(b.querySelector('svg'));
  }
}

function testHostileNamesStayText() {
  const page = makePage();
  const markup = '<img src=x onerror=alert(1)>';
  const address = markup + '@evil.org';
  const chat = chatWith(page, [
    message(1, {
      sender: address,
      text: 'hi',
      reactions: [{emoji: markup, users: [address, ME]}],
    }),
  ]);
  const row = rowOf(chat, 1);
  assert.strictEqual(row.querySelector('.uc-sender').textContent, markup);
  assert.strictEqual(row.querySelector('.uc-sender').title, address);
  assert.strictEqual(row.querySelector('.uc-avatar').textContent, '<');
  const pill = partOf(row, 'reactions')[0];
  assert.strictEqual(
    pill.querySelector('.uc-reaction-emoji').textContent,
    markup,
  );
  assert.strictEqual(pill.title, `${markup}, me reacted with ${markup}`);
  assert.strictEqual(chat.view.el.querySelector('img, script'), null);
}

// ---- Rows that stay as they are ---------------------------------------------

async function testRowIsLaidOutAgainOnlyWhenItsMessageChanged() {
  // A browser that cannot tell when a picture comes on screen fetches
  // it as soon as its message is shown.
  const page = makePage({observer: false});
  const files = [
    {id: 31, name: 'cat.png', type: 'image/png', size: 3, meta: {w: 4, h: 3}},
    {id: 32, name: 'song.mp3', type: 'audio/mpeg', size: 3, meta: {}},
  ];
  const chat = chatWith(page, [message(1), message(2, {files})]);
  const [first, second] = rows(chat);
  await serveFile(chat, 31, 'PNG');
  press(page, second.querySelector('.uc-player'));
  await serveFile(chat, 32, 'MP3');
  take(chat);
  const held = () => [
    first.querySelector('.uc-text'),
    second.querySelector('.uc-image img'),
    second.querySelector('audio'),
  ];
  const kept = held();
  assert.ok(kept.every(Boolean));
  const text = second.querySelector('.uc-text');
  const save = second.querySelector('.uc-file-save');
  save.focus();

  // A reaction comes in.  The row of its message is laid out again,
  // but the picture and the player in it are the elements they were:
  // nothing is fetched or started again, and the row above is as it was.
  chat.view.event(
    chatEvent(
      'react',
      message(2, {files, reactions: [{emoji: '🎉', users: [PEER]}]}),
    ),
  );
  assert.deepStrictEqual(rows(chat), [first, second]);
  assert.strictEqual(partOf(second, 'reactions').length, 2);
  assert.notStrictEqual(second.querySelector('.uc-text'), text);
  assert.deepStrictEqual(held(), kept);
  assert.strictEqual(page.doc.activeElement, save);
  assert.deepStrictEqual(take(chat), []);

  // A message comes in below: the rows above it are not touched.
  chat.view.event(chatEvent('message', message(3)));
  assert.deepStrictEqual(rows(chat).slice(0, 2), [first, second]);
  assert.deepStrictEqual(held(), kept);
  assert.strictEqual(page.doc.activeElement, save);
}

function testFocusStaysOnTheControlItWasOn() {
  const page = makePage();
  const text = 'see https://example.org/';
  const party = {emoji: '🎉', users: [PEER]};
  const thumb = {emoji: '👍', users: [ME]};
  const preview = {url: 'https://example.org/', title: 'Example'};
  const chat = chatWith(page, [
    message(1, {text, reactions: [party]}),
    message(2, {sender: ME, previews: [preview]}),
  ]);
  const row = rowOf(chat, 1);
  const active = () => page.doc.activeElement;
  // The reactions of the first message change: its row is laid out again.
  const react = reactions =>
    chat.view.event(chatEvent('react', message(1, {text, reactions})));

  // A button of the bar is made again: the new one has the focus.
  const copy = button(row, 'copy');
  copy.focus();
  react([party, thumb]);
  assert.notStrictEqual(button(row, 'copy'), copy);
  assert.strictEqual(active(), button(row, 'copy'));

  // A reaction: the pill of the same emoji, and the row itself once
  // that reaction is gone.
  partOf(row, 'reactions')[1].focus();
  react([party, {emoji: '👍', users: [ME, PEER]}]);
  assert.strictEqual(active(), partOf(row, 'reactions')[1]);
  assert.strictEqual(active().title, 'me, kim reacted with :+1:');
  react([party]);
  assert.strictEqual(active(), row);
  react([]);
  assert.strictEqual(active(), row);

  // A link of the text is made again too: the row has the focus.
  row.querySelector('.uc-body a').focus();
  react([party]);
  assert.strictEqual(active(), row);

  // The button that removes the only preview goes with it.
  const mine = rowOf(chat, 2);
  const remove = button(mine, 'unpreview');
  remove.focus();
  press(page, remove);
  assert.deepStrictEqual(partOf(mine, 'previews'), []);
  assert.strictEqual(active(), mine);

  // A focus that is not in the row is left where it is.
  chat.main.input.focus();
  react([]);
  assert.strictEqual(active(), chat.main.input);
}

function testRowKeepsTheFocusWhenTheLineOverItGoes() {
  const page = makePage();
  const root = message(1, {replies: 1, last_reply: message(2).ts});
  const chat = chatWith(page, [root]);
  openThread(chat, root, [reply(2, 1, {text: 'only'})]);
  const row = rowOf(chat, 2, 'thread');
  row.focus();
  // The only reply is deleted: with the event of the root the line
  // that counted it goes, and the row under it is not taken out of
  // the list for that.
  chat.view.event(
    chatEvent('delete', reply(2, 1, {text: '', deleted: T0, rev: 2})),
  );
  chat.view.event(chatEvent('edit', message(1, {rev: 3})));
  assert.deepStrictEqual(outline(chat, 'thread'), [
    '-- Today --',
    'kim: message 1',
    'kim: This message was deleted.',
  ]);
  assert.strictEqual(page.doc.activeElement, row);
}

function testFocusGoesOnWhenItsRowLeavesTheList() {
  const page = makePage();
  const root = message(12, {replies: 2, last_reply: message(22).ts});
  const chat = chatWith(page, [message(11), root], {more: true});
  const read = {[ME]: 22};
  const active = () => page.doc.activeElement;
  // The connection is back: the daemon brings the newest page again.
  const reload = messages => {
    chat.view.reconnect();
    chat.view.event(opened({messages, read}));
  };
  // An earlier page is loaded, and the user goes into a row of it.
  press(page, button(topOf(chat), 'older'));
  chat.view.event(history({before: 11, messages: [message(10)], read}));
  button(rowOf(chat, 10), 'copy').focus();
  // The reload does not bring that page: the focus goes on to the row
  // the Tab key reaches, the newest one, and not to the page.
  reload([message(11), root]);
  assert.deepStrictEqual(texts(chat), ['message 11', 'message 12']);
  assert.strictEqual(active(), rowOf(chat, 12));
  assert.deepStrictEqual(tabStops(chat), ['-1', '0']);

  // A row of the thread keeps the focus while the main list loses one...
  openThread(chat, root, [reply(21, 12), reply(22, 12)]);
  rowOf(chat, 21, 'thread').focus();
  reload([root]);
  assert.strictEqual(active(), rowOf(chat, 21, 'thread'));
  // ...and gives it to the thread's own Tab stop when it goes itself.
  const replies = messages =>
    chat.view.event(history({thread: 12, messages, read}));
  replies([root, reply(22, 12)]);
  assert.strictEqual(active(), rowOf(chat, 22, 'thread'));

  // The machine signed in elsewhere, where the chat with the peer is
  // another conversation, without a message yet.  Nothing of the old
  // one is shown, its thread is closed, and with no row left in the
  // list the focus goes to the text box.
  rowOf(chat, 12).focus();
  chat.view.reconnect();
  chat.view.event(opened({conversation: 8, read}));
  assert.deepStrictEqual(texts(chat), []);
  assert.strictEqual(chat.thread.el.hidden, true);
  assert.strictEqual(active(), chat.main.input);
}

// ---- Keys on a row ----------------------------------------------------------

function testOneRowOfAPaneIsInTheTabOrder() {
  const page = makePage();
  const root = message(2, {replies: 2, last_reply: message(5).ts});
  const chat = chatWith(page, [message(1), root, message(3)]);
  // The newest message, whatever comes in, until the user goes to
  // another one.
  assert.deepStrictEqual(tabStops(chat), ['-1', '-1', '0']);
  chat.view.event(chatEvent('message', message(6)));
  assert.deepStrictEqual(tabStops(chat), ['-1', '-1', '-1', '0']);
  rowOf(chat, 1).focus();
  assert.deepStrictEqual(tabStops(chat), ['0', '-1', '-1', '-1']);
  // It is still that one when the user comes back from elsewhere,
  // whatever came in meanwhile.
  chat.main.input.focus();
  chat.view.event(chatEvent('message', message(7)));
  assert.deepStrictEqual(tabStops(chat), ['0', '-1', '-1', '-1', '-1']);
  // The focus on a control inside a row counts for its row.
  button(rowOf(chat, 3), 'copy').focus();
  assert.deepStrictEqual(tabStops(chat), ['-1', '-1', '0', '-1', '-1']);

  // The thread pane has a stop of its own: its newest reply.
  openThread(chat, root, [reply(4, 2), reply(5, 2)]);
  assert.deepStrictEqual(tabStops(chat, 'thread'), ['-1', '-1', '0']);
  rowOf(chat, 2, 'thread').focus();
  assert.deepStrictEqual(tabStops(chat, 'thread'), ['0', '-1', '-1']);
  assert.deepStrictEqual(tabStops(chat), ['-1', '-1', '0', '-1', '-1']);
  // Another thread in the pane: its newest message again.
  openThread(chat, message(3), []);
  assert.deepStrictEqual(tabStops(chat, 'thread'), ['0']);
}

function testArrowKeysMoveAmongTheRowsOfAPane() {
  const page = makePage();
  const root = message(2, {replies: 2, last_reply: message(5).ts});
  const chat = chatWith(page, [message(1), root, message(3)]);
  openThread(chat, root, [reply(4, 2), reply(5, 2)]);
  let passed = 0;
  page.doc.addEventListener('keydown', () => passed++);
  // Press a key on the row that has the focus: where the focus is then.
  const move = name => {
    const ev = key(page, page.doc.activeElement, name);
    assert.strictEqual(ev.defaultPrevented, true, name);
    return page.doc.activeElement;
  };
  const [first, second, third] = rows(chat);
  second.focus();
  assert.strictEqual(move('ArrowDown'), third);
  // At an end of the list the focus stays where it is.
  assert.strictEqual(move('ArrowDown'), third);
  assert.strictEqual(move('ArrowUp'), second);
  assert.strictEqual(move('Home'), first);
  assert.strictEqual(move('ArrowUp'), first);
  assert.strictEqual(move('End'), third);
  // The row the keys went to is the one Tab comes back to.
  assert.deepStrictEqual(tabStops(chat), ['-1', '-1', '0']);

  // In the thread pane they move among the rows of that pane.
  const replies = rows(chat, 'thread');
  replies[1].focus();
  assert.strictEqual(move('End'), replies[2]);
  assert.strictEqual(move('Home'), replies[0]);
  assert.strictEqual(move('ArrowDown'), replies[1]);
  // The keys were the list's: none went on to the page.
  assert.strictEqual(passed, 0);
}

/** What the keys do on a row; with `caps` the letters come as capitals. */
async function keysPressTheButtonsOfTheBar(caps) {
  const page = makePage();
  const F = page.win.UserChatFormat;
  const chat = chatWith(page, [
    message(1, {text: 'theirs'}),
    message(2, {sender: ME, text: 'mine'}),
  ]);
  const el = chat.view.el;
  const [theirs, mine] = rows(chat);
  // Press a key on a row, which takes it.
  const hit = (row, name) => {
    const typed = caps && name.length === 1 ? name.toUpperCase() : name;
    row.focus();
    assert.strictEqual(key(page, row, typed).defaultPrevented, true, typed);
  };

  // r: the emoji to react with are offered.
  hit(theirs, 'r');
  assert.ok(el.querySelector('.uc-picker'));
  key(page, page.doc.activeElement, 'Escape');
  assert.strictEqual(el.querySelector('.uc-picker'), null);

  // q: the text is quoted in the composer.
  hit(theirs, 'q');
  assert.strictEqual(chat.main.input.value, F.quote('theirs'));
  assert.strictEqual(page.doc.activeElement, chat.main.input);
  type(page, chat.main.input, '');

  // c: the text is copied.
  hit(theirs, 'c');
  await flush();
  assert.deepStrictEqual(page.copied, ['theirs']);

  // u: unread from here.
  hit(theirs, 'u');
  assert.deepStrictEqual(take(chat), [readUpTo(0)]);

  // e: the user's own message is edited in the composer.
  hit(mine, 'e');
  assert.ok(mine.classList.contains('uc-editing'));
  assert.strictEqual(chat.main.input.value, 'mine');
  key(page, chat.main.input, 'Escape');
  assert.ok(!mine.classList.contains('uc-editing'));

  // Delete and Backspace: the user is asked before it is deleted.
  for (const name of ['Delete', 'Backspace']) {
    hit(mine, name);
    assert.strictEqual(
      el.querySelector('.uc-dialog-title').textContent,
      'Delete this message?',
    );
    key(page, page.doc.activeElement, 'Escape');
    assert.strictEqual(el.querySelector('.uc-dialog'), null);
  }

  // t: the thread of the message is opened.
  hit(theirs, 't');
  assert.strictEqual(chat.thread.el.hidden, false);
  assert.deepStrictEqual(take(chat), [pageBefore(0, 1)]);
  assert.strictEqual(page.doc.activeElement, chat.thread.input);
}

async function testLettersPressTheButtonsOfTheBar() {
  await keysPressTheButtonsOfTheBar(false);
  // Caps Lock is on: a letter does the same as a capital.
  await keysPressTheButtonsOfTheBar(true);
}

function testKeysThatAreNotForTheRow() {
  const page = makePage();
  const chat = chatWith(page, [
    message(1, {text: 'theirs'}),
    message(2, {text: '', files: [pdf(31)]}),
    message(3, {sender: ME, text: '', deleted: T0}),
  ]);
  const el = chat.view.el;
  const [theirs, wordless, gone] = rows(chat);
  let passed = 0;
  page.doc.addEventListener('keydown', () => passed++);
  // Press a key on `target`: it goes on to the page, and nothing comes
  // of it in the view.
  const ignored = (target, name, init) => {
    const what = `${name} ${JSON.stringify(init || {})}`;
    const before = passed;
    target.focus();
    assert.strictEqual(
      key(page, target, name, init).defaultPrevented,
      false,
      what,
    );
    assert.strictEqual(passed, before + 1, what);
    assert.strictEqual(page.doc.activeElement, target, what);
    assert.strictEqual(el.querySelector('.uc-picker, .uc-dialog'), null, what);
    assert.strictEqual(el.querySelector('.uc-editing, .uc-new'), null, what);
    assert.strictEqual(chat.main.input.value, '', what);
    assert.deepStrictEqual(page.copied, [], what);
    assert.deepStrictEqual(take(chat), [], what);
  };

  // With Ctrl, ⌘ or Alt held the keys are the browser's.
  ignored(theirs, 'r', {ctrlKey: true});
  ignored(theirs, 'c', {metaKey: true});
  ignored(theirs, 'u', {altKey: true});
  ignored(theirs, 'ArrowDown', {altKey: true});
  ignored(theirs, 'End', {ctrlKey: true});
  // A message of the peer is not the user's to edit or to delete.
  for (const name of ['e', 'E', 'Delete', 'Backspace']) ignored(theirs, name);
  // Without text there is nothing to quote or to copy.
  for (const name of ['q', 'c']) ignored(wordless, name);
  // Nothing can be done with a deleted message.
  for (const name of ['r', 't', 'q', 'c', 'u', 'e', 'Delete']) {
    ignored(gone, name);
  }
  // Other keys mean nothing on a row.
  for (const name of ['x', 'X', 'Enter', ' ', 'Escape']) ignored(theirs, name);
  // A key on a button of a row is the button's, not the row's.
  for (const name of ['c', 'ArrowDown']) ignored(button(theirs, 'copy'), name);
  assert.strictEqual(chat.thread.el.hidden, true);

  // In the thread pane there is no thread to open and nothing to mark.
  openThread(chat, message(1, {text: 'theirs'}), [reply(4, 1)]);
  for (const name of ['t', 'u']) ignored(rowOf(chat, 4, 'thread'), name);
}

// ---- The top of a list ------------------------------------------------------

function testStartOfTheConversationIsNamed() {
  const start = 'This is the start of your conversation with kim@y.org.';
  const chat = chatWith(makePage(), [message(1)]);
  assert.strictEqual(topOf(chat).textContent, start);
  assert.strictEqual(button(chat.main.list, 'older'), null);
  assert.strictEqual(topOf(chat).nextElementSibling.textContent, 'Today');

  // Also when nothing was written yet: no row, and no row to tab to.
  const empty = chatWith(makePage(), []);
  assert.strictEqual(empty.main.list.textContent, start);
  assert.deepStrictEqual(rows(empty), []);
}

function testButtonLoadsEarlierMessages() {
  const page = makePage();
  const chat = chatWith(page, [message(11), message(12)], {more: true});
  const older = button(topOf(chat), 'older');
  assert.strictEqual(topOf(chat).textContent, 'Load earlier messages');
  // The button is not made again while messages come in: it keeps the
  // focus.
  older.focus();
  chat.view.event(chatEvent('message', message(13)));
  assert.deepStrictEqual(take(chat), [readUpTo(13)]);
  assert.strictEqual(button(topOf(chat), 'older'), older);
  assert.strictEqual(page.doc.activeElement, older);

  // Pressed, it asks for the page before the first message held.  The
  // button goes, and the focus with it to that first message.
  press(page, older);
  assert.deepStrictEqual(take(chat), [pageBefore(11)]);
  assert.strictEqual(topOf(chat).textContent, 'Loading earlier messages…');
  assert.strictEqual(button(chat.main.list, 'older'), null);
  assert.strictEqual(page.doc.activeElement, rowOf(chat, 11));

  // The daemon cannot bring the page: the button is back, to ask again.
  chat.view.event({
    type: 'userChatError',
    text: 'The chat server cannot be reached.',
    code: 'unavailable',
    conversation: CONVERSATION,
    command: 'userChatHistory',
    thread: 0,
    before: 11,
  });
  press(page, button(topOf(chat), 'older'));
  assert.deepStrictEqual(take(chat), [pageBefore(11)]);

  // The page is put over what is shown.  There is more before it: the
  // button is back, and asks for the page before this one.
  const read = {[ME]: 13};
  chat.view.event(
    history({
      before: 11,
      messages: [message(9), message(10)],
      more: true,
      read,
    }),
  );
  assert.deepStrictEqual(texts(chat), [
    'message 9',
    'message 10',
    'message 11',
    'message 12',
    'message 13',
  ]);
  assert.strictEqual(page.doc.activeElement, rowOf(chat, 11));
  press(page, button(topOf(chat), 'older'));
  assert.deepStrictEqual(take(chat), [pageBefore(9)]);
  assert.strictEqual(page.doc.activeElement, rowOf(chat, 9));

  // The page that says there is no more ends at the start.
  chat.view.event(history({before: 9, messages: [message(8)], read}));
  assert.strictEqual(texts(chat)[0], 'message 8');
  assert.strictEqual(
    topOf(chat).textContent,
    'This is the start of your conversation with kim@y.org.',
  );
  assert.deepStrictEqual(tabStops(chat), ['-1', '0', '-1', '-1', '-1', '-1']);
  assert.deepStrictEqual(take(chat), []);
}

function testNothingIsAskedBeforeAPageWithoutMessages() {
  // The daemon says there is more but brought nothing: there is no
  // message to ask the page before.
  const page = makePage();
  const chat = chatWith(page, [], {more: true});
  const older = button(topOf(chat), 'older');
  older.focus();
  press(page, older);
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(button(topOf(chat), 'older'), older);
  assert.strictEqual(page.doc.activeElement, older);
}

function testScrollingToTheTopLoadsEarlierMessages() {
  const page = makePage();
  const chat = sizedChatWith(page, messagesFrom(11, 20), {more: true});
  const scroll = chat.main.scroll;
  chat.main.input.focus();
  // What else scrolls inside the view is not the list: the text box,
  // at the top of what it holds, asks for nothing.
  dispatch(page, chat.main.input, new page.win.Event('scroll'));
  assert.deepStrictEqual(take(chat), []);
  // Not yet 40 pixels from the top.
  scrollTo(chat, 'main', 40);
  assert.deepStrictEqual(take(chat), []);
  scrollTo(chat, 'main', 39);
  assert.deepStrictEqual(take(chat), [pageBefore(11)]);
  assert.strictEqual(topOf(chat).textContent, 'Loading earlier messages…');
  // The focus stays where the user has it.
  assert.strictEqual(page.doc.activeElement, chat.main.input);
  // While the page is on its way it is not asked for again.
  scrollTo(chat, 'main', 0);
  assert.deepStrictEqual(take(chat), []);

  // The page comes in over the messages, ten rows of 100 pixels: the
  // list is moved by as much, so what was on screen still is.
  chat.view.event(
    history({before: 11, messages: messagesFrom(1, 10), read: {[ME]: 20}}),
  );
  assert.strictEqual(texts(chat).length, 20);
  assert.strictEqual(scroll.scrollTop, 1000);
  // There is no earlier page now: the top of the list asks for nothing.
  scrollTo(chat, 'main', 0);
  assert.deepStrictEqual(take(chat), []);

  // A list that is at its end when the page comes stays at its end.
  const short = sizedChatWith(makePage(), messagesFrom(11, 12), {more: true});
  press(short.page, button(topOf(short), 'older'));
  short.view.event(
    history({before: 11, messages: messagesFrom(1, 10), read: {[ME]: 12}}),
  );
  assert.strictEqual(short.main.scroll.scrollHeight, 1200);
  assert.strictEqual(short.main.scroll.scrollTop, 1200);
}

function testEarlierRepliesAreLoadedInTheThread() {
  const page = makePage();
  const root = message(1, {replies: 4, last_reply: message(5).ts});
  const chat = chatWith(page, [root]);
  openThread(chat, root, [reply(4, 1), reply(5, 1)], {more: true});
  // The page before the first reply held: the root, which is always
  // there, does not count.
  const older = button(topOf(chat, 'thread'), 'older');
  assert.strictEqual(older.textContent, 'Load earlier messages');
  press(page, older);
  assert.deepStrictEqual(take(chat), [pageBefore(4, 1)]);
  assert.strictEqual(
    topOf(chat, 'thread').textContent,
    'Loading earlier messages…',
  );
  assert.strictEqual(page.doc.activeElement, rowOf(chat, 1, 'thread'));
  // The main list is not the one that loads.
  assert.strictEqual(button(chat.main.list, 'older'), null);
  assert.notStrictEqual(topOf(chat).textContent, 'Loading earlier messages…');

  chat.view.event(
    history({
      thread: 1,
      before: 4,
      messages: [reply(2, 1), reply(3, 1)],
      read: {[ME]: 5},
    }),
  );
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(outline(chat, 'thread'), [
    '-- Today --',
    'kim: message 1',
    '-- 4 replies --',
    'kim: message 2',
    '…: message 3',
    '…: message 4',
    '…: message 5',
  ]);
  assert.strictEqual(topOf(chat, 'thread').textContent, '');
}

// ---- The end of a list ------------------------------------------------------

function testListsAreNamedAndStartAtTheirEnd() {
  const chat = chatWith(makePage(), [message(1)]);
  const names = {main: 'Messages with kim@y.org', thread: 'Replies'};
  for (const pane of ['main', 'thread']) {
    const {list, scroll, jump} = chat[pane];
    assert.strictEqual(list.getAttribute('role'), 'log');
    assert.strictEqual(list.getAttribute('aria-live'), 'polite');
    assert.strictEqual(list.getAttribute('aria-label'), names[pane]);
    assert.strictEqual(list.parentNode, scroll);
    // Nothing new to go to yet.
    assert.strictEqual(jump.tagName, 'BUTTON');
    assert.strictEqual(jump.hidden, true);
    assert.ok(jump.querySelector('svg'));
  }
}

function testListFollowsItsEnd() {
  const page = makePage();
  const chat = sizedChatWith(page, messagesFrom(1, 10));
  const {scroll, jump, input} = chat.main;
  assert.strictEqual(scroll.scrollTop, 1000);
  // At its end the list goes on to each message that comes in, and
  // the daemon is told that it was read.
  chat.view.event(chatEvent('message', message(11)));
  assert.strictEqual(scroll.scrollTop, 1100);
  assert.strictEqual(jump.hidden, true);
  assert.deepStrictEqual(take(chat), [readUpTo(11)]);

  // Scrolled up, it stays where the user reads and says what came in.
  scrollTo(chat, 'main', 300);
  assert.strictEqual(jump.hidden, true);
  chat.view.event(chatEvent('message', message(12)));
  assert.strictEqual(scroll.scrollTop, 300);
  assert.strictEqual(jump.hidden, false);
  assert.strictEqual(jump.textContent, '1 new message');
  assert.strictEqual(newLineOver(chat), 'm12');
  chat.view.event(chatEvent('message', message(13)));
  assert.strictEqual(jump.textContent, '2 new messages');
  // What the user wrote on another page is not news.
  chat.view.event(chatEvent('message', message(14, {sender: ME})));
  assert.strictEqual(jump.textContent, '2 new messages');
  assert.strictEqual(scroll.scrollTop, 300);
  // None of it counts as read.
  assert.deepStrictEqual(take(chat), []);

  // The button goes to the end: all is read, and the user can answer.
  press(page, jump);
  assert.strictEqual(scroll.scrollTop, 1400);
  assert.strictEqual(jump.hidden, true);
  assert.strictEqual(page.doc.activeElement, input);
  assert.deepStrictEqual(take(chat), [readUpTo(14)]);

  // Scrolling back by hand does the same, once the end is less than
  // 40 pixels away.
  scrollTo(chat, 'main', 300);
  chat.view.event(chatEvent('message', message(15)));
  assert.strictEqual(jump.textContent, '1 new message');
  scrollTo(chat, 'main', 1500 - 300 - 40);
  assert.strictEqual(jump.hidden, false);
  assert.deepStrictEqual(take(chat), []);
  scrollTo(chat, 'main', 1500 - 300 - 39);
  assert.strictEqual(jump.hidden, true);
  assert.deepStrictEqual(take(chat), [readUpTo(15)]);
  chat.view.event(chatEvent('message', message(16)));
  assert.strictEqual(scroll.scrollTop, 1600);

  // What the user sends is shown at the end, wherever the list was.
  scrollTo(chat, 'main', 300);
  type(page, input, 'on my way');
  key(page, input, 'Enter');
  assert.strictEqual(texts(chat).pop(), 'on my way');
  assert.strictEqual(scroll.scrollTop, 1700);
  assert.strictEqual(jump.hidden, true);
}

async function testListStaysAtItsEndWhenItsBoxChangesSize() {
  const page = makePage();
  const root = message(1, {replies: 5, last_reply: message(6).ts});
  const chat = sizedChatWith(page, [root].concat(messagesFrom(7, 15)));
  openThread(
    chat,
    root,
    [2, 3, 4, 5, 6].map(id => reply(id, 1)),
  );
  sizeList(chat, 'thread');
  const [main, thread] = [chat.main.scroll, chat.thread.scroll];
  // The box of a list loses 100 of its 300 pixels (the draft grows,
  // files are attached, a keyboard opens) while a browser has the
  // list `top` pixels down: where the list is afterwards.
  const shrunk = (scroll, top) => {
    scroll.scrollTop = top;
    layout(scroll, {clientHeight: 200});
    resize(page, scroll);
    return scroll.scrollTop;
  };
  // Both lists are at their end, which a browser has 700 and 300
  // pixels down.  The one whose box changed is put at its end again.
  thread.scrollTop = 300;
  assert.strictEqual(shrunk(main, 700), 1000);
  assert.strictEqual(thread.scrollTop, 300);
  assert.strictEqual(shrunk(thread, 300), 600);
  // A list the user scrolled up stays where the user reads.
  scrollTo(chat, 'main', 300);
  assert.strictEqual(shrunk(main, 300), 300);

  // The boxes are watched, not the lists in them: one that grows at
  // its end (a snippet is opened) is not moved.  A view whose tab was
  // closed watches nothing any more.
  const [watcher] = page.resizers;
  assert.strictEqual(page.resizers.length, 1);
  assert.deepStrictEqual(Array.from(watcher.observed), [main, thread]);
  chat.view.dispose();
  assert.strictEqual(watcher.disconnected, true);

  // A browser without ResizeObserver: the list follows what comes in.
  const old = sizedChatWith(makePage({resizer: false}), messagesFrom(1, 10));
  old.view.event(chatEvent('message', message(11)));
  assert.strictEqual(old.main.scroll.scrollTop, 1100);
  old.view.dispose();

  // A picture takes its room when it has loaded and a film when it
  // has told its size, and the list grows under the user's eyes.  A
  // list at its end is put there again, one the user scrolled up
  // stays where the user reads.
  const files = [
    {id: 8, name: 'cat.png', type: 'image/png', size: 3, meta: {}},
    {id: 9, name: 'film.webm', type: 'video/webm', size: 3, meta: {}},
  ];
  const shown = sizedChatWith(
    makePage({observer: false}),
    [message(1, {files})].concat(messagesFrom(2, 10)),
  );
  press(shown.page, button(rowOf(shown, 1), 'play'));
  await serveFile(shown, 8, [1, 2, 3]);
  await serveFile(shown, 9, [1, 2, 3]);
  const sized = (tag, type, top) => {
    shown.main.scroll.scrollTop = top;
    const node = rowOf(shown, 1).querySelector(tag);
    dispatch(shown.page, node, new shown.page.win.Event(type));
    return shown.main.scroll.scrollTop;
  };
  assert.strictEqual(sized('img', 'load', 700), 1000);
  assert.strictEqual(sized('video', 'loadedmetadata', 700), 1000);
  scrollTo(shown, 'main', 300);
  assert.strictEqual(sized('img', 'load', 300), 300);
  assert.strictEqual(sized('video', 'loadedmetadata', 300), 300);
  shown.view.dispose();
}

function testThreadPaneHasAnEndOfItsOwn() {
  const page = makePage();
  const root = message(1, {replies: 5, last_reply: message(6).ts});
  const chat = chatWith(page, [root]);
  openThread(
    chat,
    root,
    [2, 3, 4, 5, 6].map(id => reply(id, 1)),
  );
  sizeList(chat, 'thread');
  const {scroll, jump, input} = chat.thread;
  // The user reads up in the thread while a reply comes in.
  scrollTo(chat, 'thread', 100);
  chat.view.event(chatEvent('message', reply(7, 1)));
  assert.strictEqual(scroll.scrollTop, 100);
  assert.strictEqual(jump.hidden, false);
  assert.strictEqual(jump.textContent, '1 new message');
  assert.strictEqual(chat.main.jump.hidden, true);
  // The line over what is new is the main list's alone.
  assert.strictEqual(chat.view.el.querySelector('.uc-new'), null);

  // The view's tab goes to the background, where a browser gives a
  // list no size, and comes back: the thread is where it was.
  chat.view.hidden();
  scroll.scrollTop = 0;
  chat.view.shown();
  assert.strictEqual(scroll.scrollTop, 100);
  assert.strictEqual(jump.hidden, false);

  // Its button goes to the end of the thread, and to its composer.
  press(page, jump);
  assert.strictEqual(scroll.scrollTop, 700);
  assert.strictEqual(jump.hidden, true);
  assert.strictEqual(page.doc.activeElement, input);
}

function testListIsWhereItWasWhenTheViewIsShownAgain() {
  const page = makePage();
  const chat = sizedChatWith(page, messagesFrom(11, 20), {more: true});
  const {scroll, jump} = chat.main;
  scrollTo(chat, 'main', 300);
  layout(chat.main.input, {scrollHeight: 90});
  // In the background the list has no size: it reads as scrolled to
  // its top, which means nothing, and no earlier page is asked for.
  chat.view.hidden();
  scrollTo(chat, 'main', 0);
  chat.view.event(chatEvent('message', message(21)));
  assert.deepStrictEqual(take(chat), []);
  chat.view.shown();
  assert.strictEqual(scroll.scrollTop, 300);
  // The text box is as tall as its text again.
  assert.strictEqual(chat.main.input.style.height, '90px');
  assert.strictEqual(jump.hidden, false);
  assert.strictEqual(jump.textContent, '1 new message');
  assert.deepStrictEqual(take(chat), []);

  // A list that was at its end is at its end again, past what came in
  // meanwhile, which is read now.
  press(page, jump);
  assert.deepStrictEqual(take(chat), [readUpTo(21)]);
  chat.view.hidden();
  chat.view.event(chatEvent('message', message(22)));
  chat.view.event(chatEvent('message', message(23)));
  assert.deepStrictEqual(take(chat), []);
  scroll.scrollTop = 0;
  chat.view.shown();
  assert.strictEqual(scroll.scrollTop, 1300);
  assert.strictEqual(jump.hidden, true);
  assert.deepStrictEqual(take(chat), [readUpTo(23)]);

  // A view whose tab was closed moves nothing any more.
  chat.view.dispose();
  scroll.scrollTop = 0;
  chat.view.shown();
  assert.strictEqual(scroll.scrollTop, 0);
  assert.deepStrictEqual(take(chat), []);
}

// ---- Unread -----------------------------------------------------------------

/** The key of the message that the one "New" line of a chat stands over. */
function newLineOver(chat) {
  const lines = chat.main.list.querySelectorAll('.uc-new');
  assert.strictEqual(lines.length, 1);
  return lines[0].nextElementSibling.dataset.key;
}

function testMarkUnreadFromAMessage() {
  const page = makePage();
  const chat = chatWith(page, [
    message(1),
    message(2),
    message(3),
    message(4, {sender: ME}),
  ]);
  // The daemon is told that the user has read up to the message before.
  press(page, button(rowOf(chat, 3), 'unread'));
  assert.deepStrictEqual(take(chat), [readUpTo(2)]);
  assert.deepStrictEqual(outline(chat), [
    '-- Today --',
    'kim: message 1',
    '…: message 2',
    '-- New --',
    'kim: message 3',
    'me: message 4',
  ]);
  const said = chat.view.el.querySelector('.uc-say');
  assert.strictEqual(said.textContent, 'Marked as unread from here.');
  assert.strictEqual(said.getAttribute('role'), 'status');

  // From now on nothing is reported as read, though the list is at
  // its end and the page on screen...
  chat.view.event(chatEvent('message', message(5)));
  scrollTo(chat, 'main', 0);
  setDocumentHidden(page, true);
  setDocumentHidden(page, false);
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(newLineOver(chat), 'm3');
  // ...until the user has left the chat and come back to it.
  chat.view.hidden();
  chat.view.shown();
  assert.deepStrictEqual(take(chat), [readUpTo(5)]);

  // The line moves to another message, the user's own too.
  press(page, button(rowOf(chat, 4), 'unread'));
  assert.deepStrictEqual(take(chat), [readUpTo(3)]);
  assert.strictEqual(newLineOver(chat), 'm4');
  // From the first message on nothing is read.
  press(page, button(rowOf(chat, 1), 'unread'));
  assert.deepStrictEqual(take(chat), [readUpTo(0)]);
  assert.strictEqual(newLineOver(chat), 'm1');

  // The first message shown is not the first there is: read up to
  // just before it.
  const later = chatWith(makePage(), [message(11), message(12)], {more: true});
  press(later.page, button(rowOf(later, 11), 'unread'));
  assert.deepStrictEqual(take(later), [readUpTo(10)]);
  assert.strictEqual(newLineOver(later), 'm11');
}

function testNewLineMovesToWhatComesInOnceTheOldOneWasRead() {
  const page = makePage();
  const chat = openChat(page, {messages: messagesFrom(1, 4), read: {[ME]: 2}});
  // The view is on screen, at its end: all of it is read now.
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatOpen', peer: PEER},
    readUpTo(4),
  ]);
  assert.strictEqual(newLineOver(chat), 'm3');
  // While the user looks on, what comes in is read at once: the line
  // stays where the user started to read.
  chat.view.event(chatEvent('message', message(5)));
  assert.deepStrictEqual(take(chat), [readUpTo(5)]);
  assert.strictEqual(newLineOver(chat), 'm3');

  // The user goes to another tab of the browser, the focus on a row.
  const row = rowOf(chat, 4);
  row.focus();
  setDocumentHidden(page, true);
  // What the user writes elsewhere meanwhile is not new...
  chat.view.event(chatEvent('message', message(6, {sender: ME})));
  assert.strictEqual(newLineOver(chat), 'm3');
  // ...the first message of the peer is, and those after it are under
  // the same line.
  chat.view.event(chatEvent('message', message(7)));
  assert.strictEqual(newLineOver(chat), 'm7');
  chat.view.event(chatEvent('message', message(8)));
  assert.strictEqual(newLineOver(chat), 'm7');
  assert.deepStrictEqual(take(chat), []);
  // The rows the line went past were not taken out of the list: the
  // focus is where it was.
  assert.strictEqual(page.doc.activeElement, row);
  // Back on the page all of it is read, under the line it came in at.
  setDocumentHidden(page, false);
  assert.deepStrictEqual(take(chat), [readUpTo(8)]);
  assert.strictEqual(newLineOver(chat), 'm7');

  // A chat without a line gets one over the first message of the peer
  // that comes in while its tab is in the background.
  const read = chatWith(makePage(), messagesFrom(1, 2));
  read.view.hidden();
  read.view.event(chatEvent('message', message(3, {sender: ME})));
  assert.strictEqual(read.main.list.querySelector('.uc-new'), null);
  read.view.event(chatEvent('message', message(4)));
  read.view.event(chatEvent('message', message(5)));
  assert.strictEqual(newLineOver(read), 'm4');
}

(async () => {
  testRowShowsWhoWroteWhatAndWhen();
  testEditedMessageSaysSo();
  testDeletedMessageLeavesATombstone();
  testMessagesOfOneSenderShareAName();
  testDateLinesStandBetweenTheDays();
  testNewLineStandsOverTheFirstUnreadMessage();
  testThreadPaneCountsTheReplies();
  testLinkPreviewsStandUnderTheMessage();
  testPreviewOfAHostileAddressIsNotALink();
  testSenderCanRemoveAPreview();
  testReactionsAreCountedAndNamed();
  testThreadIsSummedUpUnderItsRoot();
  testSummaryNamesTheDayOfALastReplyBeforeToday();
  testUnsentMessageShowsItsState();
  testBarHasTheButtonsOfItsMessage();
  testHostileNamesStayText();
  await testRowIsLaidOutAgainOnlyWhenItsMessageChanged();
  testFocusStaysOnTheControlItWasOn();
  testRowKeepsTheFocusWhenTheLineOverItGoes();
  testFocusGoesOnWhenItsRowLeavesTheList();
  testOneRowOfAPaneIsInTheTabOrder();
  testArrowKeysMoveAmongTheRowsOfAPane();
  await testLettersPressTheButtonsOfTheBar();
  testKeysThatAreNotForTheRow();
  testStartOfTheConversationIsNamed();
  testButtonLoadsEarlierMessages();
  testNothingIsAskedBeforeAPageWithoutMessages();
  testScrollingToTheTopLoadsEarlierMessages();
  testEarlierRepliesAreLoadedInTheThread();
  testListsAreNamedAndStartAtTheirEnd();
  testListFollowsItsEnd();
  await testListStaysAtItsEndWhenItsBoxChangesSize();
  testThreadPaneHasAnEndOfItsOwn();
  testListIsWhereItWasWhenTheViewIsShownAgain();
  testMarkUnreadFromAMessage();
  testNewLineMovesToWhatComesInOnceTheOldOneWasRead();
  console.log('userChatList.test.js passed');
})().catch(err => {
  console.error(err);
  process.exit(1);
});

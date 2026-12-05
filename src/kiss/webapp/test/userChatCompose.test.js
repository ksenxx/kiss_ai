// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// E2E tests for writing a message in the user chat's view
// (media/userChat.js): the text box and its keys, the limits, the
// formatting buttons and shortcuts, the suggestions after a colon and
// an @, the typing notices, editing and quoting a message, the
// reactions on a message's pills, what the view says in passing, and
// recording a clip.  The real modules run in a jsdom page
// (userChat_helpers.js), driven through UserChatView.create, the
// view's `event`, `reconnect` and `dispose`, and the DOM.
//
// Two tests prepare the page themselves (makePage's `before`), for
// browsers the shared stand-ins do not play: one without
// navigator.mediaDevices (a page that is not served securely) and one
// whose MediaRecorder refuses to start.

const assert = require('assert');
const {
  ME,
  PEER,
  CONVERSATION,
  T0,
  IDLE_TIMERS,
  makePage,
  openChat,
  advance,
  flush,
  layout,
  dispatch,
  press,
  key,
  keyUp,
  type,
  fileOf,
  choose,
  message,
  opened,
  chatEvent,
  history,
  plain,
  take,
  rows,
  rowOf,
  button,
  finishUploads,
} = require('./userChat_helpers');

// The typing notice of DESIGN 4.4.
const TYPING = {type: 'userChatTyping', conversation: CONVERSATION};
const SHRUG = '¯\\_(ツ)_/¯';

// The text the formatting tests work on: "two" is selected.
const SAMPLE = {value: 'one two three', start: 4, end: 7};
// The formatting buttons in the toolbar's order: [what `data-format`
// says, its name, its shortcut as the tooltip writes it, the key of
// the shortcut without its Ctrl or ⌘, the function of UserChatFormat
// that makes the edit, that function's arguments after the edit, the
// text it makes of SAMPLE].
const FORMATS = [
  [
    'bold',
    'Bold',
    'B',
    {key: 'b', code: 'KeyB'},
    'wrap',
    ['*', '*'],
    'one *two* three',
  ],
  [
    'italic',
    'Italic',
    'I',
    {key: 'i', code: 'KeyI'},
    'wrap',
    ['_', '_'],
    'one _two_ three',
  ],
  [
    'underline',
    'Underline',
    'U',
    {key: 'u', code: 'KeyU'},
    'wrap',
    ['__', '__'],
    'one __two__ three',
  ],
  [
    'strike',
    'Strikethrough',
    'Shift+X',
    {key: 'X', code: 'KeyX', shiftKey: true},
    'wrap',
    ['~', '~'],
    'one ~two~ three',
  ],
  [
    'link',
    'Link',
    'Shift+U',
    {key: 'U', code: 'KeyU', shiftKey: true},
    'link',
    [],
    'one [two](https://) three',
  ],
  [
    'number',
    'Numbered list',
    'Shift+7',
    {key: '&', code: 'Digit7', shiftKey: true},
    'prefixLines',
    ['number'],
    '1. one two three',
  ],
  [
    'bullet',
    'Bulleted list',
    'Shift+8',
    {key: '*', code: 'Digit8', shiftKey: true},
    'prefixLines',
    ['bullet'],
    '- one two three',
  ],
  [
    'quote',
    'Quote',
    'Shift+9',
    {key: '(', code: 'Digit9', shiftKey: true},
    'prefixLines',
    ['quote'],
    '> one two three',
  ],
  [
    'code',
    'Code',
    'Shift+C',
    {key: 'C', code: 'KeyC', shiftKey: true},
    'wrap',
    ['`', '`'],
    'one `two` three',
  ],
  [
    'codeblock',
    'Code block',
    'Alt+Shift+C',
    {key: 'Ç', code: 'KeyC', altKey: true, shiftKey: true},
    'wrap',
    ['```\n', '\n```'],
    'one ```\ntwo\n``` three',
  ],
];

// What a recorder says it writes -> what its clip is called and sent
// as: [kind, the recorder's mimeType, the file's name, its type].
const CLIPS = [
  ['audio', 'audio/webm;codecs=opus', 'Audio clip.webm', 'audio/webm'],
  ['audio', 'audio/mp4', 'Audio clip.m4a', 'audio/mp4'],
  ['audio', 'audio/ogg; codecs=opus', 'Audio clip.ogg', 'audio/ogg'],
  ['video', 'video/webm;codecs=vp9,opus', 'Video clip.webm', 'video/webm'],
  ['video', 'video/mp4;codecs=avc1', 'Video clip.mp4', 'video/mp4'],
  ['screen', 'video/webm', 'Screen recording.webm', 'video/webm'],
  // A recorder that names no type is taken to write WebM.
  ['audio', '', 'Audio clip.webm', 'audio/webm'],
  ['video', '', 'Video clip.webm', 'video/webm'],
  ['screen', '', 'Screen recording.webm', 'video/webm'],
  // What a browser that can write nothing the page plays may write.
  [
    'video',
    'video/x-matroska;codecs=avc1',
    'Video clip.mkv',
    'video/x-matroska',
  ],
  // A container the view has no ending for gets the usual one.
  ['video', 'video/x-other', 'Video clip.webm', 'video/x-other'],
];

// What the recorder of a clip is made with, by what the browser can
// write (null: everything): [kind, the types, the options].  A sound
// takes the bits browsers give it; a film those at which five minutes
// fit into nine tenths of the largest file (26,214,400 bytes).
const RECORDERS = [
  ['audio', null, {bitsPerSecond: 128000, mimeType: 'audio/webm'}],
  ['video', null, {bitsPerSecond: 629145, mimeType: 'video/webm'}],
  ['screen', null, {bitsPerSecond: 629145, mimeType: 'video/webm'}],
  // Safari.
  [
    'audio',
    ['audio/mp4', 'video/mp4'],
    {bitsPerSecond: 128000, mimeType: 'audio/mp4'},
  ],
  [
    'screen',
    ['audio/mp4', 'video/mp4'],
    {bitsPerSecond: 629145, mimeType: 'video/mp4'},
  ],
  ['audio', ['audio/ogg'], {bitsPerSecond: 128000, mimeType: 'audio/ogg'}],
  // Nothing the page plays: the browser picks.
  ['video', ['audio/ogg'], {bitsPerSecond: 629145}],
];

/** The parts of a pane's composer ('main' or 'thread') the tests look at. */
function composerOf(chat, pane) {
  const el = chat[pane || 'main'].el.querySelector('.uc-composer');
  return {
    el,
    input: el.querySelector('.uc-input'),
    send: button(el, 'send'),
    notice: el.querySelector('.uc-notice'),
    list: el.querySelector('.uc-suggest'),
    chips: el.querySelector('.uc-chips'),
    bar: el.querySelector('.uc-rec'),
    editBar: el.querySelector('.uc-edit-bar'),
  };
}

/** The one command a view sent since the last take. */
function taken(chat) {
  const cmds = take(chat);
  assert.strictEqual(cmds.length, 1, JSON.stringify(cmds));
  return cmds[0];
}

/**
 * Assert that `cmd` is the userChatSend of DESIGN 4.4 for `text`;
 * `fields` holds what differs from a message without files outside a
 * thread.
 */
function assertSend(cmd, text, fields) {
  assert.match(cmd.clientId, /^m-[0-9a-f]{16}$/);
  assert.deepStrictEqual(
    cmd,
    Object.assign(
      {
        type: 'userChatSend',
        conversation: CONVERSATION,
        text,
        files: [],
        thread: 0,
        clientId: cmd.clientId,
      },
      fields,
    ),
  );
}

/** The text and the selection of a text box, as UserChatFormat takes them. */
function editOf(input) {
  return {
    value: input.value,
    start: input.selectionStart,
    end: input.selectionEnd,
  };
}

/** Type the text of `edit` and select what it says is selected. */
function select(page, input, edit) {
  type(page, input, edit.value);
  input.setSelectionRange(edit.start, edit.end);
}

/** What is said under a composer's text box; '' when nothing is. */
function noticeOf(c) {
  return c.notice.hidden ? '' : c.notice.textContent;
}

/** The suggestions a composer lists: [drawing, label, about] of each. */
function suggestions(c) {
  return Array.from(c.list.querySelectorAll('.uc-option'), option =>
    Array.from(option.children, part => part.textContent),
  );
}

/** The labels of the suggestions a composer lists, top to bottom. */
function labels(c) {
  return suggestions(c).map(parts => parts[1]);
}

/**
 * Which suggestion of a composer is marked: its place in the list.
 * Exactly one is, and the text box names it to a screen reader.
 */
function marked(c) {
  const options = Array.from(c.list.querySelectorAll('[role="option"]'));
  const on = options.filter(o => o.getAttribute('aria-selected') === 'true');
  assert.strictEqual(on.length, 1);
  assert.strictEqual(c.input.getAttribute('aria-activedescendant'), on[0].id);
  return options.indexOf(on[0]);
}

/** Assert that a composer lists no suggestions. */
function assertNoSuggestions(c) {
  assert.strictEqual(c.list.hidden, true);
  assert.strictEqual(c.list.children.length, 0);
  assert.strictEqual(c.input.hasAttribute('aria-activedescendant'), false);
}

/** A mouse button goes down on `target`: the start of a press. */
function mouseDown(page, target) {
  const ev = new page.win.MouseEvent('mousedown', {
    bubbles: true,
    cancelable: true,
  });
  return dispatch(page, target, ev);
}

/** The messages of the editing tests: two of the user's among the peer's. */
function conversation() {
  return [
    message(1),
    message(2, {sender: ME, text: 'first of mine'}),
    message(3),
    message(4, {sender: ME, text: 'last of mine'}),
    message(5),
  ];
}

/** The userChatEdit of DESIGN 4.4 that gives message `id` the text `text`. */
function edited(id, text) {
  return {
    type: 'userChatEdit',
    conversation: CONVERSATION,
    message: id,
    text,
  };
}

/** The rows of a pane that are marked as being edited: their keys. */
function editing(chat, pane) {
  return rows(chat, pane)
    .filter(row => row.classList.contains('uc-editing'))
    .map(row => row.dataset.key);
}

/** The userChatReact of DESIGN 4.4 for the user's `emoji` on message `id`. */
function react(id, emoji, on) {
  return {
    type: 'userChatReact',
    conversation: CONVERSATION,
    message: id,
    emoji,
    on,
  };
}

/** The buttons of a pane's composer that add a file to the message. */
function adders(chat, pane) {
  return Array.from(
    chat[pane || 'main'].el.querySelectorAll(
      '[data-act="attach"], [data-act="snippet"], [data-act="record"]',
    ),
  );
}

/**
 * Open the thread of `root`, a message of the main list, and play
 * the daemon's answer: the root followed by `replies`.  The commands
 * of the opening are taken.
 */
function openThread(chat, root, replies) {
  press(chat.page, button(rowOf(chat, root.id), 'thread'));
  chat.view.event(history({thread: root.id, messages: [root].concat(replies)}));
  take(chat);
}

/** The reaction pills of a message: [emoji, count, whether the user's]. */
function pills(chat, id, pane) {
  const nodes = rowOf(chat, id, pane).querySelectorAll('[data-act="react"]');
  return Array.from(nodes, pill => [
    pill.dataset.emoji,
    pill.querySelector('.uc-reaction-count').textContent,
    pill.getAttribute('aria-pressed'),
  ]);
}

/** The pill of `emoji` on a message. */
function pillOf(chat, id, emoji, pane) {
  const nodes = rowOf(chat, id, pane).querySelectorAll('[data-act="react"]');
  return Array.from(nodes).find(pill => pill.dataset.emoji === emoji);
}

/** The button that records a clip of `kind` in a pane's composer. */
function recordButton(chat, kind, pane) {
  const all = chat[pane || 'main'].el.querySelectorAll('[data-act="record"]');
  return Array.from(all).find(b => b.dataset.kind === kind);
}

/** What a composer's recording bar says: what is recorded, and the time. */
function barOf(c) {
  return [
    c.bar.querySelector('.uc-rec-label').textContent,
    c.bar.querySelector('.uc-rec-time').textContent,
  ];
}

/**
 * Press the record button of `kind` and let the browser give a
 * stream of `tracks` tracks.
 *
 * @returns {Promise<{stream: object, recorder: object}>} The stream
 *     and the recorder the view made for it.
 */
async function startRecording(chat, kind, tracks) {
  const media = chat.page.media;
  press(chat.page, recordButton(chat, kind));
  const stream = media.grant(tracks);
  await flush();
  return {stream, recorder: media.recorders[media.recorders.length - 1]};
}

/** The names on the chips of a composer: the files of its next message. */
function chipNames(c) {
  return Array.from(
    c.chips.querySelectorAll('.uc-chip-name'),
    name => name.textContent,
  );
}

/**
 * Assert that `cmd` is the userChatUpload of DESIGN 4.4 that sends,
 * in one chunk, a clip of the `bytes` that were recorded.
 */
function assertClip(cmd, name, mime, bytes, meta) {
  assert.deepStrictEqual(cmd, {
    type: 'userChatUpload',
    conversation: CONVERSATION,
    uploadId: cmd.uploadId,
    name,
    mime,
    size: bytes.length,
    meta,
    seq: 0,
    data: Buffer.from(bytes).toString('base64'),
    last: true,
  });
}

/**
 * A browser whose recorder is made but cannot record the stream it
 * was given: MediaRecorder.start throws, as the specification has it.
 */
function refuseToStart(win) {
  win.MediaRecorder = class extends win.MediaRecorder {
    start() {
      throw Object.assign(new Error('cannot record'), {
        name: 'NotSupportedError',
      });
    }
  };
}

/** A browser on a page that is not served securely: no mediaDevices. */
function dropMediaDevices(win) {
  delete win.navigator.mediaDevices;
}

// ---- The text box ---------------------------------------------------------

function testEnterSendsWhatIsTyped() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)]});
  const c = composerOf(chat);
  const heard = [];
  page.doc.body.addEventListener('keydown', ev => heard.push(ev.key));
  take(chat);
  assert.strictEqual(c.input.placeholder, 'Message kim');
  assert.strictEqual(c.input.getAttribute('aria-label'), 'Message kim');

  type(page, c.input, '  hello there \n');
  const enter = key(page, c.input, 'Enter');
  // The key was the view's: the box does not break the line, and the
  // page's own shortcuts never see it.
  assert.strictEqual(enter.defaultPrevented, true);
  assert.deepStrictEqual(heard, []);
  const [typing, send] = take(chat);
  assert.deepStrictEqual(typing, TYPING);
  assertSend(send, 'hello there');
  assert.strictEqual(c.input.value, '');
  assert.strictEqual(page.doc.activeElement, c.input);
  assert.strictEqual(
    rows(chat)[1].querySelector('.uc-body').textContent,
    'hello there',
  );

  // An empty box, and one that holds only white space, send nothing.
  assert.strictEqual(key(page, c.input, 'Enter').defaultPrevented, true);
  type(page, c.input, ' \n ');
  key(page, c.input, 'Enter');
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(rows(chat).length, 2);

  // The Send button does what Enter does.
  type(page, c.input, 'by the button');
  press(page, c.send);
  assertSend(take(chat).pop(), 'by the button');
  assert.strictEqual(c.input.value, '');

  // A key that types is the box's own, and the page hears it.
  assert.strictEqual(key(page, c.input, 'a').defaultPrevented, false);
  assert.deepStrictEqual(heard, ['a']);
}

function testShiftEnterBreaksTheLine() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  const shift = {shiftKey: true};
  take(chat);
  // In plain text the text box breaks the line itself.
  type(page, c.input, 'plain');
  assert.strictEqual(
    key(page, c.input, 'Enter', shift).defaultPrevented,
    false,
  );
  assert.strictEqual(c.input.value, 'plain');

  // In a list the break starts the next item...
  type(page, c.input, '1. one');
  assert.strictEqual(key(page, c.input, 'Enter', shift).defaultPrevented, true);
  assert.deepStrictEqual(editOf(c.input), {
    value: '1. one\n2. ',
    start: 10,
    end: 10,
  });
  // ...and on an item without text it ends the list.
  key(page, c.input, 'Enter', shift);
  assert.deepStrictEqual(editOf(c.input), {
    value: '1. one\n',
    start: 7,
    end: 7,
  });

  // In a quote the next line is quoted too; what stands after the
  // caret goes with it.
  type(page, c.input, '> said and done', 6);
  key(page, c.input, 'Enter', shift);
  assert.deepStrictEqual(editOf(c.input), {
    value: '> said\n>  and done',
    start: 9,
    end: 9,
  });
  assert.strictEqual(page.doc.activeElement, c.input);

  // None of it was sent.
  assert.deepStrictEqual(take(chat), [TYPING]);
  assert.strictEqual(rows(chat).length, 0);
}

function testEnterOfAnInputMethodIsNotTheViews() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  const composing = {isComposing: true};
  type(page, c.input, 'にほん');
  take(chat);
  // Enter picks one of the input method's candidates: nothing is sent.
  const enter = key(page, c.input, 'Enter', composing);
  assert.strictEqual(enter.defaultPrevented, false);
  assert.strictEqual(c.input.value, 'にほん');
  assert.deepStrictEqual(take(chat), []);

  // Nor are the keys the suggestions' while the input method has them.
  type(page, c.input, ':sm');
  key(page, c.input, 'ArrowDown', composing);
  assert.strictEqual(marked(c), 0);
  key(page, c.input, 'Enter', composing);
  assert.strictEqual(c.input.value, ':sm');
  assert.strictEqual(c.list.hidden, false);

  // Safari ends the composition before the Enter that confirms it
  // comes down, and marks that key with the key code 229 alone.
  type(page, c.input, 'にほん');
  const confirm = key(page, c.input, 'Enter', {keyCode: 229});
  assert.strictEqual(confirm.defaultPrevented, false);
  assert.strictEqual(c.input.value, 'にほん');
  assert.deepStrictEqual(take(chat), []);

  // Once the composition is over Enter sends.
  type(page, c.input, 'にほん');
  key(page, c.input, 'Enter');
  assertSend(taken(chat), 'にほん');
}

function testTextBoxGrowsWithItsText() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  for (const [scrollHeight, height] of [
    [38, '38px'],
    [239, '239px'],
    [240, '240px'],
    [900, '240px'],
  ]) {
    layout(c.input, {scrollHeight});
    type(page, c.input, 'text of that height');
    assert.strictEqual(c.input.style.height, height);
  }
  // A button that changes the text changes the height...
  layout(c.input, {scrollHeight: 76});
  press(page, c.el.querySelector('[data-format="codeblock"]'));
  assert.strictEqual(c.input.style.height, '76px');
  // ...as does a suggestion that is taken...
  type(page, c.input, ':sm');
  layout(c.input, {scrollHeight: 57});
  key(page, c.input, 'Enter');
  assert.strictEqual(c.input.style.height, '57px');
  // ...and the box is small again once the text is sent.
  layout(c.input, {scrollHeight: 19});
  key(page, c.input, 'Enter');
  assert.strictEqual(c.input.value, '');
  assert.strictEqual(c.input.style.height, '19px');
}

async function testSendButtonSaysWhetherThereIsSomethingToSend() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  const c = composerOf(chat);
  // Before the chat is open nothing can be sent, whatever is typed.
  assert.strictEqual(c.send.disabled, true);
  type(page, c.input, 'early');
  assert.strictEqual(c.send.disabled, true);
  chat.view.event(opened());
  assert.strictEqual(c.send.disabled, false);
  assert.strictEqual(c.send.title, 'Send');
  assert.strictEqual(c.send.getAttribute('aria-label'), 'Send');
  for (const [text, off] of [
    ['', true],
    [' \n\t', true],
    ['x', false],
  ]) {
    type(page, c.input, text);
    assert.strictEqual(c.send.disabled, off, JSON.stringify(text));
  }
  press(page, c.send);
  assert.strictEqual(c.send.disabled, true);

  // A file alone can be sent, but only once it is uploaded.
  choose(page, c.el.querySelector('.uc-file-input'), [
    fileOf(page, 'a.bin', 'application/octet-stream', 'abc'),
  ]);
  assert.strictEqual(c.send.disabled, true);
  type(page, c.input, 'text does not make it ready');
  assert.strictEqual(c.send.disabled, true);
  type(page, c.input, '');
  await finishUploads(chat);
  assert.strictEqual(c.send.disabled, false);
  press(page, c.send);
  assertSend(take(chat).pop(), '', {files: [100]});
  assert.strictEqual(c.send.disabled, true);
}

async function testEnterWaitsForTheFiles() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  choose(page, c.el.querySelector('.uc-file-input'), [
    fileOf(page, 'a.bin', 'application/octet-stream', 'abc'),
  ]);
  type(page, c.input, 'with a file');
  await flush();
  const upload = take(chat).find(cmd => cmd.type === 'userChatUpload');
  // The Send button is off, but Enter is a key: it says why not.
  key(page, c.input, 'Enter');
  assert.strictEqual(noticeOf(c), 'Wait for the files to finish uploading.');

  // The upload fails: the message cannot go with that file.
  chat.view.event({
    type: 'userChatError',
    text: 'The file is too large.',
    code: 'too_large',
    uploadId: upload.uploadId,
  });
  key(page, c.input, 'Enter');
  assert.strictEqual(
    noticeOf(c),
    'Take the file that failed off the message, then send.',
  );
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(c.input.value, 'with a file');

  press(page, button(c.chips, 'unattach'));
  key(page, c.input, 'Enter');
  assert.strictEqual(noticeOf(c), '');
  assertSend(taken(chat), 'with a file');
}

function testWhatIsTypedStaysWhileTheChatReloads() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)]});
  const c = composerOf(chat);
  type(page, c.input, 'half a thought', 4);
  take(chat);

  // The websocket came back: the conversation is loaded again.
  chat.view.reconnect();
  assert.deepStrictEqual(take(chat), [{type: 'userChatOpen', peer: PEER}]);
  chat.view.event(opened({messages: [message(1), message(2)]}));
  assert.deepStrictEqual(editOf(c.input), {
    value: 'half a thought',
    start: 4,
    end: 4,
  });
  assert.strictEqual(c.send.disabled, false);

  // The daemon may have missed events: the same.
  chat.view.event({type: 'userChatResync'});
  chat.view.event(opened({messages: [message(2), message(3)]}));
  assert.strictEqual(c.input.value, 'half a thought');

  // No answer this time: the text stays, though it cannot be sent...
  chat.view.reconnect();
  advance(page, 20000);
  assert.strictEqual(c.input.value, 'half a thought');
  assert.strictEqual(c.send.disabled, true);
  take(chat);
  assert.strictEqual(key(page, c.input, 'Enter').defaultPrevented, true);
  assert.strictEqual(noticeOf(c), 'The chat is not open yet.');
  assert.strictEqual(c.input.value, 'half a thought');
  assert.deepStrictEqual(take(chat), []);
  // ...until the chat is open again.
  press(page, button(chat.view.el, 'reopen'));
  chat.view.event(opened({messages: [message(3)]}));
  take(chat);
  assert.strictEqual(c.send.disabled, false);
  press(page, c.send);
  assertSend(taken(chat), 'half a thought');
}

function testMeAndShrugAreSentAsWritten() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  for (const [typed, sent] of [
    ['/me waves', '/me waves'],
    ['/shrug who knows', 'who knows ' + SHRUG],
    [' /shrug ', SHRUG],
  ]) {
    type(page, c.input, typed);
    key(page, c.input, 'Enter');
    assertSend(take(chat).pop(), sent);
    assert.strictEqual(sent, page.win.UserChatFormat.outgoing(typed));
  }
  // The first is shown as an action, the others with their shrug.
  const texts = rows(chat).map(row => row.querySelector('.uc-text'));
  assert.ok(texts[0].classList.contains('uc-action'));
  assert.deepStrictEqual(
    texts.map(text => text.textContent),
    ['waves', 'who knows ' + SHRUG, SHRUG],
  );
}

// ---- Limits ---------------------------------------------------------------

function testTextOverTheLimitIsRefused() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [message(1, {sender: ME, text: 'short'})],
    limits: {fileBytes: 26214400, textChars: 1000, filesPerMessage: 10},
  });
  const c = composerOf(chat);
  const sentence =
    'This message is 1,001 characters long. ' +
    'The longest a message can be is 1,000.';
  take(chat);
  // 1,001 emoji: each is one character and two UTF-16 units.
  type(page, c.input, '😀'.repeat(1001));
  key(page, c.input, 'Enter');
  assert.strictEqual(noticeOf(c), sentence);
  assert.strictEqual(c.notice.getAttribute('role'), 'alert');
  assert.strictEqual(c.input.value, '😀'.repeat(1001));
  assert.deepStrictEqual(take(chat), [TYPING]);
  assert.strictEqual(rows(chat).length, 1);

  // One fewer is 2,000 units but 1,000 characters: it goes, and the
  // sentence with it.  White space around the text does not count.
  type(page, c.input, '  ' + '😀'.repeat(1000) + '\n');
  key(page, c.input, 'Enter');
  assertSend(taken(chat), '😀'.repeat(1000));
  assert.strictEqual(noticeOf(c), '');

  // An edit is held to the same limit, and stays open to be shortened.
  key(page, c.input, 'ArrowUp');
  type(page, c.input, 'x'.repeat(1001));
  key(page, c.input, 'Enter');
  assert.strictEqual(noticeOf(c), sentence);
  assert.strictEqual(c.editBar.hidden, false);
  assert.deepStrictEqual(take(chat), []);
  type(page, c.input, 'x'.repeat(1000));
  key(page, c.input, 'Enter');
  assert.deepStrictEqual(take(chat), [
    {
      type: 'userChatEdit',
      conversation: CONVERSATION,
      message: 1,
      text: 'x'.repeat(1000),
    },
  ]);
  assert.strictEqual(noticeOf(c), '');
}

function testNothingIsSentBeforeTheChatIsOpen() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  const c = composerOf(chat);
  take(chat);
  assert.ok(adders(chat).every(b => b.disabled));
  type(page, c.input, 'too early');
  key(page, c.input, 'Enter');
  assert.strictEqual(noticeOf(c), 'The chat is not open yet.');
  assert.strictEqual(c.input.value, 'too early');
  // Neither the message nor a typing notice went out.
  assert.deepStrictEqual(take(chat), []);

  chat.view.event(opened());
  assert.ok(adders(chat).every(b => !b.disabled));
  key(page, c.input, 'Enter');
  assertSend(taken(chat), 'too early');
  assert.strictEqual(noticeOf(c), '');
}

// ---- Formatting -----------------------------------------------------------

function testFormattingButtons() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  const F = page.win.UserChatFormat;
  const toolbar = c.el.querySelector('.uc-toolbar');
  const buttons = Array.from(toolbar.querySelectorAll('button'));
  assert.strictEqual(toolbar.getAttribute('role'), 'toolbar');
  assert.strictEqual(toolbar.getAttribute('aria-label'), 'Formatting');
  assert.deepStrictEqual(
    buttons.map(b => b.dataset.format),
    FORMATS.map(format => format[0]),
  );
  for (const [n, format] of FORMATS.entries()) {
    const [id, name, keys, , method, args, text] = format;
    const b = buttons[n];
    assert.strictEqual(b.getAttribute('aria-label'), name);
    assert.strictEqual(b.title, `${name} (Ctrl+${keys})`);
    select(page, c.input, SAMPLE);
    // A press takes the focus to the button; the edit brings it back.
    b.focus();
    press(page, b);
    const once = plain(F[method](SAMPLE, ...args));
    assert.strictEqual(once.value, text, id);
    assert.deepStrictEqual(editOf(c.input), once, id);
    assert.strictEqual(page.doc.activeElement, c.input, id);
    // A second press works on what the first left selected.
    press(page, b);
    assert.deepStrictEqual(
      editOf(c.input),
      plain(F[method](once, ...args)),
      id,
    );
  }
  // Bold pressed twice is no bold: the text is as it was.
  select(page, c.input, SAMPLE);
  press(page, buttons[0]);
  press(page, buttons[0]);
  assert.deepStrictEqual(editOf(c.input), SAMPLE);

  // In an empty box the markers come alone, the caret between them,
  // and the Send button knows there is text now.
  type(page, c.input, '');
  assert.strictEqual(c.send.disabled, true);
  press(page, buttons[0]);
  assert.deepStrictEqual(editOf(c.input), {value: '**', start: 1, end: 1});
  assert.strictEqual(c.send.disabled, false);
}

function testFormattingTooltipsOnAMac() {
  // A Mac, and the phone and the tablet that take its keyboards.
  for (const platform of ['MacIntel', 'iPhone', 'iPad']) {
    const chat = openChat(makePage({platform}));
    const buttons = chat.main.el.querySelectorAll('.uc-toolbar button');
    assert.deepStrictEqual(
      Array.from(buttons, b => b.title),
      FORMATS.map(([, name, keys]) => `${name} (⌘${keys})`),
      platform,
    );
  }
}

function testFormattingShortcuts() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  const F = page.win.UserChatFormat;
  for (const [id, , , init, method, args] of FORMATS) {
    const expected = plain(F[method](SAMPLE, ...args));
    for (const mod of ['ctrlKey', 'metaKey']) {
      select(page, c.input, SAMPLE);
      const ev = key(
        page,
        c.input,
        init.key,
        Object.assign({[mod]: true}, init),
      );
      assert.strictEqual(ev.defaultPrevented, true, id + ' ' + mod);
      assert.deepStrictEqual(editOf(c.input), expected, id + ' ' + mod);
      assert.strictEqual(page.doc.activeElement, c.input);
    }
    // Without Ctrl or ⌘ the key types what it types.
    select(page, c.input, SAMPLE);
    assert.strictEqual(
      key(page, c.input, init.key, init).defaultPrevented,
      false,
    );
    assert.deepStrictEqual(editOf(c.input), SAMPLE, id);
  }

  // A letter goes by what the keyboard's layout types (B is where N
  // is on a Dvorak keyboard), a digit by its place on the keyboard
  // (7 with Shift is not "&" everywhere).
  for (const [init, text] of [
    [{key: 'b', code: 'KeyN', ctrlKey: true}, 'one *two* three'],
    [
      {key: '7', code: 'Digit7', shiftKey: true, metaKey: true},
      '1. one two three',
    ],
    [
      {key: '/', code: 'Digit7', shiftKey: true, ctrlKey: true},
      '1. one two three',
    ],
  ]) {
    select(page, c.input, SAMPLE);
    assert.strictEqual(
      key(page, c.input, init.key, init).defaultPrevented,
      true,
    );
    assert.strictEqual(c.input.value, text);
  }

  // Other keys with Ctrl are not the composer's.
  for (const init of [
    {key: 'a', code: 'KeyA'},
    {key: 'B', code: 'KeyB', shiftKey: true},
    {key: '7', code: 'Digit7'},
    {key: 'b', code: 'KeyB', altKey: true},
    {key: 'c', code: 'KeyC', altKey: true},
    {key: 'ArrowLeft', code: 'ArrowLeft', shiftKey: true},
  ]) {
    select(page, c.input, SAMPLE);
    const ev = key(
      page,
      c.input,
      init.key,
      Object.assign({ctrlKey: true}, init),
    );
    assert.strictEqual(ev.defaultPrevented, false, JSON.stringify(init));
    assert.deepStrictEqual(editOf(c.input), SAMPLE);
  }
}

// ---- Suggestions ----------------------------------------------------------

function testColonSuggestsEmoji() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  const found = plain(page.win.UserChatEmoji.search('sm', 8));
  // One letter is too little to go by.
  type(page, c.input, ':s');
  assertNoSuggestions(c);
  // Two are enough: eight emoji at most, each with its shortcode.
  type(page, c.input, ':sm');
  assert.strictEqual(c.list.hidden, false);
  assert.strictEqual(found.length, 8);
  assert.deepStrictEqual(
    suggestions(c),
    found.map(emoji => [emoji.char, ':' + emoji.name + ':', '']),
  );
  assert.deepStrictEqual(suggestions(c)[0], ['😃', ':smiley:', '']);
  // More letters narrow the list; capitals are the same letters.
  type(page, c.input, ':SMIR');
  assert.deepStrictEqual(labels(c), [':smirk:', ':smirk_cat:']);
  // No emoji is called that: the list goes.
  type(page, c.input, ':smirx');
  assertNoSuggestions(c);
  // A name may hold a sign or a hyphen.
  type(page, c.input, ':+1');
  assert.deepStrictEqual(suggestions(c), [['👍', ':+1:', '']]);
  type(page, c.input, ':e-m');
  assert.strictEqual(labels(c)[0], ':e-mail:');
  // A smiley drawn with signs is no name, and a code that is
  // finished needs no list.
  for (const typed of [':-)', ':)', ':smile:']) {
    type(page, c.input, typed);
    assertNoSuggestions(c);
  }

  // A colon inside a word starts nothing, one after a space does.
  type(page, c.input, 'at 10:30');
  assertNoSuggestions(c);
  type(page, c.input, 'well :sm');
  assert.strictEqual(labels(c).length, 8);
  // What counts is what stands before the caret...
  type(page, c.input, 'well :sm indeed');
  assertNoSuggestions(c);
  type(page, c.input, 'well :sm indeed', 8);
  assert.strictEqual(labels(c).length, 8);
  // ...however much text there is before that.
  type(page, c.input, 'word '.repeat(40) + ':sm');
  assert.strictEqual(labels(c).length, 8);
}

function testSuggestionsAreAListboxOfTheirTextBox() {
  const page = makePage();
  const chat = openChat(page);
  const other = openChat(page);
  const composers = [
    composerOf(chat),
    composerOf(chat, 'thread'),
    composerOf(other),
    composerOf(other, 'thread'),
  ];
  // Two chats are open on the page: every list has a name of its own.
  assert.strictEqual(new Set(composers.map(c => c.list.id)).size, 4);
  for (const c of composers) {
    assert.strictEqual(c.list.getAttribute('role'), 'listbox');
    assert.strictEqual(c.list.getAttribute('aria-label'), 'Suggestions');
    assert.strictEqual(c.input.getAttribute('aria-controls'), c.list.id);
    assert.strictEqual(page.doc.querySelectorAll('#' + c.list.id).length, 1);
    assertNoSuggestions(c);
  }

  const c = composers[0];
  type(page, c.input, '@');
  const options = Array.from(c.list.children);
  assert.strictEqual(options.length, 4);
  for (const option of options) {
    assert.strictEqual(option.getAttribute('role'), 'option');
    assert.strictEqual(page.doc.querySelectorAll('#' + option.id).length, 1);
  }
  assert.deepStrictEqual(
    options.map(option => option.getAttribute('aria-selected')),
    ['true', 'false', 'false', 'false'],
  );
  assert.strictEqual(
    c.input.getAttribute('aria-activedescendant'),
    options[0].id,
  );
  // The mark moves: the text box names the option it is on now.
  key(page, c.input, 'ArrowDown');
  assert.deepStrictEqual(
    Array.from(c.list.children, option => option.getAttribute('aria-selected')),
    ['false', 'true', 'false', 'false'],
  );
  assert.strictEqual(
    c.input.getAttribute('aria-activedescendant'),
    c.list.children[1].id,
  );
}

function testKeysOfTheSuggestions() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  type(page, c.input, ':sm');
  take(chat);
  assert.strictEqual(marked(c), 0);
  assert.strictEqual(key(page, c.input, 'ArrowDown').defaultPrevented, true);
  assert.strictEqual(marked(c), 1);
  // The key comes up; the caret is where it was, and so is the mark.
  keyUp(page, c.input, 'ArrowDown');
  assert.strictEqual(marked(c), 1);
  // Up from the first goes to the last, down from the last to the first.
  key(page, c.input, 'ArrowUp');
  assert.strictEqual(key(page, c.input, 'ArrowUp').defaultPrevented, true);
  assert.strictEqual(marked(c), 7);
  key(page, c.input, 'ArrowDown');
  assert.strictEqual(marked(c), 0);
  // A key that is not the list's is the box's own, and the list stays.
  assert.strictEqual(key(page, c.input, 'ArrowLeft').defaultPrevented, false);
  assert.strictEqual(key(page, c.input, 'i').defaultPrevented, false);
  assert.strictEqual(labels(c).length, 8);
  // Another letter: other emoji, the first of them marked.
  key(page, c.input, 'ArrowDown');
  type(page, c.input, ':smi');
  assert.strictEqual(marked(c), 0);

  // Enter takes the marked one in place of what was typed, the caret
  // after it, and sends nothing.
  key(page, c.input, 'ArrowDown');
  const second = labels(c)[1];
  assert.strictEqual(key(page, c.input, 'Enter').defaultPrevented, true);
  assert.deepStrictEqual(editOf(c.input), {
    value: second + ' ',
    start: second.length + 1,
    end: second.length + 1,
  });
  assertNoSuggestions(c);
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(rows(chat).length, 0);

  // Tab takes it too, instead of leaving the box.
  type(page, c.input, 'so :sm');
  const first = labels(c)[0];
  assert.strictEqual(key(page, c.input, 'Tab').defaultPrevented, true);
  assert.strictEqual(c.input.value, 'so ' + first + ' ');
  assertNoSuggestions(c);
  // Without a list Tab is the page's.
  assert.strictEqual(key(page, c.input, 'Tab').defaultPrevented, false);
}

function testEscapeClosesTheSuggestionsAndNothingElse() {
  const page = makePage();
  const root = message(1);
  const chat = openChat(page, {
    messages: [root, message(2, {sender: ME, text: 'my words'})],
  });
  const c = composerOf(chat);
  const t = composerOf(chat, 'thread');
  openThread(chat, root, []);
  // Escape in the thread pane closes the pane; with a list open it
  // closes the list.
  type(page, t.input, ':sm');
  assert.strictEqual(key(page, t.input, 'Escape').defaultPrevented, true);
  assertNoSuggestions(t);
  assert.strictEqual(chat.thread.el.hidden, false);
  assert.strictEqual(t.input.value, ':sm');

  // Escape while a message is edited ends the edit; with a list open
  // it closes the list.
  key(page, c.input, 'ArrowUp');
  type(page, c.input, 'my words :sm');
  key(page, c.input, 'Escape');
  assertNoSuggestions(c);
  assert.strictEqual(c.editBar.hidden, false);
  assert.strictEqual(c.input.value, 'my words :sm');
  key(page, c.input, 'Escape');
  assert.strictEqual(c.editBar.hidden, true);
}

function testPressOnASuggestionTakesIt() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  type(page, c.input, 'a :sm b', 5);
  take(chat);
  const label = c.list.children[2].querySelector('.uc-option-label');
  const text = label.textContent;
  // The press begins: it must not take the focus from the text box,
  // which closes its list when it loses it.
  assert.strictEqual(mouseDown(page, label).defaultPrevented, true);
  press(page, label);
  // The emoji's code and a space stand where ":sm" was, the caret
  // after them; what came after the caret is still there.
  assert.deepStrictEqual(editOf(c.input), {
    value: 'a ' + text + '  b',
    start: 3 + text.length,
    end: 3 + text.length,
  });
  assertNoSuggestions(c);
  assert.strictEqual(page.doc.activeElement, c.input);
  assert.deepStrictEqual(take(chat), []);
  // A press anywhere else is not held back.
  assert.strictEqual(mouseDown(page, c.input).defaultPrevented, false);
  assert.strictEqual(mouseDown(page, c.send).defaultPrevented, false);
}

function testSuggestionsFollowTheCaret() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  type(page, c.input, 'hey :sm');
  assert.strictEqual(labels(c).length, 8);
  // A press in the text puts the caret after "he": nothing to finish.
  c.input.setSelectionRange(2, 2);
  press(page, c.input);
  assertNoSuggestions(c);
  // Every key that moves the caret is asked where it went, once it
  // is let go: away from ":sm", and back behind it.
  for (const name of [
    'End',
    'Home',
    'ArrowLeft',
    'ArrowRight',
    'ArrowUp',
    'ArrowDown',
  ]) {
    c.input.setSelectionRange(7, 7);
    keyUp(page, c.input, name);
    assert.strictEqual(labels(c).length, 8, name);
    c.input.setSelectionRange(2, 2);
    keyUp(page, c.input, name);
    assertNoSuggestions(c);
  }

  // Escape takes the list away, and letting that key go, or one that
  // types, does not bring it back...
  type(page, c.input, 'hey :sm');
  key(page, c.input, 'Escape');
  keyUp(page, c.input, 'Escape');
  keyUp(page, c.input, 'm');
  assertNoSuggestions(c);
  // ...but the next move of the caret does.
  keyUp(page, c.input, 'ArrowRight');
  assert.strictEqual(labels(c).length, 8);

  // The same letters at another place are another word: the mark
  // does not come along.
  type(page, c.input, ':sm or :sm', 3);
  key(page, c.input, 'ArrowDown');
  assert.strictEqual(marked(c), 1);
  c.input.setSelectionRange(10, 10);
  press(page, c.input);
  assert.strictEqual(marked(c), 0);
}

function testSuggestionsGoWithTheFocusAndTheMessage() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  type(page, c.input, 'hey :sm');
  assert.strictEqual(labels(c).length, 8);
  // The focus leaves the text box.
  c.input.blur();
  assertNoSuggestions(c);

  // The message is sent, with the Send button, while the list is open.
  type(page, c.input, 'hey :sm');
  assert.strictEqual(labels(c).length, 8);
  press(page, c.send);
  assertSend(take(chat).pop(), 'hey :sm');
  assertNoSuggestions(c);
}

function testSuggestionGoesWhereItWasTyped() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  // Ctrl+A selects all the text: the caret is elsewhere, though
  // nothing was pressed in the text and no key that moves it let go.
  type(page, c.input, 'hey :sm');
  const first = labels(c)[0];
  key(page, c.input, 'a', {ctrlKey: true, code: 'KeyA'});
  c.input.setSelectionRange(0, 7);
  keyUp(page, c.input, 'a');
  // The list is still open; what Enter takes from it stands where
  // ":sm" was typed.
  assert.strictEqual(labels(c).length, 8);
  assert.strictEqual(key(page, c.input, 'Enter').defaultPrevented, true);
  assert.deepStrictEqual(editOf(c.input), {
    value: 'hey ' + first + ' ',
    start: first.length + 5,
    end: first.length + 5,
  });
  assertNoSuggestions(c);

  // On a touch screen the caret is dragged, here to the end of the
  // text: a suggestion that is tapped leaves the words after its own
  // alone.
  type(page, c.input, 'hey :sm and more', 7);
  c.input.setSelectionRange(16, 16);
  press(page, c.list.children[0]);
  assert.deepStrictEqual(editOf(c.input), {
    value: 'hey ' + first + '  and more',
    start: first.length + 5,
    end: first.length + 5,
  });
}

function testSuggestionsGoWhenTheViewRewritesTheBox() {
  const page = makePage();
  const chat = openChat(page, {messages: conversation()});
  const c = composerOf(chat);
  // A formatting key makes the line an item of a list: the
  // suggestions were for the text as it stood, and go.
  type(page, c.input, 'see :sm');
  assert.strictEqual(labels(c).length, 8);
  key(page, c.input, '&', {ctrlKey: true, shiftKey: true, code: 'Digit7'});
  assert.strictEqual(c.input.value, '1. see :sm');
  assertNoSuggestions(c);
  // The next letter is suggested for where it stands now.
  type(page, c.input, '1. see :smi');
  const first = labels(c)[0];
  key(page, c.input, 'Enter');
  assert.strictEqual(c.input.value, '1. see ' + first + ' ');

  // Where a press on a button leaves the focus in the text box (as
  // Safari does, on a Mac and on a phone) the list is still open
  // when the button rewrites the box: a formatting button, ...
  type(page, c.input, 'see :sm');
  press(page, c.el.querySelector('[data-format="italic"]'));
  assert.strictEqual(c.input.value, 'see :sm__');
  assertNoSuggestions(c);
  // ...the Quote button of a message, ...
  type(page, c.input, 'see :sm');
  press(page, button(rowOf(chat, 1), 'quote'));
  assert.strictEqual(c.input.value, '> message 1\nsee :sm');
  assertNoSuggestions(c);
  // ...the Cancel of an edit, and its Save.
  type(page, c.input, '');
  for (const act of ['editCancel', 'send']) {
    key(page, c.input, 'ArrowUp');
    type(page, c.input, 'last of mine :sm');
    assert.strictEqual(labels(c).length, 8);
    press(page, button(c.el, act));
    assert.strictEqual(c.input.value, '');
    assertNoSuggestions(c);
  }
}

function testAtSuggestsTheMembers() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  const everybody = ['@kim', '@me', '@here', '@channel'];
  // The peer, the user, and the two words for everybody.
  type(page, c.input, '@');
  assert.deepStrictEqual(suggestions(c), [
    ['', '@kim', PEER],
    ['', '@me', ME],
    ['', '@here', 'Everyone who is online'],
    ['', '@channel', 'Everyone in this conversation'],
  ]);
  for (const [typed, found] of [
    ['@k', ['@kim']],
    ['@KI', ['@kim']],
    ['@m', ['@me']],
    ['@h', ['@here']],
    ['@chan', ['@channel']],
    ['to @', everybody],
    ['to\n@', everybody],
  ]) {
    type(page, c.input, typed);
    assert.deepStrictEqual(labels(c), found, typed);
  }
  // Nobody is called that; and an @ inside a word is an address, not
  // the start of a mention.
  for (const typed of ['@kx', 'kim@', 'kim@y']) {
    type(page, c.input, typed);
    assertNoSuggestions(c);
  }

  // Taken: the name and a space in place of what was typed.
  take(chat);
  type(page, c.input, 'ask @ki');
  key(page, c.input, 'Enter');
  assert.deepStrictEqual(editOf(c.input), {
    value: 'ask @kim ',
    start: 9,
    end: 9,
  });
  assert.deepStrictEqual(take(chat), []);
}

function testMembersOfOneNameAreSuggestedByAddress() {
  const page = makePage();
  // The daemon names the members (DESIGN 4.4, `members`): here three,
  // two of them called kim.
  const chat = openChat(page, {members: [ME, PEER, 'kim@z.org']});
  const c = composerOf(chat);
  const kims = ['@kim@y.org', '@kim@z.org'];
  type(page, c.input, '@');
  assert.deepStrictEqual(suggestions(c), [
    ['', '@kim@y.org', 'kim@y.org'],
    ['', '@kim@z.org', 'kim@z.org'],
    ['', '@me', ME],
    ['', '@here', 'Everyone who is online'],
    ['', '@channel', 'Everyone in this conversation'],
  ]);
  // The name finds both; the address, typed on, tells them apart.
  for (const [typed, found] of [
    ['@kim', kims],
    ['@kim@', kims],
    ['@kim@z', ['@kim@z.org']],
    ['@KIM@Z.ORG', ['@kim@z.org']],
    ['@me@x', ['@me']],
  ]) {
    type(page, c.input, typed);
    assert.deepStrictEqual(labels(c), found, typed);
  }
  type(page, c.input, 'ask @kim@z');
  key(page, c.input, 'Tab');
  assert.strictEqual(c.input.value, 'ask @kim@z.org ');
}

function testMentionButton() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  const mention = button(c.el, 'mention');
  assert.strictEqual(mention.getAttribute('aria-label'), 'Mention someone');
  // An @ goes where the caret is, in place of what is selected, after
  // a space when it would touch a word; then the members are listed.
  for (const [edit, value, caret] of [
    [{value: '', start: 0, end: 0}, '@', 1],
    [{value: 'ask', start: 3, end: 3}, 'ask @', 5],
    [{value: 'ask ', start: 4, end: 4}, 'ask @', 5],
    [{value: 'ask\n', start: 4, end: 4}, 'ask\n@', 5],
    [{value: 'ask now', start: 3, end: 3}, 'ask @ now', 5],
    [{value: 'ask them now', start: 4, end: 8}, 'ask @ now', 5],
  ]) {
    select(page, c.input, edit);
    // A press takes the focus to the button; the @ brings it back.
    mention.focus();
    press(page, mention);
    assert.deepStrictEqual(
      editOf(c.input),
      {value, start: caret, end: caret},
      JSON.stringify(edit),
    );
    assert.strictEqual(page.doc.activeElement, c.input);
    assert.deepStrictEqual(labels(c), ['@kim', '@me', '@here', '@channel']);
  }
  key(page, c.input, 'Enter');
  assert.strictEqual(c.input.value, 'ask @kim  now');
}

function testSuggestionsAreShownAsText() {
  const page = makePage();
  const hostile = '<img src=x onerror=alert(1)>@evil.org';
  const chat = openChat(page, {members: [ME, PEER, hostile]});
  const c = composerOf(chat);
  type(page, c.input, '@');
  assert.deepStrictEqual(suggestions(c)[1], [
    '',
    '@<img src=x onerror=alert(1)>',
    hostile,
  ]);
  assert.strictEqual(c.list.querySelector('img'), null);
}

// ---- Typing notices -------------------------------------------------------

function testTypingNoticesAreSpacedOut() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  take(chat);
  type(page, c.input, 'h');
  assert.deepStrictEqual(take(chat), [TYPING]);
  // The next goes out three seconds after the last, not before.
  type(page, c.input, 'he');
  advance(page, 2999);
  type(page, c.input, 'hel');
  assert.deepStrictEqual(take(chat), []);
  advance(page, 1);
  type(page, c.input, 'hell');
  assert.deepStrictEqual(take(chat), [TYPING]);

  // An emptied box, or one of white space, is nobody typing.
  advance(page, 3000);
  type(page, c.input, '');
  type(page, c.input, '  \n');
  assert.deepStrictEqual(take(chat), []);
  type(page, c.input, 'hello');
  assert.deepStrictEqual(take(chat), [TYPING]);

  // After a send the next key tells the peer at once.
  key(page, c.input, 'Enter');
  type(page, c.input, 'a');
  const [send, typing] = take(chat);
  assertSend(send, 'hello');
  assert.deepStrictEqual(typing, TYPING);
}

// ---- Editing --------------------------------------------------------------

function testArrowUpEditsTheUsersLastMessage() {
  const page = makePage();
  const chat = openChat(page, {messages: conversation()});
  const c = composerOf(chat);
  take(chat);
  assert.strictEqual(key(page, c.input, 'ArrowUp').defaultPrevented, true);
  assert.deepStrictEqual(editOf(c.input), {
    value: 'last of mine',
    start: 12,
    end: 12,
  });
  assert.strictEqual(page.doc.activeElement, c.input);
  assert.deepStrictEqual(editing(chat), ['m4']);
  assert.strictEqual(c.editBar.hidden, false);
  assert.strictEqual(
    c.editBar.querySelector('.uc-edit-label').textContent,
    'Editing a message',
  );
  assert.strictEqual(button(c.editBar, 'editCancel').textContent, 'Cancel');
  assert.strictEqual(c.send.title, 'Save the changes');
  assert.strictEqual(c.send.getAttribute('aria-label'), 'Save the changes');
  assert.strictEqual(c.send.disabled, false);
  // No file is added to a message that is being edited.
  assert.ok(adders(chat).every(b => b.disabled));

  // Changing the text tells the peer nothing.
  type(page, c.input, 'last of mine, changed');
  assert.deepStrictEqual(take(chat), []);
  advance(page, 60000);
  key(page, c.input, 'Enter');
  assert.deepStrictEqual(take(chat), [edited(4, 'last of mine, changed')]);
  // The change shows at once, marked as one.
  const body = rowOf(chat, 4).querySelector('.uc-body');
  assert.strictEqual(body.textContent, 'last of mine, changed (edited)');
  assert.strictEqual(
    body.querySelector('.uc-edited').title,
    'Edited ' + page.win.UserChatFormat.stamp(page.now),
  );
  // The edit is over.
  assert.deepStrictEqual(editing(chat), []);
  assert.strictEqual(c.editBar.hidden, true);
  assert.strictEqual(c.send.title, 'Send');
  assert.strictEqual(c.send.getAttribute('aria-label'), 'Send');
  assert.strictEqual(c.send.disabled, true);
  assert.strictEqual(c.input.value, '');
  assert.ok(adders(chat).every(b => !b.disabled));
  // Up again: the same message, as it reads now.
  key(page, c.input, 'ArrowUp');
  assert.strictEqual(c.input.value, 'last of mine, changed');
}

function testEditButtonAndTheEKeyEditTheirMessage() {
  const page = makePage();
  const chat = openChat(page, {messages: conversation()});
  const c = composerOf(chat);
  type(page, c.input, 'a draft');
  take(chat);
  // The Edit button of the first of the user's messages.
  press(page, button(rowOf(chat, 2), 'edit'));
  assert.deepStrictEqual(editOf(c.input), {
    value: 'first of mine',
    start: 13,
    end: 13,
  });
  assert.deepStrictEqual(editing(chat), ['m2']);
  assert.strictEqual(page.doc.activeElement, c.input);
  // "e" on the row of the other: the edit moves there.
  rowOf(chat, 4).focus();
  key(page, rowOf(chat, 4), 'e');
  assert.strictEqual(c.input.value, 'last of mine');
  assert.deepStrictEqual(editing(chat), ['m4']);
  assert.strictEqual(page.doc.activeElement, c.input);
  // The peer's messages are not the user's to edit.
  assert.strictEqual(button(rowOf(chat, 3), 'edit'), null);

  // Cancel: what was typed before the first of the edits is back.
  press(page, button(c.editBar, 'editCancel'));
  assert.deepStrictEqual(editOf(c.input), {value: 'a draft', start: 7, end: 7});
  assert.strictEqual(page.doc.activeElement, c.input);
  assert.deepStrictEqual(editing(chat), []);
  assert.strictEqual(c.editBar.hidden, true);
  assert.strictEqual(c.send.title, 'Send');
  assert.deepStrictEqual(take(chat), []);
}

function testDraftComesBackWhenAnEditEnds() {
  const page = makePage();
  const chat = openChat(page, {messages: conversation()});
  const c = composerOf(chat);
  const draft = {value: 'a draft', start: 7, end: 7};
  type(page, c.input, 'a draft');
  take(chat);

  // Escape gives the edit up, unless an input method takes the key
  // to give up the text it is composing.
  press(page, button(rowOf(chat, 4), 'edit'));
  type(page, c.input, 'not kept');
  assert.strictEqual(
    key(page, c.input, 'Escape', {isComposing: true}).defaultPrevented,
    false,
  );
  assert.strictEqual(c.editBar.hidden, false);
  assert.strictEqual(key(page, c.input, 'Escape').defaultPrevented, true);
  assert.deepStrictEqual(editOf(c.input), draft);
  assert.strictEqual(c.editBar.hidden, true);
  assert.strictEqual(
    rowOf(chat, 4).querySelector('.uc-body').textContent,
    'last of mine',
  );
  assert.deepStrictEqual(take(chat), []);
  // With no edit under way Escape is not the composer's.
  assert.strictEqual(key(page, c.input, 'Escape').defaultPrevented, false);

  // Enter saves it.
  press(page, button(rowOf(chat, 4), 'edit'));
  type(page, c.input, 'kept with Enter');
  key(page, c.input, 'Enter');
  assert.deepStrictEqual(take(chat), [edited(4, 'kept with Enter')]);
  assert.deepStrictEqual(editOf(c.input), draft);
  assert.strictEqual(page.doc.activeElement, c.input);

  // So does the Send button, which says so while the edit lasts.
  press(page, button(rowOf(chat, 2), 'edit'));
  type(page, c.input, 'kept with the button');
  assert.strictEqual(c.send.title, 'Save the changes');
  press(page, c.send);
  assert.deepStrictEqual(take(chat), [edited(2, 'kept with the button')]);
  assert.deepStrictEqual(editOf(c.input), draft);
  assert.strictEqual(c.send.title, 'Send');
  // The draft is the next message.
  key(page, c.input, 'Enter');
  assertSend(taken(chat), 'a draft');
}

function testEditStartsOverANoticeAndSuggestions() {
  const page = makePage();
  const chat = openChat(page, {
    messages: conversation(),
    limits: {fileBytes: 26214400, textChars: 20, filesPerMessage: 10},
  });
  const c = composerOf(chat);
  type(page, c.input, 'x'.repeat(21));
  key(page, c.input, 'Enter');
  type(page, c.input, 'said :sm');
  assert.notStrictEqual(noticeOf(c), '');
  assert.strictEqual(labels(c).length, 8);
  // Both were about the draft, not about the message that is edited.
  press(page, button(rowOf(chat, 4), 'edit'));
  assert.strictEqual(noticeOf(c), '');
  assertNoSuggestions(c);
  assert.strictEqual(c.input.value, 'last of mine');
  key(page, c.input, 'Escape');
  assert.strictEqual(c.input.value, 'said :sm');
}

function testEditThatChangesNothingIsNotSent() {
  const page = makePage();
  const chat = openChat(page, {messages: conversation()});
  const c = composerOf(chat);
  take(chat);
  // The same text, with white space around it or not.
  for (const text of ['last of mine', '  last of mine \n']) {
    key(page, c.input, 'ArrowUp');
    type(page, c.input, text);
    key(page, c.input, 'Enter');
    assert.deepStrictEqual(take(chat), []);
    assert.strictEqual(c.editBar.hidden, true);
    assert.strictEqual(rowOf(chat, 4).querySelector('.uc-edited'), null);
  }

  // The message was deleted meanwhile, on another of the user's
  // devices: there is nothing left to change.
  key(page, c.input, 'ArrowUp');
  type(page, c.input, 'too late');
  chat.view.event(
    chatEvent('delete', message(4, {sender: ME, text: '', deleted: page.now})),
  );
  key(page, c.input, 'Enter');
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(c.editBar.hidden, true);
  assert.strictEqual(c.input.value, '');
  // Up now finds the message before it.
  key(page, c.input, 'ArrowUp');
  assert.strictEqual(c.input.value, 'first of mine');
  assert.deepStrictEqual(editing(chat), ['m2']);

  // The chat is loaded again and its newest page does not reach back
  // to the message: the edit still goes to the daemon, which has it.
  type(page, c.input, 'changed all the same');
  chat.view.reconnect();
  chat.view.event(opened({messages: [message(5)], more: true}));
  take(chat);
  assert.strictEqual(rowOf(chat, 2), null);
  assert.strictEqual(c.input.value, 'changed all the same');
  key(page, c.input, 'Enter');
  assert.deepStrictEqual(take(chat), [edited(2, 'changed all the same')]);
  assert.strictEqual(c.editBar.hidden, true);
}

function testEditThatEmptiesAMessageAsksToDeleteIt() {
  const page = makePage();
  const file = {
    id: 9,
    name: 'a.bin',
    type: 'application/octet-stream',
    size: 3,
    meta: {},
  };
  const chat = openChat(page, {
    messages: [
      message(1, {sender: ME, text: 'with a file', files: [file]}),
      message(2, {sender: ME, text: 'only words'}),
    ],
  });
  const c = composerOf(chat);
  take(chat);
  // Nothing is left of the message: that is a deletion, asked first.
  key(page, c.input, 'ArrowUp');
  type(page, c.input, ' ');
  press(page, c.send);
  const dialog = chat.view.el.querySelector('.uc-dialog');
  assert.strictEqual(
    dialog.querySelector('.uc-dialog-title').textContent,
    'Delete this message?',
  );
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(c.editBar.hidden, true);
  assert.strictEqual(
    rowOf(chat, 2).querySelector('.uc-body').textContent,
    'only words',
  );
  // No: the message stays as it was, and the focus is in the box again.
  press(page, button(dialog, 'popupClose'));
  assert.strictEqual(chat.view.el.querySelector('.uc-dialog'), null);
  assert.strictEqual(page.doc.activeElement, c.input);
  assert.deepStrictEqual(take(chat), []);
  // Yes: it is deleted.
  key(page, c.input, 'ArrowUp');
  type(page, c.input, '');
  key(page, c.input, 'Enter');
  press(page, button(chat.view.el.querySelector('.uc-dialog'), 'confirm'));
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatDelete', conversation: CONVERSATION, message: 2},
  ]);

  // A message with a file stays, without its words.
  key(page, c.input, 'ArrowUp');
  assert.strictEqual(c.input.value, 'with a file');
  type(page, c.input, '');
  key(page, c.input, 'Enter');
  assert.strictEqual(chat.view.el.querySelector('.uc-dialog'), null);
  assert.deepStrictEqual(take(chat), [edited(1, '')]);
  const row = rowOf(chat, 1);
  assert.strictEqual(row.querySelector('.uc-body').textContent, '(edited)');
  assert.strictEqual(row.querySelector('.uc-files').children.length, 1);
}

function testArrowUpWithNothingToEdit() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [
      message(1),
      message(2, {sender: ME, text: '', deleted: T0 - 60000}),
    ],
  });
  const c = composerOf(chat);
  take(chat);
  // The peer's message and a deleted one of the user's: the key is
  // the text box's own.
  assert.strictEqual(key(page, c.input, 'ArrowUp').defaultPrevented, false);
  assert.strictEqual(c.editBar.hidden, true);
  assert.strictEqual(c.input.value, '');
  // Nor is a message edited that is still on its way.
  type(page, c.input, 'on its way');
  key(page, c.input, 'Enter');
  key(page, c.input, 'ArrowUp');
  assert.strictEqual(c.editBar.hidden, true);
  assert.strictEqual(c.input.value, '');
  const send = take(chat).pop();
  chat.view.event({
    type: 'userChatSent',
    conversation: CONVERSATION,
    clientId: send.clientId,
    message: message(3, {
      sender: ME,
      text: 'on its way',
      client_id: send.clientId,
    }),
  });

  // With text in the box the key moves the caret, as in any text box.
  type(page, c.input, 'two\nlines');
  assert.strictEqual(key(page, c.input, 'ArrowUp').defaultPrevented, false);
  assert.strictEqual(c.input.value, 'two\nlines');
  assert.strictEqual(c.editBar.hidden, true);
  // In the empty box it edits the message the daemon has by now.
  type(page, c.input, '');
  key(page, c.input, 'ArrowUp');
  assert.strictEqual(c.input.value, 'on its way');
  assert.deepStrictEqual(editing(chat), ['m3']);
  // While that is edited, in a box emptied again, it does not start over.
  type(page, c.input, '');
  assert.strictEqual(key(page, c.input, 'ArrowUp').defaultPrevented, false);
  assert.strictEqual(c.input.value, '');
  assert.strictEqual(c.editBar.hidden, false);
}

async function testFilesWaitWhileAMessageIsEdited() {
  const page = makePage();
  const chat = openChat(page, {messages: conversation()});
  const c = composerOf(chat);
  choose(page, c.el.querySelector('.uc-file-input'), [
    fileOf(page, 'a.bin', 'application/octet-stream', 'abc'),
  ]);
  await flush();
  assert.strictEqual(c.chips.hidden, false);
  assert.deepStrictEqual(chipNames(c), ['a.bin']);
  // The file is still uploading; an edit shows no files and does not
  // wait for them.
  key(page, c.input, 'ArrowUp');
  assert.strictEqual(c.chips.hidden, true);
  type(page, c.input, 'changed meanwhile');
  key(page, c.input, 'Enter');
  assert.strictEqual(noticeOf(c), '');
  assert.deepStrictEqual(
    plain(chat.sent[chat.sent.length - 1]),
    edited(4, 'changed meanwhile'),
  );
  // The file is where it was, and goes with the next message.
  assert.strictEqual(c.chips.hidden, false);
  assert.deepStrictEqual(chipNames(c), ['a.bin']);
  await finishUploads(chat);
  key(page, c.input, 'Enter');
  assertSend(take(chat).pop(), '', {files: [100]});
  assert.strictEqual(c.chips.hidden, true);
}

// ---- Quoting and reacting -------------------------------------------------

function testQuoteGoesBeforeWhatIsTyped() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [message(1, {text: 'line one\nline two'})],
  });
  const c = composerOf(chat);
  const quote = button(rowOf(chat, 1), 'quote');
  const text = '> line one\n> line two\nmy answer';
  type(page, c.input, 'my answer', 2);
  take(chat);
  // A press takes the focus to the button; the quote brings it back.
  quote.focus();
  press(page, quote);
  assert.strictEqual(
    text,
    page.win.UserChatFormat.quote('line one\nline two') + 'my answer',
  );
  assert.deepStrictEqual(editOf(c.input), {
    value: text,
    start: text.length,
    end: text.length,
  });
  assert.strictEqual(page.doc.activeElement, c.input);
  key(page, c.input, 'Enter');
  assertSend(taken(chat), text);

  // In an empty box the quote stands alone, to be answered under.
  assert.strictEqual(c.send.disabled, true);
  press(page, quote);
  assert.strictEqual(c.input.value, '> line one\n> line two\n');
  assert.strictEqual(c.send.disabled, false);
}

function testPressOnAReactionPutsTheUsersOwnOnOrOff() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [
      message(1, {
        reactions: [
          {emoji: '👍', users: [PEER]},
          {emoji: '🎉', users: [ME, PEER]},
          {emoji: '❤️', users: [ME]},
        ],
      }),
    ],
  });
  take(chat);
  assert.deepStrictEqual(pills(chat, 1), [
    ['👍', '1', 'false'],
    ['🎉', '2', 'true'],
    ['❤️', '1', 'true'],
  ]);
  // The peer's alone: the user's joins it.
  press(page, pillOf(chat, 1, '👍'));
  assert.deepStrictEqual(pills(chat, 1), [
    ['👍', '2', 'true'],
    ['🎉', '2', 'true'],
    ['❤️', '1', 'true'],
  ]);
  assert.strictEqual(pillOf(chat, 1, '👍').title, 'kim, me reacted with :+1:');
  assert.deepStrictEqual(take(chat), [react(1, '👍', true)]);
  // The user's and the peer's: the user's goes, the peer's stays.
  press(page, pillOf(chat, 1, '🎉'));
  assert.deepStrictEqual(pills(chat, 1), [
    ['👍', '2', 'true'],
    ['🎉', '1', 'false'],
    ['❤️', '1', 'true'],
  ]);
  assert.strictEqual(pillOf(chat, 1, '🎉').title, 'kim reacted with :tada:');
  assert.deepStrictEqual(take(chat), [react(1, '🎉', false)]);
  // The user's alone: the pill goes with it.
  press(page, pillOf(chat, 1, '❤️'));
  assert.deepStrictEqual(pills(chat, 1), [
    ['👍', '2', 'true'],
    ['🎉', '1', 'false'],
  ]);
  assert.deepStrictEqual(take(chat), [react(1, '❤️', false)]);
  // A second press on a pill takes back what the first put there.
  press(page, pillOf(chat, 1, '👍'));
  assert.deepStrictEqual(pills(chat, 1), [
    ['👍', '1', 'false'],
    ['🎉', '1', 'false'],
  ]);
  assert.deepStrictEqual(take(chat), [react(1, '👍', false)]);

  // An emoji nobody used yet, from the picker: a pill of its own,
  // after the others.
  press(page, button(rowOf(chat, 1), 'pick'));
  const cell = chat.view.el.querySelector('.uc-picker-cell');
  const emoji = cell.dataset.char;
  press(page, cell);
  const after = [
    ['👍', '1', 'false'],
    ['🎉', '1', 'false'],
    [emoji, '1', 'true'],
  ];
  assert.deepStrictEqual(pills(chat, 1), after);
  assert.deepStrictEqual(take(chat), [react(1, emoji, true)]);
  // The daemon's word for it changes nothing.
  chat.view.event(
    chatEvent(
      'react',
      message(1, {
        reactions: [
          {emoji: '👍', users: [PEER]},
          {emoji: '🎉', users: [PEER]},
          {emoji, users: [ME]},
        ],
      }),
    ),
  );
  assert.deepStrictEqual(pills(chat, 1), after);
  assert.deepStrictEqual(take(chat), []);
}

// ---- What the view says in passing ----------------------------------------

async function testWhatWasDoneIsSaidInPassing() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [message(1, {text: 'copy me'}), message(2)],
  });
  const said = chat.view.el.querySelector('.uc-say');
  // A place a screen reader reads out, empty until something is said.
  assert.strictEqual(said.getAttribute('role'), 'status');
  assert.strictEqual(said.children.length, 0);
  press(page, button(rowOf(chat, 1), 'copy'));
  await flush();
  assert.deepStrictEqual(page.copied, ['copy me']);
  const first = said.firstChild;
  assert.strictEqual(first.className, 'uc-toast');
  assert.strictEqual(said.textContent, 'Copied the text.');
  // Said again, it is a new element: the stylesheet shows each one
  // for a moment, from the start.
  press(page, button(rowOf(chat, 1), 'copy'));
  await flush();
  assert.strictEqual(said.textContent, 'Copied the text.');
  assert.notStrictEqual(said.firstChild, first);
  // The next thing said takes the place of the last.
  press(page, button(rowOf(chat, 2), 'unread'));
  assert.strictEqual(said.children.length, 1);
  assert.strictEqual(said.textContent, 'Marked as unread from here.');
}

// ---- The thread's composer ------------------------------------------------

function testThreadComposerWritesInItsThread() {
  const page = makePage();
  const root = message(1, {replies: 2, last_reply: message(3).ts});
  const theirs = message(2, {
    thread: 1,
    text: 'a reply',
    reactions: [{emoji: '👍', users: [PEER]}],
  });
  const mine = message(3, {sender: ME, thread: 1, text: 'my reply'});
  const chat = openChat(page, {messages: [root]});
  const c = composerOf(chat);
  const t = composerOf(chat, 'thread');
  openThread(chat, root, [theirs, mine]);
  assert.strictEqual(t.input.placeholder, 'Reply in the thread');

  // What is typed there is sent as a reply, which waits in the thread
  // (userChatPopups.test.js follows it: testReplyIsSentWithItsThread).
  type(page, t.input, 'in the thread');
  key(page, t.input, 'Enter');
  take(chat);

  // The thread's own toolbar, mention button and suggestions.
  select(page, t.input, {value: 'bold', start: 0, end: 4});
  press(page, t.el.querySelector('[data-format="bold"]'));
  assert.strictEqual(t.input.value, '*bold*');
  type(page, t.input, '');
  press(page, button(t.el, 'mention'));
  press(page, t.list.children[0]);
  assert.strictEqual(t.input.value, '@kim ');
  // A reply is quoted into the thread's box, and reacted to.
  press(page, button(rowOf(chat, 2, 'thread'), 'quote'));
  assert.strictEqual(t.input.value, '> a reply\n@kim ');
  take(chat);
  press(page, pillOf(chat, 2, '👍', 'thread'));
  assert.deepStrictEqual(pills(chat, 2, 'thread'), [['👍', '2', 'true']]);
  assert.deepStrictEqual(take(chat), [react(2, '👍', true)]);
  // None of it went into the box of the main composer.
  assert.strictEqual(c.input.value, '');

  // Up in the thread's empty box: the user's last reply the daemon has.
  type(page, t.input, '');
  key(page, t.input, 'ArrowUp');
  assert.strictEqual(t.input.value, 'my reply');
  assert.deepStrictEqual(editing(chat, 'thread'), ['m3']);
  assert.strictEqual(t.editBar.hidden, false);
  assert.strictEqual(c.editBar.hidden, true);
  // Escape ends the edit, not the thread.
  key(page, t.input, 'Escape');
  assert.strictEqual(t.editBar.hidden, true);
  assert.strictEqual(chat.thread.el.hidden, false);
  // The reply's Edit button, the Cancel of the thread's bar, a save.
  press(page, button(rowOf(chat, 3, 'thread'), 'edit'));
  assert.strictEqual(t.editBar.hidden, false);
  press(page, button(t.editBar, 'editCancel'));
  assert.strictEqual(t.editBar.hidden, true);
  press(page, button(rowOf(chat, 3, 'thread'), 'edit'));
  type(page, t.input, 'my reply, changed');
  press(page, t.send);
  assert.deepStrictEqual(take(chat), [edited(3, 'my reply, changed')]);
}

// ---- Recording a clip -----------------------------------------------------

function testRecordButtonsAreThereWhereTheBrowserCanRecord() {
  const all = [
    ['audio', 'Record an audio clip'],
    ['video', 'Record a video clip'],
    ['screen', 'Record the screen'],
  ];
  for (const [options, kinds] of [
    [{}, all],
    // A browser that cannot share the screen.
    [{display: false}, all.slice(0, 2)],
    // A browser without MediaRecorder.
    [{recorder: false}, []],
    // A recorder, but no devices to record from.
    [{before: dropMediaDevices}, []],
  ]) {
    const chat = openChat(makePage(options));
    for (const pane of ['main', 'thread']) {
      const buttons = chat[pane].el.querySelectorAll('[data-act="record"]');
      assert.deepStrictEqual(
        Array.from(buttons, b => [
          b.dataset.kind,
          b.getAttribute('aria-label'),
        ]),
        kinds,
        Object.keys(options).join(),
      );
      // Files and snippets can be added in any browser.
      assert.strictEqual(adders(chat, pane).length, kinds.length + 2);
    }
  }
}

async function testAudioClipIsRecordedAndAttached() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  take(chat);
  assert.strictEqual(c.bar.hidden, true);
  press(page, recordButton(chat, 'audio'));
  // The browser is asked for the microphone alone; meanwhile the bar
  // says so, with the two ways out, the first of them focused.
  assert.deepStrictEqual(
    page.media.asked.map(ask => [ask.kind, plain(ask.constraints)]),
    [['user', {audio: true, video: false}]],
  );
  assert.strictEqual(c.bar.hidden, false);
  assert.deepStrictEqual(barOf(c), ['Waiting for permission…', '0:00 / 5:00']);
  assert.deepStrictEqual(
    Array.from(c.bar.querySelectorAll('button'), b => b.textContent),
    ['Cancel', 'Done'],
  );
  assert.strictEqual(page.doc.activeElement, button(c.bar, 'recCancel'));

  const stream = page.media.grant(1);
  await flush();
  const recorder = page.media.recorders[0];
  assert.strictEqual(page.media.recorders.length, 1);
  assert.strictEqual(recorder.stream, stream);
  assert.strictEqual(recorder.state, 'recording');
  assert.deepStrictEqual(barOf(c), ['Audio clip', '0:00 / 5:00']);
  assert.strictEqual(
    c.bar.querySelector('.uc-rec-time').getAttribute('role'),
    'timer',
  );
  // Sound has nothing to look at.
  assert.strictEqual(c.bar.querySelector('video'), null);
  // The bar was made again: the focus is on its Cancel, as before.
  const cancel = button(c.bar, 'recCancel');
  assert.strictEqual(page.doc.activeElement, cancel);

  // The time goes with the clock; the buttons stay the ones they are.
  recorder.emit('au');
  advance(page, 5400);
  recorder.emit('dio');
  assert.deepStrictEqual(barOf(c), ['Audio clip', '0:05 / 5:00']);
  assert.strictEqual(button(c.bar, 'recCancel'), cancel);
  advance(page, 60000);
  assert.deepStrictEqual(barOf(c), ['Audio clip', '1:05 / 5:00']);

  press(page, button(c.bar, 'recDone'));
  assert.strictEqual(recorder.state, 'inactive');
  await flush();
  // The bar is gone, the microphone is let go, the focus is in the box.
  assert.strictEqual(c.bar.hidden, true);
  assert.strictEqual(c.bar.children.length, 0);
  assert.strictEqual(stream.tracks[0].stopped, true);
  assert.strictEqual(page.doc.activeElement, c.input);
  // The clip is a file of the next message.
  assert.strictEqual(c.chips.hidden, false);
  assert.deepStrictEqual(chipNames(c), ['Audio clip.webm']);
  await finishUploads(chat);
  assertClip(taken(chat), 'Audio clip.webm', 'audio/webm', 'audio', {
    clip: 'audio',
    duration: 65,
  });
  key(page, c.input, 'Enter');
  assertSend(taken(chat), '', {files: [100]});
}

async function testVideoAndScreenShowWhatIsRecorded() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  page.media.mimeType = 'video/webm;codecs=vp9,opus';
  for (const [kind, asked, label] of [
    // The camera with its microphone.
    ['video', ['user', {audio: true, video: true}], 'Video clip'],
    // The screen, with its sound where the browser shares it.
    ['screen', ['display', {video: true, audio: true}], 'Screen recording'],
  ]) {
    press(page, recordButton(chat, kind));
    assert.deepStrictEqual(
      page.media.asked.map(ask => [ask.kind, plain(ask.constraints)]),
      [asked],
    );
    assert.strictEqual(c.bar.querySelector('video'), null);
    // The user goes on typing while the browser asks: the focus is
    // not taken from the text box when the recording starts.
    c.input.focus();
    const stream = page.media.grant(2);
    await flush();
    assert.strictEqual(page.doc.activeElement, c.input);
    assert.deepStrictEqual(barOf(c), [label, '0:00 / 5:00']);
    // A look at what is recorded, without its sound.
    const preview = c.bar.querySelector('video.uc-rec-preview');
    assert.strictEqual(preview.srcObject, stream);
    assert.strictEqual(preview.muted, true);
    assert.strictEqual(preview.autoplay, true);
    assert.strictEqual(preview.hasAttribute('playsinline'), true);
    press(page, button(c.bar, 'recCancel'));
    await flush();
    assert.strictEqual(c.bar.hidden, true);
    assert.ok(stream.tracks.every(track => track.stopped));
    assert.strictEqual(page.doc.activeElement, c.input);
  }
}

async function testClipIsNamedAfterItsKindAndContainer() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  take(chat);
  for (const [kind, mimeType, name, mime] of CLIPS) {
    page.media.mimeType = mimeType;
    const {recorder} = await startRecording(chat, kind, 1);
    recorder.emit('clip');
    advance(page, 2000);
    press(page, button(c.bar, 'recDone'));
    await flush();
    assert.deepStrictEqual(chipNames(c), [name], kind + ' ' + mimeType);
    assertClip(taken(chat), name, mime, 'clip', {clip: kind, duration: 2});
    // Off the message again, for the next clip.
    press(page, button(c.chips, 'unattach'));
    take(chat);
  }
}

async function testRecorderIsAskedForWhatThePagePlaysAndWhatFits() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  for (const [kind, formats, options] of RECORDERS) {
    page.media.formats = formats;
    const {recorder} = await startRecording(chat, kind, 1);
    assert.deepStrictEqual(plain(recorder.options), options, kind);
    press(page, button(c.bar, 'recCancel'));
    await flush();
  }
  // The button of the bar that had the focus while the browser asked
  // has it when the bar is made again for the recording.
  press(page, recordButton(chat, 'audio'));
  button(c.bar, 'recDone').focus();
  page.media.grant(1);
  await flush();
  assert.strictEqual(page.doc.activeElement, button(c.bar, 'recDone'));
}

async function testRecordingEndsWhenTheClipWouldNotFitIntoAFile() {
  const page = makePage();
  const chat = openChat(page, {
    limits: {fileBytes: 10, textChars: 40000, filesPerMessage: 10},
  });
  const c = composerOf(chat);
  const cut =
    'The recording ended at 10 B, the largest file a message can hold.';
  take(chat);
  const {stream, recorder} = await startRecording(chat, 'audio', 1);
  recorder.emit('12345');
  recorder.emit('67890');
  assert.strictEqual(recorder.state, 'recording');
  // The slice that would make eleven bytes ends the recording; it
  // and what the recorder hands over after it are left out.
  recorder.emit('x');
  assert.strictEqual(recorder.state, 'inactive');
  recorder.emit('y');
  await flush();
  assert.strictEqual(c.bar.hidden, true);
  assert.strictEqual(stream.tracks[0].stopped, true);
  assert.deepStrictEqual(chipNames(c), ['Audio clip.webm']);
  assert.strictEqual(noticeOf(c), cut);
  assertClip(taken(chat), 'Audio clip.webm', 'audio/webm', '1234567890', {
    clip: 'audio',
    duration: 0,
  });

  // The rest a recorder hands over once it was told to stop is
  // weighed too (a recorder that is not recording cannot be stopped).
  press(page, button(c.chips, 'unattach'));
  take(chat);
  const second = await startRecording(chat, 'audio', 1);
  second.recorder.emit('12345678');
  press(page, button(c.bar, 'recDone'));
  second.recorder.emit('rest');
  await flush();
  assert.strictEqual(noticeOf(c), cut);
  assertClip(taken(chat), 'Audio clip.webm', 'audio/webm', '12345678', {
    clip: 'audio',
    duration: 0,
  });
}

async function testClipHasItsPlaceInTheMessage() {
  const page = makePage();
  const root = message(1);
  const chat = openChat(page, {
    messages: [root],
    limits: {fileBytes: 26214400, textChars: 40000, filesPerMessage: 1},
  });
  const c = composerOf(chat);
  const t = composerOf(chat, 'thread');
  const full = 'A message holds at most 1 files.';
  const file = name => [fileOf(page, name, 'application/octet-stream', 'abc')];
  openThread(chat, root, []);
  // A message that is full records nothing: the browser is not asked
  // and the focus stays where it is.
  choose(page, c.el.querySelector('.uc-file-input'), file('a.bin'));
  c.input.focus();
  press(page, recordButton(chat, 'audio'));
  assert.strictEqual(noticeOf(c), full);
  assert.strictEqual(page.media.asked.length, 0);
  assert.strictEqual(c.bar.hidden, true);
  assert.strictEqual(page.doc.activeElement, c.input);
  press(page, button(c.chips, 'unattach'));

  // The clip that is being recorded for the reply has its place: a
  // file chosen for the reply meanwhile is the one that is refused,
  // a file for the other message is not.
  press(page, recordButton(chat, 'audio', 'thread'));
  page.media.grant(1);
  await flush();
  choose(page, t.el.querySelector('.uc-file-input'), file('b.bin'));
  assert.strictEqual(noticeOf(t), full);
  assert.deepStrictEqual(chipNames(t), []);
  choose(page, c.el.querySelector('.uc-file-input'), file('c.bin'));
  assert.deepStrictEqual(chipNames(c), ['c.bin']);
  page.media.recorders[0].emit('reply');
  press(page, button(t.bar, 'recDone'));
  await flush();
  assert.deepStrictEqual(chipNames(t), ['Audio clip.webm']);
  assert.strictEqual(noticeOf(t), '');
}

async function testClipMadeWhileTheChatIsAwayIsAttachedWhenItIsBack() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  const {recorder} = await startRecording(chat, 'audio', 1);
  recorder.emit('kept');
  // The machine stops answering while the clip is recorded.
  chat.view.reconnect();
  advance(page, 20000);
  take(chat);
  press(page, button(c.bar, 'recDone'));
  await flush();
  // The clip is neither refused nor lost: it waits for the chat.
  assert.strictEqual(c.bar.hidden, true);
  assert.strictEqual(
    noticeOf(c),
    'The clip is attached when the chat is open.',
  );
  assert.deepStrictEqual(chipNames(c), []);
  assert.deepStrictEqual(take(chat), []);
  press(page, button(chat.view.el, 'reopen'));
  chat.view.event(opened({}));
  await flush();
  assert.deepStrictEqual(chipNames(c), ['Audio clip.webm']);
  assert.strictEqual(noticeOf(c), '');
  const upload = take(chat).find(cmd => cmd.type === 'userChatUpload');
  assertClip(upload, 'Audio clip.webm', 'audio/webm', 'kept', {
    clip: 'audio',
    duration: 20,
  });
  // Once: another answer to an open attaches nothing more.
  chat.view.event(opened({}));
  await flush();
  assert.deepStrictEqual(chipNames(c), ['Audio clip.webm']);
}

async function testCancelAttachesNothing() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  take(chat);
  // While it records.
  const {stream, recorder} = await startRecording(chat, 'audio', 1);
  recorder.emit('not kept');
  press(page, button(c.bar, 'recCancel'));
  assert.strictEqual(recorder.state, 'inactive');
  await flush();
  assert.strictEqual(c.bar.hidden, true);
  assert.strictEqual(stream.tracks[0].stopped, true);

  // While the browser still asks: the bar goes at once, and the
  // stream that comes all the same is let go unrecorded.
  press(page, recordButton(chat, 'video'));
  press(page, button(c.bar, 'recCancel'));
  assert.strictEqual(c.bar.hidden, true);
  assert.ok(adders(chat).every(b => !b.disabled));
  const late = page.media.grant(2);
  await flush();
  assert.ok(late.tracks.every(track => track.stopped));
  assert.strictEqual(page.media.recorders.length, 1);
  assert.strictEqual(c.bar.hidden, true);

  // A refusal that comes after Cancel is not news either.
  press(page, recordButton(chat, 'audio'));
  press(page, button(c.bar, 'recCancel'));
  page.media.refuse('NotAllowedError');
  await flush();
  assert.strictEqual(noticeOf(c), '');

  // Done before the browser answered: there is nothing to keep.
  press(page, recordButton(chat, 'audio'));
  press(page, button(c.bar, 'recDone'));
  assert.strictEqual(c.bar.hidden, true);
  const unused = page.media.grant(1);
  await flush();
  assert.strictEqual(unused.tracks[0].stopped, true);

  // Cancelled and asked again before the browser answered the first
  // time: the first stream is let go, the second is recorded.
  press(page, recordButton(chat, 'audio'));
  press(page, button(c.bar, 'recCancel'));
  press(page, recordButton(chat, 'audio'));
  const first = page.media.grant(1);
  await flush();
  assert.strictEqual(first.tracks[0].stopped, true);
  assert.deepStrictEqual(barOf(c), ['Waiting for permission…', '0:00 / 5:00']);
  const second = page.media.grant(1);
  await flush();
  assert.strictEqual(second.tracks[0].stopped, false);
  assert.deepStrictEqual(barOf(c), ['Audio clip', '0:00 / 5:00']);
  press(page, button(c.bar, 'recCancel'));
  await flush();
  assert.strictEqual(second.tracks[0].stopped, true);

  // Nothing of all that was attached, said or sent.
  assert.strictEqual(c.chips.hidden, true);
  assert.strictEqual(noticeOf(c), '');
  assert.deepStrictEqual(take(chat), []);
}

async function testEmptyRecordingAttachesNothing() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  take(chat);
  const {stream} = await startRecording(chat, 'audio', 1);
  // Done at once: the recorder has nothing to hand over.
  press(page, button(c.bar, 'recDone'));
  await flush();
  assert.strictEqual(c.bar.hidden, true);
  assert.strictEqual(stream.tracks[0].stopped, true);
  assert.strictEqual(c.chips.hidden, true);
  assert.strictEqual(c.send.disabled, true);
  assert.deepStrictEqual(take(chat), []);
}

async function testRecordingEndsByItselfAfterFiveMinutes() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  take(chat);
  const {stream, recorder} = await startRecording(chat, 'audio', 1);
  recorder.emit('long');
  advance(page, 299500);
  assert.deepStrictEqual(barOf(c), ['Audio clip', '4:59 / 5:00']);
  assert.strictEqual(recorder.state, 'recording');
  advance(page, 500);
  assert.deepStrictEqual(barOf(c), ['Audio clip', '5:00 / 5:00']);
  assert.strictEqual(recorder.state, 'inactive');
  await flush();
  assert.strictEqual(c.bar.hidden, true);
  assert.strictEqual(stream.tracks[0].stopped, true);
  assert.deepStrictEqual(chipNames(c), ['Audio clip.webm']);
  assertClip(taken(chat), 'Audio clip.webm', 'audio/webm', 'long', {
    clip: 'audio',
    duration: 300,
  });
  // The clock of the recording no longer runs.
  assert.strictEqual(page.timers.size, IDLE_TIMERS);
}

async function testClipIsKeptWhenTheUserStopsSharing() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  take(chat);
  page.media.mimeType = 'video/webm';
  // The screen and its sound: two tracks.
  const {stream, recorder} = await startRecording(chat, 'screen', 2);
  recorder.emit('begin');
  advance(page, 3000);
  // The browser's own "Stop sharing": both tracks end, then the
  // recorder hands over what it had not handed over yet, and stops.
  stream.tracks[0].end();
  stream.tracks[1].end();
  recorder.emit('+end');
  await flush();
  assert.strictEqual(recorder.state, 'inactive');
  assert.strictEqual(c.bar.hidden, true);
  assert.ok(stream.tracks.every(track => track.stopped));
  assert.deepStrictEqual(chipNames(c), ['Screen recording.webm']);
  assertClip(taken(chat), 'Screen recording.webm', 'video/webm', 'begin+end', {
    clip: 'screen',
    duration: 3,
  });

  // A browser may stop the recorder itself when its tracks end,
  // before it says that they ended: the clip is whole all the same.
  press(page, button(c.chips, 'unattach'));
  take(chat);
  const again = await startRecording(chat, 'screen', 1);
  again.recorder.emit('begin');
  again.recorder.stop();
  again.stream.tracks[0].end();
  again.recorder.emit('+end');
  await flush();
  assertClip(taken(chat), 'Screen recording.webm', 'video/webm', 'begin+end', {
    clip: 'screen',
    duration: 0,
  });

  // One track ends, the recorder stops, and only then the browser
  // says that the other track ended: no recording is left to end.
  press(page, button(c.chips, 'unattach'));
  take(chat);
  const last = await startRecording(chat, 'screen', 2);
  last.recorder.emit('whole');
  last.stream.tracks[0].end();
  await flush();
  assert.deepStrictEqual(chipNames(c), ['Screen recording.webm']);
  last.stream.tracks[1].end();
  await flush();
  assert.deepStrictEqual(chipNames(c), ['Screen recording.webm']);
  assert.strictEqual(c.bar.hidden, true);
  assert.strictEqual(noticeOf(c), '');
  assertClip(taken(chat), 'Screen recording.webm', 'video/webm', 'whole', {
    clip: 'screen',
    duration: 0,
  });
}

async function testRefusedRecordingIsExplained() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  take(chat);
  for (const [name, sentence] of [
    ['NotAllowedError', 'The browser did not allow the recording.'],
    ['NotFoundError', 'No microphone or camera was found.'],
    ['NotReadableError', 'The recording could not start.'],
  ]) {
    press(page, recordButton(chat, 'video'));
    // A new try takes the sentence of the last one away.
    assert.strictEqual(noticeOf(c), '');
    page.media.refuse(name);
    await flush();
    assert.strictEqual(noticeOf(c), sentence);
    assert.strictEqual(c.bar.hidden, true);
    assert.ok(adders(chat).every(b => !b.disabled));
    // The focus was on the bar's Cancel, which is gone.
    assert.strictEqual(page.doc.activeElement, c.input);
  }
  assert.strictEqual(page.media.recorders.length, 0);
  assert.deepStrictEqual(take(chat), []);
}

async function testStreamThatCannotBeRecordedIsExplained() {
  // The recorder cannot be made for the stream, or it is made and
  // cannot start on it.
  for (const options of [{recorder: 'throws'}, {before: refuseToStart}]) {
    const page = makePage(options);
    const chat = openChat(page);
    const c = composerOf(chat);
    take(chat);
    press(page, recordButton(chat, 'video'));
    const stream = page.media.grant(2);
    await flush();
    const what = Object.keys(options).join();
    assert.strictEqual(noticeOf(c), 'The recording could not start.', what);
    assert.strictEqual(c.bar.hidden, true);
    // The camera and the microphone are let go.
    assert.ok(stream.tracks.every(track => track.stopped));
    assert.ok(adders(chat).every(b => !b.disabled));
    assert.strictEqual(page.doc.activeElement, c.input);
    assert.strictEqual(page.timers.size, IDLE_TIMERS);
    assert.deepStrictEqual(take(chat), []);
  }
}

async function testNothingElseIsAddedWhileItRecords() {
  const page = makePage();
  const root = message(1);
  const chat = openChat(page, {messages: [root]});
  const c = composerOf(chat);
  const t = composerOf(chat, 'thread');
  const all = adders(chat).concat(adders(chat, 'thread'));
  openThread(chat, root, []);
  assert.strictEqual(all.length, 10);
  assert.ok(all.every(b => !b.disabled));
  // From the moment the browser is asked, in both composers.
  press(page, recordButton(chat, 'audio'));
  assert.ok(all.every(b => b.disabled));
  // The other buttons are as they were, and only the composer that
  // records shows the bar.
  assert.strictEqual(button(c.el, 'emoji').disabled, false);
  assert.strictEqual(button(c.el, 'mention').disabled, false);
  assert.strictEqual(t.bar.hidden, true);
  page.media.grant(1);
  await flush();
  assert.ok(all.every(b => b.disabled));
  assert.strictEqual(t.bar.hidden, true);
  // A press on one of them starts nothing.
  press(page, recordButton(chat, 'video', 'thread'));
  assert.strictEqual(page.media.asked.length, 0);
  page.media.recorders[0].emit('main');
  press(page, button(c.bar, 'recDone'));
  await flush();
  assert.ok(all.every(b => !b.disabled));

  // A clip recorded from the thread's composer is a file of the reply.
  press(page, recordButton(chat, 'audio', 'thread'));
  assert.strictEqual(t.bar.hidden, false);
  assert.strictEqual(c.bar.hidden, true);
  assert.strictEqual(page.doc.activeElement, button(t.bar, 'recCancel'));
  page.media.grant(1);
  await flush();
  page.media.recorders[1].emit('reply');
  press(page, button(t.bar, 'recDone'));
  await flush();
  assert.deepStrictEqual(chipNames(t), ['Audio clip.webm']);
  assert.deepStrictEqual(chipNames(c), ['Audio clip.webm']);
  assert.strictEqual(page.doc.activeElement, t.input);
}

async function testDisposeEndsARecording() {
  const page = makePage();
  const chat = openChat(page);
  const c = composerOf(chat);
  take(chat);
  const {stream, recorder} = await startRecording(chat, 'video', 2);
  recorder.emit('lost');
  advance(page, 2000);
  assert.deepStrictEqual(barOf(c), ['Video clip', '0:02 / 5:00']);
  // The tab is closed: the camera is let go and the clock stops.
  chat.view.dispose();
  assert.ok(stream.tracks.every(track => track.stopped));
  assert.strictEqual(page.timers.size, 0);
  advance(page, 5000);
  assert.deepStrictEqual(barOf(c), ['Video clip', '0:02 / 5:00']);
  // The recorder stops, its tracks being stopped: what it hands over
  // then is nobody's.
  recorder.stop();
  await flush();
  assert.deepStrictEqual(take(chat), []);

  // Closed while the browser still asked: the stream that comes is
  // let go, and a refusal is said to nobody.
  for (const answer of ['grant', 'refuse']) {
    const other = openChat(page);
    press(page, recordButton(other, 'audio'));
    other.view.dispose();
    const late = answer === 'grant' ? page.media.grant(1) : null;
    if (!late) page.media.refuse('NotAllowedError');
    await flush();
    assert.strictEqual(!late || late.tracks[0].stopped, true);
    assert.strictEqual(noticeOf(composerOf(other)), '');
    assert.strictEqual(page.media.recorders.length, 1);
  }

  // A tab that records nothing is closed without a word to anybody.
  const idle = openChat(page);
  take(idle);
  idle.view.dispose();
  assert.deepStrictEqual(take(idle), []);
  assert.strictEqual(page.media.asked.length, 0);
}

(async () => {
  testEnterSendsWhatIsTyped();
  testShiftEnterBreaksTheLine();
  testEnterOfAnInputMethodIsNotTheViews();
  testTextBoxGrowsWithItsText();
  await testSendButtonSaysWhetherThereIsSomethingToSend();
  await testEnterWaitsForTheFiles();
  testWhatIsTypedStaysWhileTheChatReloads();
  testMeAndShrugAreSentAsWritten();
  testTextOverTheLimitIsRefused();
  testNothingIsSentBeforeTheChatIsOpen();
  testFormattingButtons();
  testFormattingTooltipsOnAMac();
  testFormattingShortcuts();
  testColonSuggestsEmoji();
  testSuggestionsAreAListboxOfTheirTextBox();
  testKeysOfTheSuggestions();
  testEscapeClosesTheSuggestionsAndNothingElse();
  testPressOnASuggestionTakesIt();
  testSuggestionsFollowTheCaret();
  testSuggestionsGoWithTheFocusAndTheMessage();
  testSuggestionGoesWhereItWasTyped();
  testSuggestionsGoWhenTheViewRewritesTheBox();
  testAtSuggestsTheMembers();
  testMembersOfOneNameAreSuggestedByAddress();
  testMentionButton();
  testSuggestionsAreShownAsText();
  testTypingNoticesAreSpacedOut();
  testArrowUpEditsTheUsersLastMessage();
  testEditButtonAndTheEKeyEditTheirMessage();
  testDraftComesBackWhenAnEditEnds();
  testEditStartsOverANoticeAndSuggestions();
  testEditThatChangesNothingIsNotSent();
  testEditThatEmptiesAMessageAsksToDeleteIt();
  testArrowUpWithNothingToEdit();
  await testFilesWaitWhileAMessageIsEdited();
  testQuoteGoesBeforeWhatIsTyped();
  testPressOnAReactionPutsTheUsersOwnOnOrOff();
  await testWhatWasDoneIsSaidInPassing();
  testThreadComposerWritesInItsThread();
  testRecordButtonsAreThereWhereTheBrowserCanRecord();
  await testAudioClipIsRecordedAndAttached();
  await testVideoAndScreenShowWhatIsRecorded();
  await testClipIsNamedAfterItsKindAndContainer();
  await testRecorderIsAskedForWhatThePagePlaysAndWhatFits();
  await testRecordingEndsWhenTheClipWouldNotFitIntoAFile();
  await testClipHasItsPlaceInTheMessage();
  await testClipMadeWhileTheChatIsAwayIsAttachedWhenItIsBack();
  await testCancelAttachesNothing();
  await testEmptyRecordingAttachesNothing();
  await testRecordingEndsByItselfAfterFiveMinutes();
  await testClipIsKeptWhenTheUserStopsSharing();
  await testRefusedRecordingIsExplained();
  await testStreamThatCannotBeRecordedIsExplained();
  await testNothingElseIsAddedWhileItRecords();
  await testDisposeEndsARecording();
  console.log('userChatCompose.test.js passed');
})().catch(err => {
  console.error(err);
  process.exit(1);
});

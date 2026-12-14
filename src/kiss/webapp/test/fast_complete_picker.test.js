// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  stubRaf,
  recordTimers,
  fireTimers,
  pickerSections,
} = require('./simplify2_harness');
const {setInput} = require('./attachment_helpers');
const {swipe} = require('./textAutocomplete_helpers');

const openWindows = [];

/**
 * A chat page with synchronous animation frames and recorded 300 ms
 * timers (`timers`, cancellation aware, so the ghost debounce can be
 * fired by hand and a cleared one never fires), closed after its test.
 */
function openPage() {
  let timers = [];
  const page = makePage({
    beforeScripts: win => {
      stubRaf(win);
      timers = recordTimers(win, 300);
    },
  });
  openWindows.push(page.win);
  return {win: page.win, posted: page.posted, timers};
}

function typeChar(win, ch) {
  const inp = win.document.getElementById('task-input');
  inp.value += ch;
  inp.setSelectionRange(inp.value.length, inp.value.length);
  inp.dispatchEvent(new win.Event('input', {bubbles: true}));
  return inp;
}

function picker(win) {
  return win.document.getElementById('autocomplete');
}

function visible(win) {
  return picker(win).style.display === 'block';
}

function items(win) {
  return Array.from(picker(win).querySelectorAll('.ac-item'));
}

const COMPLETIONS = [
  {type: 'task', text: 'fix the parser bug now'},
  {type: 'task', text: 'fix the parser then commit'},
  {type: 'identifier', text: 'fix parse_arguments'},
];

function testCompletionsRendersPicker() {
  const {win} = openPage();
  setInput(win, 'fix');
  // The daemon stamps the requesting connection's id on the reply.
  send(win, {
    type: 'completions',
    completions: COMPLETIONS,
    query: 'fix',
    connId: 'sibling-window-uuid',
  });
  assert.strictEqual(
    visible(win),
    true,
    'completions event must open the picker',
  );
  const its = items(win);
  assert.strictEqual(its.length, COMPLETIONS.length);
  const text = picker(win).textContent;
  assert.ok(text.includes('fix the parser bug now'));
  assert.ok(text.includes('fix parse_arguments'));
  const hl = picker(win).querySelectorAll('strong.ac-hl');
  assert.ok(hl.length >= 1, 'matched prefix must be wrapped in .ac-hl');
  assert.strictEqual(hl[0].textContent, 'fix');
}

function testCompletionsStaleQueryDropped() {
  const {win} = openPage();
  setInput(win, 'fix the new bug');
  send(win, {
    type: 'completions',
    completions: COMPLETIONS,
    query: 'fix',
  });
  assert.strictEqual(
    visible(win),
    false,
    'completions for a stale query must not open the picker',
  );
}

function testCompletionsSuppressedDuringAtMention() {
  const {win} = openPage();
  setInput(win, 'open @util');
  send(win, {
    type: 'completions',
    completions: COMPLETIONS,
    query: 'open @util',
  });
  assert.strictEqual(
    visible(win),
    false,
    'completions must NOT clobber the @-mention file picker',
  );
}

function testCompletionsSuppressedWhenCursorNotAtEnd() {
  const {win} = openPage();
  const inp = setInput(win, 'fix the bug now');
  inp.setSelectionRange(3, 3);
  send(win, {
    type: 'completions',
    completions: COMPLETIONS,
    query: 'fix the bug now',
  });
  assert.strictEqual(
    visible(win),
    false,
    'completions must not appear when the cursor is not at end',
  );
}

function testPickerFollowsTheCaret() {
  // W3 audit 2026-11-12: the picker completes what the caret is in or
  // after.  A caret the user moves away without typing (an arrow key,
  // a click: the browser reports `selectionchange`, no `input`) closes it.
  const openers = {
    draft: win =>
      send(win, {
        type: 'completions',
        completions: [{type: 'task', text: 'abcdefghi'}],
        query: 'abcdef',
      }),
    mention: win =>
      send(win, {
        type: 'files',
        files: [{type: 'file', text: 'util/a.ts'}],
        prefix: 'util',
      }),
    command: (win, inp) => {
      send(win, {type: 'seaCommands', commands: ['write']});
      inp.dispatchEvent(new win.Event('input', {bubbles: true}));
    },
  };
  const opened = (kind, draft, caret) => {
    const {win} = openPage();
    const inp = setInput(win, draft);
    inp.setSelectionRange(caret, caret);
    openers[kind](win, inp);
    assert.strictEqual(visible(win), true, kind + ': the picker opens');
    return {win, inp};
  };
  for (const [kind, draft, caret, movedTo, stays] of [
    ['draft', 'abcdef', 6, 2, false],
    ['draft', 'abcdef', 6, 6, true],
    ['mention', 'open @util now', 10, 7, true],
    ['mention', 'open @util now', 10, 14, false],
    ['command', '/wri now', 4, 2, true],
    ['command', '/wri now', 4, 0, false],
    // Another mention or command word is not the one the picker completes.
    ['mention', '@util and @util', 15, 5, false],
    ['command', '/wri and /wri', 13, 4, false],
  ]) {
    const {win, inp} = opened(kind, draft, caret);
    inp.setSelectionRange(movedTo, movedTo);
    win.document.dispatchEvent(new win.Event('selectionchange'));
    assert.strictEqual(visible(win), stays, kind + ' with the caret at ' + movedTo);
  }
  // A key pressed before that report does not act on the picker either:
  // Tab leaves the draft and the caret as they are.
  const {win, inp} = opened('draft', 'abcdef', 6);
  inp.setSelectionRange(2, 2);
  const tab = new win.KeyboardEvent('keydown', {
    key: 'Tab',
    bubbles: true,
    cancelable: true,
  });
  inp.dispatchEvent(tab);
  assert.strictEqual(inp.value, 'abcdef');
  assert.strictEqual(inp.selectionStart, 2);
  assert.strictEqual(visible(win), false);
  assert.strictEqual(tab.defaultPrevented, false, 'Tab is no longer the picker\'s');
}

function testClickAcceptsCompletion() {
  const {win} = openPage();
  const inp = setInput(win, 'fix');
  send(win, {
    type: 'completions',
    completions: COMPLETIONS,
    query: 'fix',
  });
  const its = items(win);
  its[1].click();
  assert.strictEqual(
    inp.value,
    'fix the parser then commit ',
    'click must replace input with the chosen completion + space',
  );
  assert.strictEqual(
    visible(win),
    false,
    'picker must hide after click-accept',
  );
}

function testArrowDownMovesSelection() {
  const {win} = openPage();
  const inp = setInput(win, 'fix');
  send(win, {
    type: 'completions',
    completions: COMPLETIONS,
    query: 'fix',
  });
  const its = items(win);
  assert.ok(its[0].classList.contains('sel'), 'first item is auto-selected');
  const ev = new win.KeyboardEvent('keydown', {
    key: 'ArrowDown',
    bubbles: true,
    cancelable: true,
  });
  inp.dispatchEvent(ev);
  const its2 = items(win);
  assert.ok(its2[1].classList.contains('sel'));
  assert.ok(!its2[0].classList.contains('sel'));
}

function testTabAcceptsCompletion() {
  const {win} = openPage();
  const inp = setInput(win, 'fix');
  send(win, {
    type: 'completions',
    completions: COMPLETIONS,
    query: 'fix',
  });
  const ev = new win.KeyboardEvent('keydown', {
    key: 'Tab',
    bubbles: true,
    cancelable: true,
  });
  inp.dispatchEvent(ev);
  assert.strictEqual(
    inp.value,
    'fix the parser bug now ',
    'Tab inside picker accepts the selected completion',
  );
  assert.strictEqual(visible(win), false);
  assert.strictEqual(
    ev.defaultPrevented,
    true,
    'Tab inside the picker must not move focus',
  );
}

function testEnterDoesNotAcceptCompletion() {
  const {win, posted} = openPage();
  const inp = setInput(win, 'fix');
  send(win, {
    type: 'completions',
    completions: COMPLETIONS,
    query: 'fix',
  });
  inp.dispatchEvent(
    new win.KeyboardEvent('keydown', {
      key: 'ArrowDown',
      bubbles: true,
      cancelable: true,
    }),
  );
  inp.dispatchEvent(
    new win.KeyboardEvent('keydown', {
      key: 'Enter',
      bubbles: true,
      cancelable: true,
    }),
  );
  const submits = posted.filter(m => m.type === 'submit');
  assert.strictEqual(
    submits.length,
    1,
    'Enter with the picker open must submit the typed text',
  );
  assert.strictEqual(
    submits[0].prompt,
    'fix',
    'Enter must submit what the user typed — never the completion',
  );
  assert.strictEqual(
    visible(win),
    false,
    'the picker must be dismissed by Enter',
  );
  assert.strictEqual(
    inp.value,
    '',
    'submit clears the input; the completion text must not appear',
  );
}

function testEnterAcceptsFileMention() {
  const {win, posted} = openPage();
  const inp = setInput(win, 'open @util');
  send(win, {
    type: 'files',
    files: [
      {type: 'file', text: 'util/index.ts'},
      {type: 'file', text: 'util/parse.ts'},
    ],
    prefix: 'util',
  });
  assert.strictEqual(visible(win), true, 'file picker opens');
  inp.dispatchEvent(
    new win.KeyboardEvent('keydown', {
      key: 'Enter',
      bubbles: true,
      cancelable: true,
    }),
  );
  assert.ok(
    inp.value.indexOf('util/index.ts') !== -1,
    `Enter in the @-mention picker must insert the mention: ${inp.value}`,
  );
  assert.strictEqual(
    posted.filter(m => m.type === 'submit').length,
    0,
    'Enter in the @-mention picker must not submit the message',
  );
}

function testEscapeDismissesPicker() {
  const {win} = openPage();
  const inp = setInput(win, 'fix');
  send(win, {
    type: 'completions',
    completions: COMPLETIONS,
    query: 'fix',
  });
  assert.strictEqual(visible(win), true);
  const ev = new win.KeyboardEvent('keydown', {
    key: 'Escape',
    bubbles: true,
    cancelable: true,
  });
  inp.dispatchEvent(ev);
  assert.strictEqual(visible(win), false);
}

function testEmptyCompletionsHidesPicker() {
  const {win} = openPage();
  setInput(win, 'fix');
  send(win, {
    type: 'completions',
    completions: COMPLETIONS,
    query: 'fix',
  });
  assert.strictEqual(visible(win), true);
  send(win, {
    type: 'completions',
    completions: [],
    query: 'fix',
  });
  assert.strictEqual(
    visible(win),
    false,
    'an empty completions reply must hide the picker',
  );
}

function testGhostStillWorks() {
  const {win} = openPage();
  const inp = setInput(win, 'fix');
  send(win, {type: 'ghost', suggestion: ' the bug', query: 'fix'});
  const overlay = win.document.getElementById('ghost-overlay').textContent;
  assert.ok(
    overlay.includes('the bug'),
    'ghost event must still feed the inline overlay',
  );
  const ev = new win.KeyboardEvent('keydown', {
    key: 'Tab',
    bubbles: true,
    cancelable: true,
  });
  inp.dispatchEvent(ev);
  assert.strictEqual(inp.value, 'fix the bug ');
}

// Audit 2026-11-11 (W1): a ghost reply still on its way when the user
// leaves the composer (blur) or dismisses with Escape stays away until
// the next keystroke, as a completions reply does.  It used to paint
// the suggestion anyway, and the next Tab inserted it into the draft.
function testDismissedGhostReplyStaysAway() {
  for (const dismiss of ['blur', 'Escape']) {
    const {win, posted, timers} = openPage();
    for (const ch of 'fix') typeChar(win, ch);
    fireTimers(timers);
    const asked = posted.filter(m => m.type === 'complete').pop();
    assert.ok(asked && asked.query === 'fix', 'setup: the ghost was asked');
    const inp = win.document.getElementById('task-input');
    const overlay = win.document.getElementById('ghost-overlay');
    const keydown = key =>
      inp.dispatchEvent(
        new win.KeyboardEvent('keydown', {
          key,
          bubbles: true,
          cancelable: true,
        }),
      );
    if (dismiss === 'blur') inp.dispatchEvent(new win.Event('blur'));
    else keydown('Escape');
    send(win, {type: 'ghost', suggestion: ' the bug', query: 'fix'});
    assert.strictEqual(
      overlay.textContent,
      '',
      'BUG: the late reply painted a suggestion dismissed by ' + dismiss,
    );
    keydown('Tab');
    assert.strictEqual(inp.value, 'fix', 'Tab inserts nothing: ' + dismiss);
    // The next keystroke makes suggestions live again.
    typeChar(win, 'e');
    send(win, {type: 'ghost', suggestion: 's it', query: 'fixe'});
    assert.ok(
      overlay.textContent.includes('s it'),
      'typing brings suggestions back: ' + dismiss,
    );
  }
}

// Audit 2026-12-13 (W5-2): the suggestion continues the draft from its
// end, where Tab (or a swipe right) appends it.  A caret moved into the
// draft (a click, an arrow key: `selectionchange`, no `input`) left it
// on screen, or let a reply still on its way paint it, and Tab then
// appended it to a draft that was being edited elsewhere.
function testGhostFollowsTheCaret() {
  for (const [when, caret, reported, gesture] of [
    ['moved before the request', 1, true, 'Tab'],
    ['moved before the request, the timer ahead of its report', 1, false, 'Tab'],
    ['moved before the reply', 1, true, 'Tab'],
    ['moved after the reply', 1, true, 'Tab'],
    ['moved after the reply, Tab ahead of its report', 1, false, 'Tab'],
    ['moved after the reply, a swipe ahead of its report', 1, false, 'swipe'],
    ['left at the end', 3, true, 'swipe'],
  ]) {
    const {win, posted, timers} = openPage();
    const inp = win.document.getElementById('task-input');
    const overlay = win.document.getElementById('ghost-overlay');
    const move = () => {
      inp.setSelectionRange(caret, caret);
      if (reported) win.document.dispatchEvent(new win.Event('selectionchange'));
    };
    for (const ch of 'fix') typeChar(win, ch);
    if (when.includes('request')) move();
    fireTimers(timers);
    assert.strictEqual(
      posted.some(m => m.type === 'complete'),
      !when.includes('request'),
      'a suggestion is asked for while the caret ends the draft: ' + when,
    );
    if (when.includes('before the reply')) move();
    send(win, {type: 'ghost', suggestion: ' the bug', query: 'fix'});
    if (when.includes('after')) move();
    const kept = caret === 3;
    if (reported) {
      assert.strictEqual(overlay.textContent, kept ? 'fix the bug' : '', when);
    }
    const tab = {key: 'Tab', bubbles: true, cancelable: true};
    const taken =
      gesture === 'swipe'
        ? swipe({win}, inp, 10, 10, 100, 10)
        : new win.KeyboardEvent('keydown', tab);
    if (gesture === 'Tab') inp.dispatchEvent(taken);
    assert.strictEqual(inp.value, kept ? 'fix the bug ' : 'fix', when);
    assert.strictEqual(taken.defaultPrevented, kept, gesture + ': ' + when);
    assert.strictEqual(overlay.textContent, '', 'no suggestion is left: ' + when);
  }
}

function testTypingRequestsCompletions() {
  const {win, posted, timers} = openPage();
  const inp = win.document.getElementById('task-input');
  inp.value = 'f';
  inp.setSelectionRange(1, 1);
  inp.dispatchEvent(new win.Event('input', {bubbles: true}));
  typeChar(win, 'i');
  typeChar(win, 'x');
  // Each keystroke re-arms the 300 ms ghost debounce and clears the
  // previous one: only the last keystroke's timer is live.  Fire it.
  const live = timers.filter(t => !t.cleared);
  assert.strictEqual(live.length, 1, "only the last keystroke's debounce is live");
  fireTimers(live);
  const cmd = posted.find(p => p && p.type === 'complete');
  assert.ok(cmd, 'typing must dispatch a ``complete`` command');
  assert.strictEqual(cmd.query, 'fix');
}

function testCompletionsForEmptyInputDoesNotShow() {
  const {win} = openPage();
  setInput(win, '');
  send(win, {
    type: 'completions',
    completions: COMPLETIONS,
    query: '',
  });
  assert.strictEqual(
    visible(win),
    false,
    'completions for an empty query must not open the picker',
  );
}

function testPickerSurvivesMouseDown() {
  const {win} = openPage();
  setInput(win, 'fix');
  send(win, {
    type: 'completions',
    completions: COMPLETIONS,
    query: 'fix',
  });
  const its = items(win);
  const md = new win.MouseEvent('mousedown', {bubbles: true, cancelable: true});
  its[0].dispatchEvent(md);
  // A browser blurs the input on an uncancelled mousedown, which hides
  // the picker; jsdom moves no focus, so the cancel is what is checked.
  assert.strictEqual(md.defaultPrevented, true);
  assert.strictEqual(visible(win), true);
}

function testCompletionsBackCompatNoQuery() {
  const {win} = openPage();
  setInput(win, 'fix');
  send(win, {type: 'completions', completions: COMPLETIONS});
  assert.strictEqual(
    visible(win),
    true,
    'a prefix-less completions reply must still render',
  );
}

function testCompletionsMissingFieldHandled() {
  const {win} = openPage();
  setInput(win, 'fix');
  send(win, {type: 'completions', query: 'fix'});
  assert.strictEqual(
    visible(win),
    false,
    'missing completions field must default to empty list',
  );
}

function testCompletionsIconsPerType() {
  const {win} = openPage();
  setInput(win, 'fix');
  send(win, {
    type: 'completions',
    completions: [
      {type: 'task', text: 'fix history task'},
      {type: 'trick', text: 'fix the issue by writing'},
      {type: 'identifier', text: 'fix_my_variable'},
      {type: 'frequent', text: 'fix a frequent one'},
      // A word or symbol of a task the user ran before.
      {type: 'word', text: 'fixture_loader'},
    ],
    query: 'fix',
  });
  const icons = Array.from(picker(win).querySelectorAll('.ac-icon'));
  assert.strictEqual(icons.length, 5, 'one icon column per item');
  const drawings = icons.map(ic => ic.innerHTML.trim());
  assert.ok(
    drawings.every(d => d.length > 0),
    'every type draws an icon',
  );
  assert.strictEqual(
    new Set(drawings).size,
    5,
    'each completion type has its own icon',
  );
  assert.deepStrictEqual(pickerSections(win), [
    'History',
    'Frequent',
    'Suggestions',
    'From editor',
    'From your tasks',
  ]);
}

function testAcceptWordCompletesTheWordBeingTyped() {
  const {win} = openPage();
  const inp = setInput(win, 'rename the fixt');
  send(win, {
    type: 'completions',
    completions: [
      {type: 'identifier', text: 'fixture_factory'},
      {type: 'word', text: 'fixture_loader'},
    ],
    query: 'rename the fixt',
  });
  // The word replaces the letters of it typed so far, like a symbol
  // of the editor's file does, and the rest of the draft stays.
  items(win)[1].click();
  assert.strictEqual(inp.value, 'rename the fixture_loader ');
  assert.strictEqual(visible(win), false, 'the popup closed');
}

function testAcceptCompletionPreservesTrailingSpace() {
  const {win} = openPage();
  const inp = setInput(win, 'fix');
  send(win, {
    type: 'completions',
    completions: [{type: 'task', text: 'fix that ends in space '}],
    query: 'fix',
  });
  items(win)[0].click();
  assert.strictEqual(
    inp.value,
    'fix that ends in space ',
    'no double-space when item already ends in whitespace',
  );
}

/** Press `name` in the composer. */
function pressKey(win, name) {
  win.document
    .getElementById('task-input')
    .dispatchEvent(new win.KeyboardEvent('keydown', {key: name, bubbles: true, cancelable: true}));
}

/**
 * A mention pasted after a draft whose suggestions are on show is not
 * theirs: the list goes at once, so Enter or Tab pressed before the
 * files arrive puts no suggestion into the mention, and the list of
 * files that comes then accepts its own item.
 */
function testAMentionClosesTheDraftsSuggestions() {
  for (const name of ['Enter', 'Tab']) {
    const {win, posted} = openPage();
    setInput(win, 'fix');
    send(win, {type: 'completions', completions: COMPLETIONS, query: 'fix'});
    assert.strictEqual(visible(win), true, 'precondition: the suggestions are on show');
    const inp = setInput(win, 'fix @a');
    inp.dispatchEvent(new win.Event('input', {bubbles: true}));
    pressKey(win, name);
    // Enter sends the draft as typed; Tab leaves it.
    assert.deepStrictEqual(
      posted.filter(m => m.type === 'submit').map(m => m.prompt).concat(inp.value),
      name === 'Enter' ? ['fix @a', ''] : ['fix @a'],
      name + ': BUG: a suggestion of the draft was accepted into the mention',
    );
    if (name === 'Enter') continue;
    send(win, {type: 'files', files: [{type: 'file', text: 'app.js'}], prefix: 'a'});
    pressKey(win, 'Enter');
    assert.strictEqual(inp.value, 'fix app.js ', "the mention's own list accepts its file");
  }
}

/**
 * The list of files that answers a mention the draft no longer holds
 * closes nothing that opened since: the draft's suggestions stay, with
 * their selection.  The list of a mention that is gone still closes.
 */
function testALateFilesReplyLeavesTheDraftsSuggestions() {
  const {win} = openPage();
  const late = {type: 'files', files: [{type: 'file', text: 'old/notes.md'}], prefix: 'old'};
  const selected = () => items(win).findIndex(el => el.classList.contains('sel'));
  setInput(win, 'fix');
  send(win, {type: 'completions', completions: COMPLETIONS, query: 'fix'});
  pressKey(win, 'ArrowDown');
  send(win, late);
  assert.deepStrictEqual(
    [visible(win), selected()],
    [true, 1],
    "BUG: the files of a mention that is gone closed the draft's suggestions",
  );
  setInput(win, '@old');
  send(win, late);
  assert.strictEqual(picker(win).textContent.includes('old/notes.md'), true);
  setInput(win, 'fix');
  send(win, late);
  assert.strictEqual(visible(win), false, 'the list of the mention that is gone closes');
}

function testEmptyCompletionsDoesNotClobberAtMentionPicker() {
  const {win} = openPage();
  setInput(win, 'open @util');
  send(win, {
    type: 'files',
    files: [
      {type: 'file', text: 'util/index.ts'},
      {type: 'file', text: 'util/parse.ts'},
    ],
    prefix: 'util',
  });
  assert.strictEqual(
    visible(win),
    true,
    'precondition: file picker is open after `files` reply',
  );
  send(win, {
    type: 'completions',
    completions: [],
    query: 'open @util',
  });
  assert.strictEqual(
    visible(win),
    true,
    'empty completions reply must NOT close the file picker',
  );
  assert.ok(
    items(win).length >= 2,
    'file picker items must be preserved',
  );
}

function testIdentifierAcceptPreservesExistingText() {
  const {win} = openPage();
  const inp = setInput(win, 'please fix the bug in parse_arg');
  send(win, {
    type: 'completions',
    completions: [{type: 'identifier', text: 'parse_arguments'}],
    query: 'please fix the bug in parse_arg',
  });
  const ev = new win.KeyboardEvent('keydown', {
    key: 'Tab',
    bubbles: true,
    cancelable: true,
  });
  inp.dispatchEvent(ev);
  assert.strictEqual(
    inp.value,
    'please fix the bug in parse_arguments ',
    'accepting an identifier completion must keep the existing text',
  );
}

function testTrickAcceptPreservesEarlierSentences() {
  const {win} = openPage();
  const inp = setInput(win, 'Fix the crash. Then rep');
  send(win, {
    type: 'completions',
    completions: [
      {
        type: 'trick',
        text: 'Then reproduce the issue by writing an end-to-end test',
      },
    ],
    query: 'Fix the crash. Then rep',
  });
  items(win)[0].click();
  assert.strictEqual(
    inp.value,
    'Fix the crash. Then reproduce the issue by writing an ' +
      'end-to-end test ',
    'accepting a trick completion must keep earlier sentences',
  );
}

function testIdentifierClickAcceptPreservesExistingText() {
  const {win} = openPage();
  const inp = setInput(win, 'rename self.old_na');
  send(win, {
    type: 'completions',
    completions: [{type: 'identifier', text: 'self.old_name'}],
    query: 'rename self.old_na',
  });
  items(win)[0].click();
  assert.strictEqual(
    inp.value,
    'rename self.old_name ',
    'click-accepting an identifier completion must keep the existing text',
  );
}

const tests = [
  testCompletionsRendersPicker,
  testCompletionsStaleQueryDropped,
  testCompletionsSuppressedDuringAtMention,
  testCompletionsSuppressedWhenCursorNotAtEnd,
  testPickerFollowsTheCaret,
  testClickAcceptsCompletion,
  testArrowDownMovesSelection,
  testTabAcceptsCompletion,
  testEnterDoesNotAcceptCompletion,
  testEnterAcceptsFileMention,
  testEscapeDismissesPicker,
  testEmptyCompletionsHidesPicker,
  testGhostStillWorks,
  testDismissedGhostReplyStaysAway,
  testGhostFollowsTheCaret,
  testTypingRequestsCompletions,
  testCompletionsForEmptyInputDoesNotShow,
  testPickerSurvivesMouseDown,
  testCompletionsBackCompatNoQuery,
  testCompletionsMissingFieldHandled,
  testCompletionsIconsPerType,
  testAcceptWordCompletesTheWordBeingTyped,
  testAcceptCompletionPreservesTrailingSpace,
  testEmptyCompletionsDoesNotClobberAtMentionPicker,
  testAMentionClosesTheDraftsSuggestions,
  testALateFilesReplyLeavesTheDraftsSuggestions,
  testIdentifierAcceptPreservesExistingText,
  testTrickAcceptPreservesEarlierSentences,
  testIdentifierClickAcceptPreservesExistingText,
];

function main() {
  let failed = 0;
  for (const t of tests) {
    try {
      t();
      console.log('PASS', t.name);
    } catch (err) {
      failed += 1;
      console.error('FAIL', t.name);
      console.error(err && err.stack ? err.stack : err);
    } finally {
      while (openWindows.length) openWindows.pop().close();
    }
  }
  if (failed) {
    console.error(failed + ' test(s) failed');
    process.exit(1);
  }
  console.log('All ' + tests.length + ' tests passed');
}

main();

// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

/* global require */

'use strict';

// End-to-end (jsdom) tests of the autocomplete of the text boxes other
// than the composer (media/textAutocomplete.js, window.TextAutocomplete)
// and of what main.js does with it.
//
// The first part runs the real module in a page of boxes of every sort,
// used as its user does: the box that takes the keyboard is served, a
// box that takes no free text is not; what is typed is sent to the
// daemon once the typing rests and the answer is painted grey after the
// text; Tab and a swipe to the right take it, any other key drops it;
// "@" lists the users' addresses; the button turns the ghost text of a
// kind of box off and on, for this browser and its other windows.
//
// The second part runs the real chat.html, main.css and main.js with
// the module over a recording transport: the boxes of the page are
// served and the composer is not, a request goes out through the
// page's connection and its answer is the box's alone, and the people
// the page names are whom "@" completes, in a box and, after the
// files, in the composer.
//
// test/textAutocomplete.coverage.js requires that this suite runs every
// byte of the module's `textAutocomplete-coverage` region and of
// main.js's regions of that name.  The pages and what a user does on
// them are in textAutocomplete_helpers.js.

const assert = require('assert');
const harness = require('./simplify2_harness');
const {
  ANN,
  BOB,
  KEY,
  PEOPLE,
  FIRST_EIGHT,
  WHILE_ON,
  WHILE_OFF,
  CTRL_SPACE,
  SERVED,
  NOT_SERVED,
  HEARD,
  boxesPage,
  chatPage,
  onPage,
  main,
  turn,
  focus,
  served,
  type,
  moveCaret,
  key,
  rest,
  reply,
  offer,
  ghost,
  listed,
  shows,
  press,
  touch,
  swipe,
  machinesEvent,
  composerList,
  mention,
} = require('./textAutocomplete_helpers');

const {send, byId, ofType} = harness;

// ---- The module, in a page of boxes of every sort -------------------------

onPage(
  'the box that takes the keyboard is served while it keeps it; a box that takes no free text is left alone',
  boxesPage,
  page => {
    assert.strictEqual(
      page.doc.querySelector('[class^="kiss-ta"]'),
      null,
      'nothing is added to a page before a box is served',
    );
    for (const selector of SERVED) {
      focus(page, selector);
      assert.strictEqual(served(page), true, selector + ' is served');
      assert.deepStrictEqual(shows(page), WHILE_ON);
    }
    for (const selector of NOT_SERVED) {
      focus(page, '#search');
      focus(page, selector);
      assert.strictEqual(served(page), false, selector + ' is left alone');
    }
    // The keyboard leaves the page's boxes altogether.
    const box = focus(page, '#search');
    box.blur();
    assert.strictEqual(served(page), false);
    // What is shown is the module's alone: no box was changed.
    const btn = page.doc.querySelector('.kiss-ta-btn');
    assert.deepStrictEqual(
      [btn.type, btn.tabIndex, btn.parentElement.className],
      ['button', -1, 'kiss-ta-layer'],
    );
    assert.strictEqual(
      page.doc.querySelector('main').querySelectorAll('[class^="kiss-ta"]')
        .length,
      0,
    );
  },
);

onPage(
  'what is typed is sent to the daemon once the typing rests; the answer is painted grey after the text and Tab takes it',
  boxesPage,
  page => {
    const box = focus(page, '#search');
    type(page, box, 'f');
    type(page, box, ' f ');
    assert.deepStrictEqual(rest(page), [], 'one letter is nothing to continue');
    type(page, box, 'fi');
    type(page, box, 'fix');
    assert.deepStrictEqual(page.asked, [], 'not before the typing rests');
    assert.deepStrictEqual(
      rest(page),
      ['fix'],
      'once, for what the typing rested on',
    );
    assert.deepStrictEqual(Object.entries(page.asked[0]), [
      ['query', 'fix'],
      ['tabId', 'text-autocomplete-1'],
    ]);

    // An answer to somebody else, to an older text, of another kind, or
    // from a frame of the page is not this box's.
    const frame = byId(page.win, 'frame').contentWindow;
    for (const over of [
      {tabId: 'tab-1'},
      {query: 'fi'},
      {type: 'completions'},
    ]) {
      reply(page, ' the bug', over);
      assert.strictEqual(ghost(page), '', JSON.stringify(over));
    }
    const forged = {
      type: 'ghost',
      suggestion: ' the bug',
      query: 'fix',
      tabId: 'text-autocomplete-1',
    };
    page.win.dispatchEvent(
      new page.win.MessageEvent('message', {data: forged, source: frame}),
    );
    assert.strictEqual(ghost(page), '', 'a frame of the page');
    page.win.dispatchEvent(new page.win.MessageEvent('message', {data: null}));
    assert.strictEqual(ghost(page), '');
    reply(page, undefined);
    assert.strictEqual(ghost(page), '');

    // The answer: a box of one line takes its first line.
    const own = {...forged, suggestion: ' the bug\nand the next'};
    page.win.dispatchEvent(
      new page.win.MessageEvent('message', {data: own, source: page.win}),
    );
    assert.strictEqual(ghost(page), ' the bug');
    const mirror = page.doc.querySelector('.kiss-ta-ghost');
    assert.deepStrictEqual(
      [
        mirror.textContent,
        mirror.getAttribute('aria-hidden'),
        mirror.classList.contains('kiss-ta-line'),
      ],
      ['fix the bug', 'true', true],
      'after a copy of the text, set as the box sets its own',
    );
    assert.strictEqual(mirror.style.fontSize, '17px');

    // Tab takes it: the text is the box's, as if typed.
    const heard = page.inputs;
    const tab = key(page, box, 'Tab');
    assert.deepStrictEqual(
      [box.value, box.selectionStart, ghost(page)],
      ['fix the bug', 11, ''],
    );
    assert.deepStrictEqual(
      [tab.defaultPrevented, page.keys, page.inputs - heard],
      [true, [], 1],
    );
    assert.deepStrictEqual(
      rest(page),
      ['fix the bug'],
      'and is continued in turn',
    );

    // Nothing is asked for a text the caret does not end.
    type(page, box, 'fix the bug', 3);
    assert.deepStrictEqual(rest(page), []);

    // A text of several lines takes all that is offered.
    const note = focus(page, '#note');
    offer(page, note, 'fix', ' the bug\nand the next');
    assert.strictEqual(
      page.asked[0].tabId,
      'text-autocomplete-2',
      'each box asks under its own name',
    );
    assert.strictEqual(
      page.doc
        .querySelector('.kiss-ta-ghost')
        .classList.contains('kiss-ta-line'),
      false,
    );
    key(page, note, 'Tab');
    assert.strictEqual(note.value, 'fix the bug\nand the next');

    // No more than the box takes; a full box asks for nothing.
    const title = focus(page, '.title');
    offer(page, title, 'fix', ' the bug and the next');
    assert.strictEqual(ghost(page), ' the bug an');
    key(page, title, 'Tab');
    assert.strictEqual(title.value, 'fix the bug an');
    assert.deepStrictEqual(rest(page), []);
    // Nor half an emoji: a cut that would split one stops before it,
    // in the ghost text and in what Tab puts into a box that takes
    // less since.
    offer(page, title, 'fix', ' the bug a\u{1F9EA}!');
    assert.strictEqual(ghost(page), ' the bug a');
    offer(page, title, 'fix', ' \u{1F9EA}');
    assert.strictEqual(ghost(page), ' \u{1F9EA}');
    title.maxLength = 5;
    key(page, title, 'Tab');
    assert.strictEqual(title.value, 'fix ');
    title.maxLength = 14;

    // Ghost text continues the text the daemon was asked about.  Once
    // the page put another text in the box (a repaint, which tells
    // nobody), Tab and a swipe take nothing and are the page's, and
    // the ghost text goes with the next the module hears of the box.
    const search = focus(page, '#search');
    offer(page, search, 'the old', ' stale');
    search.value = 'new doc';
    assert.strictEqual(key(page, search, 'Tab').defaultPrevented, false);
    assert.deepStrictEqual([search.value, ghost(page)], ['new doc', '']);
    offer(page, search, 'the old', ' stale');
    search.value = 'new doc';
    assert.strictEqual(
      swipe(page, search, 10, 10, 80, 12).defaultPrevented,
      false,
    );
    assert.deepStrictEqual([search.value, ghost(page)], ['new doc', '']);
    offer(page, search, 'the old', ' stale');
    search.value = 'new doc';
    moveCaret(page, search, 7);
    assert.strictEqual(ghost(page), '');
    // The text the page put there is continued like any other.
    offer(page, search, 'new doc', ' is here');
    key(page, search, 'Tab');
    assert.strictEqual(search.value, 'new doc is here');
  },
);

onPage(
  "any other key drops the ghost text and is the page's; Escape sends it away with the answer still on its way",
  boxesPage,
  page => {
    const box = focus(page, '#search');
    offer(page, box, 'fix', ' the bug');
    const letter = key(page, box, 'x');
    assert.deepStrictEqual(
      [ghost(page), letter.defaultPrevented, page.keys],
      ['', false, ['x']],
    );

    // Escape is the ghost text's, once; the answer that comes late stays
    // away until the next keystroke.
    offer(page, box, 'fixe', 's the bug');
    const escape = key(page, box, 'Escape');
    assert.deepStrictEqual(
      [ghost(page), escape.defaultPrevented, page.keys],
      ['', true, ['x']],
    );
    reply(page, 's the bug');
    assert.strictEqual(ghost(page), '');
    assert.strictEqual(
      key(page, box, 'Escape').defaultPrevented,
      false,
      "nothing to send away: the page's",
    );
    offer(page, box, 'fixes', ' the bug');
    assert.strictEqual(ghost(page), ' the bug');

    // A key held with a modifier, and one an input method composes with,
    // are the page's and leave the ghost text where it is.
    page.keys.length = 0;
    const held = [
      {shiftKey: true},
      {ctrlKey: true},
      {altKey: true},
      {metaKey: true},
      {isComposing: true},
      {keyCode: 229},
    ];
    for (const init of held) {
      assert.strictEqual(
        key(page, box, 'Tab', init).defaultPrevented,
        false,
        JSON.stringify(init),
      );
    }
    assert.deepStrictEqual(
      [box.value, ghost(page), page.keys.length],
      ['fixes', ' the bug', 6],
    );

    // A Tab with nothing to take moves the keyboard on, as ever.
    key(page, box, 'ArrowLeft');
    assert.strictEqual(ghost(page), '');
    assert.strictEqual(key(page, box, 'Tab').defaultPrevented, false);
    // A key in what is not served is nobody's here.
    assert.strictEqual(
      key(page, byId(page.win, 'go'), 'Tab').defaultPrevented,
      false,
    );

    // The caret left the end of the text without a keystroke: the ghost
    // text goes; at the end it stays.
    offer(page, box, 'fixed', ' the bug');
    moveCaret(page, box, 5);
    assert.strictEqual(ghost(page), ' the bug');
    moveCaret(page, box, 2);
    assert.strictEqual(ghost(page), '');
    box.blur();
    page.doc.dispatchEvent(new page.win.Event('selectionchange'));
  },
);

onPage(
  '"@" lists the addresses of the users: the arrows move in the list, Tab, Enter and a press take one, Escape closes it',
  boxesPage,
  async page => {
    const box = focus(page, '#search');
    type(page, box, 'mail @');
    assert.deepStrictEqual(
      listed(page),
      ['[' + FIRST_EIGHT[0] + ']'].concat(FIRST_EIGHT.slice(1)),
      'each once, sorted, eight at most',
    );
    assert.deepStrictEqual(
      rest(page),
      [],
      'no ghost text is asked for under a list',
    );

    // The addresses that start with what is typed, then the ones that
    // hold it; an address typed from its start lists the ones it starts.
    type(page, box, 'mail @Bo');
    assert.deepStrictEqual(listed(page), [
      '[bo.li@corp.org]',
      BOB,
      'abo@site.net',
    ]);
    const list = page.doc.querySelector('.kiss-ta-list');
    assert.deepStrictEqual(
      [
        list.getAttribute('role'),
        list.querySelector('.ac-section').textContent,
      ],
      ['listbox', 'People'],
    );
    assert.deepStrictEqual(
      Array.from(list.querySelectorAll('.ac-item'), row => [
        row.getAttribute('role'),
        row.querySelectorAll('.ac-icon svg').length,
        row.querySelector('.ac-hl').textContent,
        row.querySelectorAll('.ac-hint').length,
      ]),
      [
        ['option', 1, 'bo', 1],
        ['option', 1, 'bo', 0],
        ['option', 1, 'bo', 0],
      ],
      'what is typed of an address is marked in it; the first row says "tab"',
    );
    assert.strictEqual(
      list.querySelector('.ac-footer').textContent,
      '\u2191\u2193 navigateTab acceptEsc dismiss',
    );
    for (const [text, found] of [
      ['bob@ex', ['[' + BOB + ']']],
      ['ob@ex', []],
      ['@.net', []],
      ['@nobody', []],
      [BOB, []],
      ['no at sign', []],
    ]) {
      type(page, box, text);
      assert.deepStrictEqual(listed(page), found, text);
    }

    // The arrows stay inside the list; Enter takes the marked address
    // for the whole word, and the page hears a keystroke, not the keys.
    type(page, box, 'mail @bo');
    const keys = ['ArrowUp', 'ArrowDown', 'ArrowDown', 'ArrowDown', 'ArrowUp'];
    const moved = keys.map(name => {
      assert.strictEqual(key(page, box, name).defaultPrevented, true);
      return listed(page).findIndex(row => row.startsWith('['));
    });
    assert.deepStrictEqual(moved, [0, 1, 2, 2, 1]);
    const heard = page.inputs;
    key(page, box, 'Enter');
    assert.deepStrictEqual(
      [box.value, box.selectionStart, listed(page)],
      ['mail ' + BOB, 20, []],
    );
    assert.deepStrictEqual([page.keys, page.inputs - heard], [[], 1]);
    assert.deepStrictEqual(
      rest(page),
      ['mail ' + BOB],
      'the text is continued again',
    );

    // In a text of several lines a space follows the address, unless one
    // is there; the rest of the word goes with what was typed of it.
    const note = focus(page, '#note');
    type(page, note, 'ask @an');
    key(page, note, 'Tab');
    assert.deepStrictEqual(
      [note.value, note.selectionStart],
      ['ask ' + ANN + ' ', 20],
    );
    type(page, note, 'ask @annie now', 7);
    key(page, note, 'Tab');
    assert.deepStrictEqual(
      [note.value, note.selectionStart],
      ['ask ' + ANN + ' now', 19],
    );

    // A press on a row takes its address and leaves the keyboard in the
    // box; a press beside the rows takes nothing.  Neither is one the
    // page hears: what it closes on a press outside it stays open.
    type(page, note, 'cc @bo');
    press(page, list.querySelector('.ac-footer'));
    assert.deepStrictEqual([note.value, listed(page).length], ['cc @bo', 3]);
    press(page, list.querySelectorAll('.ac-item')[1]);
    assert.deepStrictEqual(
      [note.value, page.doc.activeElement, listed(page), page.presses],
      ['cc ' + BOB + ' ', note, [], []],
    );

    // Escape closes the list, and is the list's: it stays closed until
    // the next keystroke, whomever the page hears of meanwhile.
    type(page, note, 'cc @bo');
    const escape = key(page, note, 'Escape');
    assert.deepStrictEqual(
      [listed(page), escape.defaultPrevented, note.value],
      [[], true, 'cc @bo'],
    );
    page.win.TextAutocomplete.setPeople(PEOPLE);
    assert.deepStrictEqual(listed(page), []);
    type(page, note, 'cc @bob');
    assert.deepStrictEqual(listed(page), ['[' + BOB + ']']);

    // The list follows the caret into another word, and out of them all.
    type(page, note, '@zed and @di');
    assert.deepStrictEqual(listed(page), ['[di@a.org]']);
    moveCaret(page, note, 4);
    assert.deepStrictEqual(listed(page), ['[zed@x.io]']);
    moveCaret(page, note, 7);
    assert.deepStrictEqual(listed(page), []);

    // An address the box has no room for is not listed (a part of one
    // is no address), and with no list Enter is the page's.
    const title = focus(page, '.title');
    type(page, title, 'to @bob');
    assert.deepStrictEqual(listed(page), []);
    assert.strictEqual(key(page, title, 'Enter').defaultPrevented, false);
    assert.strictEqual(title.value, 'to @bob');
    // The eight that are listed are of those that fit: the ninth user
    // is among them.
    type(page, title, '@');
    assert.deepStrictEqual(listed(page), [
      '[abo@site.net]',
      'bo.li@corp.org',
      'cy@a.org',
      'di@a.org',
      'ed@a.org',
      'flo@a.org',
      'zed@x.io',
    ]);
    type(page, title, '@bo');
    assert.deepStrictEqual(listed(page), ['[bo.li@corp.org]', 'abo@site.net']);
    // The box takes less from now on: so does the list, and Enter takes
    // an address whole.
    title.maxLength = 12;
    await turn();
    assert.deepStrictEqual(listed(page), ['[abo@site.net]']);
    key(page, title, 'Enter');
    assert.strictEqual(title.value, 'abo@site.net');

    // The list follows the users the page hears of while it is open,
    // down to nobody: a machine that lists no users opens no list.
    focus(page, '#search');
    type(page, box, 'mail @bo');
    page.win.TextAutocomplete.setPeople([BOB]);
    assert.deepStrictEqual(listed(page), ['[' + BOB + ']']);
    page.win.TextAutocomplete.setPeople();
    assert.deepStrictEqual(listed(page), []);
    assert.strictEqual(key(page, box, 'Enter').defaultPrevented, false);
    type(page, box, '@');
    assert.deepStrictEqual(listed(page), []);

    // The mark stays on its address while the list is for the same
    // word: when the page says the users again, the same ones or one
    // more before the marked, and when the caret is put where it was.
    const {setPeople} = page.win.TextAutocomplete;
    const second = ['bo.li@corp.org', '[' + BOB + ']', 'abo@site.net'];
    setPeople(PEOPLE);
    type(page, box, 'mail @bo');
    key(page, box, 'ArrowDown');
    assert.deepStrictEqual(listed(page), second);
    setPeople(PEOPLE);
    moveCaret(page, box, 8);
    assert.deepStrictEqual(listed(page), second);
    setPeople(PEOPLE.concat('bo.a@corp.org'));
    assert.deepStrictEqual(listed(page), ['bo.a@corp.org'].concat(second));
    key(page, box, 'Enter');
    assert.strictEqual(box.value, 'mail ' + BOB);
    // It is on the first address once the marked one is no user's.
    type(page, box, 'mail @bo');
    key(page, box, 'ArrowDown');
    setPeople(['abo@site.net', 'bo.li@corp.org']);
    assert.deepStrictEqual(listed(page), ['[bo.li@corp.org]', 'abo@site.net']);

    // A list that opens when the page names the users takes the place
    // of the ghost text that showed.
    setPeople();
    offer(page, box, 'mail @bo', ' today');
    assert.strictEqual(ghost(page), ' today');
    setPeople(PEOPLE);
    assert.deepStrictEqual([listed(page).length, ghost(page)], [3, '']);
    // So does one that opens before the typing rested: the daemon is
    // not asked to continue the text the list completes.
    setPeople();
    type(page, box, 'mail @bo');
    setPeople(PEOPLE);
    assert.deepStrictEqual([listed(page).length, rest(page)], [3, []]);
    // The page put another text in the box under the open list (a
    // repaint, which tells nobody): no address is taken for a word
    // that is gone, and the list closes.
    box.value = 'new doc';
    assert.strictEqual(key(page, box, 'Enter').defaultPrevented, true);
    assert.deepStrictEqual([box.value, listed(page)], ['new doc', []]);
    // Nor is the marked address taken for another word, one it fits
    // as well: the list is that word's from then on.
    type(page, box, 'mail @bo');
    key(page, box, 'ArrowDown');
    box.value = 'different @example';
    assert.strictEqual(key(page, box, 'Enter').defaultPrevented, true);
    assert.deepStrictEqual(
      [box.value, listed(page)],
      ['different @example', ['[' + ANN + ']', BOB]],
    );
    // Nor for a word the page added to after the caret, or gave
    // another end of the same length: the address would take the
    // place of text the list was not opened for.  A press on a row
    // comes as late as the key.
    type(page, box, 'mail @bo');
    key(page, box, 'ArrowDown');
    box.setRangeText('gus', 8, 8, 'preserve');
    assert.strictEqual(key(page, box, 'Enter').defaultPrevented, true);
    assert.deepStrictEqual(
      [box.value, listed(page)],
      ['mail @bogus', ['[bo.li@corp.org]', BOB, 'abo@site.net']],
    );
    box.setRangeText('xyz', 8, 11, 'preserve');
    press(page, page.doc.querySelectorAll('.kiss-ta-list .ac-item')[1]);
    assert.strictEqual(box.value, 'mail @boxyz');
    // Nor for the same word once the box has no room for the address
    // (the page added to the text behind the caret).
    title.maxLength = 20;
    focus(page, '.title');
    type(page, title, '@bo');
    key(page, title, 'ArrowDown');
    title.setRangeText(' today', 3, 3, 'preserve');
    assert.strictEqual(key(page, title, 'Enter').defaultPrevented, true);
    assert.deepStrictEqual(
      [title.value, listed(page)],
      ['@bo today', ['[bo.li@corp.org]', 'abo@site.net']],
    );
  },
);

onPage(
  'a long word costs a keystroke no more than its length, whatever follows it',
  boxesPage,
  page => {
    const {setPeople, mention: wordAt} = page.win.TextAutocomplete;
    const box = focus(page, '#search');
    // A pattern that looked for the word before the caret from every
    // character of the text took the square of the word's length in
    // steps once a space followed the word: seconds for this one, at
    // every keystroke, where a look back from the caret takes none.
    const word = 'p'.repeat(100000);
    // The main thread's CPU time, not the wall clock: a machine under
    // load that deschedules the process is no slow pattern.  (Node
    // before 22.19 has only the process-wide counter.)
    const cpuUsage = process.threadCpuUsage || process.cpuUsage;
    const began = cpuUsage.call(process);
    type(page, box, word + ' ');
    setPeople();
    type(page, box, word + ' a');
    const spent = cpuUsage.call(process, began);
    const ms = (spent.user + spent.system) / 1000;
    assert.ok(ms < 2000, 'no keystroke freezes the page: ' + ms + ' ms');
    // The word at the caret is found as before, after a long one too.
    setPeople(PEOPLE);
    const at = word.length + 1;
    const found = wordAt(word + ' @bo.x', at + 3);
    assert.deepStrictEqual(
      [found.start, found.end, found.query],
      [at, at + 5, 'bo'],
    );
    type(page, box, word + ' @bo');
    assert.strictEqual(listed(page).length, 3);
    key(page, box, 'Enter');
    assert.strictEqual(box.value, word + ' bo.li@corp.org');
  },
);

onPage(
  "the button turns the ghost text of the box's kind off and on again, for this browser and its other windows",
  boxesPage,
  page => {
    const {win} = page;
    const box = focus(page, '#search');
    const btn = page.doc.querySelector('.kiss-ta-btn');
    offer(page, box, 'fix', ' the bug');
    press(page, btn);
    assert.strictEqual(win.localStorage.getItem(KEY + 'search'), 'off');
    assert.deepStrictEqual(
      [shows(page), ghost(page), page.doc.activeElement, page.presses],
      [WHILE_OFF, '', box, []],
      "the press is the button's alone, and the keyboard stays in the box",
    );
    reply(page, ' the bug');
    assert.strictEqual(ghost(page), '', 'an answer that comes late is dropped');
    type(page, box, 'fixe');
    assert.deepStrictEqual(rest(page), [], 'off: a keystroke asks for nothing');
    type(page, box, 'fixe @bob');
    assert.deepStrictEqual(
      listed(page),
      ['[' + BOB + ']'],
      'the list of the users stays',
    );

    // Each kind of box has its own setting: what the box calls itself,
    // its id, its first class, its name, or the sort of box it is.
    const kinds = [
      'title',
      'nick',
      'input',
      'note',
      'monkey-name',
      'notes',
      'filter',
      'lookup',
    ];
    SERVED.slice(1).forEach((selector, n) => {
      focus(page, selector);
      assert.deepStrictEqual(shows(page), WHILE_ON, selector);
      press(page, btn);
      assert.strictEqual(
        win.localStorage.getItem(KEY + kinds[n]),
        'off',
        selector,
      );
    });
    // A box the page marks with a kind keeps its setting under it.
    byId(win, 'note').dataset.autocomplete = 'words';
    const note = focus(page, '#note');
    assert.deepStrictEqual(shows(page), WHILE_ON, 'a kind of its own');
    offer(page, note, 'fix', ' the bug');
    assert.strictEqual(ghost(page), ' the bug');

    // The search is still off when it has the keyboard again; the next
    // press turns it on, and its text is continued at once.
    focus(page, '#search');
    assert.deepStrictEqual(shows(page), WHILE_OFF);
    press(page, btn);
    assert.strictEqual(win.localStorage.getItem(KEY + 'search'), 'on');
    assert.deepStrictEqual(
      [shows(page), page.doc.activeElement, rest(page)],
      [WHILE_ON, box, ['fixe @bob']],
    );
    offer(page, box, 'fixes', ' the bug');
    assert.strictEqual(ghost(page), ' the bug');

    // Ctrl+Space in the box does what a press of the button does and is
    // the button's alone; held with more, the keys are the page's.
    page.keys.length = 0;
    const off = key(page, box, ' ', CTRL_SPACE);
    assert.deepStrictEqual(
      [off.defaultPrevented, shows(page), ghost(page), page.keys],
      [true, WHILE_OFF, '', []],
    );
    assert.strictEqual(win.localStorage.getItem(KEY + 'search'), 'off');
    const more = key(page, box, ' ', {...CTRL_SPACE, shiftKey: true});
    assert.deepStrictEqual(
      [more.defaultPrevented, shows(page), page.keys],
      [false, WHILE_OFF, [' ']],
    );
    key(page, box, ' ', CTRL_SPACE);
    assert.deepStrictEqual([shows(page), rest(page)], [WHILE_ON, ['fixes']]);
    reply(page, ' the bug');
    assert.strictEqual(ghost(page), ' the bug');

    // Another window turns it off: this one follows.  The setting of
    // another kind, and any other key, change nothing here.
    win.localStorage.setItem(KEY + 'title', 'on');
    win.dispatchEvent(new win.StorageEvent('storage', {key: KEY + 'title'}));
    win.dispatchEvent(
      new win.StorageEvent('storage', {key: 'kissAutocomplete'}),
    );
    assert.deepStrictEqual([shows(page), ghost(page)], [WHILE_ON, ' the bug']);
    win.localStorage.setItem(KEY + 'search', 'off');
    win.dispatchEvent(new win.StorageEvent('storage', {key: KEY + 'search'}));
    assert.deepStrictEqual([shows(page), ghost(page)], [WHILE_OFF, '']);
    win.localStorage.setItem(KEY + 'search', 'on');
    win.dispatchEvent(new win.StorageEvent('storage', {key: KEY + 'search'}));
    assert.deepStrictEqual([shows(page), rest(page)], [WHILE_ON, ['fixes']]);

    // A press beside the layer is the page's, and takes the keyboard.
    // With no box served the button is not on show: a press that reaches
    // it all the same, and another window's, change nothing.
    press(page, byId(win, 'go'));
    assert.deepStrictEqual([page.presses, served(page)], [HEARD, false]);
    btn.click();
    win.dispatchEvent(new win.StorageEvent('storage', {key: KEY + 'search'}));
    assert.strictEqual(win.localStorage.getItem(KEY + 'search'), 'on');
  },
);

onPage(
  'a browser that keeps no setting has the ghost text on: a press changes nothing and raises nothing',
  () => boxesPage({url: null}),
  page => {
    const box = focus(page, '#search');
    assert.deepStrictEqual(shows(page), WHILE_ON);
    press(page, page.doc.querySelector('.kiss-ta-btn'));
    assert.deepStrictEqual(
      [shows(page), page.doc.activeElement],
      [WHILE_ON, box],
    );
    offer(page, box, 'fix', ' the bug');
    assert.strictEqual(ghost(page), ' the bug');
  },
);

onPage(
  'a page that is connected to no daemon lists the users and asks for nothing',
  () => boxesPage({connected: false}),
  page => {
    const box = focus(page, '#search');
    type(page, box, 'fix');
    assert.strictEqual(page.timers.length, 0, 'no wait is started');
    type(page, box, 'fix @zed');
    assert.deepStrictEqual(listed(page), ['[zed@x.io]']);
  },
);

onPage(
  'a box the page marks with a kind is served whatever it is called; one that is not to be served stays so, and one marked off is served no longer',
  boxesPage,
  async page => {
    const {win} = page;
    // What it is called says an address, the mark says free text.
    const site = byId(win, 'site');
    site.dataset.autocomplete = 'places';
    focus(page, '#site');
    assert.deepStrictEqual([served(page), shows(page)], [true, WHILE_ON]);
    press(page, page.doc.querySelector('.kiss-ta-btn'));
    assert.strictEqual(win.localStorage.getItem(KEY + 'places'), 'off');
    // A box with no caret to complete at stays as it is, and so do one
    // the browser paints over this file's layer, one that holds a
    // secret, one in what is marked off and one that cannot be typed in.
    for (const id of ['amount', 'popped', 'keyed', 'inside', 'locked']) {
      byId(win, id).dataset.autocomplete = 'notes';
      focus(page, '#' + id);
      assert.strictEqual(served(page), false, id);
    }
    // Marked off while it has the keyboard, and for as long as it is.
    focus(page, '#site');
    assert.strictEqual(served(page), true);
    site.dataset.autocomplete = 'off';
    await turn();
    assert.strictEqual(served(page), false);
    focus(page, '#search');
    focus(page, '#site');
    assert.strictEqual(served(page), false);
  },
);

onPage(
  'a box whose `input` the page never hears is served all the same; one that shows a list of its own, or was locked, keeps its keys and is offered nothing meanwhile',
  boxesPage,
  async page => {
    // As the list of models does with its search box: what is typed in
    // it is kept from the page.
    const keep = e => e.stopPropagation();
    page.doc.querySelector('main').addEventListener('input', keep);
    const note = focus(page, '#note');
    type(page, note, 'fix');
    assert.deepStrictEqual([rest(page), page.inputs], [['fix'], 0]);

    // A box with a list of its own: the list is open while the text
    // ends with a name of its own or with a colon and a letter.  The
    // box says so once the module has heard what was typed, and the
    // module follows.
    const ownList = () => {
      if (/(@bob|:\w)$/.test(note.value))
        note.setAttribute('aria-activedescendant', 'option-0');
      else note.removeAttribute('aria-activedescendant');
    };
    note.addEventListener('input', ownList);
    type(page, note, 'see @bo');
    assert.strictEqual(listed(page).length, 3);
    type(page, note, 'see @bob');
    await turn();
    assert.deepStrictEqual(listed(page), []);
    for (const name of ['ArrowDown', 'Enter', 'Tab', 'Escape']) {
      assert.strictEqual(key(page, note, name).defaultPrevented, false, name);
    }
    assert.deepStrictEqual(page.keys, ['ArrowDown', 'Enter', 'Tab', 'Escape']);
    // The button shows all the while, and Ctrl+Space is the button's.
    assert.strictEqual(key(page, note, ' ', CTRL_SPACE).defaultPrevented, true);
    assert.deepStrictEqual(shows(page), WHILE_OFF);
    key(page, note, ' ', CTRL_SPACE);
    assert.deepStrictEqual(shows(page), WHILE_ON);
    // Its list closes with no keystroke (a press beside it): the box is
    // served again at once.
    note.removeAttribute('aria-activedescendant');
    await turn();
    assert.deepStrictEqual(listed(page), ['[' + BOB + ']']);
    // Nor is its text continued while its list is open.
    type(page, note, 'see :t');
    await turn();
    assert.deepStrictEqual(rest(page), []);
    note.removeEventListener('input', ownList);
    note.removeAttribute('aria-activedescendant');
    await turn();

    // The editor of a message locks itself while the message is saved:
    // from then on nothing is written into it, not by a swipe in the
    // same turn.  What was offered goes right after, so Tab writes
    // nothing, and the answer that comes then is not painted.
    offer(page, note, 'fix', ' the bug');
    assert.strictEqual(ghost(page), ' the bug');
    note.readOnly = true;
    swipe(page, note, 10, 10, 80, 12);
    assert.strictEqual(note.value, 'fix');
    await turn();
    assert.strictEqual(ghost(page), '');
    assert.strictEqual(
      swipe(page, note, 10, 10, 80, 12).defaultPrevented,
      false,
    );
    reply(page, ' the bug');
    assert.strictEqual(ghost(page), '');
    assert.strictEqual(key(page, note, 'Tab').defaultPrevented, false);
    assert.strictEqual(note.value, 'fix');
    // Nor does a press of a row of the list write, in the same turn or
    // later (no row is left then); unlocked, the list is back.
    note.readOnly = false;
    type(page, note, 'cc @bo');
    assert.strictEqual(listed(page).length, 3);
    note.readOnly = true;
    press(page, page.doc.querySelector('.kiss-ta-list .ac-item'));
    assert.strictEqual(note.value, 'cc @bo');
    await turn();
    assert.deepStrictEqual(listed(page), []);
    note.readOnly = false;
    await turn();
    assert.strictEqual(listed(page).length, 3);

    // A box that is marked as one that holds a secret while it is
    // served is served no longer, and what waited to be asked is not.
    type(page, note, 'the pass');
    note.setAttribute('data-key', 'NOTE');
    await turn();
    assert.deepStrictEqual([served(page), rest(page)], [false, []]);
    // Nor is a box in what is marked off since.
    const box = focus(page, '#search');
    type(page, box, 'the word');
    assert.strictEqual(served(page), true);
    page.doc.querySelector('main').dataset.autocomplete = 'off';
    await turn();
    assert.deepStrictEqual([served(page), rest(page)], [false, []]);
  },
);

onPage(
  'a swipe to the right over the box takes the ghost text',
  boxesPage,
  page => {
    assert.strictEqual(
      swipe(page, byId(page.win, 'go'), 10, 10, 80, 12).defaultPrevented,
      false,
      'no box is served',
    );
    const box = focus(page, '#search');
    assert.strictEqual(
      swipe(page, box, 10, 10, 80, 12).defaultPrevented,
      false,
      'nothing to take',
    );
    offer(page, box, 'fix', ' the bug');
    // Too short, more down than right, to the left, and beside the box.
    assert.strictEqual(
      swipe(page, box, 10, 10, 30, 10).defaultPrevented,
      false,
    );
    assert.strictEqual(
      swipe(page, box, 10, 10, 50, 90).defaultPrevented,
      false,
    );
    assert.strictEqual(
      swipe(page, box, 80, 10, 10, 10).defaultPrevented,
      false,
    );
    assert.strictEqual(
      swipe(page, byId(page.win, 'go'), 10, 10, 80, 10).defaultPrevented,
      false,
    );
    // A second finger on the screen ends the swipe of the first:
    // neither's lift takes the ghost text, wherever it is lifted.
    touch(page, box, 'touchstart', [[40, 10]], [40, 10]);
    touch(
      page,
      box,
      'touchstart',
      [
        [40, 10],
        [140, 10],
      ],
      [140, 10],
    );
    for (const left of [[[40, 10]], []]) {
      assert.strictEqual(
        touch(page, box, 'touchend', left, [140, 10]).defaultPrevented,
        false,
      );
    }
    assert.deepStrictEqual(
      [box.value, ghost(page), page.touches],
      ['fix', ' the bug', 8],
      "each of them is the page's",
    );
    // Nor is ghost text that came under the finger what it swiped at.
    touch(page, box, 'touchstart', [[10, 10]], [10, 10]);
    reply(page, ' it all');
    assert.strictEqual(
      touch(page, box, 'touchend', [], [80, 12]).defaultPrevented,
      false,
    );
    assert.deepStrictEqual([box.value, ghost(page)], ['fix', ' it all']);
    assert.strictEqual(swipe(page, box, 10, 10, 80, 12).defaultPrevented, true);
    assert.deepStrictEqual(
      [box.value, ghost(page), page.touches],
      ['fix it all', '', 9],
      "the box's alone: a phone does not step to its next screen",
    );
  },
);

onPage(
  'the layer lies over the box and follows it wherever the page moves it; the list opens where the window has room',
  boxesPage,
  async page => {
    const {win} = page;
    const box = byId(win, 'search');
    // The frames the page asks for, run when the test says so.
    const frames = harness.queueRaf(win);
    // jsdom lays nothing out: where the box is, is said here.
    let at = {
      left: 10,
      top: 20,
      right: 210,
      bottom: 50,
      width: 200,
      height: 30,
    };
    box.getBoundingClientRect = () => at;
    const layer = () => {
      const style = page.doc.querySelector('.kiss-ta-layer').style;
      const list = page.doc.querySelector('.kiss-ta-list').classList;
      return [
        style.left,
        style.top,
        style.width,
        style.height,
        list.contains('kiss-ta-above'),
        list.contains('kiss-ta-end'),
      ];
    };
    // A page that moves while no box is served asks for no frame.
    win.dispatchEvent(new win.Event('resize'));
    box.focus();
    assert.deepStrictEqual(layer(), [
      '10px',
      '20px',
      '200px',
      '30px',
      false,
      false,
    ]);
    assert.strictEqual(frames.frames.length, 0);
    // The page put a row over the box, which is at the lower right of
    // the window now: no scroll and no resize tells of it.  In the next
    // frame the layer is there, and the list opens over the box, from
    // its right end.
    at = {
      left: 800,
      top: 700,
      right: 1000,
      bottom: 730,
      width: 200,
      height: 30,
    };
    page.doc.querySelector('main').prepend(page.doc.createElement('p'));
    await turn();
    frames.run();
    assert.deepStrictEqual(layer(), [
      '800px',
      '700px',
      '200px',
      '30px',
      true,
      true,
    ]);
    // A box that moved may be on its way still (an animation): the
    // layer looks again in the frame after, and no more once the box
    // lies still.
    assert.strictEqual(frames.frames.length, 1);
    at = {left: 790, top: 700, right: 990, bottom: 730, width: 200, height: 30};
    frames.run();
    assert.deepStrictEqual([layer()[0], frames.frames.length], ['790px', 1]);
    frames.run();
    assert.strictEqual(frames.frames.length, 0);
    // What scrolls (the box's text, a pane around it), a window resized,
    // a picture that came in, a pointer that went over what grows under
    // it and an animation that began or ended move the box as well: the
    // layer follows once a frame, whatever happened in it.
    at = {left: 10, top: 20, right: 310, bottom: 50, width: 300, height: 30};
    for (const name of [
      'scroll',
      'resize',
      'load',
      'pointerover',
      'pointerout',
      'transitionstart',
      'transitionend',
      'animationstart',
      'animationend',
    ]) {
      box.dispatchEvent(new win.Event(name));
    }
    assert.strictEqual(frames.frames.length, 1);
    frames.run();
    assert.deepStrictEqual(layer().slice(0, 3), ['10px', '20px', '300px']);
    frames.run();
    // What the layer itself shows is no change of the page: the copy of
    // the text that is typed asks for no frame.
    type(page, box, 'fix');
    await turn();
    assert.strictEqual(frames.frames.length, 0);
    // A frame that comes once the box lost the keyboard moves nothing.
    box.dispatchEvent(new win.Event('scroll'));
    box.blur();
    at = {left: 40, top: 20, right: 340, bottom: 50, width: 300, height: 30};
    frames.run();
    assert.strictEqual(layer()[0], '10px');
  },
);

// ---- The real page --------------------------------------------------------

onPage(
  "the boxes of the chat page are served with the composer's button, and the composer by its own alone",
  chatPage,
  page => {
    const {win} = page;
    assert.strictEqual(
      served(page),
      false,
      'the composer has its own autocomplete',
    );
    const own = byId(win, 'input-autocomplete-btn');
    for (const id of ['history-search', 'tricks-add-input', 'model-search']) {
      focus(page, '#' + id);
      assert.strictEqual(served(page), true, id);
      const btn = page.doc.querySelector('.kiss-ta-btn');
      assert.deepStrictEqual(
        shows(page),
        [own.getAttribute('aria-label'), false],
        id,
      );
      assert.strictEqual(
        btn.innerHTML.replace(/\s+/g, ' '),
        own.innerHTML.trim().replace(/\s+/g, ' '),
        'the same icon',
      );
      // The colours are compared in a real browser (jsdom's `:hover` is
      // not one's: src/kiss/tests/webapp/test_text_autocomplete.py).
      const [mine, its] = [btn, own].map(el => win.getComputedStyle(el));
      for (const name of ['position', 'cursor', 'border-radius', 'padding']) {
        assert.strictEqual(
          mine.getPropertyValue(name),
          its.getPropertyValue(name),
          name,
        );
      }
      const mark = btn.querySelector('.autocomplete-off-mark');
      assert.strictEqual(
        win.getComputedStyle(mark).display,
        'none',
        'not struck through while on',
      );
      press(page, btn);
      assert.strictEqual(
        win.getComputedStyle(mark).display,
        'inline',
        'struck through while off',
      );
      assert.strictEqual(win.localStorage.getItem(KEY + id), 'off');
      assert.strictEqual(
        win.localStorage.getItem('kissAutocomplete'),
        null,
        "the composer's setting is its own",
      );
    }
    // Nor is a box of a secret or an address, or of a machine's name
    // (letters, digits, ".", "_" and "-" only).
    send(win, machinesEvent());
    for (const selector of [
      '#cfg-remote-password',
      '#cfg-tunnel-url',
      '#cfg-custom-endpoint',
      '.machines-add-form [name="name"]',
      '#task-input',
    ]) {
      focus(page, selector);
      assert.strictEqual(served(page), false, selector);
    }
  },
);

onPage(
  "a box asks through the page's connection, and the answer is the box's alone",
  chatPage,
  page => {
    const {win, inp, posted} = page;
    const box = focus(page, '#history-search');
    type(page, box, 'fix');
    posted.length = 0;
    harness.fireTimers(page.timers);
    const [asked] = ofType(posted, 'complete');
    assert.deepStrictEqual(
      [asked.query, asked.tabId],
      ['fix', 'text-autocomplete-1'],
    );
    // The composer holds the same words and takes neither answer.
    inp.value = 'fix';
    const to = {query: 'fix', tabId: asked.tabId};
    send(win, {type: 'ghost', suggestion: ' the bug', ...to});
    send(win, {
      type: 'completions',
      completions: [{type: 'task', text: 'fix the bug'}],
      ...to,
    });
    assert.deepStrictEqual(
      [ghost(page), harness.ghostText(win), composerList(page)],
      [' the bug', '', []],
    );
    // Nor does the box take the composer's.
    key(page, box, 'Escape');
    type(page, box, 'fix');
    harness.fireTimers(page.timers);
    send(win, {
      type: 'ghost',
      suggestion: ' the tests',
      query: 'fix',
      tabId: page.tabId,
    });
    assert.strictEqual(ghost(page), '');
    key(page, box, 'Tab');
    assert.strictEqual(box.value, 'fix');

    // The list of models keeps what is typed in its search box from the
    // page and closes on a press outside it.  The box asks all the same,
    // and a press of its button is none outside the list: the list stays
    // open, with what was searched for.
    byId(win, 'model-btn').click();
    const search = focus(page, '#model-search');
    type(page, search, 'gp');
    posted.length = 0;
    harness.fireTimers(page.timers);
    assert.deepStrictEqual(
      ofType(posted, 'complete').map(msg => msg.query),
      ['gp'],
    );
    press(page, page.doc.querySelector('.kiss-ta-btn'));
    assert.deepStrictEqual(
      [
        byId(win, 'model-dropdown').classList.contains('open'),
        search.value,
        shows(page),
      ],
      [true, 'gp', WHILE_OFF],
    );
  },
);

onPage(
  'the people the page names are whom "@" completes, in a box and, after the files, in the composer',
  chatPage,
  page => {
    const {win, inp} = page;
    const files = [{type: 'file', text: './src/bob.py'}];
    // Nobody is known yet: a box lists nobody, the composer its files.
    mention(page, 'see @bo', files);
    assert.deepStrictEqual(composerList(page), ['Files', './src/bob.py']);
    mention(page, 'see @bo', []);
    assert.deepStrictEqual(composerList(page), []);
    const box = focus(page, '#tricks-add-input');
    type(page, box, 'ask @bo');
    assert.deepStrictEqual(listed(page), []);

    // The page is told whose addresses there are (a page that lists
    // its users says so itself).
    win.TextAutocomplete.setPeople([ANN, BOB]);
    type(page, box, 'ask @bo');
    assert.deepStrictEqual(listed(page), ['[' + BOB + ']']);
    const icon = page.doc.querySelector('.kiss-ta-list .ac-icon').innerHTML;
    key(page, box, 'Enter');
    assert.strictEqual(box.value, 'ask ' + BOB);

    // The composer: the files first, then the people, each with the icon
    // a person has in a box's list; a press takes the address for the word.
    inp.focus();
    mention(page, 'see @bo', files);
    assert.deepStrictEqual(composerList(page), [
      'Files',
      './src/bob.py',
      'People',
      BOB,
    ]);
    const person = byId(win, 'autocomplete').querySelectorAll('.ac-item')[1];
    assert.deepStrictEqual(
      [
        person.querySelector('.ac-icon').innerHTML,
        person.querySelector('.ac-hl').textContent,
      ],
      [icon, 'bo'],
    );
    person.click();
    assert.deepStrictEqual(
      [inp.value, inp.selectionStart, composerList(page)],
      ['see ' + BOB + ' ', 20, []],
    );
    // A word no file is called: the people alone.  An address typed from
    // its start goes whole, and no second space is put before one.
    const asked = page.posted.length;
    harness.typeInto(win, inp, 'cc ann@ex now');
    assert.deepStrictEqual(ofType(page.posted.slice(asked), 'getFiles'), []);
    assert.deepStrictEqual(composerList(page), []);
    inp.setSelectionRange(9, 9);
    mention(page, 'cc ann@ex now', []);
    assert.deepStrictEqual(composerList(page), ['People', ANN]);
    key(page, inp, 'Tab');
    assert.strictEqual(inp.value, 'cc ' + ANN + ' now');
    // A file is still taken as a file, and "@" alone lists files only.
    mention(page, 'see @bo', files);
    byId(win, 'autocomplete').querySelector('.ac-item').click();
    assert.strictEqual(inp.value, 'see ./src/bob.py ');
    mention(page, 'see @', files);
    assert.deepStrictEqual(composerList(page), ['Files', './src/bob.py']);
    mention(page, 'see @zz', []);
    assert.deepStrictEqual(
      composerList(page),
      [],
      'nobody and no file: no list',
    );
  },
);

onPage(
  'a page without the module completes files as before',
  () => chatPage({module: false}),
  page => {
    mention(page, 'see @bo', [{type: 'file', text: './src/bob.py'}]);
    assert.deepStrictEqual(composerList(page), ['Files', './src/bob.py']);
    mention(page, 'see @bo', []);
    assert.deepStrictEqual(composerList(page), []);
    focus(page, '#history-search');
    assert.strictEqual(served(page), false);
  },
);

main('textAutocomplete');

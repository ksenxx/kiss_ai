// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// E2E tests for the emoji table of the user chat (userChatEmoji.js):
// the lookups by shortcode, by emoji and by typed emoticon, the search
// behind a ":" completion, the picker's categories, and what the
// generated table has to keep true (no shortcode names two emoji, the
// skin tones stay out of the picker, the file stays small).  The real
// media file is eval'd into a bare jsdom window; nothing is stubbed.

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {JSDOM} = require('jsdom');

const EMOJI_JS = path.join(__dirname, '..', 'media', 'userChatEmoji.js');

// The picker's categories, in its order.
const CATEGORIES = [
  'Smileys & Emotion',
  'People & Body',
  'Animals & Nature',
  'Food & Drink',
  'Travel & Places',
  'Activities',
  'Objects',
  'Symbols',
  'Flags',
];
// The skin tone modifiers, `skin-tone-2` to `skin-tone-6`.
const TONES = ['🏻', '🏼', '🏽', '🏾', '🏿'];

/** The UserChatEmoji of a bare page that loaded the real file. */
function makePage() {
  const dom = new JSDOM('<!DOCTYPE html><body></body>', {
    runScripts: 'outside-only',
  });
  dom.window.eval(
    fs.readFileSync(EMOJI_JS, 'utf8') + '\n//# sourceURL=userchat-emoji.js',
  );
  return dom.window.UserChatEmoji;
}

/** A value made in the page as one of this realm, for deepStrictEqual. */
function plain(value) {
  return JSON.parse(JSON.stringify(value));
}

/** How `name` matches `q`: 0 it is `q`, 1 it starts with it, 2 it holds it. */
function matchOf(name, q) {
  if (name === q) return 0;
  return name.startsWith(q) ? 1 : 2;
}

function testFind() {
  const emoji = makePage();
  assert.strictEqual(emoji.find('tada'), '🎉');
  assert.strictEqual(emoji.find('TADA'), '🎉', 'a shortcode in any case');
  assert.strictEqual(emoji.find('Heart_Eyes'), '😍');
  // Two shortcodes of one emoji name the same.
  assert.strictEqual(emoji.find('+1'), '👍');
  assert.strictEqual(emoji.find('thumbsup'), '👍');
  assert.strictEqual(emoji.find('laughing'), '😆');
  assert.strictEqual(emoji.find('satisfied'), '😆');
  for (const unknown of ['nosuchemoji', '', 'tada ', 'constructor']) {
    assert.strictEqual(emoji.find(unknown), '', JSON.stringify(unknown));
  }
}

function testNameOf() {
  const emoji = makePage();
  assert.strictEqual(emoji.nameOf('🎉'), 'tada');
  assert.strictEqual(emoji.nameOf('👍'), '+1', 'the first of its shortcodes');
  // The table writes a heart with its variation selector (U+FE0F); a
  // reaction may come without one, or with one the table does not have.
  assert.strictEqual(emoji.find('heart'), '\u2764\ufe0f');
  assert.strictEqual(emoji.nameOf('\u2764\ufe0f'), 'heart');
  assert.strictEqual(emoji.nameOf('\u2764'), 'heart');
  assert.strictEqual(emoji.nameOf('🎉\ufe0f'), 'tada');
  assert.strictEqual(emoji.nameOf('x'), '');
  assert.strictEqual(emoji.nameOf(''), '');
}

function testEmoticon() {
  const emoji = makePage();
  assert.strictEqual(emoji.emoticon(':)'), '🙂');
  assert.strictEqual(emoji.emoticon(':-)'), '🙂');
  assert.strictEqual(emoji.emoticon('<3'), '\u2764\ufe0f');
  assert.strictEqual(emoji.emoticon('>:-('), '😠');
  assert.strictEqual(emoji.emoticon(':D'), '😄');
  assert.strictEqual(emoji.emoticon(':d'), '', 'its case is part of it');
  for (const other of ['', 'hello', ':tada:', ' :)', 'constructor']) {
    assert.strictEqual(emoji.emoticon(other), '', JSON.stringify(other));
  }
}

function testSearchListsExactThenPrefixThenSubstring() {
  const emoji = makePage();
  const cars = plain(emoji.search('car', 1000));
  assert.deepStrictEqual(cars[0], {name: 'car', char: '🚗'});
  const kinds = cars.map(found => matchOf(found.name, 'car'));
  assert.ok(cars.every(found => found.name.includes('car')));
  assert.deepStrictEqual(kinds, kinds.slice().sort(), JSON.stringify(cars));
  assert.deepStrictEqual(Array.from(new Set(kinds)), [0, 1, 2]);
  assert.deepStrictEqual(plain(emoji.search('thu', 8))[0], {
    name: 'thumbsup',
    char: '👍',
  });

  // An emoji is listed under the best matching of its shortcodes, not
  // under the first: 👊 is `facepunch` and `punch`, 👞 is `mans_shoe`
  // and `shoe`.
  assert.deepStrictEqual(plain(emoji.search('punch', 8)), [
    {name: 'punch', char: '👊'},
  ]);
  assert.deepStrictEqual(plain(emoji.search('shoe', 1)), [
    {name: 'shoe', char: '👞'},
  ]);
  assert.deepStrictEqual(
    plain(emoji.search('pun', 1000)).filter(found => found.char === '👊'),
    [{name: 'punch', char: '👊'}],
    'under the shortcode that starts with what was typed',
  );
}

function testSearchListsEachEmojiOnceUpToTheLimit() {
  const emoji = makePage();
  // ✋ is `hand` and `raised_hand`: both match, it is listed once.
  const hands = plain(emoji.search('hand', 1000));
  assert.deepStrictEqual(hands[0], {name: 'hand', char: '✋'});
  assert.ok(hands.length > 10, 'many shortcodes hold "hand"');
  assert.strictEqual(new Set(hands.map(h => h.char)).size, hands.length);
  assert.deepStrictEqual(plain(emoji.search('hand', 4)), hands.slice(0, 4));
  assert.deepStrictEqual(plain(emoji.search('hand', 0)), []);
  assert.deepStrictEqual(plain(emoji.search('HAND', 1000)), hands);
  assert.deepStrictEqual(plain(emoji.search('nosuchemoji', 5)), []);
}

function testCategories() {
  const emoji = makePage();
  const categories = emoji.categories();
  assert.deepStrictEqual(
    Array.from(categories, category => category.name),
    CATEGORIES,
  );
  assert.deepStrictEqual(plain(categories[0].emoji[0]), {
    char: '😀',
    name: 'grinning',
  });
  for (const category of categories) {
    assert.ok(category.emoji.length > 50, category.name);
    for (const entry of category.emoji) {
      const what = category.name + ': ' + JSON.stringify(entry);
      assert.deepStrictEqual(Object.keys(entry), ['char', 'name'], what);
      assert.ok(entry.char, what);
      // What a message can hold between two colons.
      assert.match(entry.name, /^[a-z0-9_+-]+$/, what);
      assert.strictEqual(emoji.find(entry.name), entry.char, what);
      assert.strictEqual(emoji.nameOf(entry.char), entry.name, what);
    }
  }
}

function testSkinTonesAreShortcodesThePickerLeavesOut() {
  const emoji = makePage();
  TONES.forEach((tone, n) => {
    const name = 'skin-tone-' + (n + 2);
    assert.strictEqual(emoji.find(name), tone);
    assert.strictEqual(emoji.nameOf(tone), name);
  });
  assert.strictEqual(emoji.find('skin-tone-1'), '');
  assert.strictEqual(emoji.find('skin-tone-7'), '');
  assert.deepStrictEqual(
    plain(emoji.search('skin-tone', 10)).map(found => found.char),
    TONES,
  );
  const shown = plain(emoji.categories()).flatMap(category => category.emoji);
  assert.deepStrictEqual(
    shown.filter(e => TONES.includes(e.char) || e.name.startsWith('skin')),
    [],
  );
}

function testNoShortcodeNamesTwoEmoji() {
  const emoji = makePage();
  const shown = plain(emoji.categories()).flatMap(category => category.emoji);
  assert.strictEqual(
    new Set(shown.map(e => e.name)).size,
    shown.length,
    'two emoji have the same first shortcode',
  );
  assert.strictEqual(
    new Set(shown.map(e => e.char)).size,
    shown.length,
    'an emoji is in the table twice',
  );
  // Every emoji once, under its first shortcode, in the table's order:
  // a shortcode that an earlier emoji has too would list the later one
  // under it, at the earlier one's place.
  assert.deepStrictEqual(
    plain(emoji.search('', Infinity)).filter(e => !TONES.includes(e.char)),
    shown.map(e => ({name: e.name, char: e.char})),
  );
}

function testTheFileStaysSmall() {
  // Every page that opens a user chat loads the table.
  const size = fs.statSync(EMOJI_JS).size;
  assert.ok(size < 120 * 1024, 'userChatEmoji.js is ' + size + ' bytes');
}

(async () => {
  testFind();
  testNameOf();
  testEmoticon();
  testSearchListsExactThenPrefixThenSubstring();
  testSearchListsEachEmojiOnceUpToTheLimit();
  testCategories();
  testSkinTonesAreShortcodesThePickerLeavesOut();
  testNoShortcodeNamesTwoEmoji();
  testTheFileStaysSmall();
  console.log('userChatEmoji.test.js passed');
})().catch(err => {
  console.error(err);
  process.exit(1);
});

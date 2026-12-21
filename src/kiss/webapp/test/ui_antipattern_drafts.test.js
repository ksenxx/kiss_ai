// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests for anti-patterns A3/A8 in media/main.js:
// user text is never thrown away silently.  The promptlet Add box keeps
// its text until the daemon confirms and shows a rejection inside the
// sheet; closing the settings sheet mid custom-model edit asks before
// discarding typed changes.  Each test fails on the old code.
'use strict';

/* global require, console, process */

const assert = require('assert');
const h = require('./ui_antipattern_harness');
const {typeInto} = require('./simplify2_harness');

const {test, report} = h.makeRunner();

/**
 * The open discard question of a custom-model edit, or null.  It is
 * asked in the Settings sheet, right after the edit's Save / Cancel
 * row, never in the notification area.
 */
function discardQuestion(win) {
  assert.strictEqual(h.toast(win, 'settings-discard-model-edit'), null);
  const asked = h.question(win, 'settings-discard-model-edit');
  if (!asked) return null;
  assert.ok(
    asked.previousElementSibling.classList.contains('custom-model-actions'),
    "the question sits right after the edit's Save / Cancel row",
  );
  return asked;
}

async function main() {
  await test('promptlet Add keeps the text until tricksData confirms; a rejection shows in the sheet', () => {
    const {win, posted} = h.makePage();
    // The list of a daemon that answers an add with no result of its
    // own (an older one), as it answers the page's `ready`: its lists
    // and its errors that name no command are the answers to an add.
    h.send(win, {type: 'tricksData', tricks: [], userCount: 0});
    h.click(win, h.byId(win, 'tricks-btn'));
    const box = h.byId(win, 'tricks-add-input');
    typeInto(win, box, 'new promptlet');
    h.click(win, h.byId(win, 'tricks-add-btn'));
    assert.strictEqual(h.ofType(posted, 'addTrick').length, 1, 'posted once');
    assert.strictEqual(
      box.value,
      'new promptlet',
      'the box is not cleared yet',
    );

    // The daemon rejects it (error, then the unchanged list for the sender).
    h.send(win, {type: 'error', text: 'Duplicate promptlet'});
    h.send(win, {type: 'tricksData', tricks: [], userCount: 0});
    const err = h.byId(win, 'tricks-add-error');
    assert.ok(err && !err.hidden, 'the rejection is shown under the box');
    assert.strictEqual(err.textContent, 'Duplicate promptlet');
    assert.strictEqual(err.getAttribute('role'), 'alert');
    assert.strictEqual(box.value, 'new promptlet', 'the text survives');

    typeInto(win, box, 'new promptlet 2');
    assert.ok(err.hidden, 'editing the text clears the message');
    h.click(win, h.byId(win, 'tricks-add-btn'));
    h.send(win, {
      type: 'tricksData',
      tricks: ['new promptlet 2'],
      userCount: 1,
    });
    assert.strictEqual(box.value, '', 'the confirming list clears the box');
    assert.ok(h.byId(win, 'tricks-add-btn').disabled);
    win.close();
  });

  await test("a foreign tricksData does not clear a pending add it doesn't list", () => {
    const {win} = h.makePage();
    win.__TRICKS__ = [];
    h.click(win, h.byId(win, 'tricks-btn'));
    const box = h.byId(win, 'tricks-add-input');
    typeInto(win, box, 'pending');
    h.click(win, h.byId(win, 'tricks-add-btn'));
    h.send(win, {type: 'tricksData', tricks: ['someone else'], userCount: 1});
    assert.strictEqual(box.value, 'pending');
    win.close();
  });

  await test("a promptlet Add's refusal is not told of the Add that followed it", () => {
    const {win, posted} = h.makePage();
    win.__TRICKS__ = ['already there'];
    h.click(win, h.byId(win, 'tricks-btn'));
    const box = h.byId(win, 'tricks-add-input');
    const add = text => {
      typeInto(win, box, text);
      h.click(win, h.byId(win, 'tricks-add-btn'));
      return h.ofType(posted, 'addTrick').pop().generation;
    };
    const answer = (generation, error, tricks) => {
      h.send(win, {type: 'trickResult', generation, error});
      h.send(win, {
        type: 'tricksData',
        tricks,
        userCount: tricks.length,
        trickResults: true,
      });
    };

    // The first Add is refused, the second made: the second's text is
    // not kept under the first's refusal for a retry of an Add that worked.
    const first = add('already there');
    const second = add('my second promptlet');
    const error = h.byId(win, 'tricks-add-error');
    answer(first, 'Duplicate promptlet', ['already there']);
    assert.strictEqual(box.value, 'my second promptlet');
    assert.ok(error.hidden, 'not this text was refused');
    const told = () =>
      h.all(win, '.kiss-notification-message').map(el => el.textContent);
    assert.deepStrictEqual(told(), [
      'The promptlet "already there" was not added: Duplicate promptlet',
    ]);
    const listed = ['already there', 'my second promptlet'];
    answer(second, '', listed);
    assert.strictEqual(box.value, '', 'the Add that was made clears the box');
    assert.ok(error.hidden);

    // The first Add is made, the second is of a promptlet the list the
    // first left already holds: that list is not the second's answer,
    // nor is an error about something else; its refusal is.
    const made = add('one more');
    const again = add('already there');
    answer(made, '', listed.concat('one more'));
    h.send(win, {type: 'error', text: 'That folder cannot be used.'});
    assert.strictEqual(box.value, 'already there', 'BUG: taken for added');
    assert.ok(error.hidden, 'BUG: told an error that is not its own');
    answer(again, 'Duplicate promptlet', listed.concat('one more'));
    assert.strictEqual(box.value, 'already there');
    assert.strictEqual(error.textContent, 'Duplicate promptlet');

    // Both refused: the box keeps the second text with its own refusal.
    const long = 'my second promptlet'.padEnd(70, '!');
    const third = add(long);
    const fourth = add('## not a promptlet');
    answer(third, 'Too long', listed);
    assert.ok(error.hidden);
    assert.ok(
      told().includes(
        `The promptlet "${long.slice(0, 60)}\u2026" was not added: Too long`,
      ),
      told().join(' | '),
    );
    answer(fourth, 'A promptlet cannot start a section', listed);
    assert.strictEqual(box.value, '## not a promptlet');
    assert.strictEqual(error.textContent, 'A promptlet cannot start a section');
    assert.ok(!error.hidden);
    assert.strictEqual(told().length, 2, 'the box says its own refusal');

    // An Add that was made leaves the text typed since alone.
    const fifth = add('a third promptlet');
    typeInto(win, box, 'in the making');
    answer(fifth, '', listed.concat('a third promptlet'));
    assert.strictEqual(box.value, 'in the making');
    assert.strictEqual(new Set([first, second, third, fourth, fifth]).size, 5);
    win.close();
  });

  await test("a page's first promptlet Add is answered by its result alone", () => {
    // A page that has had no result yet took its daemon for one that
    // sends none: another window's list, or an error about something
    // else, settled the Add, and its result then found none (W7-RR2).
    const page = () => {
      const {win, posted} = h.makePage();
      h.click(win, h.byId(win, 'tricks-btn'));
      const box = h.byId(win, 'tricks-add-input');
      typeInto(win, box, 'exists');
      h.click(win, h.byId(win, 'tricks-add-btn'));
      const {generation} = h.ofType(posted, 'addTrick').pop();
      return {win, box, generation, error: h.byId(win, 'tricks-add-error')};
    };
    const list = (win, tricks) =>
      h.send(win, {
        type: 'tricksData',
        tricks,
        userCount: tricks.length,
        trickResults: true,
      });

    // Another window adds the same promptlet first: the list it leaves
    // reaches every window, ahead of this page's refusal.
    let {win, box, generation, error} = page();
    list(win, ['exists']);
    assert.strictEqual(box.value, 'exists', "BUG: another's list took it");
    h.send(win, {
      type: 'trickResult',
      generation,
      error: 'Duplicate promptlet',
    });
    list(win, ['exists']);
    assert.strictEqual(box.value, 'exists');
    assert.strictEqual(error.textContent, 'Duplicate promptlet');
    assert.ok(!error.hidden);
    win.close();

    // An error that names no command, before the daemon's first list.
    ({win, box, generation, error} = page());
    h.send(win, {type: 'error', text: 'That folder cannot be used.'});
    assert.ok(error.hidden, 'BUG: told an error that is not its own');
    h.send(win, {type: 'trickResult', generation, error: ''});
    list(win, ['exists']);
    assert.strictEqual(box.value, '', 'the Add that was made clears the box');
    assert.ok(error.hidden);
    win.close();
  });

  await test('closing settings mid custom-model edit asks: Discard changes / Keep editing', () => {
    const {win} = h.makePage();
    h.click(win, h.byId(win, 'settings-row'));
    h.send(win, {type: 'configData', config: {}, apiKeys: {}});
    h.send(win, {
      type: 'myModelsData',
      models: [
        {name: 'model-b', endpoint: 'http://b/v1', api_key: '', headers: ''},
      ],
    });
    h.click(win, win.document.querySelector('.custom-model-edit-btn'));
    typeInto(win, h.byId(win, 'cfg-custom-endpoint'), 'http://b-new/v1');
    h.click(win, h.byId(win, 'settings-panel-close'));
    const panel = h.byId(win, 'settings-panel');
    assert.ok(panel.classList.contains('open'), 'the sheet stays open');
    const t = discardQuestion(win);
    assert.ok(t, 'the question is asked');
    assert.strictEqual(
      t.querySelector('.inline-question-text').textContent,
      'The custom model "model-b" has unsaved changes.',
    );
    const discard = h.questionButton(t, 'Discard changes');
    const keep = h.questionButton(t, 'Keep editing');
    assert.ok(discard && keep, 'verb-labelled buttons');
    assert.strictEqual(
      win.document.activeElement,
      keep,
      'the safe button has focus',
    );
    h.click(win, keep);
    assert.ok(panel.classList.contains('open'));
    assert.strictEqual(
      h.byId(win, 'custom-model-save-btn').style.display,
      '',
      'the edit is still in progress',
    );
    assert.strictEqual(
      h.byId(win, 'cfg-custom-endpoint').value,
      'http://b-new/v1',
    );

    h.click(win, h.byId(win, 'settings-panel-close'));
    h.click(win, h.questionButton(discardQuestion(win), 'Discard changes'));
    assert.ok(!panel.classList.contains('open'), 'Discard closes the sheet');
    assert.strictEqual(
      h.byId(win, 'custom-model-save-btn').style.display,
      'none',
    );
    win.close();
  });

  await test('the discard question leaves with its edit: a late answer discards no other', () => {
    const {win, posted} = h.makePage();
    h.click(win, h.byId(win, 'settings-row'));
    h.send(win, {type: 'configData', config: {}, apiKeys: {}});
    const models = [
      {name: 'model-a', endpoint: 'http://a/v1', api_key: '', headers: ''},
      {name: 'model-b', endpoint: 'http://b/v1', api_key: '', headers: ''},
    ];
    h.send(win, {type: 'myModelsData', models});
    const pencil = name =>
      win.document.querySelector(`[aria-label="Edit ${name}"]`);
    const endpoint = h.byId(win, 'cfg-custom-endpoint');
    const panel = h.byId(win, 'settings-panel');
    const asked = () => discardQuestion(win);

    // Asked about model-a, then model-a is saved instead of answered.
    h.click(win, pencil('model-a'));
    typeInto(win, endpoint, 'http://a-new/v1');
    h.click(win, h.byId(win, 'settings-panel-close'));
    assert.ok(asked(), 'the question is asked');
    h.click(win, h.byId(win, 'custom-model-save-btn'));
    assert.strictEqual(h.ofType(posted, 'saveMyModel').length, 1);
    assert.ok(!asked(), 'a saved edit takes its question with it');
    models[0].endpoint = 'http://a-new/v1';
    h.send(win, {type: 'myModelsData', models});

    // Nothing is left to answer while model-b is being typed.
    h.click(win, pencil('model-b'));
    typeInto(win, endpoint, 'http://b-new/v1');
    assert.ok(!asked());
    assert.ok(panel.classList.contains('open'));
    assert.strictEqual(endpoint.value, 'http://b-new/v1');

    // Nor does a cancelled edit's question outlive it into a new edit
    // of the same model.
    h.click(win, h.byId(win, 'settings-panel-close'));
    assert.ok(asked());
    h.click(win, h.byId(win, 'custom-model-cancel-btn'));
    assert.ok(!asked(), 'a cancelled edit takes its question with it');
    h.click(win, pencil('model-b'));
    typeInto(win, endpoint, 'http://b-newer/v1');
    assert.ok(panel.classList.contains('open'));
    assert.strictEqual(endpoint.value, 'http://b-newer/v1');
    assert.strictEqual(h.ofType(posted, 'saveMyModel').length, 1);
    win.close();
  });

  await test('closing settings with an untouched edit needs no question', () => {
    const {win} = h.makePage();
    h.click(win, h.byId(win, 'settings-row'));
    h.send(win, {type: 'configData', config: {}, apiKeys: {}});
    h.send(win, {
      type: 'myModelsData',
      models: [{name: 'model-b', endpoint: '', api_key: '', headers: ''}],
    });
    h.click(win, win.document.querySelector('.custom-model-edit-btn'));
    h.click(win, h.byId(win, 'settings-panel-close'));
    assert.ok(!h.byId(win, 'settings-panel').classList.contains('open'));
    assert.ok(!discardQuestion(win));
    win.close();
  });

  report('ui_antipattern_drafts');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});

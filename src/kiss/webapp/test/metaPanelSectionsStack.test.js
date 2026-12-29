// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end tests for the stack of the side panel's SECTIONS
// (the metasections block of media/main.js): the sections a page
// starts with, the collapse state and the heights it restores at boot,
// the keyboard, double-click and pointer paths of a separator, and the
// bodies a drag pins.  The other cases of the sections are in
// metaPanelSections.test.js.

'use strict';

const assert = require('assert');
const {send, click, flushMicrotasks} = require('./simplify2_harness');
const {makeRunner, key} = require('./ui_antipattern_harness');
const {pointer} = require('./panel_resize_helpers');
const {
  pages,
  makePage,
  el,
  toggleOf,
  resizerAfter,
  sections,
  assertExpanded,
  assertNeverFolds,
  bodyLayout,
  assertResizer,
} = require('./metaPanelSections_helpers');

const {test, report} = makeRunner({windows: pages});
const APPS_HEIGHT = 'kiss-meta-section-h:meta-launcher-section';
const RECS_HEIGHT = 'kiss-meta-section-h:meta-recommendations';

async function main() {
  await test('Apps and Recommendations start visible and expanded with a 3:1 split', () => {
    const {win} = makePage();
    assert.deepStrictEqual(
      sections(win).map(section => section.id),
      ['meta-launcher-section', 'meta-recommendations'],
    );
    const [apps, recommendations] = sections(win);
    const panel = el(win, 'meta-panel');
    assert.strictEqual(panel.querySelectorAll('.meta-section-resizer').length, 2);
    assert.strictEqual(panel.querySelector('[role="tablist"]'), null);
    // The Apps section has two bodies and shows one: the grid here,
    // the window of an open app otherwise.  Its divider names both.
    for (const [section, title, bodyId, share, controls] of [
      [apps, 'Apps', 'meta-launcher', 3, 'meta-launcher meta-app-host'],
      [
        recommendations,
        'Recommendations',
        'meta-recommendations-body',
        1,
        'meta-recommendations-body',
      ],
    ]) {
      assert.strictEqual(section.hidden, false, title + ' is visible at boot');
      const resizer = resizerAfter(section);
      assert.strictEqual(section.getAttribute('aria-label'), title);
      assert.strictEqual(
        resizer.getAttribute('aria-label'),
        'Resize the ' + title + ' section',
      );
      assert.strictEqual(resizer.getAttribute('aria-controls'), controls);
      const body = el(win, bodyId);
      assert.strictEqual(section.querySelector('.meta-section-body'), body);
      assert.strictEqual(bodyLayout(body), share);
    }
    // The Recommendations have no title row.  Their fold button is
    // an icon in the body, in the group that follows the list of the
    // cards (the list is what it folds to one line), and it is named
    // for what a press does.
    assertExpanded(recommendations, true);
    assert.strictEqual(recommendations.querySelector('.sidebar-hdr'), null);
    const toggle = toggleOf(recommendations);
    const tools = toggle.parentElement;
    assert.strictEqual(tools.className, 'recommendation-tools');
    assert.strictEqual(
      tools.parentElement,
      el(win, 'meta-recommendations-body'),
    );
    assert.strictEqual(
      tools.previousElementSibling,
      el(win, 'meta-recommendations-list'),
    );
    assert.strictEqual(toggle.textContent.trim(), '');
    assert.strictEqual(
      toggle.getAttribute('aria-label'),
      'Collapse the recommendation',
    );
    assert.strictEqual(
      toggle.getAttribute('aria-controls'),
      'meta-recommendations-list',
    );
    // The Apps have no fold button and never fold: their first row is
    // that of the search box, after the back button of an open app,
    // which is away while the grid shows, and before the "_" that
    // collapses the panel.
    assertNeverFolds(apps);
    const top = apps.firstElementChild;
    assert.strictEqual(top.className, 'meta-section-top');
    assert.deepStrictEqual(
      Array.from(top.children, child => child.id).slice(0, 3),
      ['meta-app-back', 'meta-launcher-search', 'meta-collapse-btn'],
    );
    assert.ok(el(win, 'meta-app-back').hidden, 'no app is open');
    assert.ok(el(win, 'meta-app-host').hidden, 'no app is open');
    assert.ok(
      el(win, 'meta-launcher-search').contains(el(win, 'meta-launcher-query')),
    );
    assertResizer(resizerAfter(apps), 'handle');
    assertResizer(resizerAfter(recommendations), 'hidden');
    // The task's progress is no section either: it is the first thing
    // in the body of the chat's Task Info line, over the list of the
    // task's properties, and has its refresh button.  The line is no
    // part of the panel: a chat with no task yet has it at the head
    // of its welcome page, folded; its header names the body it
    // folds.  Without a task neither the progress nor the button
    // shows.
    const info = el(win, 'task-info');
    const infoBody = el(win, 'task-info-body');
    const progress = el(win, 'meta-info');
    const refresh = el(win, 'meta-info-refresh');
    assert.strictEqual(info.parentElement.id, 'welcome');
    assert.ok(!el(win, 'meta-panel').contains(info), 'no part of the panel');
    assert.ok(info.classList.contains('collapsed'), 'the line starts folded');
    assert.strictEqual(info.firstElementChild.textContent, 'Task Info');
    assert.strictEqual(
      info.firstElementChild.getAttribute('aria-controls'),
      infoBody.id,
    );
    assert.deepStrictEqual(
      Array.from(infoBody.children, child => child.id),
      ['meta-info', 'meta-list'],
    );
    assert.deepStrictEqual(
      Array.from(progress.children, child => child.id),
      [
        'meta-info-refresh',
        'meta-info-status',
        'meta-info-eta',
        'meta-info-content',
      ],
    );
    assert.ok(!progress.classList.contains('visible'), 'no task: no progress');
    assert.strictEqual(refresh.hidden, true, 'no task: no refresh button');
    // A response fills the existing body without changing the split.
    send(win, {
      type: 'recommendations',
      generatedAt: 1,
      tasks: ['Fix the parser'],
    });
    assert.strictEqual(recommendations.hidden, false);
    assert.strictEqual(bodyLayout(el(win, 'meta-launcher')), 3);
    assert.strictEqual(bodyLayout(el(win, 'meta-recommendations-body')), 1);
    assertResizer(resizerAfter(apps), 'handle');
    assertResizer(resizerAfter(recommendations), 'hidden');
  });

  await test('a stored fold and height are restored, but no fold of the Apps; the last open body always fills', () => {
    const {win} = makePage({
      storage: {
        // An older page, whose Apps had a chevron, stored their fold.
        'kiss-meta-section-collapsed:meta-launcher-section': '1',
        'kiss-meta-section-collapsed:meta-recommendations': '1',
        [APPS_HEIGHT]: '123',
        [RECS_HEIGHT]: '234',
      },
    });
    const [apps, recs] = sections(win);
    assertNeverFolds(apps);
    assertExpanded(recs, false);
    assert.strictEqual(bodyLayout(el(win, 'meta-launcher')), 3);
    assertResizer(resizerAfter(apps), 'static');
    // Apps temporarily fills the column. A double-click on the static
    // separator cannot clear its stored height.
    resizerAfter(apps).dispatchEvent(
      new win.MouseEvent('dblclick', {bubbles: true}),
    );
    assert.strictEqual(win.localStorage.getItem(APPS_HEIGHT), '123');
    click(win, toggleOf(recs));
    assertExpanded(recs, true);
    assertNeverFolds(apps);
    assertResizer(resizerAfter(apps), 'handle');
    assert.strictEqual(bodyLayout(el(win, 'meta-launcher')), '123px');
    assert.strictEqual(bodyLayout(el(win, 'meta-recommendations-body')), 1);

    // A malformed value must be ignored even on the first body, where
    // a valid one would apply.
    const invalid = makePage({storage: {[APPS_HEIGHT]: 'junk'}}).win;
    assert.strictEqual(bodyLayout(el(invalid, 'meta-launcher')), 3);
  });

  await test('remote webapp: arrow keys, double-click and pointer drag on the separator', async () => {
    const {win} = makePage({bodyHeight: 200});
    const [apps, recs] = sections(win);
    const r = resizerAfter(apps);
    const body = el(win, 'meta-launcher');
    recs.hidden = true;
    await flushMicrotasks();
    assertResizer(r, 'hidden');

    // Hidden / static separators ignore every input.
    key(win, r, 'ArrowDown');
    pointer(win, r, 'pointerdown');
    pointer(win, r, 'pointermove', {clientY: 40});
    pointer(win, r, 'pointerup');
    r.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
    assert.strictEqual(win.localStorage.getItem(APPS_HEIGHT), null);

    // Showing Recommendations turns the Apps divider back into a handle.
    recs.hidden = false;
    await flushMicrotasks();
    assertResizer(r, 'handle');

    // Arrow keys move the boundary by 16px, fixing the height, and
    // persist it (it can take the 200px of the body below at most);
    // other keys are ignored.  (key() returns false when the page
    // consumed the key.)
    assert.strictEqual(key(win, r, 'Tab'), true, 'Tab keeps its default');
    assert.strictEqual(win.localStorage.getItem(APPS_HEIGHT), null);
    assert.strictEqual(
      key(win, r, 'ArrowDown'),
      false,
      'the arrow is consumed',
    );
    assert.strictEqual(win.localStorage.getItem(APPS_HEIGHT), '216');
    assert.strictEqual(bodyLayout(body), '216px');
    // Recommendations, last, still fills the remaining height.
    assert.strictEqual(bodyLayout(el(win, 'meta-recommendations-body')), 1);
    assert.strictEqual(r.getAttribute('aria-valuenow'), '216');
    assert.strictEqual(r.getAttribute('aria-valuemax'), '400');
    assert.strictEqual(key(win, r, 'ArrowUp'), false, 'the arrow is consumed');
    assert.strictEqual(win.localStorage.getItem(APPS_HEIGHT), '200');
    assert.strictEqual(bodyLayout(body), '200px');
    assert.strictEqual(r.getAttribute('aria-valuenow'), '200');

    // Double-click restores the default three-to-one split.
    r.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
    assert.strictEqual(win.localStorage.getItem(APPS_HEIGHT), null);
    assert.strictEqual(bodyLayout(body), 3);

    // A pointer drag: the body class marks the drag, moves resize,
    // release ends it; a move without a press does nothing.
    pointer(win, r, 'pointermove', {clientY: 40});
    assert.strictEqual(bodyLayout(body), 3);
    pointer(win, r, 'pointerdown', {button: 2});
    assert.ok(
      !win.document.body.classList.contains('meta-section-resizing'),
      'right button ignored',
    );
    // jsdom has no pointer capture: record what the page asks for.
    const captured = [];
    r.setPointerCapture = id => captured.push(id);
    const press = pointer(win, r, 'pointerdown', {pointerId: 7, clientY: 100});
    assert.ok(press.defaultPrevented, 'the press is consumed');
    assert.deepStrictEqual(captured, [7], 'the drag captures its pointer');
    assert.ok(win.document.body.classList.contains('meta-section-resizing'));
    // 40px down from the press: the body is 40px taller.
    const mine = {pointerId: 7};
    pointer(win, r, 'pointermove', {...mine, clientY: 140});
    assert.strictEqual(bodyLayout(body), '240px');
    assert.strictEqual(r.getAttribute('aria-valuenow'), '240');
    // Another finger neither starts a drag of its own, moves the
    // boundary, nor ends the drag.
    const other = {pointerId: 8};
    pointer(win, r, 'pointerdown', {...other, clientY: 0});
    pointer(win, r, 'pointermove', {...other, clientY: 175});
    pointer(win, r, 'pointerup', other);
    assert.strictEqual(
      bodyLayout(body),
      '240px',
      'another pointer moved the boundary',
    );
    assert.ok(win.document.body.classList.contains('meta-section-resizing'));
    // The drag is clamped: going down at the 400px the two bodies have
    // between them, going up at 0px.
    pointer(win, r, 'pointermove', {...mine, clientY: 1000});
    assert.strictEqual(bodyLayout(body), '400px');
    pointer(win, r, 'pointermove', {...mine, clientY: -1000});
    assert.strictEqual(bodyLayout(body), '0px');
    // Released 40px below the press: that height is the one kept.
    pointer(win, r, 'pointermove', {...mine, clientY: 140});
    pointer(win, r, 'pointerup', mine);
    assert.ok(!win.document.body.classList.contains('meta-section-resizing'));
    pointer(win, r, 'pointerup', mine);
    assert.strictEqual(win.localStorage.getItem(APPS_HEIGHT), '240');
    // pointercancel ends a drag too, and so does a lost capture: a
    // hover after it resizes nothing.
    pointer(win, r, 'pointerdown');
    pointer(win, r, 'pointercancel');
    assert.ok(!win.document.body.classList.contains('meta-section-resizing'));
    pointer(win, r, 'pointerdown', {...mine, clientY: 100});
    pointer(win, r, 'lostpointercapture', mine);
    assert.ok(!win.document.body.classList.contains('meta-section-resizing'));
    pointer(win, r, 'pointermove', {...mine, clientY: 177});
    assert.strictEqual(
      win.localStorage.getItem(APPS_HEIGHT),
      '240',
      'a lost capture left the drag on',
    );
    // A move after the drag ended resizes nothing.
    r.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
    pointer(win, r, 'pointermove', {clientY: 40});
    assert.strictEqual(bodyLayout(body), 3);
  });

  await test('a fold during a drag clamps the saved height to the visible body', () => {
    const {win} = makePage({bodyHeight: 200});
    const [apps, recs] = sections(win);
    const r = resizerAfter(apps);
    pointer(win, r, 'pointerdown', {clientY: 100});
    // With Recommendations folded, Apps fills the column. Its measured
    // height, not the pointer's requested 240px, becomes the new limit.
    click(win, toggleOf(recs));
    pointer(win, r, 'pointermove', {clientY: 140});
    assert.strictEqual(r.getAttribute('aria-valuenow'), '200');
    assert.strictEqual(r.getAttribute('aria-valuemax'), '200');
    click(win, toggleOf(recs));
    pointer(win, r, 'pointermove', {clientY: 150});
    pointer(win, r, 'pointerup');
    assert.strictEqual(bodyLayout(el(win, 'meta-launcher')), '200px');
    assert.strictEqual(win.localStorage.getItem(APPS_HEIGHT), '200');
  });

  await test('a drag pins only the expanded, unfixed bodies above the boundary', async () => {
    // With Extra below Recommendations, drag the second separator. The
    // Apps body above it stays where it was; Extra still fills the rest.
    const {win} = makePage({bodyHeight: 200, extraSection: true});
    const r = resizerAfter(el(win, 'meta-recommendations'));
    assertResizer(r, 'handle');
    pointer(win, r, 'pointerdown');
    pointer(win, r, 'pointermove', {clientY: 40});
    pointer(win, r, 'pointerup');
    assert.strictEqual(win.localStorage.getItem(APPS_HEIGHT), '200');
    assert.strictEqual(win.localStorage.getItem(RECS_HEIGHT), '240');
    assert.strictEqual(bodyLayout(el(win, 'meta-launcher')), '200px');
    assert.strictEqual(
      bodyLayout(el(win, 'meta-recommendations-body')),
      '240px',
    );
    assert.strictEqual(bodyLayout(el(win, 'meta-extra-body')), 1);
    // Restoring Recommendations to its share leaves Apps fixed.
    r.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
    assert.strictEqual(bodyLayout(el(win, 'meta-recommendations-body')), 1);
    assert.strictEqual(bodyLayout(el(win, 'meta-launcher')), '200px');

    // One drag at a time in the panel: while a finger drags this
    // boundary, a press of another finger on the separator above starts
    // nothing, and neither finger moves that boundary; leaving the
    // window ends the drag.
    const above = resizerAfter(el(win, 'meta-launcher-section'));
    assertResizer(above, 'handle');
    pointer(win, r, 'pointerdown', {pointerId: 7, clientY: 0});
    pointer(win, above, 'pointerdown', {pointerId: 8, clientY: 0});
    pointer(win, above, 'pointermove', {pointerId: 8, clientY: 50});
    pointer(win, above, 'pointermove', {pointerId: 7, clientY: 50});
    assert.strictEqual(bodyLayout(el(win, 'meta-launcher')), '200px');
    win.dispatchEvent(new win.Event('blur'));
    assert.ok(!win.document.body.classList.contains('meta-section-resizing'));
    pointer(win, r, 'pointermove', {pointerId: 7, clientY: 50});
    assert.strictEqual(bodyLayout(el(win, 'meta-recommendations-body')), 1);

    // Without layout jsdom measures zero. An existing height above the
    // separator must survive, rather than being overwritten with zero.
    const fixed = makePage({
      storage: {[APPS_HEIGHT]: '123'},
      extraSection: true,
    }).win;
    key(fixed, resizerAfter(el(fixed, 'meta-recommendations')), 'ArrowDown');
    assert.strictEqual(fixed.localStorage.getItem(APPS_HEIGHT), '123');
    assert.strictEqual(fixed.localStorage.getItem(RECS_HEIGHT), '0');

    // A hidden Apps section must not get a fixed height.
    const other = makePage({extraSection: true}).win;
    const [apps, recs] = sections(other);
    apps.hidden = true;
    await flushMicrotasks();
    key(other, resizerAfter(recs), 'ArrowUp');
    assert.strictEqual(other.localStorage.getItem(APPS_HEIGHT), null);
    assert.strictEqual(other.localStorage.getItem(RECS_HEIGHT), '0');
    assert.strictEqual(bodyLayout(el(other, 'meta-extra-body')), 1);
    click(other, toggleOf(recs));
    assert.strictEqual(bodyLayout(el(other, 'meta-extra-body')), 1);
  });

  report('metaPanelSectionsStack');
}

main();

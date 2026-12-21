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
  foldable,
  assertExpanded,
  bodyLayout,
  assertResizer,
  hideGlobalSections,
  tabsOf,
  assertTabPicked,
} = require('./metaPanelSections_helpers');

const {test, report} = makeRunner();

async function main() {
  await test('remote webapp: every section starts expanded, the Recommendations one hidden', () => {
    const {win} = makePage();
    // Machines opens the panel, before the workspace's section: the
    // panel has no Task Info section, which is a line of the chat.
    assert.deepStrictEqual(
      sections(win).map(section => section.id),
      [
        'meta-users',
        'meta-explorer',
        'meta-skills',
        'meta-apps',
        'meta-recommendations',
      ],
    );
    const [machines, explorer, skills, apps, recommendations] = sections(win);
    // One separator a section, each after its own (below): the one
    // that stood under Task Info left with it.
    assert.strictEqual(
      win.document.querySelectorAll('#meta-panel > .meta-section-resizer')
        .length,
      sections(win).length,
    );
    // A tabbed section is headed by the names of its tabs, and keeps
    // the id it had as the section of its first one.  The count of
    // uncommitted files in the first header is empty until a git
    // status.
    assert.strictEqual(toggleOf(machines).textContent, 'Machines');
    assert.strictEqual(
      toggleOf(skills).textContent,
      'Skills · Extensions · Plugins',
    );
    // The section and the separator under it are named after the
    // header.
    for (const [section, title] of [
      [explorer, 'Apps · Explorer · Source Control'],
      [apps, 'Connectors · Schedule · Spend'],
    ]) {
      assert.strictEqual(toggleOf(section).textContent, title);
      assert.strictEqual(section.getAttribute('aria-label'), title);
      assert.strictEqual(
        resizerAfter(section).getAttribute('aria-label'),
        'Resize the ' + title + ' section',
      );
    }
    // Recommendations is pinned to the strip: its chevron is the first
    // control of the section (its top left) and names the body it
    // folds.  The section is hidden until its machine has answered.
    assert.strictEqual(toggleOf(recommendations).textContent, 'Recommendations');
    assert.strictEqual(
      recommendations.firstElementChild.firstElementChild,
      toggleOf(recommendations),
    );
    for (const control of [
      toggleOf(recommendations),
      resizerAfter(recommendations),
    ])
      assert.strictEqual(
        control.getAttribute('aria-controls'),
        'meta-recommendations-body',
      );
    assert.strictEqual(recommendations.hidden, true, 'no reply: hidden');
    assert.strictEqual(machines.hidden, false, 'Machines is always there');
    assert.deepStrictEqual(foldable(win), sections(win).slice(0, -1));
    for (const section of sections(win)) assertExpanded(section, true);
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
    // The workspace section (Apps · Explorer · Source Control) is
    // shown.
    assert.strictEqual(explorer.hidden, false, 'the workspace views shown');
    // Nothing is dragged: every expanded body that folds takes an
    // equal share.  The pinned body is sized by main.css alone.
    // The Machines section has no tabs: its one body is named by the
    // toggle and the separator, and takes the section's share.
    for (const control of [toggleOf(machines), resizerAfter(machines)])
      assert.strictEqual(
        control.getAttribute('aria-controls'),
        'meta-machines-pane',
      );
    assert.strictEqual(tabsOf(machines).length, 0);
    assert.strictEqual(bodyLayout(el(win, 'meta-machines-pane')), 'equal');
    // The Skills · Extensions · Plugins body, which its three panes
    // share, scrolls under its tab strip and its search row, which
    // keep their own height.
    assert.strictEqual(
      toggleOf(skills).getAttribute('aria-controls'),
      'meta-skills-body',
    );
    assert.strictEqual(bodyLayout(el(win, 'meta-skills-body')), 'equal');
    // The panes of the other two tabbed sections have a body each,
    // all named by the toggle and the separator; the one of the pane
    // on show, the first tab's, takes the section's share.
    for (const [section, bodies] of [
      [explorer, ['meta-launcher', 'explorer-tree', 'scm-body']],
      [apps, ['meta-apps-list', 'meta-schedule-body', 'meta-spend-body']],
    ]) {
      for (const control of [toggleOf(section), resizerAfter(section)])
        assert.strictEqual(
          control.getAttribute('aria-controls'),
          bodies.join(' '),
        );
      assert.strictEqual(bodyLayout(el(win, bodies[0])), 'equal');
      for (const id of bodies.slice(1))
        assert.strictEqual(el(win, id).style.flex, '', id + ' is not on show');
    }
    // In every tabbed section the first tab is the picked one, and a
    // pane is a tabpanel labelled by its tab.
    for (const section of [explorer, skills, apps]) {
      const tabs = tabsOf(section);
      assertTabPicked(win, tabs[0]);
      assert.strictEqual(tabs[0].parentElement.getAttribute('role'), 'tablist');
      for (const tab of tabs) {
        const pane = el(win, tab.getAttribute('aria-controls'));
        assert.strictEqual(tab.getAttribute('role'), 'tab');
        assert.strictEqual(pane.getAttribute('role'), 'tabpanel');
        assert.strictEqual(pane.getAttribute('aria-labelledby'), tab.id);
      }
    }
    assert.deepStrictEqual(
      [explorer, skills, apps].map(section =>
        tabsOf(section).map(tab => tab.textContent),
      ),
      [
        ['Apps', 'Explorer', 'Source Control'],
        ['Skills', 'Extensions', 'Plugins'],
        ['Connectors', 'Schedule', 'Spend'],
      ],
    );
    assert.strictEqual(el(win, 'meta-recommendations-body').style.flex, '');
    assertResizer(resizerAfter(explorer), 'handle');
    assertResizer(resizerAfter(machines), 'handle');
    assertResizer(resizerAfter(skills), 'handle');
    // Nothing shown follows Connectors · Schedule · Spend until
    // the machine has answered for Recommendations.
    assertResizer(resizerAfter(apps), 'hidden');
    assertResizer(resizerAfter(recommendations), 'hidden');
    // The reply brings the pinned section on show: Connectors · Schedule
    // · Spend, the last that shares, has no handle under it, and no
    // separator follows Recommendations, the last shown section.
    send(win, {
      type: 'recommendations',
      generatedAt: 1,
      tasks: ['Fix the parser'],
    });
    assert.strictEqual(recommendations.hidden, false);
    assert.strictEqual(el(win, 'meta-recommendations-body').style.flex, '');
    assertResizer(resizerAfter(apps), 'static');
    assertResizer(resizerAfter(recommendations), 'hidden');
  });

  await test('remote webapp: a stored collapse state and height are restored at boot', () => {
    const {win} = makePage({
      storage: {
        'kiss-meta-section-collapsed:meta-explorer': '1',
        'kiss-meta-section-h:meta-users': '123',
        'kiss-meta-section-h:meta-explorer': 'junk',
      },
    });
    const machines = el(win, 'meta-users');
    const explorer = el(win, 'meta-explorer');
    assertExpanded(machines, true);
    assertExpanded(explorer, false);
    // Machines is not the last expanded section (Skills · Extensions ·
    // Plugins and Connectors · Schedule · Spend follow), so its stored
    // height applies.
    assert.strictEqual(bodyLayout(el(win, 'meta-machines-pane')), '123px');
    assert.strictEqual(bodyLayout(el(win, 'meta-skills-body')), 'equal');
    assert.strictEqual(bodyLayout(el(win, 'meta-apps-list')), 'equal');
    // The collapsed workspace section, opened by a click, folds
    // Machines (one section at a time) and keeps an equal share ('junk'
    // is no stored height) for the pane it opens on, the Apps grid.
    click(win, toggleOf(explorer));
    assertExpanded(explorer, true);
    assertExpanded(machines, false);
    assert.strictEqual(bodyLayout(el(win, 'meta-launcher')), 'equal');
    assertResizer(resizerAfter(machines), 'static');
    // A static separator ignores a double-click: the stored height stays.
    resizerAfter(machines).dispatchEvent(
      new win.MouseEvent('dblclick', {bubbles: true}),
    );
    assert.strictEqual(
      win.localStorage.getItem('kiss-meta-section-h:meta-users'),
      '123',
    );
  });

  await test('remote webapp: arrow keys, double-click and pointer drag on the separator', async () => {
    // Each sharing body is laid out 200px tall, so a move shows.
    const wv = makePage({bodyHeight: 200});
    const win = wv.win;
    // Only Skills · Extensions · Plugins is left in the stack.
    await hideGlobalSections(win);
    const r = resizerAfter(el(win, 'meta-skills'));
    const body = el(win, 'meta-skills-body');
    const HK = 'kiss-meta-section-h:meta-skills';

    // Hidden / static separators ignore every input.
    key(win, r, 'ArrowDown');
    pointer(win, r, 'pointerdown');
    pointer(win, r, 'pointermove', {clientY: 40});
    pointer(win, r, 'pointerup');
    r.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
    assert.strictEqual(win.localStorage.getItem(HK), null);

    // Connectors · Schedule · Spend back under it: the separator
    // between the two is a handle.
    el(win, 'meta-apps').hidden = false;
    await flushMicrotasks();
    assertResizer(r, 'handle');

    // Arrow keys move the boundary by 16px, fixing the height, and
    // persist it (it can take the 200px of the body below at most);
    // other keys are ignored.  (key() returns false when the page
    // consumed the key.)
    assert.strictEqual(key(win, r, 'Tab'), true, 'Tab keeps its default');
    assert.strictEqual(win.localStorage.getItem(HK), null);
    assert.strictEqual(
      key(win, r, 'ArrowDown'),
      false,
      'the arrow is consumed',
    );
    assert.strictEqual(win.localStorage.getItem(HK), '216');
    assert.strictEqual(bodyLayout(body), '216px');
    // The last expanded body below a dragged one still fills (the
    // body of the pane the section below shows, the connectors' list).
    assert.strictEqual(bodyLayout(el(win, 'meta-apps-list')), 'equal');
    assert.strictEqual(r.getAttribute('aria-valuenow'), '216');
    assert.strictEqual(r.getAttribute('aria-valuemax'), '400');
    assert.strictEqual(key(win, r, 'ArrowUp'), false, 'the arrow is consumed');
    assert.strictEqual(win.localStorage.getItem(HK), '200');
    assert.strictEqual(bodyLayout(body), '200px');
    assert.strictEqual(r.getAttribute('aria-valuenow'), '200');

    // Double-click restores the equal share.
    r.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
    assert.strictEqual(win.localStorage.getItem(HK), null);
    assert.strictEqual(bodyLayout(body), 'equal');

    // A pointer drag: the body class marks the drag, moves resize,
    // release ends it; a move without a press does nothing.
    pointer(win, r, 'pointermove', {clientY: 40});
    assert.strictEqual(bodyLayout(body), 'equal');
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
    pointer(win, r, 'pointermove', {clientY: 140});
    assert.strictEqual(bodyLayout(body), '240px');
    assert.strictEqual(r.getAttribute('aria-valuenow'), '240');
    // The drag is clamped: going down at the 400px the two bodies have
    // between them, going up at 0px.
    pointer(win, r, 'pointermove', {clientY: 1000});
    assert.strictEqual(bodyLayout(body), '400px');
    pointer(win, r, 'pointermove', {clientY: -1000});
    assert.strictEqual(bodyLayout(body), '0px');
    // Released 40px below the press: that height is the one kept.
    pointer(win, r, 'pointermove', {clientY: 140});
    pointer(win, r, 'pointerup');
    assert.ok(!win.document.body.classList.contains('meta-section-resizing'));
    pointer(win, r, 'pointerup');
    assert.strictEqual(win.localStorage.getItem(HK), '240');
    // pointercancel ends a drag too.
    pointer(win, r, 'pointerdown');
    pointer(win, r, 'pointercancel');
    assert.ok(!win.document.body.classList.contains('meta-section-resizing'));
    // A move after the drag ended resizes nothing.
    r.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
    pointer(win, r, 'pointermove', {clientY: 40});
    assert.strictEqual(bodyLayout(body), 'equal');
  });

  await test('a drag pins the expanded bodies above the moved boundary, and only those', () => {
    const HK = 'kiss-meta-section-h:';
    // No task: Machines, Apps · Explorer · Source Control, Skills ·
    // Extensions · Plugins, Connectors · Schedule · Spend and a section
    // added under them (Extra) share the panel equally, each body laid
    // out 200px tall.
    let win = makePage({bodyHeight: 200, extraSection: true}).win;
    const r = resizerAfter(el(win, 'meta-apps'));
    assertResizer(r, 'handle');
    // Dragging the boundary under Connectors · Schedule · Spend 40px
    // down pins Machines and Skills · Extensions · Plugins at the height
    // they have and fixes Connectors · Schedule · Spend 40px taller;
    // Extra, last, fills.  A hidden section above (Apps · Explorer ·
    // Source Control here) is not pinned.
    el(win, 'meta-explorer').hidden = true;
    pointer(win, r, 'pointerdown');
    pointer(win, r, 'pointermove', {clientY: 40});
    pointer(win, r, 'pointerup');
    assert.strictEqual(win.localStorage.getItem(HK + 'meta-users'), '200');
    assert.strictEqual(win.localStorage.getItem(HK + 'meta-skills'), '200');
    assert.strictEqual(win.localStorage.getItem(HK + 'meta-apps'), '240');
    assert.strictEqual(win.localStorage.getItem(HK + 'meta-explorer'), null);
    assert.strictEqual(bodyLayout(el(win, 'meta-machines-pane')), '200px');
    assert.strictEqual(bodyLayout(el(win, 'meta-skills-body')), '200px');
    assert.strictEqual(bodyLayout(el(win, 'meta-apps-list')), '240px');
    assert.strictEqual(bodyLayout(el(win, 'meta-extra-body')), 'equal');
    // Double-click returns Connectors · Schedule · Spend to an equal
    // share; the pinned bodies above keep their heights.
    r.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
    assert.strictEqual(bodyLayout(el(win, 'meta-apps-list')), 'equal');
    assert.strictEqual(bodyLayout(el(win, 'meta-machines-pane')), '200px');
    assert.strictEqual(bodyLayout(el(win, 'meta-skills-body')), '200px');

    // A body above that already has a dragged height keeps it (jsdom
    // has no layout: every rect is 0, so the clamp of the workspace's
    // section lands on 0).
    win = makePage({
      storage: {[HK + 'meta-users']: '123'},
    }).win;
    let explorer = el(win, 'meta-explorer');
    key(win, resizerAfter(explorer), 'ArrowDown');
    assert.strictEqual(win.localStorage.getItem(HK + 'meta-users'), '123');
    assert.strictEqual(win.localStorage.getItem(HK + 'meta-explorer'), '0');

    // A collapsed body above is not pinned either.
    win = makePage().win;
    explorer = el(win, 'meta-explorer');
    click(win, toggleOf(el(win, 'meta-users')));
    key(win, resizerAfter(explorer), 'ArrowDown');
    assert.strictEqual(win.localStorage.getItem(HK + 'meta-users'), null);
    assert.strictEqual(win.localStorage.getItem(HK + 'meta-explorer'), '0');
    assert.strictEqual(bodyLayout(el(win, 'meta-apps-list')), 'equal');
    // Collapsing the dragged body leaves nothing dragged above the last:
    // it returns to a plain share.
    click(win, toggleOf(explorer));
    assert.strictEqual(bodyLayout(el(win, 'meta-apps-list')), 'equal');
  });

  for (const win of pages) win.close();
  report('metaPanelSectionsStack');
}

main();

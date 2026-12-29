// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end tests of the Apps and Recommendations sections. The
// Recommendations fold at the fold button in their card, to one line;
// the Apps have none and never fold. Both keep their layout through
// task starts and reconnects.
// A new version restores the default shares. See metaPanelSectionsStack
// for keyboard and pointer resizing and the initial accessibility checks.
'use strict';

const assert = require('assert');
const {
  send,
  click,
  makeLaunchedPage,
  openChat,
  flushMicrotasks,
  storageSnapshot,
} = require('./simplify2_harness');
const {makeRunner, key} = require('./ui_antipattern_harness');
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
  showTaskUpdate,
  startOnChat,
} = require('./metaPanelSections_helpers');

const {test, report} = makeRunner({windows: pages});
const COLLAPSED = 'kiss-meta-section-collapsed:';
const HEIGHT = 'kiss-meta-section-h:';
const VERSION = 'kiss-meta-sections-version';
const APPS = 'meta-launcher-section';
const RECS = 'meta-recommendations';

/**
 * Check the Apps, which never fold, the fold button of the
 * Recommendations, its saved choice, the body, which a fold leaves on
 * show, as tall as its one line, under Apps that take the rest of the
 * column, and the divider between the two.  *appsFlag* is the fold an
 * older page, whose Apps had a chevron, left in storage ('1'): this
 * page stores none and does not obey that one.
 */
function assertLayout(win, recsOpen, appsFlag = null) {
  const [apps, recs] = sections(win);
  assertNeverFolds(apps);
  assertExpanded(recs, recsOpen);
  assert.strictEqual(
    bodyLayout(el(win, 'meta-recommendations-body')),
    recsOpen ? 1 : 'folded',
  );
  if (!recsOpen) assert.strictEqual(bodyLayout(el(win, 'meta-launcher')), 3);
  assert.strictEqual(win.localStorage.getItem(COLLAPSED + APPS), appsFlag);
  assert.strictEqual(
    win.localStorage.getItem(COLLAPSED + RECS),
    recsOpen ? null : '1',
  );
  assertResizer(resizerAfter(apps), recsOpen ? 'handle' : 'static');
  assertResizer(resizerAfter(recs), 'hidden');
}

/** A version reset opens the Recommendations and clears all fixed heights. */
function assertFreshLayout(win) {
  const [apps, recs] = sections(win);
  assertNeverFolds(apps);
  assertExpanded(recs, true);
  assertResizer(resizerAfter(apps), 'handle');
  assert.strictEqual(bodyLayout(el(win, 'meta-launcher')), 3);
  assert.strictEqual(bodyLayout(el(win, 'meta-recommendations-body')), 1);
}

async function main() {
  await test('the fold button of the Recommendations folds and opens them and persists that choice; the Apps have none', () => {
    const {win} = makePage();
    const [apps, recs] = sections(win);
    click(win, toggleOf(recs));
    assertLayout(win, false);
    // A press on the row that heads the Apps, their search box, folds
    // nothing.
    click(win, apps.firstElementChild);
    assertLayout(win, false);
    click(win, toggleOf(recs));
    assertLayout(win, true);
    assertFreshLayout(win);
  });

  await test('a task start leaves the sections, their separator and saved choices alone', () => {
    const {win} = makePage({storage: {[COLLAPSED + RECS]: '1'}});
    assertLayout(win, false);
    startOnChat(win, 'a1');
    assertLayout(win, false);
    // Opening the folded section during a run survives another running
    // status, a recommendation, the end of the run and the next start.
    click(win, toggleOf(el(win, RECS)));
    send(win, {type: 'recommendations', tasks: ['Write the release notes']});
    for (const status of [
      {running: true, startTs: 1},
      {running: false},
      {running: true, startTs: 2},
    ]) {
      send(win, {type: 'status', tabId: 'a1', ...status});
      assertLayout(win, true);
    }
  });

  await test('progress in the Task Info line leaves the stack unchanged', () => {
    const page = makePage();
    const {win} = page;
    const stack = sections(win);
    const progress = el(win, 'meta-info');
    const refresh = el(win, 'meta-info-refresh');
    assert.strictEqual(progress.parentElement, el(win, 'task-info-body'));
    assert.ok(!el(win, 'meta-panel').contains(progress), 'out of the panel');

    showTaskUpdate(page, '<p>progress</p>');
    assert.ok(progress.classList.contains('visible'));
    assert.strictEqual(el(win, 'meta-info-content').textContent, 'progress');
    assert.strictEqual(refresh.hidden, false, 'its refresh button shows too');
    assert.deepStrictEqual(sections(win).filter(s => !s.hidden), stack);
    assertFreshLayout(win);

    send(win, {type: 'status', running: false});
    assert.ok(!progress.classList.contains('visible'), 'emptied: hidden');
    assert.strictEqual(refresh.hidden, true, 'and its refresh button too');
    assert.deepStrictEqual(sections(win).filter(s => !s.hidden), stack);
    assertFreshLayout(win);
  });

  await test('a third section shares the stack and folds on its own; hidden sections drop out', async () => {
    const {win} = makePage({extraSection: true});
    const [apps, recs, extra] = sections(win);
    assert.strictEqual(extra.id, 'meta-section-extra');
    assertExpanded(extra, true);
    // Extra has no data-share: like Recommendations, it gets one part.
    assert.strictEqual(bodyLayout(el(win, 'meta-launcher')), 3);
    assert.strictEqual(bodyLayout(el(win, 'meta-recommendations-body')), 1);
    assert.strictEqual(bodyLayout(el(win, 'meta-extra-body')), 1);
    assertResizer(resizerAfter(apps), 'handle');
    assertResizer(resizerAfter(recs), 'handle');
    assertResizer(resizerAfter(extra), 'hidden');

    recs.hidden = true;
    await flushMicrotasks();
    assertResizer(resizerAfter(apps), 'handle');
    assertResizer(resizerAfter(recs), 'hidden');
    recs.hidden = false;
    await flushMicrotasks();
    assertResizer(resizerAfter(recs), 'handle');

    // Folding the middle section leaves a draggable boundary above
    // it because Extra is still expanded. Opening it affects neither.
    click(win, toggleOf(recs));
    assertResizer(resizerAfter(apps), 'handle');
    assertResizer(resizerAfter(recs), 'static');
    click(win, toggleOf(recs));
    assertNeverFolds(apps);
    assertExpanded(extra, true);
    assertResizer(resizerAfter(apps), 'handle');
    assertResizer(resizerAfter(recs), 'handle');

    // Each fold button folds and opens just its own section and
    // persists that choice: with both folded, a click on one leaves
    // the other.
    click(win, toggleOf(extra));
    click(win, toggleOf(recs));
    assertExpanded(recs, false);
    assertExpanded(extra, false);
    assertResizer(resizerAfter(apps), 'static');
    click(win, toggleOf(recs));
    assertExpanded(recs, true);
    assertExpanded(extra, false);
    assert.strictEqual(win.localStorage.getItem(COLLAPSED + RECS), null);
    assert.strictEqual(win.localStorage.getItem(COLLAPSED + extra.id), '1');
    click(win, toggleOf(extra));
    assertExpanded(recs, true);
    assertExpanded(extra, true);
    assert.strictEqual(win.localStorage.getItem(COLLAPSED + extra.id), null);

    extra.hidden = true;
    await flushMicrotasks();
    assertResizer(resizerAfter(recs), 'hidden');
    assertResizer(resizerAfter(extra), 'hidden');
    extra.hidden = false;
    await flushMicrotasks();
    assert.strictEqual(bodyLayout(el(win, 'meta-extra-body')), 1);
    assertResizer(resizerAfter(recs), 'handle');
  });

  await test('a compact page without the sidebar wrapper still opens its app tiles', () => {
    // Only a single-column page can omit the panel itself: the desktop
    // grid needs the panel's width even while its column is closed.
    const {win} = makeLaunchedPage({
      sourceUrl: 'metasections-main.js',
      beforeScripts(w) {
        pages.push(w);
        const panel = el(w, 'meta-panel');
        panel.replaceWith(...panel.children);
      },
    });
    send(win, {type: 'daemonStatus', connected: true});
    openChat(win);
    click(win, el(win, 'explorer-app-btn'));
    assert.ok(!el(win, 'explorer-app').hidden, 'the app shows');
    assert.ok(el(win, 'meta-launcher').hidden, 'in the place of the grid');
    assert.ok(el(win, 'meta-app-host').contains(el(win, 'explorer-app')));
  });

  await test('orphan dividers and a section without a body do not interfere with the others', () => {
    const {win} = makePage({
      extraSection: true,
      preparePanel(panel) {
        // A leading separator has no section. Recommendations now has
        // no separator; Extra has a fold button but no resizable body.
        const recs = panel.querySelector('#meta-recommendations');
        panel.prepend(resizerAfter(recs));
        panel.querySelector('#meta-extra-body').remove();
      },
    });
    const [apps, recs, extra] = sections(win);
    const leading = el(win, 'meta-panel').firstElementChild;
    for (const divider of [leading, resizerAfter(extra)]) {
      assert.ok(key(win, divider, 'ArrowDown'), 'unpaired divider ignored');
      assert.strictEqual(divider.getAttribute('aria-valuenow'), null);
    }
    click(win, toggleOf(recs));
    assertExpanded(recs, false);
    click(win, toggleOf(extra));
    assertExpanded(extra, false);
    assertResizer(resizerAfter(apps), 'static');
    click(win, toggleOf(recs));
    assertExpanded(recs, true);
    assertResizer(resizerAfter(apps), 'handle');
    assert.strictEqual(key(win, resizerAfter(apps), 'ArrowDown'), false);
  });

  await test('opaque origin (no localStorage): sections still resize and fold', () => {
    const {win} = makePage({url: null});
    assert.throws(
      () => win.localStorage,
      'jsdom must refuse localStorage on an opaque origin',
    );
    const [apps, recs] = sections(win);
    assertFreshLayout(win);
    const r = resizerAfter(apps);
    key(win, r, 'ArrowDown');
    assert.strictEqual(bodyLayout(el(win, 'meta-launcher')), '0px');
    r.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
    assertFreshLayout(win);
    click(win, toggleOf(recs));
    assertExpanded(recs, false);
    assertNeverFolds(apps);
    click(win, toggleOf(recs));
    assertFreshLayout(win);
  });

  await test('the first load of a version opens the Recommendations, forgets dragged heights and the fold stored for the Apps', () => {
    const tips = {tips: [], show: false, version: '2026.10.1'};
    const {win} = makePage({
      tips,
      bodyHeight: 200,
      storage: {
        [COLLAPSED + APPS]: '1',
        [COLLAPSED + RECS]: '1',
        [HEIGHT + APPS]: '123',
        [HEIGHT + RECS]: '234',
      },
    });
    assertFreshLayout(win);
    assertLayout(win, true);
    assert.strictEqual(win.localStorage.getItem(VERSION), tips.version);
    assert.strictEqual(win.localStorage.getItem(HEIGHT + APPS), null);
    assert.strictEqual(win.localStorage.getItem(HEIGHT + RECS), null);

    // Change the split and fold the Recommendations. A reload on the
    // same version must keep both choices, even when the new height is
    // not visible: the Apps, the last open body, fill the column.
    key(win, resizerAfter(el(win, APPS)), 'ArrowDown');
    click(win, toggleOf(el(win, RECS)));
    const storage = storageSnapshot(win);
    const reload = makePage({tips, storage}).win;
    assertLayout(reload, false);
    assert.strictEqual(bodyLayout(el(reload, 'meta-launcher')), 3);
    click(reload, toggleOf(el(reload, RECS)));
    assert.strictEqual(bodyLayout(el(reload, 'meta-launcher')), '216px');

    const update = makePage({
      storage,
      tips: {...tips, version: '2026.10.2'},
    }).win;
    assertFreshLayout(update);
    assertLayout(update, true);
    assert.strictEqual(update.localStorage.getItem(HEIGHT + APPS), null);
    assert.strictEqual(update.localStorage.getItem(VERSION), '2026.10.2');
  });

  await test('no version (an empty bootstrap version, or none at all): nothing is reset', () => {
    // The fold an older page stored for the Apps, which had a chevron
    // then, stays in storage too, and is not obeyed.
    const storage = {[COLLAPSED + APPS]: '1', [COLLAPSED + RECS]: '1'};
    for (const tips of [{tips: [], show: false, version: ''}, undefined]) {
      const {win} = makePage({storage, tips});
      assertLayout(win, false, '1');
      assert.strictEqual(win.localStorage.getItem(VERSION), null);
    }
  });

  await test('a page booted without a version learns it from tipsData and resets once', () => {
    const {win} = makePage({
      storage: {[COLLAPSED + RECS]: '1', [HEIGHT + APPS]: '123'},
      tips: {tips: [], show: false, version: ''},
    });
    assertLayout(win, false);
    const tips = {type: 'tipsData', tips: [], show: false};
    send(win, {...tips, version: '2026.10.1'});
    assertFreshLayout(win);
    assert.strictEqual(win.localStorage.getItem(VERSION), '2026.10.1');
    assert.strictEqual(win.localStorage.getItem(HEIGHT + APPS), null);
    // A reconnect with the same version, or no version, keeps a fold.
    click(win, toggleOf(el(win, RECS)));
    send(win, {...tips, version: '2026.10.1'});
    assertLayout(win, false);
    send(win, tips);
    assertLayout(win, false);
  });

  await test('opaque origin (no localStorage): the version is remembered on this page', () => {
    const {win} = makePage({
      url: null,
      tips: {tips: [], show: false, version: '2026.10.1'},
    });
    assertFreshLayout(win);
    click(win, toggleOf(el(win, RECS)));
    assertExpanded(el(win, RECS), false);
    send(win, {type: 'tipsData', tips: [], show: false, version: '2026.10.1'});
    assertExpanded(el(win, RECS), false);
    send(win, {type: 'tipsData', tips: [], show: false, version: '2026.10.2'});
    assertFreshLayout(win);
  });

  await test('the equal share is published as --meta-body-share and re-measured when the panel resizes', () => {
    const wv = makePage();
    const win = wv.win;
    const panel = el(win, 'meta-panel');
    // jsdom has no layout: every body measures 0, so the share is 0px
    // (and every minimum with it); a real browser measures the free
    // height (test_meta_panel_sections.py checks the numbers).
    assert.strictEqual(
      panel.style.getPropertyValue('--meta-body-share'),
      '0.00px',
    );
    const observer = wv.observers.find(o => o.target === panel);
    assert.ok(observer, 'setupMetaSections observes #meta-panel');
    panel.style.setProperty('--meta-body-share', '99px');
    observer.fn([]);
    assert.strictEqual(
      panel.style.getPropertyValue('--meta-body-share'),
      '0.00px',
    );
    // Layout changes re-measure too.
    panel.style.setProperty('--meta-body-share', '99px');
    click(win, toggleOf(el(win, RECS)));
    assert.strictEqual(
      panel.style.getPropertyValue('--meta-body-share'),
      '0.00px',
    );
  });

  await test('a column cut off at the bottom gives its bodies that much less', () => {
    // The sections are `display: contents`: their rows and bodies
    // are the column's items, so the measure looks into them.  One
    // body 400px tall ends 100px under a 300px panel; in a taller panel
    // nothing is cut.
    const win = makePage().win;
    const panel = el(win, 'meta-panel');
    const section = el(win, RECS);
    section.style.display = 'contents';
    const body = section.querySelector('.meta-section-body');
    let panelBottom = 1000;
    const jsdomRect = win.Element.prototype.getBoundingClientRect;
    win.Element.prototype.getBoundingClientRect = function () {
      if (this === panel)
        return {top: 0, bottom: panelBottom, height: panelBottom, left: 0, right: 300, width: 300};
      if (this === body)
        return {top: 0, bottom: 400, height: 400, left: 0, right: 300, width: 300};
      return jsdomRect.call(this);
    };
    const share = () => {
      click(win, toggleOf(section));
      click(win, toggleOf(section));
      return parseFloat(panel.style.getPropertyValue('--meta-body-share'));
    };
    const whole = share();
    panelBottom = 300;
    assert.ok(whole > 0, 'setup: the body is measured');
    assert.strictEqual(share(), whole * 0.75, 'the 100px cut off is taken off');
    // A departing body fades in place, outside the column's flow. Its
    // bottom edge must no longer count against the available height.
    body.style.position = 'absolute';
    assert.strictEqual(share(), whole);
  });

  report('metaPanelSections');
}

main();

// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end tests for the side panel's SECTIONS (the
// metasections block of media/main.js): the panels are collapsible,
// their bodies scroll, and the separator between two of them drags
// the boundary.  Covered here:
//
// * every section starts EXPANDED (aria-expanded="true", no
//   `collapsed` class) when nothing is stored;
// * the chevron button collapses / expands its section, updates
//   aria-expanded and persists the choice in localStorage, which a
//   fresh page restores;
// * the layout rule: by default every expanded body takes an equal
//   share (flex-grow 1, basis 0); a dragged body has a fixed pixel
//   basis, except the last expanded one, which always fills (every
//   body keeps the minimum height main.css sets); a drag pins the
//   expanded bodies above the boundary it moves; the resizer after a
//   section is hidden while nothing shown follows it, `static` unless
//   both sides are expanded, and a real handle otherwise;
// * a .meta-section-pinned section (Recommendations, hidden until its
//   machine has answered) sits on the bottom strip: its body takes no share, no
//   separator beside it is a handle, and only its own chevron folds or
//   opens it, whatever the other sections do (the first load of a
//   version opens it);
// * a task that starts arranges nothing: the sections, their
//   separators and the stored choices stay as the user left them;
// * the task's progress (#meta-info) is no part of the panel: it is
//   content of the Task Info line of the chat, over the list of the
//   task's properties.  It shows once it has content (the `visible`
//   class, and with it its refresh button) and leaves when emptied,
//   and the stack is the same either way;
// * a tabbed section (Apps · Explorer · Source Control, Skills ·
//   Extensions · Plugins, Connectors · Schedule · Spend) shows the
//   pane of the tab picked in its strip, by a click or from the
//   keyboard, with what else in the section is that pane's alone; the
//   pick persists (the first tab, Apps of the first of them, until
//   there is one), a pane comes back scrolled as it was left, and the
//   body of the pane on show is the one the section's share and its
//   separator size;
// * the resizer's keyboard, double-click and pointer paths, and a
//   window whose localStorage is unavailable (opaque origin), where
//   every choice lasts for the page only.
//
// Geometry (pixel heights, scrolling) needs a layout engine and is
// covered by tests/webapp/test_meta_panel_sections.py; here the resize
// arithmetic runs on bodies given a height (layOutSectionBodies).
//
// The stack itself (the sections a page starts with, what it restores
// at boot, the paths of a separator, the bodies a drag pins) is in
// metaPanelSectionsStack.test.js.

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
  showTaskUpdate,
  startOnChat,
  hideGlobalSections,
  tabsOf,
  assertTabPicked,
} = require('./metaPanelSections_helpers');

const {test, report} = makeRunner();

async function main() {
  await test('remote webapp: the chevron collapses; re-expanding folds every other section, persisting the choices', () => {
    const {win} = makePage();
    const stored = id =>
      win.localStorage.getItem('kiss-meta-section-collapsed:' + id);
    // Skills · Extensions · Plugins stands for any section here and
    // below: it is the same on the released page and on the whole
    // product, whose first section has other panes.
    const skills = el(win, 'meta-skills');
    const others = foldable(win).filter(section => section !== skills);
    const pinned = el(win, 'meta-recommendations');
    assert.strictEqual(others.length, 3);
    click(win, toggleOf(skills));
    assertExpanded(skills, false);
    assert.strictEqual(stored('meta-skills'), '1');
    for (const section of others) assertExpanded(section, true);
    assert.strictEqual(bodyLayout(el(win, 'meta-skills-body')), 'equal');
    // The separator under a collapsed section is no longer a handle.
    assertResizer(resizerAfter(skills), 'static');
    // Opening a collapsed section folds the rest: the panel shows one
    // section at a time, as much of it as fits.
    click(win, toggleOf(skills));
    assertExpanded(skills, true);
    assert.strictEqual(stored('meta-skills'), null);
    for (const section of others) {
      assertExpanded(section, false);
      assert.strictEqual(stored(section.id), '1', section.id + ' folded');
    }
    // ... but for the pinned section, which only its own chevron folds.
    assertExpanded(pinned, true);
    assert.strictEqual(stored(pinned.id), null);
    // Nothing that shares follows the open section: its separator is
    // static.
    assertResizer(resizerAfter(skills), 'static');
    assert.strictEqual(bodyLayout(el(win, 'meta-skills-body')), 'equal');
    // Opening Connectors · Schedule · Spend folds it in turn; a click
    // on the open section just folds it.
    const apps = el(win, 'meta-apps');
    click(win, toggleOf(apps));
    assertExpanded(apps, true);
    assertExpanded(skills, false);
    assert.strictEqual(stored('meta-apps'), null);
    assert.strictEqual(stored('meta-skills'), '1');
    assert.strictEqual(bodyLayout(el(win, 'meta-apps-list')), 'equal');
    click(win, toggleOf(apps));
    assertExpanded(apps, false);
    assert.strictEqual(stored('meta-apps'), '1');
    for (const section of foldable(win)) assertExpanded(section, false);
    assertExpanded(pinned, true);
    // The pinned section's chevron folds it and opens it again, alone:
    // the open section stays open through both.
    click(win, toggleOf(skills));
    click(win, toggleOf(pinned));
    assertExpanded(pinned, false);
    assert.strictEqual(stored(pinned.id), '1');
    assertExpanded(skills, true);
    // Another section opening, or a task starting, leaves it folded;
    // the start opens no section over the one the user opened.
    click(win, toggleOf(apps));
    startOnChat(win, 'a1');
    assertExpanded(pinned, false);
    assertExpanded(apps, true);
    assertExpanded(skills, false);
    click(win, toggleOf(pinned));
    assertExpanded(pinned, true);
    assert.strictEqual(stored(pinned.id), null);
    assertExpanded(apps, true);
  });

  await test('remote webapp: a task start leaves the sections, their separators and the stored choices as the user arranged them', () => {
    // The user's arrangement before the start: Skills · Extensions ·
    // Plugins folded, every other section open.
    const {win} = makePage({
      storage: {
        'kiss-meta-section-collapsed:meta-skills': '1',
      },
    });
    const stored = id =>
      win.localStorage.getItem('kiss-meta-section-collapsed:' + id);
    const skills = el(win, 'meta-skills');
    const others = foldable(win).filter(section => section !== skills);
    const explorer = el(win, 'meta-explorer');
    const pinned = el(win, 'meta-recommendations');
    const assertAsArranged = why => {
      assertExpanded(skills, false);
      assert.strictEqual(stored(skills.id), '1', why + ': the fold stored');
      for (const section of [...others, pinned]) {
        assertExpanded(section, true);
        assert.strictEqual(stored(section.id), null, why + ': ' + section.id);
      }
      // The workspace's section has Connectors · Schedule · Spend open
      // below it; the folded one drags nothing.
      assertResizer(resizerAfter(explorer), 'handle');
      assertResizer(resizerAfter(skills), 'static');
    };
    assertAsArranged('before the start');
    // The daemon's running status starts a task in the chat tab on
    // screen.  The page arranges nothing for the run, whose figures
    // are in the Task Info line of the chat: no section opens or
    // folds, no separator changes, nothing is stored.
    startOnChat(win, 'a1');
    assertAsArranged('a task started');
    // What the user opens during the run (the folded section, which
    // folds the rest) stays through a repeated running status, the
    // task's end and the start of the next task.
    click(win, toggleOf(skills));
    for (const status of [
      {running: true, startTs: 1},
      {running: false},
      {running: true, startTs: 2},
    ]) {
      send(win, {type: 'status', tabId: 'a1', ...status});
      assertExpanded(skills, true);
      for (const section of others) {
        assertExpanded(section, false);
        assert.strictEqual(stored(section.id), '1', section.id + ' folded');
      }
      assertExpanded(pinned, true);
    }
  });

  await test("remote webapp: the task's progress shows in the Task Info line of the chat and leaves when emptied, the stack unchanged", async () => {
    const wv = makePage();
    const win = wv.win;
    const skills = el(win, 'meta-skills');
    const body = el(win, 'meta-skills-body');
    const progress = el(win, 'meta-info');
    const refresh = el(win, 'meta-info-refresh');
    await hideGlobalSections(win);
    assertResizer(resizerAfter(skills), 'hidden');
    // The progress is content of the Task Info line, not of the panel.
    assert.strictEqual(progress.parentElement, el(win, 'task-info-body'));
    assert.ok(!el(win, 'meta-panel').contains(progress), 'out of the panel');

    showTaskUpdate(wv, '<p>progress</p>');
    assert.ok(progress.classList.contains('visible'));
    assert.strictEqual(el(win, 'meta-info-content').textContent, 'progress');
    assert.strictEqual(refresh.hidden, false, 'its refresh button shows too');
    // Still one section with one body, and no separator under it.
    assert.deepStrictEqual(sections(win).filter(s => !s.hidden), [skills]);
    assert.strictEqual(bodyLayout(body), 'equal');
    assertResizer(resizerAfter(skills), 'hidden');

    // The task ends: the progress is emptied and leaves the line.
    send(win, {type: 'status', running: false});
    assert.ok(!progress.classList.contains('visible'), 'emptied: hidden');
    assert.strictEqual(refresh.hidden, true, 'and its refresh button too');
    assert.strictEqual(bodyLayout(body), 'equal');
    assertResizer(resizerAfter(skills), 'hidden');
  });

  await test('a third section added per the chat.html recipe joins the stack; `hidden` removes it', async () => {
    const {win} = makePage({extraSection: true});
    await hideGlobalSections(win);
    const skills = el(win, 'meta-skills');
    const apps = el(win, 'meta-apps');
    const extra = sections(win).pop();
    assert.strictEqual(extra.id, 'meta-section-extra');
    assertExpanded(extra, true);
    // Skills · Extensions · Plugins and Extra are shown, sharing
    // equally.
    assert.strictEqual(bodyLayout(el(win, 'meta-skills-body')), 'equal');
    assert.strictEqual(bodyLayout(el(win, 'meta-extra-body')), 'equal');
    assertResizer(resizerAfter(skills), 'handle');
    assertResizer(resizerAfter(apps), 'hidden');
    assertResizer(resizerAfter(extra), 'hidden');

    // Connectors · Schedule · Spend back between the two: three
    // bodies share (its body is the one of the pane on show, the
    // list of the connectors).
    apps.hidden = false;
    await flushMicrotasks();
    assert.strictEqual(bodyLayout(el(win, 'meta-apps-list')), 'equal');
    assert.strictEqual(bodyLayout(el(win, 'meta-extra-body')), 'equal');
    assertResizer(resizerAfter(skills), 'handle');
    assertResizer(resizerAfter(apps), 'handle');
    assertResizer(resizerAfter(extra), 'hidden');

    // Collapse the middle one: the separator above it is still a
    // handle (Extra below is expanded), the one below it is static.
    click(win, toggleOf(apps));
    assertResizer(resizerAfter(skills), 'handle');
    assertResizer(resizerAfter(apps), 'static');
    // Opening it again folds the other two: both separators static.
    click(win, toggleOf(apps));
    assertExpanded(skills, false);
    assertExpanded(extra, false);
    assertResizer(resizerAfter(skills), 'static');
    assertResizer(resizerAfter(apps), 'static');
    click(win, toggleOf(extra));
    assertExpanded(extra, true);
    assertExpanded(apps, false);

    // A section hidden with the `hidden` attribute is out of the stack:
    // the page watches the attribute and lays the panel out again.
    extra.hidden = true;
    await flushMicrotasks();
    assertResizer(resizerAfter(apps), 'hidden');
    assertResizer(resizerAfter(extra), 'hidden');
    extra.hidden = false;
    await flushMicrotasks();
    assert.strictEqual(bodyLayout(el(win, 'meta-extra-body')), 'equal');
    assertResizer(resizerAfter(apps), 'static');
  });

  await test('opaque origin (no localStorage): sections still work, choices last for the page', () => {
    const wv = makePage({url: null});
    const win = wv.win;
    assert.throws(
      () => win.localStorage,
      'jsdom must refuse localStorage on an opaque origin',
    );
    const skills = el(win, 'meta-skills');
    const explorer = el(win, 'meta-explorer');
    assertExpanded(skills, true);
    assertExpanded(explorer, true);
    // Every section starts expanded, so the separator under Skills ·
    // Extensions · Plugins is a handle: a height is set and reset
    // without storage.
    const r = resizerAfter(skills);
    assertResizer(r, 'handle');
    key(win, r, 'ArrowDown');
    assert.strictEqual(bodyLayout(el(win, 'meta-skills-body')), '0px');
    r.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
    assert.strictEqual(bodyLayout(el(win, 'meta-skills-body')), 'equal');
    click(win, toggleOf(explorer));
    assertExpanded(explorer, false);
    assertExpanded(skills, true);
    click(win, toggleOf(explorer));
    assertExpanded(explorer, true);
    assertExpanded(skills, false);
    click(win, toggleOf(skills));
    assertExpanded(skills, true);
    assertExpanded(explorer, false);
    // A tab is picked without storage too, the first one until then.
    const [appsTab, , scmTab] = tabsOf(explorer);
    assertTabPicked(win, appsTab);
    click(win, scmTab);
    assertTabPicked(win, scmTab);
  });

  // ---- Tabbed sections ----
  const TK = 'kiss-meta-section-tab:';

  await test('a tabbed section: a click on a tab shows its pane, scrolled as it was left, with what else is that pane\u2019s; the pick persists', () => {
    const {win} = makePage();
    const apps = el(win, 'meta-apps');
    const [connectors, schedule] = tabsOf(apps);
    const connectorsBody = el(win, 'meta-apps-list');
    const scheduleBody = el(win, 'meta-schedule-body');
    assert.strictEqual(win.localStorage.getItem(TK + 'meta-apps'), null);
    connectorsBody.scrollTop = 12;
    click(win, schedule);
    // (A browser drops the scroll offset of a body that leaves the
    // layout; jsdom, which lays nothing out, keeps it: dropped by
    // hand, here and below.)
    connectorsBody.scrollTop = 0;
    assertTabPicked(win, schedule);
    assert.strictEqual(
      win.localStorage.getItem(TK + 'meta-apps'),
      'meta-schedule-tab',
    );
    // The body of the pane on show takes the section's share.
    assert.strictEqual(bodyLayout(scheduleBody), 'equal');
    assert.strictEqual(scheduleBody.scrollTop, 0, 'not looked at yet: its top');
    // The other tabbed sections keep their own pick: the first tab of
    // each, nothing being stored for them.
    assertTabPicked(win, el(win, 'meta-launcher-tab'));
    assertTabPicked(win, el(win, 'meta-skills-tab'));
    assert.strictEqual(win.localStorage.getItem(TK + 'meta-explorer'), null);
    // Each pane comes back as it was left.
    scheduleBody.scrollTop = 30;
    click(win, connectors);
    scheduleBody.scrollTop = 0;
    assertTabPicked(win, connectors);
    assert.strictEqual(connectorsBody.scrollTop, 12);
    assert.strictEqual(win.localStorage.getItem(TK + 'meta-apps'), 'meta-apps-tab');
    click(win, schedule);
    assert.strictEqual(scheduleBody.scrollTop, 30);
    // A click on the picked tab leaves it as it is.
    click(win, schedule);
    assertTabPicked(win, schedule);
    assert.strictEqual(scheduleBody.scrollTop, 30);
    // A folded section keeps its pick, and opens on it.
    click(win, toggleOf(apps));
    assertExpanded(apps, false);
    assertTabPicked(win, schedule);
    click(win, toggleOf(apps));
    assertTabPicked(win, schedule);
    assert.strictEqual(bodyLayout(scheduleBody), 'equal');
  });

  await test('a tabbed section: the tab picked when the page was last open is picked at boot; a stored id that is no tab of the section is not', () => {
    const {win} = makePage({
      storage: {
        [TK + 'meta-explorer']: 'meta-scm-tab',
        [TK + 'meta-skills']: 'meta-plugins-tab',
        // A tab of another section's strip.
        [TK + 'meta-apps']: 'meta-scm-tab',
      },
    });
    assertTabPicked(win, el(win, 'meta-scm-tab'));
    assertTabPicked(win, el(win, 'meta-plugins-tab'));
    assertTabPicked(win, el(win, 'meta-apps-tab'));
    // The body of the pane the page opened on takes the section's
    // share; the other panes' have had none yet.
    assert.strictEqual(bodyLayout(el(win, 'scm-body')), 'equal');
    assert.strictEqual(el(win, 'explorer-tree').style.flex, '');
    assert.strictEqual(el(win, 'meta-launcher').style.flex, '');
    // A pick of the middle tab, stored before the section had its
    // Apps tab, is honoured the same way.
    const older = makePage({
      storage: {[TK + 'meta-explorer']: 'meta-explorer-tab'},
    }).win;
    assertTabPicked(older, el(older, 'meta-explorer-tab'));
    assert.strictEqual(bodyLayout(el(older, 'explorer-tree')), 'equal');
    assert.strictEqual(el(older, 'meta-launcher').style.flex, '');
  });

  await test('a tabbed section: the arrow keys walk the tabs around the ends, Home and End jump to them, and the tab reached is picked and takes the keyboard', () => {
    const {win} = makePage();
    // A key pressed on the tab that has the keyboard: whether the
    // strip took it (it then keeps the browser from acting on it).
    const press = (name, extra) =>
      !key(win, win.document.activeElement, name, extra);
    // The two strips of three tabs, each with its last tab.
    for (const [sectionId, lastTabId] of [
      ['meta-explorer', 'meta-scm-tab'],
      ['meta-apps', 'meta-spend-tab'],
    ]) {
      const tabs = tabsOf(el(win, sectionId));
      tabs[0].focus();
      for (const [name, to] of [
        ['ArrowRight', 1],
        ['ArrowRight', 2],
        ['ArrowRight', 0],
        ['ArrowLeft', 2],
        ['ArrowLeft', 1],
        ['Home', 0],
        ['End', 2],
      ]) {
        assert.ok(press(name), name + ' is the strip\u2019s');
        assert.strictEqual(win.document.activeElement, tabs[to], name);
        assertTabPicked(win, tabs[to]);
      }
      assert.strictEqual(
        win.localStorage.getItem(TK + sectionId),
        lastTabId,
        'a pick from the keyboard persists too',
      );
      // Any other key, and an arrow that is a browser shortcut, are
      // not.
      for (const [name, extra] of [
        ['Enter'],
        ['ArrowLeft', {altKey: true}],
        ['ArrowRight', {ctrlKey: true}],
        ['Home', {metaKey: true}],
      ]) {
        assert.ok(!press(name, extra), name + ' is left alone');
        assertTabPicked(win, tabs[2]);
      }
    }
  });

  await test('a tabbed section: its separator sizes the body of the pane on show, at the height that is the section\u2019s whichever tab is picked', () => {
    // Each sharing body is laid out 200px tall, so a move shows.
    const {win} = makePage({bodyHeight: 200});
    const r = resizerAfter(el(win, 'meta-explorer'));
    const HK = 'kiss-meta-section-h:meta-explorer';
    const grid = el(win, 'meta-launcher');
    const tree = el(win, 'explorer-tree');
    const scmBody = el(win, 'scm-body');
    assertResizer(r, 'handle');
    // The pane the section opens on is the Apps grid.
    key(win, r, 'ArrowDown');
    assert.strictEqual(win.localStorage.getItem(HK), '216');
    assert.strictEqual(bodyLayout(grid), '216px');
    // The body of the Source Control pane takes the height over with
    // the tab, and is the one the separator moves from then on, by
    // the keyboard and by a drag.
    click(win, el(win, 'meta-scm-tab'));
    assert.strictEqual(bodyLayout(scmBody), '216px');
    key(win, r, 'ArrowDown');
    assert.strictEqual(win.localStorage.getItem(HK), '232');
    assert.strictEqual(bodyLayout(scmBody), '232px');
    assert.strictEqual(r.getAttribute('aria-valuenow'), '232');
    pointer(win, r, 'pointerdown', {clientY: 100});
    pointer(win, r, 'pointermove', {clientY: 110});
    pointer(win, r, 'pointerup');
    assert.strictEqual(win.localStorage.getItem(HK), '242');
    assert.strictEqual(bodyLayout(scmBody), '242px');
    // A double-click returns the section to an equal share, for the
    // pane on show and for the other one once it is.
    r.dispatchEvent(new win.MouseEvent('dblclick', {bubbles: true}));
    assert.strictEqual(win.localStorage.getItem(HK), null);
    assert.strictEqual(bodyLayout(scmBody), 'equal');
    click(win, el(win, 'meta-explorer-tab'));
    assert.strictEqual(bodyLayout(tree), 'equal');
  });

  // ---- First load after an install or an update ----
  const CK = 'kiss-meta-section-collapsed:';
  const VK = 'kiss-meta-sections-version';
  const RECS = 'meta-recommendations';

  /**
   * Only the pinned Recommendations is open; every section that folds
   * is folded, so no separator is a handle.
   */
  function assertFreshLayout(win) {
    for (const section of sections(win))
      assertExpanded(section, section.id === RECS);
    assertResizer(resizerAfter(el(win, 'meta-users')), 'static');
  }

  await test('remote webapp: the first load of a version folds every section but the pinned Recommendations, whatever was stored', () => {
    // A profile in which Recommendations was folded and Skills ·
    // Extensions · Plugins open.
    let win = makePage({
      storage: {[CK + RECS]: '1', [CK + 'meta-explorer']: '1'},
      tips: {tips: [], show: false, version: '2026.10.1'},
    }).win;
    assertFreshLayout(win);
    assert.strictEqual(win.localStorage.getItem(VK), '2026.10.1');
    // The reset persists like clicks on the chevrons.
    assert.strictEqual(win.localStorage.getItem(CK + RECS), null);
    assert.strictEqual(win.localStorage.getItem(CK + 'meta-skills'), '1');
    assert.strictEqual(win.localStorage.getItem(CK + 'meta-apps'), '1');
    // The user opens Skills · Extensions · Plugins (Recommendations
    // stays under it) ...
    click(win, toggleOf(el(win, 'meta-skills')));
    assertExpanded(el(win, 'meta-skills'), true);
    assertExpanded(el(win, RECS), true);
    const kept = {};
    for (let i = 0; i < win.localStorage.length; i++) {
      const k = win.localStorage.key(i);
      kept[k] = win.localStorage.getItem(k);
    }
    // ... and the next load of the SAME version keeps that choice.
    win = makePage({
      storage: kept,
      tips: {tips: [], show: false, version: '2026.10.1'},
    }).win;
    assertExpanded(el(win, 'meta-skills'), true);
    assertExpanded(el(win, 'meta-apps'), false);
    // An update: the fresh layout again, once, a Recommendations the
    // user folded meanwhile open again.
    kept[CK + RECS] = '1';
    win = makePage({
      storage: kept,
      tips: {tips: [], show: false, version: '2026.10.2'},
    }).win;
    assertFreshLayout(win);
    assert.strictEqual(win.localStorage.getItem(VK), '2026.10.2');
  });

  await test('no version (an empty bootstrap version, or none at all): nothing is reset', () => {
    // A folded Connectors · Schedule · Spend and a folded
    // Recommendations: both are the user's choices, and both are kept.
    const storage = {[CK + 'meta-apps']: '1', [CK + RECS]: '1'};
    let win = makePage({
      storage,
      tips: {tips: [], show: false, version: ''},
    }).win;
    assertExpanded(el(win, 'meta-apps'), false);
    assertExpanded(el(win, 'meta-skills'), true);
    assertExpanded(el(win, RECS), false);
    assert.strictEqual(win.localStorage.getItem(CK + RECS), '1');
    assert.strictEqual(win.localStorage.getItem(VK), null);
    win = makePage({storage}).win;
    assertExpanded(el(win, 'meta-apps'), false);
    assert.strictEqual(win.localStorage.getItem(VK), null);
  });

  await test('a page booted without a version learns it from tipsData and resets once', () => {
    {
      const win = makePage({
        storage: {[CK + 'meta-apps']: '1'},
        tips: {tips: [], show: false, version: ''},
      }).win;
      assertExpanded(el(win, 'meta-skills'), true);
      send(win, {
        type: 'tipsData',
        tips: [],
        show: false,
        version: '2026.10.1',
      });
      assertFreshLayout(win);
      assert.strictEqual(win.localStorage.getItem(VK), '2026.10.1');
      // The user's later choice survives the tipsData a reconnect
      // re-sends.
      click(win, toggleOf(el(win, 'meta-apps')));
      assertExpanded(el(win, 'meta-apps'), true);
      send(win, {
        type: 'tipsData',
        tips: [],
        show: false,
        version: '2026.10.1',
      });
      assertExpanded(el(win, 'meta-apps'), true);
      // A tipsData without a version string changes nothing.
      send(win, {type: 'tipsData', tips: [], show: false});
      assertExpanded(el(win, 'meta-apps'), true);
    }
  });

  await test('opaque origin (no localStorage): a version makes every load a first one', () => {
    const win = makePage({
      url: null,
      tips: {tips: [], show: false, version: '2026.10.1'},
    }).win;
    assertFreshLayout(win);
    click(win, toggleOf(el(win, 'meta-apps')));
    assertExpanded(el(win, 'meta-apps'), true);
    // The page itself remembers the version: the tipsData of the
    // connect (and of every reconnect) leaves its choices alone.
    send(win, {type: 'tipsData', tips: [], show: false, version: '2026.10.1'});
    assertExpanded(el(win, 'meta-apps'), true);
    // A new version (the daemon updated under an open page) resets.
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
    click(win, toggleOf(el(win, 'meta-skills')));
    assert.strictEqual(
      panel.style.getPropertyValue('--meta-body-share'),
      '0.00px',
    );
  });

  await test('a column cut off at the bottom gives its bodies that much less', () => {
    // The sections are `display: contents`: their headers and bodies
    // are the column's items, so the measure looks into them.  One
    // body 400px tall ends 100px under a 300px panel; in a taller panel
    // nothing is cut.
    const win = makePage().win;
    const panel = el(win, 'meta-panel');
    const section = el(win, 'meta-skills');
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
  });

  for (const win of pages) win.close();
  report('metaPanelSections');
}

main();

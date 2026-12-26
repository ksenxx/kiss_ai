// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests for the remote webapp's workspace views
// (media/chat.html + media/main.js): the Explorer (listDir /
// dirListing) and Source Control (gitStatus / gitLog) protocol
// handling that a browser test cannot steer as precisely —
//
// * a dirListing / gitStatus / gitLog reply carrying a stale token (an
//   older tree generation or refresh) is ignored,
// * task news (tasks_updated -> refreshHistory) re-lists the folders on
//   screen and re-reads git, debounced, but only for the VISIBLE view,
// * the commit graph lays a diamond history out on two lanes and
//   truncates listings and errors are shown in place.

'use strict';

const assert = require('assert');
const {
  makePage: makeHarnessPage,
  send,
  click,
  stubRaf,
  fakeMatchMedia,
  waitFor,
  ofType,
  readyTabId,
} = require('./simplify2_harness');
const {
  WD,
  makeRunner,
  byId,
  key,
  showSection,
  showApp,
  scmBadge,
  pinWorkspace,
  all: rowsIn,
} = require('./ui_antipattern_harness');

const {test, report} = makeRunner();

function makePage(opts) {
  const {collapsed = null} = opts || {};
  return makeHarnessPage({
    bodyClass: 'remote-chat',
    extraScripts: ['marked.min.js', 'panelExpand.js'],
    sourceUrl: 'activitybar-main.js',
    beforeScripts(win) {
      if (collapsed)
        win.localStorage.setItem(
          'kiss-meta-section-collapsed:' + collapsed,
          '1',
        );
      stubRaf(win);
      fakeMatchMedia(win, true);
    },
  });
}

/** A git log entry as the daemon sends it. */
function commit(sha, parents, subject, files) {
  return {
    sha,
    shortSha: sha.slice(0, 7),
    parents,
    author: 'A',
    date: new Date().toISOString(),
    refs: [],
    subject,
    files: files || [],
  };
}

async function main() {
  test('Explorer: root listing, stale-token replies ignored, errors in place', () => {
    const {win, posted} = makePage();
    pinWorkspace(win);
    showApp(win, 'explorer');
    const list = ofType(posted, 'listDir');
    assert.strictEqual(list.length, 1);
    assert.strictEqual(list[0].path, WD);
    assert.strictEqual(list[0].workDir, WD);
    const token = list[0].token;
    // The node key after the generation is "<top-level folder>\0<path>",
    // so the same folder listed under two nested top-level folders
    // (a repository and one of its worktrees) stays two nodes.
    assert.ok(
      /^\d+:\/ws\/repo\0\/ws\/repo$/.test(token),
      'token = generation:root\\0path',
    );
    // A reply for an older tree generation of the same folder is dropped.
    const serial = Number(token.split(':')[0]);
    send(win, {
      type: 'dirListing',
      token: token.replace(/^\d+:/, serial - 1 + ':'),
      path: WD,
      root: WD,
      entries: [{name: 'ghost', path: WD + '/ghost', isDir: false}],
    });
    assert.strictEqual(rowsIn(win, '.explorer-row.is-file').length, 0);
    // A reply for a folder the tree never asked about is dropped.
    send(win, {
      type: 'dirListing',
      token: token + '/nowhere',
      path: WD + '/nowhere',
      root: WD,
      entries: [{name: 'ghost', path: WD + '/nowhere/ghost', isDir: false}],
    });
    assert.strictEqual(rowsIn(win, '.explorer-row.is-file').length, 0);
    // The real reply fills the root, folders first as sent, and a
    // truncated listing says so.
    send(win, {
      type: 'dirListing',
      token,
      path: WD,
      root: WD,
      truncated: true,
      entries: [
        {name: 'src', path: WD + '/src', isDir: true},
        {name: 'a.py', path: WD + '/a.py', isDir: false},
      ],
    });
    const names = rowsIn(
      win,
      '.explorer-row[aria-level="2"] .explorer-name',
    ).map(e => e.textContent);
    assert.deepStrictEqual(
      JSON.stringify(names),
      JSON.stringify(['src', 'a.py']),
    );
    const notes = rowsIn(win, '.explorer-note').map(e => e.textContent);
    assert.deepStrictEqual(
      JSON.stringify(notes),
      JSON.stringify(['(more entries not shown)']),
    );
    // Expanding a folder asks once; an error reply lands in place.
    const srcRow = win.document.querySelector(
      '.explorer-row[data-explorer-path="' + WD + '/src"]',
    );
    click(win, srcRow);
    const list2 = ofType(posted, 'listDir');
    assert.strictEqual(list2.length, 2);
    assert.strictEqual(list2[1].path, WD + '/src');
    assert.ok(srcRow.classList.contains('loading'));
    send(win, {
      type: 'dirListing',
      token: list2[1].token,
      path: WD + '/src',
      root: WD,
      error: 'Failed to list src: permission denied',
    });
    assert.ok(!srcRow.classList.contains('loading'));
    assert.strictEqual(
      srcRow.nextSibling.querySelector('.explorer-note').textContent,
      'Failed to list src: permission denied',
    );
    // A file click posts openFile with the tree's workspace.
    const fileRow = win.document.querySelector(
      '.explorer-row[data-explorer-path="' + WD + '/a.py"]',
    );
    click(win, fileRow);
    const opened = ofType(posted, 'openFile');
    assert.strictEqual(opened.length, 1);
    assert.strictEqual(opened[0].path, WD + '/a.py');
    assert.strictEqual(opened[0].workDir, WD);
    win.close();
  });

  test('Explorer: task news re-lists loaded folders only; empty folder note', () => {
    const {win, posted} = makePage();
    pinWorkspace(win);
    showApp(win, 'explorer');
    const first = ofType(posted, 'listDir')[0];
    send(win, {
      type: 'dirListing',
      token: first.token,
      path: WD,
      root: WD,
      entries: [
        {name: 'src', path: WD + '/src', isDir: true},
        {name: 'docs', path: WD + '/docs', isDir: true},
      ],
    });
    const before = ofType(posted, 'listDir').length;
    send(win, {type: 'tasks_updated'});
    const after = ofType(posted, 'listDir');
    // Only the root was listed so far: exactly one re-list, not one
    // per folder row.
    assert.strictEqual(after.length, before + 1);
    assert.strictEqual(after[after.length - 1].path, WD);
    // The re-listing keeps rows and drops vanished ones.
    send(win, {
      type: 'dirListing',
      token: after[after.length - 1].token,
      path: WD,
      root: WD,
      entries: [{name: 'src', path: WD + '/src', isDir: true}],
    });
    const names = rowsIn(
      win,
      '.explorer-row[aria-level="2"] .explorer-name',
    ).map(e => e.textContent);
    assert.deepStrictEqual(JSON.stringify(names), JSON.stringify(['src']));
    // An empty folder says so.
    const srcRow = win.document.querySelector(
      '.explorer-row[data-explorer-path="' + WD + '/src"]',
    );
    click(win, srcRow);
    const req = ofType(posted, 'listDir').pop();
    send(win, {
      type: 'dirListing',
      token: req.token,
      path: WD + '/src',
      root: WD,
      entries: [],
    });
    assert.strictEqual(
      srcRow.nextSibling.querySelector('.explorer-note').textContent,
      '(empty)',
    );
    // Keyboard: Enter on a folder row toggles it (collapses here).
    key(win, srcRow, 'Enter');
    assert.strictEqual(srcRow.getAttribute('aria-expanded'), 'false');
    assert.ok(srcRow.nextSibling.hidden);
    win.close();
  });

  await test('Source Control: stale tokens ignored; diamond history on two lanes', async () => {
    const {win, posted} = makePage();
    pinWorkspace(win);
    // The Explorer lists the root while its tab is picked; Source
    // Control, picked next, takes its place.
    showApp(win, 'explorer');
    showApp(win, 'source-control');
    const st = ofType(posted, 'gitStatus');
    const lg = ofType(posted, 'gitLog');
    assert.strictEqual(st.length, 1);
    assert.strictEqual(lg.length, 1);
    assert.strictEqual(st[0].token, lg[0].token);
    assert.strictEqual(st[0].workDir, WD);
    assert.strictEqual(lg[0].limit, 50);
    assert.strictEqual(
      byId(win, 'scm-changes').textContent.trim(),
      'Loading...',
    );
    // Stale replies leave "Loading..." up.
    send(win, {type: 'gitStatus', token: 'stale', workDir: WD, changes: []});
    send(win, {type: 'gitLog', token: 'stale', workDir: WD, commits: []});
    assert.strictEqual(
      byId(win, 'scm-changes').textContent.trim(),
      'Loading...',
    );
    assert.strictEqual(byId(win, 'scm-graph').textContent.trim(), 'Loading...');
    send(win, {
      type: 'gitStatus',
      token: st[0].token,
      workDir: WD,
      repo: WD,
      branch: 'main',
      changes: [
        {path: 'a.py', absPath: WD + '/a.py', status: 'M', group: 'changes'},
      ],
    });
    assert.strictEqual(byId(win, 'scm-branch').textContent, 'main');
    assert.strictEqual(byId(win, 'scm-changes-count').textContent, '1');
    // The app icon repeats the count in the Apps grid.
    assert.strictEqual(scmBadge(win).textContent, '1');
    // One group only: no group header.
    assert.strictEqual(rowsIn(win, '#scm-changes .scm-group-hdr').length, 0);
    // Diamond: M merges B (first parent) and C; both descend from R.
    const M = 'm'.repeat(40);
    const B = 'b'.repeat(40);
    const C = 'c'.repeat(40);
    const R = 'r'.repeat(40);
    send(win, {
      type: 'gitLog',
      token: lg[0].token,
      workDir: WD,
      repo: WD,
      head: M,
      commits: [
        commit(M, [B, C], 'merge'),
        commit(C, [R], 'side', [{path: 'c.py', status: 'A'}]),
        commit(B, [R], 'main work', [{path: 'b.py', status: 'M'}]),
        commit(R, [], 'root', [{path: 'r.py', status: 'A'}]),
      ],
    });
    const subjects = rowsIn(win, '#scm-graph .scm-commit-subject').map(
      e => e.textContent,
    );
    assert.deepStrictEqual(
      JSON.stringify(subjects),
      JSON.stringify([
        'Uncommitted changes',
        'merge',
        'side',
        'main work',
        'root',
      ]),
    );
    assert.strictEqual(byId(win, 'scm-graph-count').textContent, '4');
    const widths = rowsIn(win, '#scm-graph .scm-graph-cell').map(e =>
      Number(e.getAttribute('width')),
    );
    assert.deepStrictEqual(
      JSON.stringify(widths),
      JSON.stringify([28, 28, 28, 28, 28]),
    );
    const paths = rowsIn(win, '#scm-graph .scm-commit-wrap').map(
      e => e.querySelectorAll('path').length,
    );
    // uncommitted: 1 out.  merge: 1 in + 2 out.  side: 1 in + 1 out +
    // lane 0 passing through.  main work: 1 in + 1 out + the side
    // lane passing through — both already heading to R, so they
    // converge on one lane and root gets a single 'in'.
    assert.deepStrictEqual(
      JSON.stringify(paths),
      JSON.stringify([1, 3, 3, 3, 1]),
    );
    // Expand the side commit: clicking its file asks for the file's
    // diff (parent vs commit) in the repo, as VS Code opens a diff
    // editor for a history item's file; no working file is opened.
    const side = win.document.querySelector(
      '#scm-graph .scm-commit[data-scm-sha="' + C + '"]',
    );
    click(win, side);
    assert.strictEqual(side.getAttribute('aria-expanded'), 'true');
    const fileRow = side.parentNode.querySelector('.scm-commit-files .scm-row');
    assert.strictEqual(fileRow.dataset.scmPath, WD + '/c.py');
    click(win, fileRow);
    assert.strictEqual(ofType(posted, 'openFile').length, 0);
    const shows = ofType(posted, 'gitShow');
    assert.strictEqual(shows.length, 1);
    assert.strictEqual(shows[0].mode, 'diff');
    assert.strictEqual(shows[0].sha, C);
    assert.strictEqual(shows[0].path, 'c.py');
    assert.strictEqual(shows[0].workDir, WD);
    // The reply opens a diff tab titled like VS Code's.
    send(win, {
      type: 'gitShow',
      token: shows[0].token,
      workDir: WD,
      sha: C,
      parent: R,
      path: 'c.py',
      originalPath: 'c.py',
      mode: 'diff',
      repo: WD,
      original: 'x = 1\ny = 2\n',
      modified: 'x = 1\ny = 3\n',
      originalMissing: false,
      modifiedMissing: false,
      truncated: false,
    });
    // handleGitShow -> openGitDiffTab -> handleFileContent is synchronous.
    const diffTab = Array.from(win.document.querySelectorAll('.chat-tab')).find(
      t =>
        t.textContent.includes(
          'c.py (' + R.slice(0, 7) + ' \u2194 ' + C.slice(0, 7) + ')',
        ),
    );
    assert.ok(diffTab, 'a diff tab titled like VS Code');
    // The diff replaces Source Control on screen. Returning to the app
    // does not reload an unchanged workspace.
    assert.ok(win.document.body.classList.contains('content-pane-open'));
    assert.strictEqual(diffTab.getAttribute('aria-selected'), 'true');
    assert.strictEqual(ofType(posted, 'gitStatus').length, 1);
    showApp(win, 'source-control');
    assert.strictEqual(ofType(posted, 'gitStatus').length, 1);
    // Section headers collapse their lists.
    const graphToggle = win.document.querySelector(
      '.scm-section-hdr[aria-controls="scm-graph"]',
    );
    click(win, graphToggle);
    assert.ok(byId(win, 'scm-graph').hidden);
    assert.strictEqual(graphToggle.getAttribute('aria-expanded'), 'false');
    click(win, graphToggle);
    assert.ok(!byId(win, 'scm-graph').hidden);
    // Task news re-reads git once (debounced) for the visible view.
    const nSt = ofType(posted, 'gitStatus').length;
    send(win, {type: 'tasks_updated'});
    send(win, {type: 'tasks_updated'});
    send(win, {type: 'tasks_updated'});
    assert.strictEqual(ofType(posted, 'gitStatus').length, nSt);
    await waitFor(
      () => ofType(posted, 'gitStatus').length > nSt,
      'the debounced git re-read never came',
    );
    assert.strictEqual(ofType(posted, 'gitStatus').length, nSt + 1);
    // The Explorer listed the root once, while its tab was picked;
    // task news re-lists loaded folders only and that listing was
    // never answered.
    assert.strictEqual(
      ofType(posted, 'listDir').length,
      1,
      'Explorer: the listing of its tab pick only',
    );
    // Expansion state survives the re-render.
    send(win, {
      type: 'gitLog',
      token: ofType(posted, 'gitLog').pop().token,
      workDir: WD,
      repo: WD,
      head: M,
      commits: [commit(C, [], 'side', [{path: 'c.py', status: 'A'}])],
    });
    const sideAgain = win.document.querySelector(
      '#scm-graph .scm-commit[data-scm-sha="' + C + '"]',
    );
    assert.strictEqual(sideAgain.getAttribute('aria-expanded'), 'true');
    win.close();
  });

  test('Source Control: error replies and empty repo', () => {
    const {win, posted} = makePage();
    pinWorkspace(win);
    showApp(win, 'source-control');
    const tok = ofType(posted, 'gitStatus')[0].token;
    send(win, {
      type: 'gitStatus',
      token: tok,
      workDir: WD,
      error: 'Not a git repository: /ws/repo',
    });
    send(win, {
      type: 'gitLog',
      token: tok,
      workDir: WD,
      error: 'Not a git repository: /ws/repo',
    });
    assert.strictEqual(
      byId(win, 'scm-changes').textContent.trim(),
      'Not a git repository: /ws/repo',
    );
    assert.strictEqual(
      byId(win, 'scm-graph').textContent.trim(),
      'Not a git repository: /ws/repo',
    );
    assert.strictEqual(byId(win, 'scm-branch').textContent, '');
    assert.strictEqual(byId(win, 'scm-changes-count').textContent, '');
    assert.strictEqual(scmBadge(win).textContent, '');
    // The refresh button asks again with a fresh token.
    click(win, byId(win, 'scm-refresh'));
    const st = ofType(posted, 'gitStatus');
    assert.strictEqual(st.length, 2);
    assert.notStrictEqual(st[1].token, tok);
    send(win, {
      type: 'gitStatus',
      token: st[1].token,
      workDir: WD,
      repo: WD,
      branch: 'main',
      changes: [],
    });
    send(win, {
      type: 'gitLog',
      token: st[1].token,
      workDir: WD,
      repo: WD,
      head: '',
      commits: [],
    });
    assert.strictEqual(
      byId(win, 'scm-changes').textContent.trim(),
      'No changes',
    );
    assert.strictEqual(byId(win, 'scm-graph').textContent.trim(), 'No commits');
    win.close();
  });

  test('Explorer and Source Control load when their app tab is shown', () => {
    const {win, posted} = makePage({collapsed: 'meta-launcher-section'});
    const section = byId(win, 'meta-launcher-section');
    const toggle = section.querySelector('.meta-section-toggle');
    const grid = byId(win, 'meta-launcher');
    const dock = byId(win, 'app-dock');
    const explorer = byId(win, 'explorer-app');
    const scm = byId(win, 'source-control-app');
    assert.ok(!section.hidden && section.closest('#meta-panel'));
    assert.strictEqual(toggle.textContent, 'Apps');
    assert.ok(grid.contains(byId(win, 'explorer-app-btn')));
    assert.ok(grid.contains(byId(win, 'source-control-app-btn')));
    assert.ok(dock.contains(explorer) && dock.contains(scm));
    // The history panel holds the Chats view only.
    assert.ok(!byId(win, 'sidebar-tab-history-panel').hidden);
    // The section came back collapsed from the last visit.
    assert.ok(section.classList.contains('collapsed'));
    assert.strictEqual(toggle.getAttribute('aria-expanded'), 'false');
    // No workspace yet: nothing was asked, the tree says so.
    assert.strictEqual(ofType(posted, 'listDir').length, 0);
    assert.strictEqual(
      byId(win, 'explorer-tree').textContent.trim(),
      'No workspace folder',
    );
    // The config reply pins the workspace but neither app has opened.
    pinWorkspace(win);
    assert.strictEqual(ofType(posted, 'listDir').length, 0);
    assert.strictEqual(ofType(posted, 'gitStatus').length, 0);
    // Unfolding the launcher alone does not load either view.
    showSection(win, 'meta-launcher-section');
    assert.ok(!section.classList.contains('collapsed'));
    assert.strictEqual(toggle.getAttribute('aria-expanded'), 'true');
    assert.strictEqual(ofType(posted, 'listDir').length, 0);
    assert.strictEqual(ofType(posted, 'gitStatus').length, 0);
    showApp(win, 'explorer');
    const explorerView = explorer.closest('.kapp-tab-view');
    assert.ok(explorer.contains(byId(win, 'meta-explorer-pane')));
    assert.ok(explorer.contains(byId(win, 'explorer-refresh')));
    assert.ok(dock.contains(scm));
    assert.strictEqual(win.PanelExpand.expanded(), null);
    assert.strictEqual(ofType(posted, 'listDir').length, 1);
    assert.strictEqual(ofType(posted, 'listDir')[0].path, WD);
    assert.strictEqual(ofType(posted, 'gitStatus').length, 0);
    send(win, {
      type: 'dirListing',
      token: ofType(posted, 'listDir')[0].token,
      path: WD,
      root: WD,
      entries: [{name: 'a.txt', type: 'file'}],
    });
    showApp(win, 'source-control');
    const scmView = scm.closest('.kapp-tab-view');
    assert.ok(scm.contains(byId(win, 'meta-scm-pane')));
    assert.ok(scm.contains(byId(win, 'scm-refresh')));
    assert.strictEqual(explorerView.style.display, 'none');
    assert.strictEqual(win.PanelExpand.expanded(), null);
    assert.strictEqual(ofType(posted, 'gitStatus').length, 1);
    assert.strictEqual(ofType(posted, 'gitLog').length, 1);
    assert.strictEqual(ofType(posted, 'listDir').length, 1);
    // Task news leaves the Explorer, behind the other tab, as it is; it
    // catches up when its tab is picked -- here from the keyboard.
    send(win, {type: 'tasks_updated'});
    assert.strictEqual(ofType(posted, 'listDir').length, 1);
    const tabs = rowsIn(win, '.chat-tab.content-tab');
    assert.deepStrictEqual(
      tabs.map(tab => tab.querySelector('.chat-tab-label').textContent),
      ['Explorer', 'Source Control'],
    );
    tabs[1].focus();
    key(win, tabs[1], 'ArrowLeft');
    assert.strictEqual(win.document.activeElement, tabs[0]);
    key(win, tabs[0], 'Enter');
    assert.notStrictEqual(explorerView.style.display, 'none');
    assert.strictEqual(scmView.style.display, 'none');
    assert.strictEqual(ofType(posted, 'listDir').length, 2);
    // Clicking the tile again reuses the tab. Folding Apps leaves it open.
    showApp(win, 'explorer');
    assert.strictEqual(rowsIn(win, '.chat-tab.content-tab').length, 2);
    click(win, toggle);
    assert.strictEqual(
      win.localStorage.getItem('kiss-meta-section-collapsed:' + section.id),
      '1',
    );
    assert.notStrictEqual(explorerView.style.display, 'none');
    const selected = win.document.querySelector(
      '.chat-tab.content-tab[aria-selected="true"]',
    );
    assert.strictEqual(selected.dataset.tabId, explorerView.dataset.tabId);
    click(win, selected.querySelector('.chat-tab-close'));
    assert.ok(dock.contains(explorer), 'closing the tab docks the app');
    win.close();
  });

  test('Source Control: graph waits for the matching log during a refresh', () => {
    const {win, posted} = makePage();
    pinWorkspace(win);
    showApp(win, 'source-control');
    const tok = ofType(posted, 'gitStatus')[0].token;
    const H1 = '1'.repeat(40);
    const H2 = '2'.repeat(40);
    send(win, {
      type: 'gitStatus',
      token: tok,
      workDir: WD,
      repo: WD,
      branch: 'main',
      changes: [],
    });
    // Status alone does not paint the graph: it still says Loading.
    assert.strictEqual(byId(win, 'scm-graph').textContent.trim(), 'Loading...');
    send(win, {
      type: 'gitLog',
      token: tok,
      workDir: WD,
      repo: WD,
      head: H1,
      commits: [commit(H1, [], 'one')],
    });
    let subjects = rowsIn(win, '#scm-graph .scm-commit-subject').map(
      e => e.textContent,
    );
    assert.deepStrictEqual(JSON.stringify(subjects), JSON.stringify(['one']));
    // A manual refresh: the NEW status (one change) arrives first.
    // The graph keeps showing the old pair rather than hanging a new
    // uncommitted row off the OLD head; the changes list repaints.
    click(win, byId(win, 'scm-refresh'));
    const tok2 = ofType(posted, 'gitStatus').pop().token;
    assert.notStrictEqual(tok2, tok);
    send(win, {
      type: 'gitStatus',
      token: tok2,
      workDir: WD,
      repo: WD,
      branch: 'main',
      changes: [
        {path: 'n.py', absPath: WD + '/n.py', status: 'U', group: 'changes'},
      ],
    });
    assert.strictEqual(byId(win, 'scm-changes-count').textContent, '1');
    subjects = rowsIn(win, '#scm-graph .scm-commit-subject').map(
      e => e.textContent,
    );
    assert.deepStrictEqual(JSON.stringify(subjects), JSON.stringify(['one']));
    send(win, {
      type: 'gitLog',
      token: tok2,
      workDir: WD,
      repo: WD,
      head: H2,
      commits: [commit(H2, [H1], 'two'), commit(H1, [], 'one')],
    });
    subjects = rowsIn(win, '#scm-graph .scm-commit-subject').map(
      e => e.textContent,
    );
    assert.deepStrictEqual(
      JSON.stringify(subjects),
      JSON.stringify(['Uncommitted changes', 'two', 'one']),
    );
    win.close();
  });

  test('Explorer: an entry that turned from file into folder is a live folder', () => {
    const {win, posted} = makePage();
    pinWorkspace(win);
    showApp(win, 'explorer');
    const first = ofType(posted, 'listDir')[0];
    send(win, {
      type: 'dirListing',
      token: first.token,
      path: WD,
      root: WD,
      entries: [{name: 'thing', path: WD + '/thing', isDir: false}],
    });
    assert.ok(
      win.document.querySelector(
        '.explorer-row.is-file[data-explorer-path="' + WD + '/thing"]',
      ),
    );
    click(win, byId(win, 'explorer-refresh'));
    const again = ofType(posted, 'listDir').pop();
    send(win, {
      type: 'dirListing',
      token: again.token,
      path: WD,
      root: WD,
      entries: [{name: 'thing', path: WD + '/thing', isDir: true}],
    });
    const row = win.document.querySelector(
      '.explorer-row[data-explorer-path="' + WD + '/thing"]',
    );
    assert.ok(row.classList.contains('is-dir'));
    assert.strictEqual(
      rowsIn(win, '.explorer-row[data-explorer-path="' + WD + '/thing"]')
        .length,
      1,
    );
    click(win, row);
    assert.strictEqual(row.getAttribute('aria-expanded'), 'true');
    const req = ofType(posted, 'listDir').pop();
    assert.strictEqual(req.path, WD + '/thing');
    win.close();
  });

  test('Explorer: two folders resolving to one target stay separate nodes', () => {
    const {win, posted} = makePage();
    pinWorkspace(win);
    showApp(win, 'explorer');
    const first = ofType(posted, 'listDir')[0];
    // The daemon canonicalizes symlinks: both aliases report the SAME
    // path for their children; the tree keys rows by the path it
    // asked for, so each alias keeps its own state.
    send(win, {
      type: 'dirListing',
      token: first.token,
      path: WD,
      root: WD,
      entries: [
        {name: 'alias-one', path: WD + '/target', isDir: true},
        {name: 'alias-two', path: WD + '/target', isDir: true},
      ],
    });
    const one = win.document.querySelector(
      '.explorer-row[data-explorer-path="' + WD + '/alias-one"]',
    );
    const two = win.document.querySelector(
      '.explorer-row[data-explorer-path="' + WD + '/alias-two"]',
    );
    assert.ok(one && two);
    click(win, one);
    const req = ofType(posted, 'listDir').pop();
    assert.strictEqual(req.path, WD + '/alias-one');
    send(win, {
      type: 'dirListing',
      token: req.token,
      path: WD + '/target',
      root: WD,
      entries: [{name: 'sub', path: WD + '/target/sub', isDir: true}],
    });
    assert.strictEqual(one.getAttribute('aria-expanded'), 'true');
    assert.ok(!one.nextSibling.hidden, 'alias-one shows its children');
    assert.strictEqual(two.getAttribute('aria-expanded'), 'false');
    assert.ok(two.nextSibling.hidden, 'alias-two stays collapsed');
    assert.ok(
      win.document.querySelector(
        '.explorer-row[data-explorer-path="' + WD + '/alias-one/sub"]',
      ),
      'children are keyed under the alias that listed them',
    );
    win.close();
  });

  test('active tab changes retarget the views to the tab workspace', () => {
    // No pinned workspace: every tab is visible, and each browses the
    // folder it runs in.
    const {win, posted} = makePage();
    send(win, {type: 'configData', config: {work_dir: ''}});
    showApp(win, 'explorer');
    assert.strictEqual(ofType(posted, 'listDir').length, 0);
    assert.strictEqual(
      byId(win, 'explorer-tree').textContent.trim(),
      'No workspace folder',
    );
    const mine = readyTabId(posted);
    send(win, {
      type: 'tabs_state',
      tabs: [
        {tabId: mine, chatId: 'c1', title: 'mine', workDir: ''},
        {tabId: 'other-1', chatId: 'c2', title: 'other', workDir: '/ws/other'},
      ],
    });
    assert.ok(
      win._testApi.openTabs().some(t => t.id === 'other-1'),
      'the adopted tab is listed',
    );
    // Chat tabs have no row of their own: the Chats panel's pick is
    // switchToTab.
    win._testApi.switchToTab('other-1');
    const last = ofType(posted, 'listDir').pop();
    assert.ok(last, 'switching tabs re-roots the tree');
    assert.strictEqual(last.path, '/ws/other');
    assert.strictEqual(last.workDir, '/ws/other');
    // Back on the first tab the tree follows again.
    win._testApi.switchToTab(mine);
    assert.strictEqual(
      byId(win, 'explorer-tree').textContent.trim(),
      'No workspace folder',
    );
    win.close();
  });

  report('activityBarViews');
  // main.js starts timers (metainfo polling, debounces) in every window
  // opened above; exit explicitly instead of waiting for them.
  process.exit(0);
}

main().catch(e => {
  console.error(e);
  process.exit(1);
});

// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Standalone viewer script for shared chat pages
// (reports/chat-<id>.html, written by the daemon's shareChat
// handler).  The page body holds one section per task of the chat —
// the task's panel above the task's transcript, as in the chat page's
// thread — so this script re-creates the interactions the chat page
// attaches through JavaScript: collapsing / expanding event panels
// by click or by Enter / Space on a focused header, keeping the
// header's aria-expanded in step (media/main.js addCollapse).  The styling
// comes from the page's inlined main.css, driven purely by the same
// classes this script toggles.
(function () {
  'use strict';

  // HTML's text-level tags, and INS / DEL, as the chat page reads them
  // (media/panelCopy.js INLINE_TAG_RE): such an element continues the
  // text it is in; any other element is a block on lines of its own.
  const INLINE_TAG_RE = new RegExp(
    '^(?:A|ABBR|B|BDI|BDO|CITE|CODE|DATA|DEL|DFN|EM|I|INS|KBD|MARK|Q|RP|RT|' +
      'RUBY|S|SAMP|SMALL|SPAN|STRONG|SUB|SUP|TIME|U|VAR)$',
  );

  /**
   * Collect the visible text of *node* for a collapsed panel's
   * one-line preview, skipping the chrome elements the chat page's
   * collectText (media/main.js) also skips, and a task panel's info
   * rows (`.task-panel-info`, hidden while the panel is folded): a
   * folded task panel previews its task text alone.  As on the chat
   * page, a block element's text has a space on either side (the
   * caller folds the runs of white space) and an inline element
   * (INLINE_TAG_RE) continues the text it is in.
   *
   * @param {Node} node Panel content node.
   * @returns {string} The concatenated text.
   */
  function collectText(node) {
    if (node.nodeType === 3) return node.textContent || '';
    if (node.nodeType === 1 && node.classList) {
      if (
        node.classList.contains('panel-copy-btn') ||
        node.classList.contains('panel-stop-btn') ||
        node.classList.contains('collapse-preview') ||
        node.classList.contains('panel-ts') ||
        node.classList.contains('panel-time') ||
        node.classList.contains('task-panel-info')
      )
        return '';
    }
    let out = '';
    for (let i = 0; i < node.childNodes.length; i++) {
      const child = node.childNodes[i];
      const t = collectText(child);
      const block = child.nodeType === 1 && !INLINE_TAG_RE.test(child.tagName);
      out += block ? ' ' + t + ' ' : t;
    }
    return out;
  }

  /**
   * Keep a collapsible panel's own header aria-expanded true to its
   * state, mirroring syncCollapseAria in media/main.js.
   *
   * @param {Element} panelEl The collapsible panel.
   */
  function syncCollapseAria(panelEl) {
    const headers = panelEl.querySelectorAll('.collapse-header');
    for (let i = 0; i < headers.length; i++) {
      if (headers[i].closest('.collapsible') !== panelEl) continue;
      headers[i].setAttribute(
        'aria-expanded',
        panelEl.classList.contains('collapsed') ? 'false' : 'true',
      );
      return;
    }
  }

  /**
   * Sync a panel's header aria-expanded and fill or clear its one-line
   * collapsed preview, mirroring collapsePreview in media/main.js: an
   * expanded panel and a summary panel show no preview; a collapsed
   * panel with a description argument (Bash, run_agent, run_parallel,
   * run_commands_parallel) previews its description and a collapsed
   * Read, Write or Edit panel its path (no "description:" / "path:" label);
   * any other collapsed panel previews its content text.
   *
   * @param {Element} panelEl The collapsible panel.
   */
  function collapsePreview(panelEl) {
    syncCollapseAria(panelEl);
    const prev = panelEl.querySelector('.collapse-preview');
    if (!prev) return;
    if (
      panelEl.classList.contains('tc-summary') ||
      !panelEl.classList.contains('collapsed')
    ) {
      prev.textContent = '';
      return;
    }
    // A finished task's Trajectory panel (foldTrajectory in main.js)
    // previews its event count, as in the chat page.
    if (panelEl.classList.contains('trajectory')) {
      const sub = panelEl.querySelector(':scope > .trajectory-sub');
      const n = sub ? sub.children.length : 0;
      prev.textContent = n + (n === 1 ? ' event' : ' events');
      return;
    }
    let briefSel = null;
    if (panelEl.classList.contains('tc-desc'))
      briefSel = '.tc-arg-desc .tc-arg-val';
    else if (panelEl.classList.contains('tc-path'))
      briefSel = '.tc-arg-path .tp';
    const brief = briefSel
      ? panelEl.querySelector(':scope > .tc-b > ' + briefSel)
      : null;
    if (brief) {
      prev.textContent = brief.textContent.trim();
      return;
    }
    let txt = '';
    for (let i = 0; i < panelEl.children.length; i++) {
      const ch = panelEl.children[i];
      if (
        ch.classList.contains('collapse-header') ||
        ch.querySelector('.collapse-header')
      )
        continue;
      txt += collectText(ch) + ' ';
    }
    prev.textContent = txt.replace(/\s+/g, ' ').trim();
  }

  /**
   * Collapse every run_parallel panel inside *root*: a collapsed panel
   * hides its children, so a fan-out panel it swallowed must show as
   * collapsed too when it is expanded again, and the swallowed
   * fan-out's sub-agent tabs close with it.
   *
   * @param {Element} root The panel that just collapsed.
   */
  function collapseNestedRunParallel(root) {
    const nested = root.querySelectorAll('.tc-run-parallel');
    for (let i = 0; i < nested.length; i++) {
      const p = nested[i];
      if (!p.classList.contains('collapsed')) {
        p.classList.add('collapsed');
        p.classList.remove('user-pinned');
        collapsePreview(p);
      }
    }
    closeFanOutTabs([root].concat(Array.from(nested)));
  }

  // The shared page's sub-agent tabs.
  //
  // The export (buildShareableHtml in media/main.js) renders every
  // sub-agent's transcript into a hidden .share-subagent section and
  // stamps each run_parallel panel with the task ids of the
  // sub-agents it fanned out (data-rp-subagents). This block gives
  // the shared page its tabs on top of that static data: expanding
  // a fan-out panel opens its sub-agents' tabs, collapsing it
  // closes them, a tab closed by hand stays closed until its panel
  // is collapsed and expanded again, closing a tab takes its
  // descendants' tabs with it, and selecting a tab swaps the
  // transcript on screen (the root tab being the chat itself). The
  // tab strip reuses the chat page's own markup and classes
  // (#tab-bar / .chat-tab..., styled by the inlined main.css).

  // Ordered ids of the open sub-agent tabs (the root chat tab is
  // always open and lives outside this list).
  const openSubTabs = [];
  // The selected tab: a sub-agent task id, or null for the root tab.
  let activeSubTab = null;

  // The sub-agents' sections by task id.  The exported transcript is
  // static, so the page is searched for them once, not at every
  // lookup (a collapse looks up the section of each tab it closes and
  // of its parents).  Backwards, so that the first section of an id
  // stays.
  const subagentSections = Object.create(null);
  const exported = document.querySelectorAll('.share-subagent');
  for (let i = exported.length - 1; i >= 0; i--) {
    subagentSections[exported[i].getAttribute('data-task-id')] = exported[i];
  }
  // The orphan children (openOrphanChildTabs), in export order, and
  // their ids by parent task id.
  const orphans = document.querySelectorAll('.share-subagent[data-sub-orphan]');
  const orphansByParent = Object.create(null);
  for (let i = 0; i < orphans.length; i++) {
    const pid = orphans[i].getAttribute('data-parent-task-id');
    if (!orphansByParent[pid]) orphansByParent[pid] = [];
    orphansByParent[pid].push(orphans[i].getAttribute('data-task-id'));
  }

  /**
   * The section holding *taskId*'s exported transcript, or null.
   *
   * @param {string} taskId The sub-agent's task id.
   * @returns {Element|null} Its .share-subagent section.
   */
  function subagentSection(taskId) {
    return subagentSections[taskId] || null;
  }

  /**
   * The sub-agent task ids a fan-out panel was stamped with.
   *
   * @param {Element} panelEl A .tc-run-parallel panel.
   * @returns {Array<string>} The ids (possibly empty).
   */
  function panelSubagentIds(panelEl) {
    const raw = panelEl.getAttribute('data-rp-subagents') || '';
    return raw.split(/\s+/).filter(Boolean);
  }

  /**
   * The tab strip, created on first use: the chat page's own
   * #tab-bar > #tab-list markup inserted above #app (so the inlined
   * main.css styles it), holding the root chat tab.
   *
   * @returns {Element} The #tab-list element.
   */
  function ensureTabBar() {
    let list = document.getElementById('tab-list');
    if (list) return list;
    const bar = document.createElement('div');
    bar.id = 'tab-bar';
    list = document.createElement('div');
    list.id = 'tab-list';
    list.setAttribute('role', 'tablist');
    list.setAttribute('aria-label', 'Chat tabs');
    bar.appendChild(list);
    const app = document.getElementById('app');
    document.body.insertBefore(bar, app || document.body.firstChild);
    return list;
  }

  /**
   * Select the root chat tab (*taskId* null) or a sub-agent's tab:
   * swap which sections are on screen, repaint the strip, and put the
   * reader back at the top — the shared page's switchToTab.
   *
   * @param {string|null} taskId The tab to select.
   */
  function selectSubTab(taskId) {
    activeSubTab = taskId;
    const sections = document.querySelectorAll('.share-task');
    for (let i = 0; i < sections.length; i++) {
      const s = sections[i];
      // The [hidden] attribute is what the page CSS keys on.
      if (s.classList.contains('share-subagent')) {
        s.toggleAttribute('hidden', s.getAttribute('data-task-id') !== taskId);
      } else {
        s.toggleAttribute('hidden', taskId !== null);
      }
    }
    renderShareTabBar();
    window.scrollTo(0, 0);
  }

  /**
   * Rebuild the tab strip from the open-tab list, mirroring the
   * chat page's renderTabBar: the root chat tab first, then one
   * .chat-tab.subagent-tab per open sub-agent (done indicator, title,
   * close button), roving tabindex on the active tab. The bar only
   * shows when there is something beyond the root chat to switch to.
   * A focus inside the strip (Enter / Space on a tab or its close
   * button rebuilds it) moves to the active tab, the strip's one Tab
   * stop, so the arrow keys keep working instead of focus falling to
   * the body; a focus elsewhere is left alone.
   */
  function renderShareTabBar() {
    const list = ensureTabBar();
    const bar = list.parentElement;
    bar.style.display = openSubTabs.length > 0 ? '' : 'none';
    const refocus = list.contains(document.activeElement);
    list.innerHTML = '';
    const rootTitle = (document.title || '').trim() || 'Chat';

    function makeTab(taskId, title) {
      const el = document.createElement('div');
      el.className =
        'chat-tab' +
        (taskId === null ? '' : ' subagent-tab') +
        (taskId === activeSubTab ? ' active' : '');
      el.setAttribute('role', 'tab');
      el.setAttribute('tabindex', taskId === activeSubTab ? '0' : '-1');
      el.setAttribute(
        'aria-selected',
        taskId === activeSubTab ? 'true' : 'false',
      );
      el.setAttribute('aria-label', title);
      el.setAttribute('aria-controls', 'app');
      if (taskId !== null) {
        el.setAttribute('data-sub-tab-id', taskId);
        const dot = document.createElement('span');
        dot.className = 'subagent-indicator done status-tick';
        dot.title = 'Done';
        el.appendChild(dot);
      }
      const label = document.createElement('span');
      label.className = 'chat-tab-label';
      label.textContent = title;
      el.appendChild(label);
      if (taskId !== null) {
        const closeBtn = document.createElement('span');
        closeBtn.className = 'chat-tab-close';
        closeBtn.textContent = '\u00d7';
        closeBtn.setAttribute('role', 'button');
        closeBtn.setAttribute('tabindex', '0');
        closeBtn.setAttribute('aria-label', 'Close tab');
        el.appendChild(closeBtn);
      }
      list.appendChild(el);
    }

    makeTab(null, rootTitle.substring(0, 40));
    // Only a sub-agent with a section is opened (openSubagentTab).
    for (let i = 0; i < openSubTabs.length; i++) {
      const section = subagentSection(openSubTabs[i]);
      makeTab(
        openSubTabs[i],
        section.getAttribute('data-sub-title') || 'Sub-agent',
      );
    }
    const stop = refocus && list.querySelector('.chat-tab[tabindex="0"]');
    if (stop) stop.focus();
  }

  /**
   * Open the tab of sub-agent *taskId* (a no-op when it has no
   * exported section or is open already), then open the tabs of the
   * expanded fan-outs INSIDE its transcript.  The strip is not
   * rebuilt here: the caller does that once, after every tab it
   * opens (rebuilt per tab, the strip of a fan-out of thirty
   * sub-agents was built thirty times over, a tab longer each time).
   *
   * @param {string} taskId The sub-agent to open.
   */
  function openSubagentTab(taskId) {
    const section = subagentSection(taskId);
    if (!section || openSubTabs.indexOf(taskId) !== -1) return;
    openSubTabs.push(taskId);
    const nested = section.querySelectorAll(
      '.tc-run-parallel[data-rp-subagents]',
    );
    for (let i = 0; i < nested.length; i++) {
      if (!nested[i].classList.contains('collapsed')) openPanelTabs(nested[i]);
    }
    openOrphanChildTabs(taskId);
  }

  /**
   * Open a tab per sub-agent of an expanded fan-out panel that the
   * user has not closed by hand, and what opens with each
   * (openSubagentTab).  The caller rebuilds the strip.
   *
   * @param {Element} panelEl The expanded .tc-run-parallel panel.
   */
  function openPanelTabs(panelEl) {
    const ids = panelSubagentIds(panelEl);
    const closed = panelEl._shareClosedSubs || {};
    for (let i = 0; i < ids.length; i++) {
      if (!closed[ids[i]]) openSubagentTab(ids[i]);
    }
  }

  /**
   * Open the tabs of *taskId*'s orphan children — sub-agents no
   * fan-out panel claims (exported with `data-sub-orphan`; e.g. a
   * `run_agent` sub-task whose panel never learned its task id). The
   * static page has no panel entry to expand for them, so their tabs
   * ride along with their parent's transcript.
   *
   * @param {string} taskId The parent whose transcript just opened.
   */
  function openOrphanChildTabs(taskId) {
    const children = orphansByParent[taskId] || [];
    for (let i = 0; i < children.length; i++) openSubagentTab(children[i]);
  }

  /**
   * True when *taskId* is one of the sub-agents marked in *under* or
   * a descendant of one, walked over the sections'
   * data-parent-task-id chain.  Every sub-agent on the way is marked
   * with the answer: a chain is walked once, however many tabs hang
   * from it, and one that loops ends where it began.
   *
   * @param {string} taskId The candidate descendant.
   * @param {Object<string, boolean>} under By task id, whether a
   *     sub-agent is one of the ancestors looked for or a descendant
   *     of one: the ancestors (true) to begin with.
   * @returns {boolean} Whether the chain passes through an ancestor.
   */
  function isSubagentDescendant(taskId, under) {
    const chain = [];
    let cur = taskId;
    while (cur && under[cur] === undefined) {
      under[cur] = false;
      chain.push(cur);
      const section = subagentSection(cur);
      cur = section ? section.getAttribute('data-parent-task-id') : '';
    }
    const found = !!cur && under[cur];
    for (let i = 0; i < chain.length; i++) under[chain[i]] = found;
    return found;
  }

  /**
   * Close the tab of sub-agent *taskId*, as the user asked by its close
   * button, along with every open descendant's tab (closing a sub-agent
   * also closes the tabs of the fan-outs that sub-agent ran itself — the
   * chat page's rule).  The close is remembered on the owning panel, so
   * the sub-agent stays closed until the panel is collapsed and expanded
   * again (a collapsing panel closes its tabs through `dropSubagentTabs`
   * itself, see `closeFanOutTabs`).
   *
   * @param {string} taskId The sub-agent tab to close.
   */
  function closeSubagentTab(taskId) {
    // Which tab takes over when the SELECTED tab is closed: plain index
    // adjacency (whatever now sits where the tab was).
    const before = [null].concat(openSubTabs);
    const activeAt = before.indexOf(activeSubTab);
    const activeClosed = dropSubagentTabs([taskId]);
    const panels = document.querySelectorAll(
      '.tc-run-parallel[data-rp-subagents]',
    );
    for (let i = 0; i < panels.length; i++) {
      if (panelSubagentIds(panels[i]).indexOf(taskId) === -1) continue;
      if (!panels[i]._shareClosedSubs) panels[i]._shareClosedSubs = {};
      panels[i]._shareClosedSubs[taskId] = true;
    }
    if (activeClosed) {
      // dropSubagentTabs kept the open tabs in their order.
      const now = [null].concat(openSubTabs);
      selectSubTab(now[Math.min(activeAt, now.length - 1)]);
    } else {
      renderShareTabBar();
    }
  }

  /**
   * Take the tabs of the sub-agents *taskIds* and of their descendants
   * out of the open list, in one pass over it, and hide their
   * transcripts.  The strip is not rebuilt here: the caller does that
   * once.
   *
   * @param {Array<string>} taskIds The sub-agents whose tabs go.
   * @returns {boolean} Whether the selected tab was among them.
   */
  function dropSubagentTabs(taskIds) {
    const under = Object.create(null);
    for (let i = 0; i < taskIds.length; i++) under[taskIds[i]] = true;
    let activeClosed = false;
    let kept = 0;
    for (let i = 0; i < openSubTabs.length; i++) {
      const open = openSubTabs[i];
      if (!isSubagentDescendant(open, under)) {
        openSubTabs[kept++] = open;
        continue;
      }
      if (activeSubTab === open) activeClosed = true;
      const section = subagentSection(open);
      section.toggleAttribute('hidden', true);
      // The section's fan-outs fold, so reopening the tab never
      // resurrects grandchild tabs on its own.
      const panels = section.querySelectorAll(
        '.tc-run-parallel[data-rp-subagents]',
      );
      for (let j = 0; j < panels.length; j++) {
        panels[j].classList.add('collapsed');
        panels[j].classList.remove('user-pinned');
        collapsePreview(panels[j]);
        panels[j]._shareClosedSubs = {};
      }
    }
    openSubTabs.length = kept;
    return activeClosed;
  }

  /**
   * An expanded fan-out panel opens a tab per sub-agent the user has
   * not closed by hand; the strip is rebuilt once, if a tab opened.
   *
   * @param {Element} panelEl The .tc-run-parallel panel.
   */
  function expandFanOutTabs(panelEl) {
    const open = openSubTabs.length;
    openPanelTabs(panelEl);
    if (openSubTabs.length > open) renderShareTabBar();
  }

  /**
   * The collapsed fan-out *panels* take their sub-agents' tabs with
   * them, in one pass, and forgive every hand-close (so expanding
   * reopens them all).  The strip is rebuilt once, if a tab went; a
   * close of the selected tab returns to the root chat.
   *
   * @param {Array<Element>} panels The collapsed .tc-run-parallel panels.
   */
  function closeFanOutTabs(panels) {
    let ids = [];
    for (let i = 0; i < panels.length; i++) {
      ids = ids.concat(panelSubagentIds(panels[i]));
      panels[i]._shareClosedSubs = {};
    }
    const open = openSubTabs.length;
    if (dropSubagentTabs(ids)) selectSubTab(null);
    else if (openSubTabs.length < open) renderShareTabBar();
  }

  /**
   * Move focus between tabs with the arrow / Home / End keys — the
   * chat page's roving-tabindex pattern.
   *
   * @param {Element} fromEl The tab that has focus.
   * @param {string} key The pressed navigation key.
   */
  function moveShareTabFocus(fromEl, key) {
    const list = document.getElementById('tab-list');
    if (!list) return;
    const els = Array.prototype.slice.call(list.querySelectorAll('.chat-tab'));
    const at = els.indexOf(fromEl);
    if (at === -1) return;
    let to = at;
    if (key === 'ArrowLeft') to = at > 0 ? at - 1 : els.length - 1;
    else if (key === 'ArrowRight') to = at < els.length - 1 ? at + 1 : 0;
    else if (key === 'Home') to = 0;
    else if (key === 'End') to = els.length - 1;
    if (!els[to]) return;
    // Roving tabindex, exactly like the chat page's moveTabFocus: the
    // freshly focused tab becomes the tablist's one Tab stop.
    for (let i = 0; i < els.length; i++) {
      els[i].setAttribute('tabindex', i === to ? '0' : '-1');
    }
    els[to].focus();
  }

  /**
   * Activate the tab element *tabEl* (the root tab has no
   * data-sub-tab-id).
   *
   * @param {Element} tabEl The clicked or activated .chat-tab.
   */
  function activateShareTab(tabEl) {
    selectSubTab(tabEl.getAttribute('data-sub-tab-id'));
  }

  /**
   * Close, as the user, the sub-agent tab whose close button is
   * *closeEl* (the root tab has none).
   *
   * @param {Element} closeEl The clicked or activated .chat-tab-close.
   */
  function closeTabOfButton(closeEl) {
    const tabEl = closeEl.closest('.chat-tab');
    const id = tabEl && tabEl.getAttribute('data-sub-tab-id');
    if (id) closeSubagentTab(id);
  }

  document.addEventListener('keydown', e => {
    const target = e.target;
    if (!target || typeof target.closest !== 'function') return;
    const activates = e.key === 'Enter' || e.key === ' ';
    // A focused panel header (role=button in the export) acts on Enter /
    // Space like a click, as the chat page's onDisclosureHeaderKey; a
    // control inside the header keeps its own keys.
    if (activates && target.classList.contains('collapse-header')) {
      e.preventDefault();
      target.click();
      return;
    }
    const closeEl = target.closest('.chat-tab-close');
    if (closeEl && activates) {
      e.preventDefault();
      e.stopPropagation();
      closeTabOfButton(closeEl);
      return;
    }
    const tabEl = target.closest('.chat-tab');
    if (!tabEl) return;
    if (activates) {
      e.preventDefault();
      activateShareTab(tabEl);
    } else if (
      e.key === 'ArrowLeft' ||
      e.key === 'ArrowRight' ||
      e.key === 'Home' ||
      e.key === 'End'
    ) {
      e.preventDefault();
      moveShareTabFocus(tabEl, e.key);
    }
  });

  // The exported page may hold fan-out panels the user left expanded:
  // their sub-agent tabs open on load (a collapsed panel's stay
  // shut). A chat task's orphan children (sub-agents no fan-out
  // panel claims in the export) open alongside, there being no panel
  // entry to expand for them here.
  (function initShareSubagentTabs() {
    const roots = document.querySelectorAll(
      '.share-task:not(.share-subagent) .tc-run-parallel[data-rp-subagents]',
    );
    for (let i = 0; i < roots.length; i++) {
      if (!roots[i].classList.contains('collapsed')) openPanelTabs(roots[i]);
    }
    for (let i = 0; i < orphans.length; i++) {
      const pid = orphans[i].getAttribute('data-parent-task-id');
      if (subagentSection(pid)) continue; // opens with its parent's tab
      openSubagentTab(orphans[i].getAttribute('data-task-id'));
    }
    if (openSubTabs.length > 0) renderShareTabBar();
  })();

  // Light / dark mode for the shared page.  The page ships dark (the
  // inlined :root palette); the floating #share-theme-btn switches the
  // whole document to the light palette by toggling the
  // `light-theme` class on <html> (which the inlined
  // `html.light-theme` variable overrides key off) and flips the
  // active highlight.js theme through the two inlined style elements'
  // media attributes.  The choice persists in localStorage.
  const SHARE_THEME_KEY = 'kissShareTheme';

  const THEME_SUN_SVG =
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" ' +
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" ' +
    'stroke-linejoin="round" aria-hidden="true">' +
    '<circle cx="12" cy="12" r="5"/>' +
    '<line x1="12" y1="1" x2="12" y2="3"/>' +
    '<line x1="12" y1="21" x2="12" y2="23"/>' +
    '<line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/>' +
    '<line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/>' +
    '<line x1="1" y1="12" x2="3" y2="12"/>' +
    '<line x1="21" y1="12" x2="23" y2="12"/>' +
    '<line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/>' +
    '<line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>';

  const THEME_MOON_SVG =
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" ' +
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" ' +
    'stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';

  /**
   * Apply *theme* ('light' or 'dark') to the shared page: toggle the
   * root element's `light-theme` class, enable the matching inlined
   * highlight.js stylesheet, and repaint the toggle button (which
   * shows the theme it switches TO: a sun in dark mode, a moon in
   * light mode).
   *
   * @param {string} theme 'light' or 'dark'.
   */
  function applyShareTheme(theme) {
    const light = theme === 'light';
    document.documentElement.classList.toggle('light-theme', light);
    const darkStyle = document.getElementById('hljs-style-dark');
    const lightStyle = document.getElementById('hljs-style-light');
    if (darkStyle) darkStyle.setAttribute('media', light ? 'not all' : 'all');
    if (lightStyle) lightStyle.setAttribute('media', light ? 'all' : 'not all');
    const btn = document.getElementById('share-theme-btn');
    if (btn) {
      btn.innerHTML = light ? THEME_MOON_SVG : THEME_SUN_SVG;
      const label = light ? 'Switch to dark mode' : 'Switch to light mode';
      btn.title = label;
      btn.setAttribute('aria-label', label);
    }
  }

  (function initShareTheme() {
    let saved = 'dark';
    try {
      if (localStorage.getItem(SHARE_THEME_KEY) === 'light') saved = 'light';
    } catch (_e) {
      /* file:// or private browsing: default to dark */
    }
    applyShareTheme(saved);
    const btn = document.getElementById('share-theme-btn');
    if (!btn) return;
    btn.addEventListener('click', () => {
      const next = document.documentElement.classList.contains('light-theme')
        ? 'dark'
        : 'light';
      try {
        localStorage.setItem(SHARE_THEME_KEY, next);
      } catch (_e) {
        /* the theme simply won't persist */
      }
      applyShareTheme(next);
    });
  })();

  document.addEventListener('click', e => {
    const target = e.target;
    if (!target || typeof target.closest !== 'function') return;

    const closeEl = target.closest('.chat-tab-close');
    if (closeEl) {
      e.stopPropagation();
      closeTabOfButton(closeEl);
      return;
    }
    const tabEl = target.closest('.chat-tab');
    if (tabEl) {
      activateShareTab(tabEl);
      return;
    }

    // Tool-result images: the chat page installs a per-element
    // click-to-zoom listener (appendResultImages in main.js), which
    // outerHTML serialization cannot carry over — re-wire it here.
    const trImg = target.closest('.tr-img');
    if (trImg) {
      e.stopPropagation();
      trImg.classList.toggle('tr-img-full');
      return;
    }

    const header = target.closest('.collapse-header');
    if (!header) return;
    const panelEl = header.closest('.collapsible');
    if (!panelEl) return;
    e.stopPropagation();
    panelEl.classList.toggle('collapsed');
    if (panelEl.classList.contains('collapsed')) {
      panelEl.classList.remove('user-pinned');
    } else {
      panelEl.classList.add('user-pinned');
    }
    collapsePreview(panelEl);
    // A fan-out panel's sub-agent tabs follow its collapsed state.
    if (panelEl.classList.contains('collapsed')) {
      collapseNestedRunParallel(panelEl);
    } else if (panelEl.classList.contains('tc-run-parallel')) {
      expandFanOutTabs(panelEl);
    }
  });
})();

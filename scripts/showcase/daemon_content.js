// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Fake-daemon answers of the showcase's content area: the Explorer and
// Source Control sections, the file tabs, the Browser tab and the
// Terminal tab.
//
// What the storyboard (and the other areas) reach through window.__daemon:
//
//   files                     every file of the made-up machine: absolute
//                             path -> its text, or {mime, base64} for a
//                             picture or a PDF.  Any area may add its own.
//   content.viewport          {width, height, scale} that the Browser tab
//                             on screen reported last, or null.
//   content.setBrowserFrames  take the JPEGs of
//                             data_content.render_browser_frames and paint
//                             them into the open Browser tabs.
//   content.showPage          open a Browser tab on the page an agent
//   content.streamFrame       shows, paint the page's next picture into
//   content.takeInputs        it, hand over what its viewer did on the
//   content.hidePage          picture since the last call, and close it
//                             (remote_browser.py holds the page).
//   content.terminalTab       tab id of the Terminal tab opened last: the
//                             tab_id of the terminalData events that play
//                             data.content.terminal.chunks.
(function () {
  'use strict';
  const daemon = window.__daemon;
  const data = daemon.data.content;
  const git = data.git;
  const files = (daemon.files = daemon.files || {});
  Object.assign(files, data.files);
  const folders = new Set(data.folders);
  const browser = data.browser;
  const browserTabs = new Map();
  let browserCount = 0;
  // The tab of the page an agent shows ('' when none), and what its viewer
  // did on the picture: the event of each browserInput command, in order.
  let shown = '';
  const inputs = [];
  const content = {viewport: null, terminalTab: '', setBrowserFrames: setBrowserFrames,
    showPage: showPage, streamFrame: streamFrame, takeInputs: takeInputs, hidePage: hidePage};
  daemon.content = content;

  // ---- the file system ---------------------------------------------------

  // web_server.py: _resolve_tab_file ("~", then relative to the work dir).
  function resolve(raw, workDir) {
    let path = raw;
    if (path === '~' || path.startsWith('~/')) path = data.home + path.slice(1);
    else if (!path.startsWith('/')) path = (workDir || data.root) + '/' + path;
    const parts = [];
    for (const part of path.split('/')) {
      if (part === '..') parts.pop();
      else if (part && part !== '.') parts.push(part);
    }
    return '/' + parts.join('/');
  }
  function baseName(path) {
    return path.replace(/\/+$/, '').split('/').pop();
  }
  function isUnder(path, folder) {
    return path.startsWith(folder === '/' ? '/' : folder + '/');
  }
  function isFolder(path) {
    if (path === '/' || folders.has(path)) return true;
    return Object.keys(files).concat(Array.from(folders)).some(function (other) {
      return isUnder(other, path);
    });
  }
  function exists(path) {
    return Object.hasOwn(files, path) || isFolder(path);
  }
  function byName(a, b) {
    const x = a.name.toLowerCase();
    const y = b.name.toLowerCase();
    if (x !== y) return x < y ? -1 : 1;
    return a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
  }
  // explorer.py: list_directory (folders first, each group by name; the
  // files of the showcase carry no times, so a time order is the name order).
  function entries(folder, sort) {
    const prefix = folder === '/' ? '/' : folder + '/';
    const kinds = new Map();
    function note(path, isDir) {
      if (!path.startsWith(prefix)) return;
      const rest = path.slice(prefix.length).split('/');
      kinds.set(rest[0], rest.length > 1 || isDir || kinds.get(rest[0]) === true);
    }
    for (const path of Object.keys(files)) note(path, false);
    for (const path of folders) note(path, true);
    const listed = Array.from(kinds, function (kind) {
      return {name: kind[0], path: prefix + kind[0], isDir: kind[1]};
    });
    const groups = [true, false].map(function (isDir) {
      const group = listed.filter(entry => entry.isDir === isDir).sort(byName);
      return sort.endsWith('-desc') ? group.reverse() : group;
    });
    return groups[0].concat(groups[1]);
  }
  function routed(event, command) {
    if (command.machine) event.machine = command.machine;
    return event;
  }

  // web_server.py: _handle_list_dir; main.js: handleDirListing,
  // handleFolderPickerListing, handleWorkDirListing.
  function listDir(command) {
    const workDir = command.workDir || data.root;
    const raw = command.path || workDir;
    const reply = routed({type: 'dirListing', path: raw, root: workDir,
      tabId: command.tabId || '', token: command.token || ''}, command);
    const path = resolve(raw, workDir);
    if (!isFolder(path)) {
      reply.error = 'Directory not found: ' + raw;
      return reply;
    }
    reply.path = path;
    reply.entries = entries(path, command.sort || '');
    reply.truncated = false;
    return reply;
  }

  // web_server.py: _handle_open_file; main.js: handleFileContent.
  function openFile(command) {
    if (!command.path) return null;
    const reply = routed({type: 'fileContent', path: command.path,
      name: baseName(command.path), tabId: command.tabId || ''}, command);
    if (command.token) reply.token = command.token;
    if (Number.isInteger(command.line) && command.line > 0) reply.line = command.line;
    if (command.background === true) reply.background = true;
    const path = resolve(command.path, command.workDir);
    const file = files[path];
    if (file === undefined) {
      reply.error = 'File not found: ' + command.path;
      return reply;
    }
    reply.path = path;
    reply.name = baseName(path);
    if (typeof file === 'string') {
      reply.content = file;
      reply.version = 'showcase-0';
    } else {
      reply.binary = true;
      reply.mime = file.mime;
      reply.size = atob(file.base64).length;
      reply.base64 = file.base64;
    }
    return reply;
  }

  // web_server.py: _handle_check_paths; main.js: handlePathsExist.
  function checkPaths(command) {
    const results = {};
    for (const raw of command.paths || []) {
      if (typeof raw === 'string' && raw) results[raw] = exists(resolve(raw, command.workDir));
    }
    return routed({type: 'pathsExist', results: results, workDir: command.workDir || '',
      tabId: command.tabId || ''}, command);
  }

  // ---- Source Control ----------------------------------------------------

  // web_server.py: _git_reply; explorer.py: repo_root.
  function gitReply(type, command, fields) {
    const workDir = command.workDir || data.root;
    const reply = routed(Object.assign({type: type, workDir: workDir,
      tabId: command.tabId || '', token: command.token || ''}, fields), command);
    const inRepo = workDir === git.repo || isUnder(workDir, git.repo);
    if (!inRepo) reply.error = 'Not a git repository: ' + workDir;
    return reply;
  }
  function worktrees() {
    return [Object.assign({}, git.worktree, {changes: git.changes})];
  }
  function commitOf(sha) {
    return git.commits.find(commit => commit.sha.startsWith(sha));
  }

  // explorer.py: git_status; main.js: handleGitStatus.
  function gitStatus(command) {
    const reply = gitReply('gitStatus', command, {taskWorktree: ''});
    if (reply.error) return reply;
    return Object.assign(reply, {repo: git.repo, branch: git.branch, changes: git.changes,
      worktrees: worktrees()});
  }
  // explorer.py: git_log; main.js: handleGitLog.
  function gitLog(command) {
    const reply = gitReply('gitLog', command, {});
    if (reply.error) return reply;
    const limit = Number.isInteger(command.limit) && command.limit > 0 ? command.limit : 50;
    return Object.assign(reply, {repo: git.repo, head: git.head,
      commits: git.commits.slice(0, limit), worktrees: worktrees()});
  }
  // explorer.py: git_file_diff; main.js: handleGitShow.  Only the mode
  // "diff" is answered: both sides of one file's change in a commit.
  // The working tree is clean: only commits have something to show.
  function gitShowResult(sha, path, base, mode) {
    if (base) return {error: 'Unknown revision: ' + base};
    if (mode !== 'diff') return {error: 'Unknown mode: ' + mode};
    const commit = sha ? commitOf(sha) : null;
    if (!commit) return {error: 'Unknown commit: ' + sha};
    const sides = git.diffs[commit.sha][path];
    if (!sides) return {error: 'No ' + path + ' in commit ' + sha.slice(0, 8)};
    return Object.assign({repo: git.repo, sha: sha, parent: commit.parents[0] || '',
      path: path, originalPath: path, truncated: false}, sides);
  }
  function gitShow(command) {
    const fields = {sha: command.sha || '', path: command.path || '', base: command.base || '',
      mode: command.mode || ''};
    const reply = gitReply('gitShow', command, fields);
    if (reply.error) return reply;
    return Object.assign(reply, gitShowResult(fields.sha, fields.path, fields.base, fields.mode));
  }

  // ---- the Browser tab ---------------------------------------------------

  // browser_tab.py: normalize_url (a search for words is not played).
  function browserUrl(text) {
    const typed = text.trim();
    if (!typed) return browser.pages[browser.home].url;
    if (/^[a-z][a-z0-9+.-]*:/i.test(typed) && !/^localhost:/i.test(typed)) return typed;
    return (/^(localhost|[\d.]+)(:\d+)?(\/|$)/i.test(typed) ? 'http://' : 'https://') + typed;
  }
  function pageNamed(url) {
    return Object.keys(browser.pages).find(name => browser.pages[name].url === url);
  }
  // remote_views.py: namespaced, split_tab_id, _stamped.  A page of a
  // registered machine's browser has the tab id browser__N@machine here,
  // and every event of it names the machine (main.js: openBrowserTab
  // labels the tab with it).
  function stamped(event) {
    const at = event.tab_id.lastIndexOf('@');
    if (at >= 0) event.machine = event.tab_id.slice(at + 1);
    return event;
  }
  // browser_tab.py: the browserState event; main.js: applyBrowserState.
  function browserState(tab) {
    const page = browser.pages[tab.history[tab.index]];
    return stamped({type: 'browserState', tab_id: tab.id, url: page.url, title: page.title,
      canGoBack: tab.index > 0, canGoForward: tab.index < tab.history.length - 1});
  }
  // browser_tab.py: the browserFrame event; browserTab.js: view.frame.
  function frameEvent(tab, picture) {
    return stamped({type: 'browserFrame', tab_id: tab.id, data: picture,
      width: tab.viewport.width, height: tab.viewport.height});
  }
  // No frame until the storyboard has stored the pictures; a page an agent
  // shows has no stored picture.
  function browserFrame(tab) {
    const picture = browser.frames[tab.history[tab.index]];
    if (!picture || !tab.viewport) return [];
    return [frameEvent(tab, picture)];
  }
  function setBrowserFrames(frames) {
    browser.frames = frames;
    for (const tab of browserTabs.values()) browserFrame(tab).forEach(daemon.emit);
  }
  // browser_tab.py: _open, _open_event; main.js: openBrowserTab.  The
  // page is one of the browser of `machine`, a registered machine, or of
  // the daemon's own ('').
  function openTab(name, machine) {
    browserCount += 1;
    const tab = {id: 'browser__' + browserCount + (machine ? '@' + machine : ''),
      history: [name], index: 0, viewport: null};
    browserTabs.set(tab.id, tab);
    const announcement = stamped({type: 'openBrowserTab', tab_id: tab.id,
      url: 'about:blank', title: '', browser: browser.name, isDefaultBrowser: true, note: '',
      focus: true, popup: false, canGoBack: false, canGoForward: false});
    return [announcement, browserState(tab)];
  }
  // The Browser app of a chat bound to a registered machine opens the page
  // in that machine's browser: its command names the machine.
  function browserOpen(command) {
    const name = pageNamed(browserUrl(command.url || ''));
    if (!name) return {type: 'browserError', tab_id: '', text: 'Cannot open ' + command.url};
    const events = openTab(name, command.machine || '');
    if (command.openId) events[0].openId = command.openId;
    return events;
  }
  // browser_tab.py: set_viewport; browserTab.js: reportViewport.
  function browserViewport(command) {
    const tab = browserTabs.get(command.tab_id);
    if (!tab || !command.visible) return null;
    tab.viewport = {width: command.width, height: command.height, scale: command.scale};
    content.viewport = tab.viewport;
    return browserFrame(tab);
  }
  function browserClose(command) {
    browserTabs.delete(command.tab_id);
  }

  // ---- the page an agent shows -------------------------------------------
  //
  // An agent that needs the user on its web page shows it (web_use_tool.py:
  // show_browser): the page opens as a Browser tab that every surface
  // switches to.  The page is a real one, held by remote_browser.py: it
  // sends the tab the page's pictures and does on the page what the tab's
  // viewer did on the picture.

  // The tab of data.browser.pages[name] opens by itself; the viewport of
  // content.viewport is this tab's once it has reported one.  The agent of
  // a task that runs on a registered machine shows a page of the browser of
  // that `machine` ('' for the daemon's own).
  function showPage(name, machine) {
    const events = openTab(name, machine);
    shown = events[0].tab_id;
    content.viewport = null;
    events.forEach(daemon.emit);
  }
  // browser_tab.py: a screencast frame of the page.
  function streamFrame(picture) {
    daemon.emit(frameEvent(browserTabs.get(shown), picture));
  }
  // browser_tab.py: _input.
  function browserInput(command) {
    if (command.tab_id === shown) inputs.push(command.event);
  }
  function takeInputs() {
    return inputs.splice(0);
  }
  // web_use_tool.py: show_browser(visible=False); browser_tab.py: the
  // closeBrowserTab event; main.js: its case of handleEvent.
  function hidePage() {
    browserTabs.delete(shown);
    daemon.emit(stamped({type: 'closeBrowserTab', tab_id: shown}));
    shown = '';
  }

  // ---- the Terminal tab --------------------------------------------------

  // terminal_tab.py: open, _emit_opened; terminalTab.js: view.opened.
  // The shell prints its first prompt; the storyboard plays the rest.
  function terminalOpen(command) {
    content.terminalTab = command.tab_id;
    return [{type: 'terminalOpened', tab_id: command.tab_id, attached: false},
      {type: 'terminalData', tab_id: command.tab_id, data: data.terminal.prompt}];
  }
  // The daemon counts the frames a page has not acknowledged; here nothing does.
  function unanswered() {}

  const handlers = {listDir, openFile, checkPaths, gitStatus, gitLog, gitShow,
    browserOpen, browserViewport, browserClose, browserInput,
    browserFrameAck: unanswered, terminalOpen};
  for (const name of Object.keys(handlers)) daemon.on(name, handlers[name]);
})();

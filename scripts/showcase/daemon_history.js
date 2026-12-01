// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Fake-daemon answers of the showcase's history area: the Chats panel
// (getHistory), the projects (getProjects) and the tags of a task
// (getTaskTags).
//
// The state is window.__daemon.data.history, as data_history.py builds
// it: `rows` (one per task: the per-task fields of a `history`
// session), `chats` (per chat id: title, summary, is_favorite,
// is_pinned, project) and `projects`.  daemon_run.js changes it in
// place (the row and the chat of the task it runs), so every later
// answer shows them.
(function () {
  'use strict';
  const daemon = window.__daemon;
  const data = daemon.data.history;

  // machines.py: LOCAL_MACHINE, HISTORY_PAGE and HISTORY_MAX_PAGE;
  // projects.py: HISTORY_PROJECT_PAGE.
  const LOCAL_MACHINE = '__local__';
  const HISTORY_PAGE = 50;
  const HISTORY_MAX_PAGE = 500;
  const HISTORY_PROJECT_PAGE = 200;

  /** The row of task *taskId*, if there is one. */
  function rowOfTask(taskId) {
    for (const row of data.rows) {
      if (row.task_id === String(taskId)) return row;
    }
    return undefined;
  }

  /** The rows of chat *chatId*. */
  function rowsOfChat(chatId) {
    const rows = [];
    for (const row of data.rows) {
      if (row.id === chatId) rows.push(row);
    }
    return rows;
  }

  /** Whether one of *rows* is the row of a running task. */
  function anyRunning(rows) {
    for (const row of rows) {
      if (row.is_running) return true;
    }
    return false;
  }

  /**
   * *row* as a `history` session: the task's own fields and those of
   * its chat, which the daemon stamps on every row of the chat
   * (server.py: _get_history, after its loop over the entries).
   */
  function session(row) {
    const chat = data.chats[row.id];
    const rows = rowsOfChat(row.id);
    let first = row;
    let last = row;
    for (const other of rows) {
      if (other.startTs < first.startTs) first = other;
      if (other.startTs > last.startTs) last = other;
    }
    return Object.assign({}, row, {
      chat_running: anyRunning(rows),
      chat_first_task: first.title,
      chat_summary: chat.title || chat.summary,
      chat_last_launched: last.startTs,
      chat_last_finished: last.endTs,
      chat_is_favorite: chat.is_favorite,
      chat_is_pinned: chat.is_pinned,
    });
  }

  /** When *row*'s task ended, or was launched while it runs: epoch seconds. */
  function doneAt(row) {
    return row.endTs > 0 ? row.endTs / 1000 : row.timestamp;
  }

  /** The place of session *s* in the list: 2 running, 1 pinned, 0 the rest. */
  function rank(s) {
    if (s.is_running) return 2;
    return s.is_pinned || s.chat_is_pinned ? 1 : 0;
  }

  /**
   * The list's order (machines.py: _history_order): the running tasks,
   * then the pinned rows, then the rest, each newest completion first.
   */
  function historyOrder(a, b) {
    return rank(b) - rank(a) || doneAt(b) - doneAt(a);
  }

  /**
   * Whether *row* ran on a machine *command* asks about (server.py:
   * _get_history): this daemon's rows alone for the local machine, a
   * working directory or a project; one registered machine's rows for
   * its name; otherwise all of them.
   */
  function inScope(row, command) {
    const machine = command.machine || '';
    if (machine === LOCAL_MACHINE || command.workDir || command.project) {
      return !row.machine;
    }
    return !machine || row.machine === machine;
  }

  /**
   * Whether *row* passes the filters of *command* (persistence.py:
   * _load_history): the query is a case-insensitive part of the task
   * text, the tag one of the row's tags, the directory the one the
   * task ran in, the project the one its chat is in.
   */
  function matches(row, command) {
    const query = String(command.query || '').toLowerCase();
    if (query && !row.title.toLowerCase().includes(query)) return false;
    if (command.tag && !row.tags.split(',').includes(command.tag)) return false;
    if (command.workDir && row.work_dir !== command.workDir) return false;
    return !command.project || data.chats[row.id].project === command.project;
  }

  /**
   * getHistory -> `history` (server.py: _get_history; main.js: case
   * 'history', renderHistory and, for a reply that names a `project`,
   * noteHistoryProjectPage).  The reply echoes `offset`, `generation`
   * and `project`, and names the page size it granted as `limit`: a
   * page of fewer rows is the last.  `dateRange` spans every task of
   * the machines asked about, whatever the filters.
   */
  function history(command) {
    const offset = command.offset || 0;
    const pageSize = command.project
      ? command.limit || HISTORY_PROJECT_PAGE
      : Math.min(command.limit || HISTORY_PAGE, HISTORY_MAX_PAGE);
    const sessions = [];
    const range = {min: null, max: null};
    for (const row of data.rows) {
      if (!inScope(row, command)) continue;
      const done = doneAt(row);
      if (range.min === null || done < range.min) range.min = done;
      if (range.max === null || done > range.max) range.max = done;
      if (matches(row, command)) sessions.push(session(row));
    }
    sessions.sort(historyOrder);
    const event = {
      type: 'history',
      sessions: sessions.slice(offset, offset + pageSize),
      offset: offset,
      limit: pageSize,
      generation: command.generation || 0,
      dateRange: range,
      machines: data.machines,
      machineLabels: data.machineLabels,
      localMachine: data.localMachine,
    };
    if (command.project) event.project = command.project;
    if (offset === 0) event.workDirs = data.workDirs;
    return event;
  }

  /**
   * getProjects -> `projects` with `chatProjects` (commands.py:
   * _cmd_get_projects; projects.py: projects_event; main.js:
   * handleProjectsEvent): every project, oldest first, and the project
   * of each chat that is in one.
   */
  function getProjects() {
    const event = {type: 'projects', projects: data.projects, chatProjects: {}};
    for (const chatId of Object.keys(data.chats)) {
      const project = data.chats[chatId].project;
      if (project) event.chatProjects[chatId] = project;
    }
    return event;
  }

  /**
   * The `taskTags` event of task *taskId* (commands.py: _task_tags_event;
   * main.js: showTaskTags): the tags of its row, every tag there is,
   * and whether the tags can be edited (the task is over and has
   * some).  A row of a registered machine is answered stamped with the
   * `machine` the command named, which the page checks.
   */
  function taskTagsEvent(command) {
    const row = rowOfTask(command.taskId);
    const tags = row && row.tags ? row.tags.split(',') : [];
    const event = {
      type: 'taskTags',
      taskId: String(command.taskId || ''),
      tags: tags,
      allTags: data.allTags,
      editable: tags.length > 0 && !row.is_running,
    };
    if (command.machine) event.machine = command.machine;
    return event;
  }

  daemon.on('getHistory', history);
  daemon.on('getProjects', getProjects);
  daemon.on('getTaskTags', taskTagsEvent);
})();

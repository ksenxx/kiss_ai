// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Fake-daemon answers of the showcase's run area: a task from submit to
// result with its sub-agent tabs and its question, Task Progress, and the
// stored chats the Chats sidebar opens.
//
// The task a `submit` starts is a script (data_run.py: live.steps).  The
// daemon does not play it by itself; the storyboard does, at its pace:
//
//   window.__daemon.run.play(index)     emit one step; false when it does
//                                       not apply (played, ended)
//   window.__daemon.run.last(phase)     index of a phase's last step
//   window.__daemon.run.position()      index of the last step played,
//                                       -1 before the first
//
// A stored task that waits for an answer goes on once it has one, in the
// steps of data.sequels[taskId] (data_run.py: _sequel), which the
// storyboard plays as well:
//
//   window.__daemon.run.sequel(taskId, index)   emit one of those steps
(function () {
  'use strict';
  const daemon = window.__daemon;
  const data = daemon.data.run;
  // The script of the task a submit plays: the offsite's, or the one
  // data.scripts holds for the submitted text.
  let live = data.live;
  const stored = data.stored;
  let steps = live.steps;
  Object.assign(daemon.files, data.files);
  for (const script of Object.values(data.scripts)) Object.assign(daemon.files, script.files);

  // The submitted task: its tab, when it and each sub-agent started, the
  // steps played, the events sent to each sub-agent's tab, and the Task
  // Progress report written last with its time.  null until a submit.
  let run = null;

  // main.js: subagentTabIdFor.
  function subagentTab(taskId) {
    return run.tabId + '__sub_' + taskId;
  }

  // The tab registry is the composer area's (daemon_composer.js); a run or
  // a replay binds the tab's entry to its chat and its folder
  // (tab_registry.py; main.js: reconcileTabs).
  function bindTab(tabId, chatId, title, taskId, workDir) {
    const entry = daemon.chatTabs.get(tabId);
    if (!entry) return [];
    Object.assign(entry, {chatId: chatId, title: title, taskId: String(taskId),
      workDir: workDir});
    return [daemon.tabsState()];
  }

  // The registered machine each tab is bound to, by tab id.  The tab a
  // chat of a registered machine is opened in, or a task is sent to one
  // from, is bound to that machine, and a chat of this one opened there
  // later takes the binding away; the page is told of either change
  // (remote_tabs.py: BINDING_COMMANDS, _tell_machine; main.js:
  // setTabBoundMachine).
  const boundMachines = {};
  function bindMachine(tabId, machine) {
    if ((boundMachines[tabId] || '') === machine) return [];
    boundMachines[tabId] = machine;
    return [{type: 'tabMachine', tabId: tabId, machine: machine}];
  }

  // The task's row in the store of the Chats sidebar (daemon_history.js),
  // there from the task's first start on.
  function listing() {
    const rows = daemon.data.history.rows;
    let row = rows.find(function (other) { return other.task_id === String(live.taskId); });
    if (!row) rows.push((row = {}));
    return row;
  }

  // The row takes `fields` and every page reads its history anew, as
  // after each change of a task's state (task_runner.py: _run_task;
  // main.js: the tasks_updated case of handleEvent).
  function list(fields) {
    Object.assign(listing(), fields);
    daemon.emit({type: 'tasks_updated'});
  }

  // commands.py: _cmd_run; task_runner.py: _run_task, _move_chat_to_project
  // (the chat joins the project the header named); main.js: handleEvent
  // (the setTaskText, clear, status and chatProject cases).  A task sent to
  // a registered machine has its tab bound there before its first frame
  // (remote_tabs.py: _bind announces the binding, then the submit is forwarded).
  function submit(command) {
    const now = Date.now();
    const ids = command.promptId ? [command.promptId] : [];
    live = data.scripts[command.prompt.trim()] || data.live;
    steps = live.steps;
    run = {
      tabId: command.tabId, task: command.prompt, starts: {}, played: {}, at: -1, ended: false,
      sent: {}, answer: '', update: null,
    };
    run.starts[live.taskId] = now;
    const events = bindMachine(run.tabId, command.machine || '').concat(
      [
        {type: 'status', running: true, tabId: run.tabId},
        {type: 'setTaskText', text: command.prompt, tabId: run.tabId, promptIds: ids},
        {type: 'clear', chat_id: live.chatId, tabId: run.tabId, workDir: live.workDir,
          promptIds: ids},
        {type: 'status', running: true, tabId: run.tabId, startTs: now},
      ],
      bindTab(run.tabId, live.chatId, command.prompt, live.taskId, live.workDir),
    );
    if (command.projectId) {
      events.push({type: 'chatProject', chatId: live.chatId, projectId: command.projectId,
        tabId: ''});
    }
    daemon.data.history.chats[live.chatId] = Object.assign({}, live.listing.chat,
      {project: command.projectId || ''});
    Object.assign(listing(), live.listing.row, {timestamp: now / 1000, startTs: now});
    events.push({type: 'tasks_updated'});
    return events;
  }

  // One event of the script as the printer broadcasts it: for its tab,
  // at this moment (json_printer.py: broadcast, stamp_event_ts; main.js:
  // handleEvent, processOutputEvent, handleOutputEvent).
  function stamped(template, tabId, taskId, now) {
    const event = JSON.parse(
      JSON.stringify(template)
        .replace(/"@start"/g, String(run.starts[taskId]))
        .replace(/"@now"/g, String(now))
        .replace(/"@tab"/g, JSON.stringify(tabId)),
    );
    if (event.tabId === undefined) event.tabId = tabId;
    event.ts = now;
    return event;
  }

  function play(index) {
    const step = steps[index];
    if (!run || run.ended || !step || run.played[index]) return false;
    run.played[index] = true;
    run.at = Math.max(run.at, index);
    const main = step.tab === 'main';
    const taskId = main ? String(live.taskId) : step.tab;
    const tabId = main ? run.tabId : subagentTab(taskId);
    const now = Date.now();
    const sent = run.sent[taskId] || (run.sent[taskId] = []);
    for (const template of step.events) {
      const event = stamped(template, tabId, taskId, now);
      if (event.type === 'new_tab') run.starts[event.task_id] = now;
      if (event.tool_name === 'ask_user_question') event.content = run.answer || live.answer;
      if (event.taskId !== undefined) sent.push(event);
      daemon.emit(event);
      // The binding of a sub-agent's tab ends with the sub-agent
      // (remote_tabs.py: the done frame, then _tell_machine(tab, '')).
      if (event.type === 'subagentDone') bindMachine(event.tab_id, '').forEach(daemon.emit);
    }
    if (step.phase === 'question') list({awaiting_answer: true});
    if (step.phase === 'answer') list({awaiting_answer: false});
    if (step.phase === 'done') {
      run.ended = true;
      list(Object.assign({endTs: now}, live.listing.ended));
    }
    return true;
  }

  function phases() {
    return steps.map(function (step) { return step.phase; });
  }

  // commands.py: _cmd_user_answer, _deliver_user_answer; main.js: the
  // askUserDone case of handleEvent.
  function userAnswer(command) {
    if (run && !run.ended && command.tabId === run.tabId && run.played[first('question')]) {
      run.answer = command.answer;
      play(first('answer'));
      return [];
    }
    return {type: 'askUserDone', tabId: command.tabId};
  }

  // When the next Task Progress report is due, on the film's own schedule
  // (data_run.py: FIRST_UPDATE_S after the start, then every UPDATE_INTERVAL_S).
  function updateDue() {
    return run.update ? run.update.at + live.updateIntervalS * 1000
      : run.starts[live.taskId] + live.firstUpdateS * 1000;
  }
  // web_server.py: _handle_get_task_update; task_update.py:
  // TaskUpdate.payload; main.js: renderTaskUpdateEvent, renderTaskUpdate.
  // A poll past the due time or a press on refresh has the report written:
  // the one of the phase the task is in.  The page's word about its screen
  // (`visible`) is a poll here, also where it asks for a report because the
  // user came back to the chat from another: the film's schedule is its own.
  function getTaskUpdate(command) {
    const reply = {
      type: 'taskUpdate', tabId: command.tabId, token: command.token || '', taskId: '',
      exists: false, sig: '', content: '', etaAt: 0, etaLowAt: 0, etaHighAt: 0,
    };
    if (!run || run.ended || command.tabId !== run.tabId) return reply;
    const now = Date.now();
    const reports = live.updates.filter(function (update) { return update.fromStep <= run.at; });
    const pressed = command.refresh && command.visible === undefined;
    if (reports.length && (pressed || now >= updateDue())) {
      run.update = {at: now, report: reports.pop()};
    }
    const at = run.update ? run.update.at : 0;
    const report = run.update ? run.update.report : {content: '', cost: 0};
    Object.assign(reply, {
      taskId: String(live.taskId), exists: true, error: '', running: false,
      content: report.content, cost: report.cost, updatedAt: at, dueAt: updateDue(),
      etaAt: at && at + report.etaS * 1000,
      etaLowAt: at && at + report.etaLowS * 1000,
      etaHighAt: at && at + report.etaHighS * 1000,
      sig: (at / 1000).toFixed(3) + ':0',
    });
    if (command.knownSig === reply.sig) {
      reply.unchanged = true;
      delete reply.content;
    }
    return reply;
  }

  // The tasks of a chat as the Chats sidebar lists them (no sub-agents),
  // oldest first: Object.keys lists the task ids in ascending order.
  function chatTasks(chatId) {
    return Object.keys(stored).filter(function (taskId) {
      return stored[taskId].chatId === chatId && !stored[taskId].parent;
    });
  }

  // server.py: _subagent_announcement; main.js: the openSubagentTab case of
  // handleEvent.
  function subagentTabEvent(tabId, taskId, description, parentTaskId) {
    return {
      type: 'openSubagentTab', tab_id: tabId, parent_tab_id: tabId.split('__sub_')[0],
      description: description, task_id: taskId, parent_task_id: parentTaskId,
      isSubagentTab: true,
    };
  }

  // server.py: _replay_session for a sub-agent that still runs: its tab,
  // the running status and what it has printed so far.  The tab is bound
  // to the machine its task's tab is bound to, before its frames
  // (remote_tabs.py: the sub-agent tab's _tell_machine).
  function attachSubagent(tabId, taskId) {
    const started = run.starts[taskId];
    return bindMachine(tabId, boundMachines[run.tabId] || '').concat([
      subagentTabEvent(tabId, taskId, live.subagents[taskId], String(live.taskId)),
      {type: 'status', running: true, tabId: tabId, startTs: started, attached: true},
      {type: 'task_events', events: (run.sent[taskId] || []).slice(), task: live.subagents[taskId],
        task_id: taskId, chat_id: live.chatId, tabId: tabId,
        extra: JSON.stringify({model: live.model, work_dir: live.workDir, startTs: started})},
    ]);
  }

  // server.py: _replay_session for the task a submit started, which no
  // stored chat holds: its status and what it has printed so far, whole
  // (main.js: loadGonePanels asks for it so, for the events of the
  // transcript that left the page).
  function attachRun(tabId) {
    const taskId = String(live.taskId);
    const started = run.starts[taskId];
    const status = {type: 'status', running: !run.ended, tabId: tabId};
    if (!run.ended) status.startTs = started;
    return [
      status,
      {type: 'task_events', events: (run.sent[taskId] || []).slice(), task: run.task,
        task_id: taskId, chat_id: live.chatId, tabId: tabId,
        extra: JSON.stringify({model: live.model, work_dir: live.workDir, startTs: started})},
    ];
  }

  // server.py: _replay_session, _broadcast_replay_status, _replay_events
  // (the lazy first piece), _emit_pending_ask; main.js: the task_events
  // case of handleEvent, replayTaskEvents.
  function resumeSession(command) {
    const tabId = command.tabId;
    const taskId = String(command.taskId || chatTasks(command.chatId).pop() || '');
    const subagentRuns = run && !run.ended && run.starts[taskId] && live.subagents[taskId] &&
      !run.played[last('subagent-done-' + taskId)];
    if (subagentRuns) return attachSubagent(tabId, taskId);
    const task = stored[taskId];
    if (!task && run && taskId === String(live.taskId)) return attachRun(tabId);
    if (!task) {
      return [
        {type: 'status', running: false, tabId: tabId},
        {type: 'task_events', events: [], task: '', task_id: taskId,
          chat_id: command.chatId || '', extra: '', tabId: tabId},
      ];
    }
    const events = bindMachine(tabId, command.machine || '').concat(task.parent
      ? [subagentTabEvent(tabId, taskId, task.task, task.parent)]
      : bindTab(tabId, task.chatId, task.task, taskId, JSON.parse(task.extra).work_dir));
    const status = {type: 'status', running: task.running, tabId: tabId};
    if (task.running) status.startTs = task.startTs;
    events.push(status, {
      type: 'task_events', events: task.first, task: task.task, task_id: taskId,
      chat_id: task.chatId, extra: task.extra, tabId: tabId,
    });
    if (task.question) {
      events.push({type: 'askUser', question: task.question, questionId: 'ask-' + taskId,
        tabId: tabId});
    }
    return events;
  }

  // web_server.py: _handle_get_task_events; server.py: task_events_piece;
  // main.js: handleTaskEventsPiece.
  function getTaskEvents(command) {
    const task = stored[command.taskId];
    const seg = Number.isInteger(command.seg) ? command.seg : -1;
    const reply = {type: 'taskEventsPiece', taskId: command.taskId, seg: seg,
      token: command.token || ''};
    reply.events = !task ? [] : seg < 0 ? task.outline : task.segments[seg] || [];
    return reply;
  }

  // server.py: _get_adjacent_task; main.js: renderAdjacentTask.
  function getAdjacentTask(command) {
    const taskId = String(command.taskId || '');
    const tasks = stored[taskId] ? chatTasks(stored[taskId].chatId) : [];
    const at = tasks.indexOf(taskId);
    const neighbourId = at < 0 ? undefined : tasks[at + (command.direction === 'prev' ? -1 : 1)];
    const neighbour = stored[neighbourId];
    return {
      type: 'adjacent_task_events', direction: command.direction, adjacent_to: taskId,
      task: neighbour ? neighbour.task : '', task_id: neighbour ? neighbourId : null,
      events: neighbour ? neighbour.first : [], extra: neighbour ? neighbour.extra : '',
      tabId: command.tabId,
    };
  }

  function first(phase) { return phases().indexOf(phase); }
  function last(phase) { return phases().lastIndexOf(phase); }
  function position() { return run ? run.at : -1; }
  function script() { return steps; }

  // Broadcast step `index` of the sequel of stored task `taskId` to the tab
  // that shows the task.  What the step adds to the task's transcript is
  // stored with it: a chat that opens the task later replays that as well
  // (resumeSession, getTaskEvents).  With a step that changes the task's
  // state, its row in the Chats sidebar and the stored task say so, and
  // every page reads its history anew (as `list` has it for a submitted
  // task).
  function sequel(taskId, index) {
    const step = data.sequels[taskId][index];
    const task = stored[taskId];
    const now = Date.now();
    let tabId = '';
    daemon.chatTabs.forEach(function (entry, id) { if (entry.taskId === taskId) tabId = id; });
    for (const template of step.events) {
      const event = JSON.parse(JSON.stringify(template)
        .replace(/"@start"/g, String(task.startTs)).replace(/"@now"/g, String(now)));
      event.tabId = tabId;
      event.ts = now;
      // The first piece of a running task's replay is all of its transcript;
      // the outline holds the panels, without the usage and the result
      // (lazy_replay.py: Plan.outline).
      if (event.taskId !== undefined) {
        task.first.push(event);
        if (event.type !== 'usage_info' && event.type !== 'result') task.outline.push(event);
      }
      daemon.emit(event);
    }
    if (!step.row) return;
    const row = daemon.data.history.rows.find(function (other) {
      return other.task_id === taskId;
    });
    Object.assign(row, step.row);
    Object.assign(task, {question: '', running: row.is_running});
    if (!row.is_running) {
      row.endTs = now;
      // A replay of the task says when it ended (data_run.py: _task).
      task.extra = JSON.stringify(Object.assign(JSON.parse(task.extra), {endTs: now}));
    }
    daemon.emit({type: 'tasks_updated'});
  }

  // commands.py: task_budget_event; main.js: showTaskBudget.  The running
  // task takes the new budget; any other task is not running here.
  function setTaskBudget(command) {
    const runs = run && !run.ended && command.taskId === String(live.taskId);
    const reply = {type: 'taskBudget', taskId: String(command.taskId || ''),
      maxBudget: runs ? command.maxBudget : null};
    if (!runs) reply.error = 'This task is not running: its budget cannot be changed.';
    return reply;
  }

  // web_server.py: _handle_get_task_timeline; sidebar_panels.py:
  // _machine_reply (a registered machine's answer names the machine);
  // main.js: showCompactTimeline.  The chart of a chat of the history
  // (data_run.py: _timelines), empty for a task with no sub-agent or that
  // the history does not hold, and that of the build once it has ended:
  // the chart tells all of its days.  The data holds no chart of a task
  // still being played, nor of the other tasks a submit plays: their
  // Timeline line gets no answer and says that the chart is loading (an
  // empty chart would say that the task has started no sub-agent).
  function getTaskTimeline(command) {
    const svg = data.timelines[command.taskId];
    const played = run && command.taskId === String(live.taskId);
    if (played && (!run.ended || svg === undefined)) return undefined;
    const reply = {type: 'taskTimeline', taskId: command.taskId, token: command.token || '',
      svg: svg || ''};
    if (command.machine) reply.machine = command.machine;
    return reply;
  }

  daemon.run = {play: play, last: last, position: position, script: script, sequel: sequel};
  daemon.on('submit', submit);
  daemon.on('setTaskBudget', setTaskBudget);
  daemon.on('userAnswer', userAnswer);
  daemon.on('getTaskUpdate', getTaskUpdate);
  daemon.on('resumeSession', resumeSession);
  daemon.on('getTaskEvents', getTaskEvents);
  daemon.on('getAdjacentTask', getAdjacentTask);
  daemon.on('getTaskTimeline', getTaskTimeline);
})();

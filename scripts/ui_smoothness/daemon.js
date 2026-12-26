// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Fake daemon of the UI smoothness harness (scripts/ui_smoothness).
//
// session.py puts this script into the chat page in place of
// media/transport.js.  The page talks to its daemon through
// window.acquireTransport(); here every command it posts is answered
// from made-up data in the shape the real daemon uses (the shapes follow
// scripts/showcase/daemon*.js and src/kiss/server), at fixed delays and
// from fixed seeds, so two runs see the same events at the same pace:
//
//   ready          the app is revealed CONNECT_MS later, models and
//                  settings MODELS_MS after that
//   getProjects    three projects, in the command's turn: REPLY_MS after
//                  the commands posted before it were answered, and not
//                  before the app is revealed (the page asks for them
//                  before anything else; the phone page asks for its
//                  history when they arrive)
//   getHistory     the first page of the Chats list HISTORY_MS after the
//                  reveal, or REPLY_MS after the command when that is
//                  later; a later page is held until the scenario calls
//                  __daemon.deliverPage(), so that it can let the reader
//                  come to rest at the end of the list first
//   submit         a task runs: STREAM_EVENTS events at EVENTS_PER_SECOND
//                  (thinking, text with a table and a code block, tool
//                  calls with results, warnings, the result); the stream
//                  waits at the event __daemon.holdAt until the scenario
//                  calls __daemon.release(), so that what the user does
//                  meanwhile meets the same transcript in every run;
//                  held at its last event, the task does not end, so
//                  that its end falls into the phase the scenario
//                  began for it however slow the page is; a scenario
//                  that set __daemon.code gets another task: one
//                  answer with a code block of CODE_LINES lines, a
//                  line an event, between two paragraphs
//   resumeSession  a finished chat is replayed (the same kind of events);
//                  the task of submit is replayed as far as it was sent
//   openFile       the file's text
//
// window.__daemon tells the scenarios where the daemon is: `booted`
// (the window has got the answers to `ready` and to the page's requests
// for the first page of the Chats list), `sent`
// (events of the running task sent so far), `done` (the task
// ended), `replayed` (the chat replayed last), `heldPage` (a later page
// of the Chats list was asked for and waits), `posted` (every command).
(function () {
  'use strict';

  const CONNECT_MS = 50;
  const MODELS_MS = 150;
  const HISTORY_MS = 400;
  const REPLY_MS = 60;
  // Between the result and the end of the task, so that a scenario can
  // name the two apart.
  const END_MS = 400;
  const EVENTS_PER_SECOND = 120;
  const STREAM_EVENTS = 600;
  const STEPS = 40;
  const CODE_LINES = 40;
  const HISTORY_ROWS = 100;
  const LIVE_SEED = 7;
  const LIVE_CHAT = 'chat-live';
  const LIVE_TASK = '4242';
  const WORK_DIR = '/home/demo/project';
  const MODEL = 'model-03';
  // A fixed clock for the Chats list: the same days in every run.
  const EPOCH_MS = Date.UTC(2026, 11, 1, 12);
  // Between two events of a stored task: its STREAM_EVENTS events span
  // the five minutes from the task's startTs to its endTs.
  const STORED_STEP_MS = 500;
  const WORDS = ('the settings module keeps its values in one table and every reader goes ' +
    'through a single function so a change of the schema touches two places only while the ' +
    'tests cover both the cold start and the upgrade path of an older file with missing ' +
    'keys').split(' ');

  const daemon = {
    posted: [], booted: false, sent: 0, done: false, replayed: '', heldPage: null, holdAt: 0,
    code: false,
    /** Answer the later page of the Chats list that the page asked for. */
    deliverPage() {
      const answer = daemon.heldPage;
      daemon.heldPage = null;
      if (answer) answer();
    },
  };
  window.__daemon = daemon;
  const transcripts = new Map();
  let markRevealed;
  const revealed = new Promise(resolve => { markRevealed = resolve; });
  let revealedAt = 0;

  function emit(event) {
    window.postMessage(event, '*');
  }

  /** A seeded random number generator (mulberry32): 0 <= value < 1. */
  function random(seed) {
    let state = seed >>> 0;
    return function () {
      state = (state + 0x6D2B79F5) >>> 0;
      let t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function sentence(rand, words) {
    const picked = [];
    for (let i = 0; i < words; i += 1) picked.push(WORDS[Math.floor(rand() * WORDS.length)]);
    const text = picked.join(' ');
    return text[0].toUpperCase() + text.slice(1) + '.';
  }

  function paragraph(rand, sentences) {
    const parts = [];
    for (let i = 0; i < sentences; i += 1) parts.push(sentence(rand, 9 + Math.floor(rand() * 8)));
    return parts.join(' ');
  }

  /** *text* in *count* pieces of about the same length, as a model streams it. */
  function pieces(text, count) {
    const size = Math.ceil(text.length / count);
    const parts = [];
    for (let i = 0; i < count; i += 1) parts.push(text.slice(i * size, (i + 1) * size) || ' ');
    return parts;
  }

  function lines(prefix, count) {
    const rows = [];
    for (let i = 0; i < count; i += 1) rows.push(prefix + ' ' + (i + 1));
    return rows.join('\n');
  }

  /** The text of one step: two paragraphs; step 3 has a table, step 5 a code block. */
  function stepText(rand, step) {
    let text = paragraph(rand, 2) + '\n\n';
    if (step === 3) {
      text += '| File | Readers | Writers |\n|---|---|---|\n| settings.py | 14 | 3 |\n' +
        '| schema.py | 6 | 1 |\n| upgrade.py | 2 | 2 |\n\n';
    }
    if (step === 5) {
      text += '```python\ndef read_setting(name, default=None):\n    table = load_table()\n' +
        '    if name not in table:\n        return default\n    value = table[name]\n' +
        '    return upgrade(name, value)\n\n\ndef write_setting(name, value):\n' +
        '    table = load_table()\n    table[name] = value\n    store_table(table)\n```\n\n';
    }
    return text + paragraph(rand, 2);
  }

  /** The tool call of *step* and its result: Bash, Read, Edit and Write in turn. */
  function toolEvents(rand, step) {
    const callId = 'call-' + step;
    const path = 'src/app/module_' + step + '.py';
    const failed = step % 13 === 12;
    const kind = step % 4;
    if (kind === 0) {
      return [
        {type: 'tool_call', name: 'Bash', callId, command: 'pytest tests/test_module_' + step +
          '.py -q', description: 'Run the tests of module ' + step},
        {type: 'system_output',
          text: lines('tests/test_module_' + step + '.py::test_case', 6) + '\n'},
        {type: 'tool_result', content: lines('passed test_case', 8), is_error: false,
          tool_name: 'Bash'},
      ];
    }
    if (kind === 1) {
      return [
        {type: 'tool_call', name: 'Read', callId, path},
        {type: 'tool_result', content: failed ? 'ENOENT: no such file' :
          lines('    value = table[name]  # line', 20), is_error: failed, tool_name: 'Read'},
      ];
    }
    if (kind === 2) {
      return [
        {type: 'tool_call', name: 'Edit', callId, path, old_string: 'return table[name]',
          new_string: 'return upgrade(name, table[name])'},
        {type: 'tool_result', content: 'Edited ' + path, is_error: false, tool_name: 'Edit'},
      ];
    }
    return [
      {type: 'tool_call', name: 'Write', callId, path: 'docs/notes_' + step + '.md',
        lang: 'markdown', content: '# Notes ' + step + '\n\n' + paragraph(rand, 3) + '\n'},
      {type: 'tool_result', content: 'Wrote docs/notes_' + step + '.md', is_error: false,
        tool_name: 'Write'},
    ];
  }

  /**
   * The STREAM_EVENTS transcript events of the task with *seed*: STEPS
   * steps of thinking, text and one tool call, three warnings, a closing
   * message and the result.
   */
  function transcript(seed) {
    if (transcripts.has(seed)) return transcripts.get(seed);
    const rand = random(seed);
    const events = [{type: 'task_settings', settings: {
      model: MODEL, work_dir: WORK_DIR, is_parallel: true, max_budget: 25}}];
    for (let step = 0; step < STEPS; step += 1) {
      events.push({type: 'thinking_start'});
      for (const text of pieces(paragraph(rand, 2), 3)) events.push({type: 'thinking_delta', text});
      events.push({type: 'thinking_end'});
      for (const text of pieces(stepText(rand, step), 5)) events.push({type: 'text_delta', text});
      events.push({type: 'text_end'});
      events.push(...toolEvents(rand, step));
      events.push({type: 'usage_info', total_tokens: 1200 * (step + 1),
        cost: '$' + (0.01 * (step + 1)).toFixed(4), cost_usd: 0.01 * (step + 1),
        total_steps: step + 1});
      if (step % 14 === 6) {
        events.push({type: 'warning', message: 'Context usage is above ' + (40 + step) + '%.'});
      }
    }
    const closing = paragraph(rand, 6) + '\n\n' + paragraph(rand, 6);
    for (const text of pieces(closing, STREAM_EVENTS - events.length - 2)) {
      events.push({type: 'text_delta', text});
    }
    events.push({type: 'text_end'});
    events.push({type: 'result', text: 'Done.', summary: '<p>' + paragraph(rand, 3) + '</p>',
      success: true, is_continue: false, total_tokens: 1200 * STEPS, cost: '$0.4000',
      cost_usd: 0.4, step_count: STEPS});
    transcripts.set(seed, events);
    return events;
  }

  /**
   * The transcript events of the task of a scenario that set
   * `__daemon.code`: one answer, which is a paragraph, a code block of
   * CODE_LINES lines, a line an event, and a second paragraph in five
   * pieces, then the result.  The page gives the block its colours
   * when the second paragraph begins.
   */
  function codeTranscript() {
    const rand = random(LIVE_SEED);
    const events = [{type: 'task_settings', settings: {
      model: MODEL, work_dir: WORK_DIR, is_parallel: true, max_budget: 25}}];
    events.push({type: 'text_delta', text: paragraph(rand, 2) + '\n\n```python\n'});
    for (let line = 0; line < CODE_LINES; line += 1) {
      events.push({type: 'text_delta', text: 'row_' + line + ' = table[' + line + ']\n'});
    }
    events.push({type: 'text_delta', text: '```\n\n'});
    for (const text of pieces(paragraph(rand, 2), 5)) events.push({type: 'text_delta', text});
    events.push({type: 'text_end'});
    events.push({type: 'result', text: 'Done.', summary: '<p>' + paragraph(rand, 3) + '</p>',
      success: true, is_continue: false, total_tokens: 1200, cost: '$0.0100',
      cost_usd: 0.01, step_count: 1});
    return events;
  }

  /**
   * *events* as the daemon stores them: each with `ts`, the time it was
   * broadcast (epoch ms; json_printer.py stamps every event), from which
   * the page writes the time line under a panel.
   */
  function stored(events, startTs) {
    return events.map(
      (event, index) => Object.assign({ts: startTs + index * STORED_STEP_MS}, event));
  }

  /** Row *index* of the Chats list: one finished chat of one task. */
  function session(index) {
    const rand = random(1000 + index);
    const end = EPOCH_MS - index * 40 * 60 * 1000;
    const title = sentence(rand, 6);
    return {
      id: 'chat' + String(index).padStart(4, '0'), task_id: String(1000 + index), title,
      timestamp: Math.floor(end / 1000), startTs: end - 300000, endTs: end, has_events: true,
      failed: false, is_running: false, awaiting_answer: false, tokens: 48000, cost: 0.4,
      steps: STEPS, is_favorite: false, is_pinned: false, work_dir: WORK_DIR, model: MODEL,
      is_parallel: true, is_cron: false, tags: '', sea: '', chat_running: false,
      chat_first_task: title, chat_summary: title, chat_last_launched: end - 300000,
      chat_last_finished: end, chat_is_favorite: false, chat_is_pinned: false,
    };
  }
  const sessions = [];
  for (let index = 0; index < HISTORY_ROWS; index += 1) sessions.push(session(index));

  function tabsState(tabId, chatId, title, taskId) {
    return {type: 'tabs_state', acks: [], tabId: '', tabs: [{
      tabId, chatId, title, workDir: WORK_DIR, scopeWorkDir: '', taskId}]};
  }

  // src/kiss/server/web_server.py: _handle_ready, in its order.
  function ready(command) {
    const tabId = command.tabId;
    busy += 1;
    setTimeout(() => {
      emit({type: 'daemonStatus', connected: true});
      revealedAt = performance.now();
      markRevealed();
      setTimeout(() => {
        const models = [];
        for (let i = 0; i < 30; i += 1) {
          models.push({name: 'model-' + String(i).padStart(2, '0'),
            vendor: ['Anthropic', 'OpenAI', 'Google'][i % 3], inp: 1.5 + i, out: 7.5 + i,
            uses: i < 4 ? 9 - i : 0, last: 0});
        }
        emit({type: 'models', models, selected: MODEL});
        emit({type: 'inputHistory', tasks: [], newest: 0});
        emit({type: 'configData', apiKeys: {}, machine: 'demo-machine', opensBrowser: true,
          config: {model_name: MODEL, work_dir: WORK_DIR, max_budget: 25, recent_work_dirs: []}});
        emit({type: 'tasks_updated'});
        emit({type: 'remote_url', url: ''});
        emit({type: 'focusInput', tabId});
        emit({type: 'tabs_state', tabs: [], acks: [], tabId: ''});
        emit({type: 'status', running: false, tabId});
        answered();
      }, MODELS_MS);
      setTimeout(bootInTurn, HISTORY_MS + REPLY_MS + 100);
    }, CONNECT_MS);
  }

  // The real daemon answers the commands of one connection in the order
  // they were posted (src/kiss/server/web_server.py: its receive loop
  // awaits every dispatch; src/kiss/server/sorcar.py,
  // _dispatch_detached: "dispatched one after another").  `ready` and
  // the first page of the history take their time here: `busy` counts
  // those that are not answered yet, and `queued` holds the answers
  // that wait for them.
  let busy = 0;
  const queued = [];

  /**
   * Send *answer* in its turn: REPLY_MS after the commands that take
   * their time are answered, and not before the page is let in.  The
   * real transport sends what the page posted before that when it is
   * (media/transport.js, at `auth_ok`), so no answer comes to an app
   * that is still off screen, however slowly the page starts.
   */
  function inTurn(answer) {
    if (busy) {
      queued.push(answer);
      return;
    }
    const due = performance.now() + REPLY_MS;
    revealed.then(() => setTimeout(answer, Math.max(0, due - performance.now())));
  }

  /** A command that takes its time was answered. */
  function answered() {
    answers += 1;
    busy -= 1;
    if (busy) return;
    for (const answer of queued.splice(0)) setTimeout(answer, REPLY_MS);
  }

  // The page is booted when the window has got the answer to every
  // command that takes its time (the page handles an answer as the
  // window gets it, unless a test holds it back).  With the first
  // page of its Chats list the page asks for that page once more
  // (main.js: flushHistoryRefresh, for the `tasks_updated` of
  // `ready`), on a busy machine later than any
  // fixed time, and a scenario that began before the page had that
  // answer would have the list drawn anew in its midst.  So the daemon
  // posts TURN to the window while no such command is unanswered: a
  // message as its answers are, which the window gets after those
  // posted before it.  When TURN arrives and no such command was
  // posted or answered meanwhile (`answers` counts the answered ones),
  // the window has got them all.
  const TURN = 'ui_smoothness: the answers so far were handled';
  let answers = 0;
  let answersAtTurn = 0;

  /** Post TURN, or look again when the command that waits has had its answer. */
  function bootInTurn() {
    if (busy) {
      setTimeout(bootInTurn, REPLY_MS);
      return;
    }
    answersAtTurn = answers;
    window.postMessage(TURN, '*');
  }

  /**
   * TURN has arrived: the page is booted, or it asked again.  The
   * page's listeners, which are added after this one, do not get TURN.
   */
  function onTurn(event) {
    if (event.data !== TURN) return;
    event.stopImmediatePropagation();
    if (busy || answers !== answersAtTurn) bootInTurn();
    else daemon.booted = true;
  }
  window.addEventListener('message', onTurn, true);

  // src/kiss/server/server.py: _get_history; main.js: renderHistory.
  function getHistory(command) {
    const offset = command.offset || 0;
    const limit = Math.min(command.limit || 50, 500);
    const answer = () => emit({type: 'history', sessions: sessions.slice(offset, offset + limit),
      offset, limit, generation: command.generation || 0, localMachine: 'demo-machine'});
    if (offset) {
      daemon.heldPage = answer;
      return;
    }
    busy += 1;
    revealed.then(() => setTimeout(() => {
      answer();
      answered();
    }, Math.max(REPLY_MS, revealedAt + HISTORY_MS - performance.now())));
  }

  // src/kiss/server/commands.py: projects_event; main.js:
  // handleProjectsEvent.  Three projects and no chat in them: the Chats
  // list gets its Projects section when this answer arrives.
  function getProjects() {
    const projects = ['Storefront', 'Offsite', 'Finance'].map((name, index) => {
      const created = EPOCH_MS / 1000 - 86400 * (index + 1);
      return {id: 'project' + index, name, description: '', isPinned: false,
        settings: {default_work_dir: WORK_DIR}, createdAt: created, updatedAt: created};
    });
    inTurn(() => emit({type: 'projects', projects, chatProjects: {}}));
  }

  // The task of submit(): when it started (epoch ms), its text, and its
  // events as they were sent (the daemon's recording of a running task).
  let liveStartTs = 0;
  let liveTask = '';
  const liveSent = [];

  // scripts/showcase/daemon_run.js: the answer to submit, the live events, the end.
  function submit(command) {
    const tabId = command.tabId;
    const promptIds = [command.promptId];
    const startTs = Date.now();
    liveStartTs = startTs;
    liveTask = command.prompt;
    emit({type: 'status', running: true, tabId});
    emit({type: 'setTaskText', text: command.prompt, tabId, promptIds});
    emit({type: 'clear', chat_id: LIVE_CHAT, tabId, workDir: WORK_DIR, promptIds});
    emit({type: 'status', running: true, tabId, startTs});
    emit(tabsState(tabId, LIVE_CHAT, command.prompt, LIVE_TASK));
    emit({type: 'tasks_updated'});
    const events = daemon.code ? codeTranscript() : transcript(LIVE_SEED);
    let began = performance.now();
    let sentAt = began;
    // The stream waits at event `holdAt` (0: nowhere) until the scenario
    // lets it go on, at its pace, as far as the event *next*.  Held at
    // its last event, the task does not end: it ends END_MS after that
    // event, or when it is let go if that is later.
    daemon.release = (next) => {
      daemon.holdAt = next || 0;
      began = performance.now() - daemon.sent * 1000 / EVENTS_PER_SECOND;
    };
    (function pump() {
      const due = Math.min(daemon.holdAt || events.length,
        1 + Math.floor((performance.now() - began) * EVENTS_PER_SECOND / 1000));
      while (daemon.sent < due) {
        const event = Object.assign({ts: Date.now()}, events[daemon.sent]);
        liveSent.push(event);
        emit(Object.assign({tabId, taskId: LIVE_TASK}, event));
        daemon.sent += 1;
        sentAt = performance.now();
      }
      if (daemon.sent < events.length || daemon.holdAt) {
        setTimeout(pump, 4);
        return;
      }
      setTimeout(() => {
        emit({type: 'task_done', success: true, startTs, endTs: Date.now(), subagent: false,
          cron: false, chatId: LIVE_CHAT, tabId});
        emit({type: 'followup_suggestion', text: 'Add a test for the upgrade path', tabId});
        emit({type: 'status', running: false, tabId});
        emit({type: 'tasks_updated'});
        daemon.done = true;
      }, Math.max(0, sentAt + END_MS - performance.now()));
    })();
  }

  // src/kiss/server/server.py: the replay of a stored task; main.js: replayTaskEvents.
  function resumeSession(command) {
    const tabId = command.tabId;
    const row = sessions.find(item => item.id === command.chatId);
    setTimeout(() => {
      if (!row) {
        // The task of submit() is asked for again, whole: its Trajectory
        // line was opened, or it runs and is read without the compact
        // view (main.js: loadGonePanels).  server.py, _replay_session:
        // the task's status, then what the daemon has recorded so far;
        // the events of a running task that come later follow live.
        emit(daemon.done
          ? {type: 'status', running: false, tabId}
          : {type: 'status', running: true, tabId, startTs: liveStartTs, attached: true});
        emit({type: 'task_events', tabId, chat_id: LIVE_CHAT, task_id: Number(LIVE_TASK),
          task: liveTask, events: liveSent.slice(),
          extra: JSON.stringify({model: MODEL, work_dir: WORK_DIR, is_parallel: true,
            max_budget: 25, startTs: liveStartTs})});
        return;
      }
      emit(tabsState(tabId, row.id, row.title, row.task_id));
      emit({type: 'status', running: false, tabId});
      emit({type: 'task_events', tabId, chat_id: row.id, task_id: Number(row.task_id),
        task: row.title, events: stored(transcript(Number(row.task_id)), row.startTs),
        extra: JSON.stringify({model: MODEL, work_dir: WORK_DIR, is_parallel: true,
          max_budget: 25, startTs: row.startTs, endTs: row.endTs})});
      daemon.replayed = row.id;
    }, REPLY_MS);
  }

  // No neighbour task: the empty answer takes the "loading" row away.
  function getAdjacentTask(command) {
    setTimeout(() => emit({type: 'adjacent_task_events', direction: command.direction,
      adjacent_to: command.taskId, task: '', events: [], tabId: command.tabId}), REPLY_MS);
  }

  // Every path of a transcript exists, so its file names become links.
  function checkPaths(command) {
    const results = {};
    for (const path of command.paths) results[path] = true;
    setTimeout(() => emit({type: 'pathsExist', tabId: command.tabId,
      workDir: command.workDir || '', results}), REPLY_MS);
  }

  function openFile(command) {
    setTimeout(() => emit({type: 'fileContent', path: command.path,
      name: command.path.split('/').pop(), content: lines('value = table[name]  # line', 200),
      tabId: command.tabId, token: command.token}), REPLY_MS);
  }

  const handlers = {ready, getHistory, getProjects, submit, resumeSession, getAdjacentTask,
    checkPaths, openFile};

  window.acquireTransport = function () {
    return {
      postMessage(command) {
        daemon.posted.push(command);
        const handler = handlers[command.type];
        if (handler) handler(command);
      },
      setState() {},
      getState() { return null; },
    };
  };
})();

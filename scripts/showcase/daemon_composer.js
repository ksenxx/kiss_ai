// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Fake-daemon answers of the showcase's composer area.
(function () {
  'use strict';
  const daemon = window.__daemon;
  const data = daemon.data.composer;
  const tabs = new Map();
  daemon.chatTabs = tabs;
  daemon.tabsState = tabsState;

  function echo(event, command) {
    if (command.generation) event.generation = command.generation;
    return event;
  }
  function scoped(event, command) {
    if (command.tabId) event.tabId = command.tabId;
    if (command.machine) event.machine = command.machine;
    return event;
  }
  function tabEntry(command) {
    return {
      tabId: command.tabId, chatId: '', title: command.title || 'new chat',
      workDir: command.workDir || '', scopeWorkDir: '', taskId: '',
    };
  }
  function tabsState(ack) {
    return {type: 'tabs_state', tabs: Array.from(tabs.values()).map(copyEntry),
      acks: ack ? [ack] : [], tabId: ''};
  }
  function copyEntry(entry) { return Object.assign({}, entry); }

  // src/kiss/server/server.py: _get_models; main.js: noteMachineModels.
  function getModels(command) {
    const event = echo({type: 'models', models: data.models, selected: data.selected}, command);
    if (command.machine) event.machine = command.machine;
    return event;
  }
  // src/kiss/server/commands.py: _config_data_event; main.js: populateConfigForm.
  function getConfig() {
    return {type: 'configData', config: Object.assign({}, data.config),
      apiKeys: Object.assign({}, data.apiKeys), machine: data.machine, user: data.user,
      opensBrowser: true};
  }
  // src/kiss/server/commands.py: _cmd_get_my_models/_my_models_event;
  // main.js: renderCustomModels.
  function getMyModels() { return {type: 'myModelsData', models: data.myModels.slice()}; }
  // src/kiss/server/commands.py: sea_commands_event; main.js: renderSlashCommands.
  function getSeaCommands() { return Object.assign({type: 'seaCommands'}, data.seaCommands); }
  // src/kiss/server/autocomplete.py: _complete/_emit_ghost/_emit_completions;
  // main.js: updateGhost, renderCompletions.  The candidates are offered
  // while the offsite task is being typed; the ghost text is the rest of
  // that task (_ghost_suffix), the top candidate.
  function complete(command) {
    const query = command.query || '';
    const typing = query.length >= 2 && data.offsiteTask.startsWith(query);
    return [
      scoped({type: 'ghost', query: query,
        suggestion: typing ? data.offsiteTask.slice(query.length) : ''}, command),
      scoped({type: 'completions', query: query,
        completions: typing ? data.completions : []}, command),
    ];
  }
  // src/kiss/server/server.py: _get_input_history; main.js: handleInputHistory.
  function getInputHistory(command) {
    const event = {type: 'inputHistory', tasks: data.inputHistory,
      newest: data.inputHistoryNewest};
    if (command.since > 0) {
      event.since = command.since;
      if (command.since >= event.newest) event.tasks = [];
      event.newest = Math.max(event.newest, command.since);
    }
    return event;
  }
  // src/kiss/server/input_draft.py: read_reply; main.js: handleInputDraft.
  function getInputDraft() { return {type: 'inputDraft', text: '', path: data.inputDraftPath}; }
  // src/kiss/server/web_server.py: _send_welcome_info/_remote_url_message;
  // main.js: remote_url message case, showWelcomeScreen.
  function getWelcomeInfo() { return Object.assign({}, data.welcomeInfo); }
  // src/kiss/server/commands.py: _cmd_open_tab; main.js: handleTabsState.
  function openTab(command) {
    if (!tabs.has(command.tabId)) tabs.set(command.tabId, tabEntry(command));
    return tabsState(command.ack);
  }
  // src/kiss/server/commands.py: _cmd_close_tab; main.js: handleTabsState.
  function closeTab(command) { tabs.delete(command.tabId); return tabsState(command.ack); }
  // src/kiss/server/server.py: _new_chat; main.js: showWelcomeScreen.
  function newChat(command) {
    const entry = tabs.get(command.tabId);
    if (entry) { entry.pickedWorkDir = ''; entry.pickedModel = ''; }
    return {type: 'showWelcome', tabId: command.tabId, model: data.selected};
  }
  function tricksData() {
    return {type: 'tricksData', tricks: data.tricks.slice(), userCount: data.userCount};
  }
  // src/kiss/server/web_server.py: _handle_ready, in its exact bootstrap order;
  // main.js: message cases, handleTabsState, showWelcomeScreen. The transport has
  // already emitted daemonStatus. No update_available when latest is unknown;
  // no signin for the bundled brand, no install notices on this healthy daemon.
  function ready(command) {
    if (!tabs.size) {
      for (const restored of command.restoredTabs || []) tabs.set(restored.tabId, tabEntry(restored));
    }
    const events = [getModels(command),
      getInputHistory({since: command.inputHistorySince}), getConfig(), getMyModels(),
      getSeaCommands(), {type: 'tasks_updated'}, {type: 'browserTabs', tabs: []},
      getWelcomeInfo(), tricksData(),
      {type: 'tipsData', tips: data.tips, show: false, optOut: true, version: ''},
      {type: 'focusInput', tabId: command.tabId}, tabsState(),
      {type: 'tabMachines', machines: {}},
    ];
    for (const entry of tabs.values()) {
      if (!entry.chatId) events.push({type: 'status', running: false, tabId: entry.tabId});
    }
    return events;
  }
  const handlers = {ready, complete, getInputHistory, getInputDraft, getWelcomeInfo, newChat,
    openTab, closeTab};
  for (const name of Object.keys(handlers)) daemon.on(name, handlers[name]);
})();

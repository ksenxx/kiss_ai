// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
(function (global) {
  'use strict';

  // The daemon commands the chat page sends.  Commands the daemon
  // accepts from other clients only (the Python ``run`` API, the
  // installer's ``activeTasksQuery``) are not here.
  const SORCAR_API_COMMANDS = [
    'submit',
    'appendUserMessage',
    'stop',
    'interruptTool',
    'deleteSteerMessage',
    'editSteerMessage',
    'forceSteerMessage',
    'userAnswer',
    'newChat',
    'openTab',
    'closeTab',
    'resumeSession',
    'ready',
    'getHistory',
    'getAdjacentTask',
    'setFavorite',
    'setChatSummary',
    'setChatFavorite',
    'setPinned',
    'setChatPinned',
    'getTaskTags',
    'setTaskTags',
    'setTaskBudget',
    'deleteTask',
    'deleteChat',
    'getProjects',
    'saveProject',
    'deleteProject',
    'setProjectPinned',
    'setChatProject',
    // @@singularity:share-commands@@
    'openExternal',
    'getInputHistory',
    'getSeaCommands',
    'getWelcomeInfo',
    'getBrandLogos',
    'getModels',
    'selectModel',
    'getConfig',
    'saveConfig',
    'getMyModels',
    'getClaudeCodeStatus',
    'getClaudeCodeUsage',
    'getCodexStatus',
    'startCodexLogin',
    'getTunnelStatus',
    'setTunnelMode',
    'startTunnelLogin',
    'cancelTunnelLogin',
    'tunnelLogout',
    // @@singularity:allowed-users-commands@@
    'saveMyModel',
    'deleteMyModel',
    'addTrick',
    'deleteTrick',
    'editTrick',
    'setWorkDir',
    'pickWorkDir',
    'setMachine',
    'getFiles',
    'recordFileUsage',
    'openFile',
    'saveFile',
    'openInBrowser',
    'openWithDefaultApp',
    'stageHtmlView',
    'checkPaths',
    'getReplayImage',
    'getTaskEvents',
    'getTaskTimeline',
    // @@singularity:discovery-graph-command@@
    'getTaskUpdate',
    'getCronJobs',
    'cronAction',
    'getMachines',
    // What the Machines pane (media/machinesPane.js) does to the
    // registry and to a machine: add, remove, reboot.
    'machineAction',
    // The load (CPU, memory, disk I/O) of a machine whose row the pane
    // has unfolded, asked again every few seconds.
    'getMachineLoad',
    'getMachineWorkDirs',
    // @@singularity:users-commands@@
    'getAppsStatus',
    'appAction',
    'getSkills',
    'searchSkills',
    'installSkill',
    'deleteSkill',
    'getPackages',
    'searchPackages',
    'installPackage',
    'deletePackage',
    'getSpendReport',
    'getRecommendations',
    'recommendationClicked',
    'recommendationSeen',
    'listDir',
    'gitStatus',
    'gitLog',
    'gitShow',
    'gitAction',
    'fsAction',
    'shareChat',
    'shareChatTasks',
    'complete',
    'worktreeAction',
    'autocommitAction',
    'createPrAction',
    'runUpdate',
    'updateModels',
    'snoozeUpdate',
    'updateWhenIdle',
    'serverReset',
    'voiceTranscribe',
    'voiceStream',
    'tipsOptOut',
    'dismissNotice',
    'signinLogin',
    'signinPaste',
    'signinCancel',
    'browserOpen',
    'browserClose',
    'browserNavigate',
    'browserInput',
    'browserViewport',
    'browserFrameAck',
    'terminalOpen',
    'terminalInput',
    'terminalResize',
    'terminalClose',
    'officeOpen',
    'officeAi',
    'officeConvert',
    'connectOpen',
    'connectSync',
    'googleSync',
    'googleSyncNote',
  ];

  function createSorcarApi(post) {
    const api = {
      send: function (msg) {
        if (!msg || SORCAR_API_COMMANDS.indexOf(msg.type) < 0) {
          throw new Error('SorcarApi: unknown command ' + (msg && msg.type));
        }
        post(msg);
      },
    };
    SORCAR_API_COMMANDS.forEach(name => {
      api[name] = function (fields) {
        post(Object.assign({}, fields, {type: name}));
      };
    });
    return api;
  }

  global.createSorcarApi = createSorcarApi;
})(typeof window !== 'undefined' ? window : globalThis);

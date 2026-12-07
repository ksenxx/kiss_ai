// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
/* global module */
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
    'deleteTask',
    'deleteChat',
    'getProjects',
    'saveProject',
    'deleteProject',
    'setProjectPinned',
    'setChatProject',
    // Sharing a task, a chat or a project with another user of the
    // machine: both are answered by the `shares` event.
    'getShares',
    'setShare',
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
    'tunnelLogout',
    'setAllowedUsers',
    'addAllowedUser',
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
    'getTaskUpdate',
    'getCronJobs',
    'cronAction',
    'getMachines',
    'getMachineWorkDirs',
    'getUsers',
    // The chats between users: the Users subpanel asks for the unread
    // counts (userChatList), the chat view (media/userChat.js) sends
    // the rest through the `send` main.js hands it.
    'userChatList',
    'userChatOpen',
    'userChatHistory',
    'userChatSend',
    'userChatEdit',
    'userChatDelete',
    'userChatReact',
    'userChatRead',
    'userChatTyping',
    'userChatUpload',
    'userChatUploadCancel',
    'userChatDownload',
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
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      createSorcarApi: createSorcarApi,
      SORCAR_API_COMMANDS: SORCAR_API_COMMANDS,
    };
  }
})(typeof window !== 'undefined' ? window : globalThis);

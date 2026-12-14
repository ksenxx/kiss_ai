// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Fake-daemon answers of the showcase's share area: the Share button's
// saved chat page.  The area has no data of its own: it answers from
// what the page sends.

(function () {
  'use strict';
  const daemon = window.__daemon;

  // web_server.py: _handle_share_chat_tasks, _handle_share_chat.  The
  // page exports what it shows; the daemon names the file it saved.
  function shareChatTasks(command) {
    return {type: 'share_tasks', tabId: command.tabId, chatId: command.chatId,
      token: command.token, tasks: [], truncated: false};
  }

  // The page is saved where the reply says, so the banner's path checks
  // out as a file and becomes a link (main.js: the share_done case).
  function shareChat(command) {
    const path = 'reports/chat-' + String(command.chatId || '').slice(0, 8) + '.html';
    daemon.files[(command.workDir || daemon.data.content.root) + '/' + path] = command.html;
    return {type: 'share_done', ok: true, tabId: command.tabId, path: path};
  }

  daemon.on('shareChatTasks', shareChatTasks);
  daemon.on('shareChat', shareChat);
})();

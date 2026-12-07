// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Fake-daemon answers of the showcase's users area: the Users subpanel
// of every machine, Maya's direct chat with Dev, and the Share button's
// saved chat page.  The data is window.__daemon.data.users (data_users.py).
// The film has Dev answer with daemon.users.reply() (demo.py).

(function () {
  'use strict';
  const daemon = window.__daemon;
  const data = daemon.data.users;
  const messages = data.messages.slice();
  const LIMITS = {fileBytes: 26214400, textChars: 40000, filesPerMessage: 10};

  // web_server.py: _users_event; a registered machine's reply is
  // forwarded, stamped with the machine (main.js: replyMachine).
  function getUsers(command) {
    const machine = command.machine || '';
    const reply = JSON.parse(JSON.stringify(data.rosters[machine] || data.rosters['']));
    if (machine) Object.assign(reply, {machine: machine, forwarded: true});
    return reply;
  }

  function members() { return [data.me, data.peer]; }

  // user_chat.py: _list.
  function userChatList() {
    return {type: 'userChatConversations', conversations: [{
      conversation: data.conversation, peer: data.peer, unread: 0,
      last: messages[messages.length - 1],
    }], notes: null};
  }

  // user_chat.py: _open; a peer the film has no chat with is refused as
  // _error refuses one (userChatError naming the command and the peer).
  function userChatOpen(command) {
    if (command.peer !== data.peer) {
      return {type: 'userChatError', text: command.peer + ' is not online.',
        code: 'unavailable', command: 'userChatOpen', peer: command.peer};
    }
    return {type: 'userChatOpened', peer: data.peer, conversation: data.conversation,
      members: members(), messages: messages.slice(), more: false, read: {}, limits: LIMITS};
  }

  function userChatHistory(command) {
    return {type: 'userChatHistory', conversation: data.conversation, thread: command.thread || 0,
      before: command.before || 0, messages: [], more: false, read: {}};
  }

  // user_chat.py: _send.
  function userChatSend(command) {
    const message = Object.assign({}, messages[messages.length - 1], {
      id: messages.length + 1, sender: data.me, ts: Date.now(), text: command.text,
      files: null, reactions: null, client_id: command.clientId,
    });
    messages.push(message);
    return {type: 'userChatSent', conversation: data.conversation, message: message,
      clientId: command.clientId};
  }

  // Dev is typing, then his answer comes (user_chat.py: _typing, _send).
  function typing() {
    daemon.emit({type: 'userChatTyping', conversation: data.conversation, user: data.peer});
  }

  function reply() {
    const message = Object.assign({}, data.reply, {id: messages.length + 1, ts: Date.now()});
    messages.push(message);
    daemon.emit({type: 'userChatEvent', conversation: data.conversation, members: members(),
      kind: 'message', message: message});
  }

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

  daemon.users = {typing: typing, reply: reply};
  const handlers = {getUsers, userChatList, userChatOpen, userChatHistory, userChatSend,
    shareChatTasks, shareChat};
  for (const name of Object.keys(handlers)) daemon.on(name, handlers[name]);
})();

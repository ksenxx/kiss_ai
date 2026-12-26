// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Fake daemon of the showcase page (scripts/sorcar_showcase.py).
//
// The chat page talks to its daemon through window.acquireTransport()
// (media/transport.js in the product).  This script takes that place:
// every command the page posts is answered from made-up data, in the
// shape the real daemon answers it, so the real page code renders a
// product nobody's private history is in.
//
// The daemon_<area>.js files that follow this one register the
// answers, one command type each:
//
//   window.__daemon.on('getCronJobs', function (command) {
//     return {type: 'cronJobs', jobs: window.__daemon.data.panels.jobs};
//   });
//
// A handler returns one event, a list of events or nothing.  The data
// is the JSON that app_page.py builds from the data_<area>.py modules.
(function () {
  'use strict';
  const handlers = Object.create(null);
  let markers = 0;

  const daemon = {
    // {area: data} as built by app_page.showcase_data().
    data: window.__SHOWCASE_DATA__,
    // Every command the page has posted, oldest first.
    posted: [],

    // Register the answer to one command type.  Two areas answering the
    // same command is a mistake: the later one would silently win.
    on: function (type, handler) {
      if (handlers[type]) throw new Error('two answers to the command ' + type);
      handlers[type] = handler;
    },

    // Deliver one daemon event to the page (a self-post, which the
    // page's message listener accepts as the transport's).
    emit: function (event) {
      window.postMessage(event, '*');
    },

    // Take one command from the page and deliver its answer.
    handle: function (command) {
      daemon.posted.push(command);
      // The real transport reports the connection, which un-hides the
      // app, before the daemon's first answer arrives.
      if (command.type === 'ready') {
        daemon.emit({type: 'daemonStatus', connected: true});
      }
      const handler = handlers[command.type];
      if (!handler) return;
      const events = handler(command) || [];
      for (const event of [].concat(events)) daemon.emit(event);
    },

    // A promise: the page has handled every event emitted so far.
    // Messages are delivered in order: a marker posted now comes back
    // once the page has handled every event emitted before it, and the
    // answers to the commands those events made it post are queued by
    // then.
    settled: function () {
      const marker = 'showcase-settled-' + ++markers;
      return new Promise(function (resolve) {
        function onMessage(message) {
          if (!message.data || message.data.type !== marker) return;
          window.removeEventListener('message', onMessage);
          resolve();
        }
        window.addEventListener('message', onMessage);
        window.postMessage({type: marker}, '*');
      });
    },

    // A promise: the page has handled every event and every answer to
    // what the events made it ask, down to the last: a marker came back
    // with no command posted since it left.
    idle: async function () {
      let posted;
      do {
        posted = daemon.posted.length;
        await daemon.settled();
      } while (daemon.posted.length !== posted);
    },
  };

  window.__daemon = daemon;
  window.acquireTransport = function () {
    return {
      postMessage: daemon.handle,
      // transport.js: what only the connection that is up may carry
      // (a terminal's commands); this connection is always up.
      postLive: function (command) {
        daemon.handle(command);
        return true;
      },
      setState: function () {},
      getState: function () {
        return null;
      },
    };
  };
})();

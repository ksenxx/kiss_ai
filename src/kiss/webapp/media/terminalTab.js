// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The terminal tab: a shell on the machine running the daemon, shown
// in an xterm.js terminal.  The daemon half is
// kiss/server/terminal_tab.py: it runs the shell on a pty and streams
// its output as terminalData events; keystrokes go back as
// terminalInput.  This module builds the view for one such tab:
//
//   const view = TerminalTabView.create(tabId, {
//     send: msg => api[msg.type](msg),   // terminalOpen / terminalResize /
//                                        // terminalClose
//     sendLive: msg => bool,   // terminalInput: sent on the connection
//                              // that is up now (true), or not at all
//     workDir: '/path/the/shell/starts/in',   // '' = the daemon's work dir
//     machine: 'box',       // a registered machine the shell runs on,
//                           // '' (default) = the daemon's own machine
//     fontSize: 13,         // the text size in px (default 13)
//   });
//   view.el                 -> element to mount in the content area
//   view.setVisible(bool)   -> shown: load xterm, open the shell, fit, focus
//   view.data(text)         -> write a terminalData event
//   view.opened(ev)         -> a terminalOpened reply (new or re-attached)
//   view.exit(code)         -> the shell ended (terminalExit)
//   view.error(text)        -> the shell could not start (terminalError)
//   view.disconnected()     -> the WebSocket dropped: keystrokes wait for
//                              the re-attach
//   view.reconnect()        -> the WebSocket came back: re-attach the shell
//   view.retheme()          -> the page theme changed
//   view.setFontSize(px)    -> the text size changed
//   view.dispose()          -> drop the terminal (the daemon is told
//                              separately, through terminalClose)
//
// xterm.js (6.x) and its fit addon come from jsDelivr on first use.
// Their UMD bundles register as an AMD module whenever a global
// `define` exists, which it does once Monaco's loader has run, so the
// bundles are evaluated with `define` shadowed and attach `Terminal`
// and `FitAddon` to the window as on a plain page.

(function (global) {
  'use strict';

  const XTERM_BASE = 'https://cdn.jsdelivr.net/npm/@xterm/xterm@6.0.0';
  const FIT_BASE = 'https://cdn.jsdelivr.net/npm/@xterm/addon-fit@0.11.0';
  const LOAD_TIMEOUT_MS = 15000;
  const RESIZE_DEBOUNCE_MS = 100;
  const DIM = '\x1b[2m';
  const RED = '\x1b[31m';
  const RESET = '\x1b[0m';

  let xtermPromise = null;

  function fetchText(url) {
    const ctl = new global.AbortController();
    const timer = setTimeout(() => ctl.abort(), LOAD_TIMEOUT_MS);
    return fetch(url, {signal: ctl.signal})
      .then(r => {
        if (!r.ok) throw new Error(url + ' -> HTTP ' + r.status);
        return r.text();
      })
      .finally(() => clearTimeout(timer));
  }

  function evalUmd(code) {
    // Neither CommonJS nor AMD in scope: the bundle takes its
    // browser-global branch.
    new Function('define', 'module', 'exports', code)(
      undefined,
      undefined,
      undefined,
    );
  }

  function ensureXterm() {
    if (xtermPromise) return xtermPromise;
    if (global.Terminal && global.FitAddon) {
      xtermPromise = Promise.resolve();
      return xtermPromise;
    }
    xtermPromise = Promise.all([
      fetchText(XTERM_BASE + '/css/xterm.css'),
      fetchText(XTERM_BASE + '/lib/xterm.js'),
      fetchText(FIT_BASE + '/lib/addon-fit.js'),
    ])
      .then(parts => {
        evalUmd(parts[1]);
        evalUmd(parts[2]);
        if (!global.Terminal || !global.FitAddon) {
          throw new Error('xterm.js did not initialise');
        }
        // Only now: a failed load (whose retry downloads again) must
        // not leave its stylesheet in the page.
        const style = document.createElement('style');
        style.textContent = parts[0];
        document.head.appendChild(style);
      })
      .catch(err => {
        // A failed download must not poison every later open.
        xtermPromise = null;
        throw err;
      });
    return xtermPromise;
  }

  function cssVar(name, fallback) {
    const v = global
      .getComputedStyle(document.body)
      .getPropertyValue(name)
      .trim();
    return v || fallback;
  }

  // The page palette (the dark or the light one, injected by
  // web_server.py) as an xterm theme.  Only names the palette defines
  // are read (test_remote_theme keeps that list honest); the
  // terminal sits on the chat canvas colour.  The fallbacks are the
  // dark palette's values.
  function themeFromPage() {
    const bg = cssVar('--theme-editor-background', '#0b0f14');
    const fg =
      cssVar('--theme-terminal-foreground', '') ||
      cssVar('--theme-editor-foreground', '#e7edf3');
    const ansi = name => cssVar('--theme-terminal-ansi' + name, '');
    const theme = {
      background: bg,
      foreground: fg,
      cursor: fg,
      cursorAccent: bg,
      selectionBackground: cssVar(
        '--theme-editor-selectionBackground',
        '#1d3d63',
      ),
    };
    const names = [
      'Black',
      'Red',
      'Green',
      'Yellow',
      'Blue',
      'Magenta',
      'Cyan',
      'White',
      'BrightBlack',
      'BrightRed',
      'BrightGreen',
      'BrightYellow',
      'BrightBlue',
      'BrightMagenta',
      'BrightCyan',
      'BrightWhite',
    ];
    names.forEach(n => {
      const c = ansi(n);
      if (c) theme[n.charAt(0).toLowerCase() + n.slice(1)] = c;
    });
    return theme;
  }

  function create(tabId, opts) {
    const send = opts.send;
    const sendLive = opts.sendLive;
    const el = document.createElement('div');
    el.className = 'terminal-view';
    const surface = document.createElement('div');
    surface.className = 'terminal-surface';
    el.appendChild(surface);

    const view = {el: el, disposed: false, exited: false};
    let term = null;
    let fit = null;
    let observer = null;
    let resizeTimer = null;
    let visible = false;
    let starting = false;
    let fontSize = opts.fontSize || 13;
    // Output that arrived before xterm was ready (a re-attached shell
    // may print before the terminal exists on this page).
    let pending = [];
    // Set once a shell was opened for this tab, so a later
    // terminalOpened with attached:false means the old shell is gone.
    let hadShell = false;
    // Set once terminalOpen was sent, so a reconnect re-sends it even
    // when the socket dropped before the first terminalOpened came.
    let openRequested = false;
    // Set while an Enter on an ended shell asks for a new one, so the
    // fresh shell's terminalOpened is not reported as a lost session.
    let restarting = false;
    // Set until terminalOpened says the daemon attached the shell to
    // the current connection, and again once that connection is gone
    // or a new shell was asked for: keystrokes typed meanwhile wait in
    // heldInput.  They never wait in the transport's queues: from
    // there they would reach the daemon ahead of the terminalOpen,
    // from a connection that does not own the shell yet, and be
    // dropped; join the offline batch, which a reconnect re-sends
    // until a pong confirms it (a shell command run twice is not a
    // settings save applied twice); or go out on a later connection,
    // into the shell that replaced the one they were typed for.
    let detached = true;
    let heldInput = [];
    let lastSize = {cols: 0, rows: 0};

    // Keystrokes go to the shell over the connection it is attached
    // to, now, or wait for the re-attach: sendLive refuses when that
    // connection is not up any more (a socket is CLOSING before its
    // onclose has disconnected() called).
    function input(data) {
      const msg = {type: 'terminalInput', tab_id: tabId, data: data};
      if (detached || !sendLive(msg)) {
        detached = true;
        heldInput.push(data);
      }
    }

    function note(text, colour) {
      const line = '\r\n' + (colour || DIM) + text + RESET + '\r\n';
      if (term) term.write(line);
      else pending.push(line);
    }

    function openShell() {
      lastSize = {cols: term.cols, rows: term.rows};
      openRequested = true;
      const open = {
        type: 'terminalOpen',
        tab_id: tabId,
        cols: lastSize.cols,
        rows: lastSize.rows,
        workDir: opts.workDir || '',
      };
      // A shell on a registered machine: the daemon forwards the
      // command there (kiss/server/remote_views.py).
      if (opts.machine) open.machine = opts.machine;
      send(open);
    }

    function restartShell() {
      view.exited = false;
      restarting = true;
      // Typed for the ended shell while the socket was down: not for
      // the one asked for now.  What is typed from here on is, once
      // the daemon has started it.
      detached = true;
      heldInput = [];
      if (term) term.write('\r\n');
      openShell();
    }

    // Runs before xterm's own key handling (which stops propagation).
    function keyHandler(ev) {
      if (ev.type !== 'keydown') return true;
      // Enter on an ended shell (or one the daemon could not start)
      // asks for a new one in the same tab.
      if (ev.key === 'Enter' && view.exited) {
        restartShell();
        return false;
      }
      // Keep the browser's copy/paste chords: Ctrl/Cmd+Shift+C copies
      // the selection (through PanelCopy, whose execCommand fallback
      // covers a clipboard API that refuses, e.g. an unfocused
      // document), Ctrl/Cmd+Shift+V pastes through the textarea's
      // native paste event (which xterm handles).
      if (!ev.shiftKey || !(ev.ctrlKey || ev.metaKey)) return true;
      if (ev.key === 'C' || ev.key === 'c') {
        const sel = term.getSelection();
        if (sel) global.PanelCopy.copyText(sel);
        return false;
      }
      return !(ev.key === 'V' || ev.key === 'v');
    }

    function start() {
      if (term || starting || view.disposed) return;
      starting = true;
      ensureXterm().then(
        () => {
          starting = false;
          if (view.disposed || term) return;
          term = new global.Terminal({
            cursorBlink: true,
            fontSize: fontSize,
            // main.css's --font-mono: the editor font with the platform
            // monospace fallback chain (a custom property's computed
            // value has its var() references substituted).
            fontFamily: cssVar(
              '--font-mono',
              'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, ' +
                '"Liberation Mono", "Courier New", monospace',
            ),
            scrollback: 5000,
            theme: themeFromPage(),
          });
          fit = new global.FitAddon.FitAddon();
          term.loadAddon(fit);
          surface.replaceChildren(); // a load-error note from an earlier try
          term.open(surface);
          term.attachCustomKeyEventHandler(keyHandler);
          fit.fit();
          term.onData(data => {
            if (!view.exited) input(data);
          });
          term.onResize(size => {
            if (size.cols === lastSize.cols && size.rows === lastSize.rows)
              return;
            lastSize = {cols: size.cols, rows: size.rows};
            send({
              type: 'terminalResize',
              tab_id: tabId,
              cols: size.cols,
              rows: size.rows,
            });
          });
          // Refit the terminal to its surface; the onResize handler
          // above forwards a changed size to the pty.  fit() is a no-op
          // until xterm has measured a cell size, and Terminal.resize()
          // ignores an unchanged grid, so nothing is sent unless the
          // grid really changed.
          observer = new ResizeObserver(() => {
            clearTimeout(resizeTimer);
            resizeTimer = setTimeout(() => {
              if (visible && !view.disposed) fit.fit();
            }, RESIZE_DEBOUNCE_MS);
          });
          observer.observe(el);
          pending.forEach(chunk => term.write(chunk));
          pending = [];
          openShell();
          if (visible) term.focus();
        },
        err => {
          starting = false;
          // No terminal to write into: say so in the tab itself.  A
          // later show of the tab (switch away and back) retries.
          const msg = document.createElement('div');
          msg.className = 'terminal-load-error';
          msg.textContent =
            'The terminal could not load xterm.js from jsDelivr (' +
            (err && err.message ? err.message : err) +
            ').  Check the connection, then switch to another tab and back to retry.';
          surface.replaceChildren(msg);
        },
      );
    }

    view.setVisible = function (show) {
      visible = !!show;
      if (!visible) return;
      if (!term) {
        start();
        return;
      }
      // The tab is on screen already (the caller set its display), so
      // keystrokes may follow at once; the fit waits for the layout.
      term.focus();
      requestAnimationFrame(() => {
        if (view.disposed || !visible) return;
        fit.fit();
      });
    };

    view.data = function (text) {
      if (term) term.write(text);
      else pending.push(text);
    };

    // What is dropped on the terminal (the path of a file or a folder,
    // media/main.js) is typed into the shell as a paste is: xterm
    // brackets it where the shell asked for that, so nothing in it
    // runs by itself.  Not into a shell that has ended, nor before
    // there is a terminal to type into.
    view.paste = function (text) {
      if (!term || view.exited) return;
      term.paste(text);
      term.focus();
    };

    view.opened = function (ev) {
      // A fresh shell in place of one this page had, other than the
      // one Enter asked for: what was typed for the old one is not run
      // in the new one.
      const lost = hadShell && !ev.attached && !restarting;
      if (lost) {
        note(
          'The shell ended while this page was disconnected; a new one started.',
        );
      }
      hadShell = true;
      restarting = false;
      view.exited = false;
      detached = false;
      const held = heldInput;
      heldInput = [];
      if (!lost) held.forEach(input);
    };

    view.exit = function (code) {
      view.exited = true;
      note(
        'The shell exited' +
          (code ? ' with code ' + code : '') +
          '.  Close the tab, or press Enter to start a new one.',
      );
    };

    view.error = function (text) {
      // A restart the daemon refused is over: the next shell to open
      // is not its fresh shell.
      restarting = false;
      view.exited = true;
      note(text + '  Press Enter to try again.', RED);
    };

    view.disconnected = function () {
      detached = true;
    };

    view.reconnect = function () {
      if (view.disposed || view.exited || !openRequested) return;
      openShell();
    };

    view.retheme = function () {
      if (term) term.options.theme = themeFromPage();
    };

    // A terminal that is not loaded yet starts at the new size; a
    // loaded one is refitted, since its grid holds more or fewer cells
    // now (a hidden one when it is shown again, see setVisible).
    view.setFontSize = function (px) {
      fontSize = px;
      if (!term) return;
      term.options.fontSize = px;
      if (visible) fit.fit();
    };

    view.dispose = function () {
      if (view.disposed) return;
      view.disposed = true;
      clearTimeout(resizeTimer);
      if (observer) observer.disconnect();
      if (term) term.dispose();
      term = null;
      fit = null;
    };

    return view;
  }

  global.TerminalTabView = {create};
})(typeof window !== 'undefined' ? window : globalThis);

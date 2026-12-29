/* global sessionStorage, WebSocket, PasswordCredential, AbortController */
// WebSocket transport of the webapp: provides acquireTransport(), the
// postMessage / getState / setState object media/main.js and
// media/api.js talk to the daemon through.  Every frame sent through
// it is a command of the server API catalog defined in
// src/kiss/server/sorcar.py (dispatched by
// kiss.server.sorcar.ServerApi.dispatch); the pre-app ``auth``
// handshake frames sent below are serviced by
// kiss.server.sorcar.ServerApi.authenticate before the daemon starts
// dispatching this connection's commands.  Server frames reach the
// app as window ``message`` events.
(function () {
  let _state = null;
  try {
    _state = JSON.parse(sessionStorage.getItem('sorcar-state'));
  } catch (_e) {}
  let _ws = null;
  let _pending = [];
  let _authenticated = false;
  // True once an authenticated session has lost its socket (a server
  // restart, a network blip, the phone's browser sleeping the tab).
  // The page is NOT reloaded when the socket comes back: main.js keeps
  // every tab, transcript and draft in memory, and on the
  // ``daemonStatus`` ``connected: true`` that follows the re-auth it
  // sends ``ready`` again, which makes the server push what changed
  // meanwhile (tab registry, transcript replays, tasks, settings).  A
  // reload would repaint the whole app from a blank page on every
  // blip — visible as flicker on a phone that drops the connection
  // each time the browser is backgrounded.  This flag picks the
  // wording of the status surface ("Reconnecting" vs "starting"), and
  // a way of signing in may read it: the page was let in before.
  let _hadAuthThenClosed = false;
  // Reconnect backoff attempt count — reset to 0 once a session has
  // stayed up ``_STABLE_AFTER_MS``, so a fresh disconnect of a healthy
  // connection tries again almost immediately.
  let _reconnectAttempt = 0;
  // Pending reconnect timer id, used so visibilitychange / pageshow /
  // online wake-ups can short-circuit the scheduled delay.
  let _reconnectTimer = null;

  /**
   * Replace the overlay text so the user sees an accurate status.
   *
   * On a brand-new tab the message is "KISS Sorcar Server is starting
   * ..." because the server may legitimately not be up yet.  Once we
   * have proven the server is reachable (a previous ``auth_ok`` came
   * through, then the socket later closed) every subsequent display of
   * the overlay represents a RECONNECT, not a cold start — say so.
   */
  function _updateLoadingMsg(reconnecting) {
    const msg = document.getElementById('kiss-server-loading-msg');
    if (!msg) return;
    _setOverlayAction(null, null);
    msg.textContent = reconnecting
      ? 'Reconnecting to ' + _productName() + ' Server ...'
      : _productName() + ' Server is starting ...';
  }

  function _productName() {
    return (window.__BRAND__ && window.__BRAND__.productName) || 'KISS Sorcar';
  }

  // The overlay's single action button ("Retry now" / "Enter
  // password").  Created on demand next to the message node — the
  // overlay markup itself lives in media/chat.html — and removed
  // whenever the overlay text is not about a choice the user can make.
  let _overlayAction = null;

  /**
   * Show one button under the overlay message, or remove it.
   *
   * ``label`` is the verb on the button and ``handler`` runs on
   * click; passing ``null`` for either removes the button.  A second
   * call replaces the previous label/handler, so the button never
   * accumulates listeners.
   */
  function _setOverlayAction(label, handler) {
    const msg = document.getElementById('kiss-server-loading-msg');
    if (!msg || !msg.parentNode) return;
    if (!label || !handler) {
      if (_overlayAction && _overlayAction.parentNode) {
        _overlayAction.parentNode.removeChild(_overlayAction);
      }
      _overlayAction = null;
      return;
    }
    if (!_overlayAction) {
      _overlayAction = document.createElement('button');
      _overlayAction.type = 'button';
      _overlayAction.id = 'kiss-server-loading-action';
      _overlayAction.className = 'auth-modal-btn auth-modal-ok';
      _overlayAction.style.marginTop = '12px';
    }
    _overlayAction.textContent = label;
    _overlayAction.onclick = handler;
    if (_overlayAction.parentNode !== msg.parentNode) {
      msg.parentNode.insertBefore(_overlayAction, msg.nextSibling);
    }
  }

  // Wall-clock start of the current outage (0 while connected).  Set
  // by the first ``onclose`` after a connect attempt fails, cleared by
  // ``auth_ok``.  Drives the overlay escalation below.
  let _outageSince = 0;
  // Once-a-second overlay refresh while disconnected: after
  // OVERLAY_ESCALATE_MS of failed reconnects the message gains the
  // elapsed time, a plain hint and a "Retry now" button, and during
  // an auth lockout it counts the wait down.  Cleared on ``auth_ok``.
  let _overlayTick = null;
  const OVERLAY_ESCALATE_MS = 8000;

  function _startOverlayTick() {
    if (_overlayTick) return;
    _overlayTick = setInterval(_refreshOverlay, 1000);
  }

  function _stopOverlayTick() {
    if (!_overlayTick) return;
    clearInterval(_overlayTick);
    _overlayTick = null;
  }

  // The server answered: any outage or lockout is over, so the overlay
  // escalation / lockout countdown stops.  So is what the previous
  // answer left for the close that was to follow it: a close that
  // never consumed it (the password dialog was open, or a wake-up
  // replaced the socket before its onclose ran) must not hand it to
  // this session's own close.
  function _endOutage() {
    _outageSince = 0;
    _lockedUntil = 0;
    _lockedRetryMs = 0;
    _preAuthErrorShown = false;
    _stopOverlayTick();
  }

  /**
   * Re-render the overlay text for the current disconnected state.
   *
   * Lockout wins (the server told us exactly how long to wait); then
   * an outage past OVERLAY_ESCALATE_MS gets the escalated wording
   * with the elapsed seconds and a "Retry now" button, so the user is
   * never left with a bare spinner and no idea whether waiting helps.
   * The tick only runs between ``onclose`` / ``auth_locked`` (which set
   * ``_outageSince`` / ``_lockedUntil``) and the server's next answer
   * (``_endOutage`` clears them and stops it).  A lockout that
   * has run out with no server answer hands over to the outage (or
   * cancelled-dialog) wording via ``_endLockout`` instead of counting
   * "0 s" forever.
   */
  function _refreshOverlay() {
    if (_lockedUntil && Date.now() < _lockedUntil) {
      _showLockedMsg(Math.ceil((_lockedUntil - Date.now()) / 1000));
      return;
    }
    if (_lockedUntil) _endLockout();
    if (!_outageSince) return;
    const elapsed = Date.now() - _outageSince;
    if (elapsed < OVERLAY_ESCALATE_MS) return;
    const msg = document.getElementById('kiss-server-loading-msg');
    if (!msg) return;
    msg.textContent =
      'Still trying to reach the ' +
      _productName() +
      ' server (' +
      Math.floor(elapsed / 1000) +
      ' s). ' +
      'Check that it is running on this machine.';
    _setOverlayAction('Retry now', _reconnectNowIfNeeded);
  }

  /**
   * The lockout deadline passed without a server answer clearing it.
   *
   * Only a server answer (``_endOutage``) resets ``_lockedUntil``, so an
   * expired lockout with the socket still down means the reconnect
   * scheduled for its end is failing (server gone, device offline).
   * Stop the countdown and hand the overlay to the state that now
   * applies: the cancelled-dialog explanation ("A password is
   * needed" + "Enter password"), or the outage wording, whose clock
   * starts at the lockout's end so "Still trying ..." + "Retry now"
   * follows OVERLAY_ESCALATE_MS later.  An open socket is about to
   * be answered by the server, so only the countdown ends.
   */
  function _endLockout() {
    const until = _lockedUntil;
    _lockedUntil = 0;
    if (_ws && _ws.readyState === WebSocket.OPEN) return;
    if (_promptDeclined) {
      _stopOverlayTick();
      _showPasswordNeeded();
      return;
    }
    if (_outageSince) return;
    _outageSince = until;
    _updateLoadingMsg(_hadAuthThenClosed || _offlineShell);
  }

  // Non-zero while the server has told us (via an ``auth_locked``
  // frame) that this source IP is rate-limited after too many failed
  // logins.  Holds the retry delay in milliseconds; consumed by the
  // ``onclose`` handler so the follow-up reconnect waits out the
  // lockout instead of hammering the server on the fast backoff, and
  // so the overlay keeps showing the lockout explanation rather than
  // the generic "starting ..." label.
  let _lockedRetryMs = 0;
  // Wall-clock end of the lockout (0 when not locked) for the countdown.
  let _lockedUntil = 0;
  // True after a pre-auth ``error`` frame was written onto the overlay
  // (e.g. "remote access is turned off"); the close that follows must
  // not replace that explanation with the generic "starting" label.
  let _preAuthErrorShown = false;

  /**
   * Replace the overlay text with the auth-lockout explanation.
   *
   * Shown when the server answers the handshake with ``auth_locked``:
   * without this the user would stare at a promptless "KISS Sorcar
   * Server is starting ..." spinner with no hint that the remote
   * password rate-limit is what is keeping the password modal away.
   * The lock is per source network (the tunnel collapses every
   * visitor onto one IP), so the wording does not blame the reader,
   * and the seconds count down once a second via the overlay tick.
   */
  function _showLockedMsg(secs) {
    const msg = document.getElementById('kiss-server-loading-msg');
    if (!msg) return;
    _setOverlayAction(null, null);
    msg.textContent =
      'Too many wrong passwords from this network. ' +
      'You can try again in ' +
      secs +
      ' s.';
  }

  // A page the service worker answered from its cache because the
  // server was unreachable carries the ``kiss-offline-shell`` meta
  // (see media/sw.js).  Its code may be older than what the server
  // now runs, so the first successful handshake reloads it — the one
  // reload the shim still performs, and only on a page that was never
  // live.  The sessionStorage flag survives that reload and stops a
  // loop when the page fetch keeps timing out (slow link) while the
  // WebSocket still comes up: the second cached load is kept.  A page
  // the server itself served clears the flag.
  //
  // The worker only holds a copy because the server was reachable
  // earlier, so a cached page is a reconnect from the user's point of
  // view and its overlay says so from the start (and keeps saying so
  // while the connection attempts fail).
  const _OFFLINE_RELOADED_FLAG = 'sorcar-offline-reloaded';
  const _offlineShell = !!document.querySelector(
    'meta[name="kiss-offline-shell"]',
  );
  let _reloadOnFirstAuth = false;
  if (_offlineShell) _updateLoadingMsg(true);
  // The commands flushed on a reconnected socket, kept until the
  // server's ``pong`` confirms it has taken them (see ``auth_ok``).
  let _inflight = [];
  // The frames posted while such a batch was unconfirmed (and every
  // frame posted after them): sent once, after a ``pong`` confirmed
  // the batch, and never part of a batch a reconnect re-sends.
  let _held = [];
  // @@singularity:confirm-waits@@
  // The frames a re-sent batch must never carry: the daemon cannot tell
  // a re-sent one from a new one.  It would run the user's action again
  // (a prompt, a Stop, which names no run and so would stop the task
  // started on its tab since, a scheduled job, a device login, a
  // keystroke, an Explorer
  // paste that names its copy afresh each time, a step Back or Forward
  // in the browser's history, a new browser page, a second tab of KISS
  // Office, a file opened in the
  // default browser or in its default application, a new project, a
  // daemon restart or
  // update, a machine added, removed, renamed or restarted (restarted
  // again once it is back up),
  // a Git, worktree, commit, pull request or connector action, a
  // sign-in step, a tunnel switched, signed in at its server again or
  // signed out, the sign-in that waits there abandoned (one another
  // surface started since),
  // a paid transcription, forced task update or model call of KISS
  // Office, a sync with Google (the second is refused while the first
  // runs, and the page would take the refusal for the answer), a file
  // or model usage
  // count, a click on a suggestion (its recorded time would move past
  // the task the user started from it)), take back
  // the folder or the model another surface picked for the chat since,
  // take a piece of a dictated utterance's audio for the next
  // one (the pieces must also stay ahead of the ``voiceTranscribe`` that
  // ends them), or refuse the second delivery of the change the first one
  // made (a promptlet edited or deleted, a custom model added or
  // deleted: a second delete would take the one of that name another
  // window added since, a skill,
  // an extension or a plugin checked and installed, or deleted, a
  // waiting message edited that the agent has read since).  Posted
  // while the daemon is unreachable (main.js holds prompts back once it
  // hears of the drop, but a socket is CLOSING before ``onclose`` says
  // so) such a frame waits in ``_held``, never in ``_pending``.  Every
  // other command of api.js changes nothing when delivered twice.
  // @@singularity:once-only-note@@
  const _ONCE_ONLY = new Set([
    'submit',
    'stop',
    'appendUserMessage',
    'editSteerMessage',
    'userAnswer',
    'newChat',
    'cronAction',
    'machineAction',
    'appAction',
    'addTrick',
    'editTrick',
    'deleteTrick',
    'saveMyModel',
    'deleteMyModel',
    'saveProject',
    'selectModel',
    'pickWorkDir',
    'setWorkDir',
    'recordFileUsage',
    'recommendationClicked',
    'recommendationSeen',
    'getTaskUpdate',
    'installSkill',
    'deleteSkill',
    'installPackage',
    'deletePackage',
    'voiceTranscribe',
    'voiceStream',
    'startCodexLogin',
    'setTunnelMode',
    'startTunnelLogin',
    'cancelTunnelLogin',
    'tunnelLogout',
    // @@singularity:once-only-private@@
    'openExternal',
    'openInBrowser',
    'openWithDefaultApp',
    'shareChat',
    'browserOpen',
    'officeOpen',
    'browserNavigate',
    'browserInput',
    'officeAi',
    'connectOpen',
    'googleSync',
    'terminalInput',
    'fsAction',
    'serverReset',
    'runUpdate',
    'updateWhenIdle',
    'updateModels',
    'gitAction',
    'worktreeAction',
    'autocommitAction',
    'createPrAction',
    'signinLogin',
    'signinPaste',
    'signinCancel',
  ]);
  try {
    if (_offlineShell) {
      _reloadOnFirstAuth =
        sessionStorage.getItem(_OFFLINE_RELOADED_FLAG) !== '1';
    } else {
      sessionStorage.removeItem(_OFFLINE_RELOADED_FLAG);
    }
  } catch (_e) {}

  // The daemon process this page first authenticated with, as GET
  // /api/daemon names it (``DAEMON_INSTANCE`` in web_server.py).
  // Reconnecting in place is right for a network blip but wrong after
  // ``install.sh`` updated or reinstalled KISS Sorcar: the restarted
  // daemon runs new code while the page still runs the JavaScript it
  // loaded before, so a reconnect that reaches a DIFFERENT daemon
  // process reloads the page once the new daemon is up.  Asked on
  // every auth_ok, after the queued commands were flushed.
  //
  // The answer is acted on only while the connection it was asked for
  // is still the live, authenticated one: a late answer after the
  // socket dropped again would reload a page whose unconfirmed batch
  // was just re-queued in memory (``_requeueUnconfirmed``) and lose it;
  // the next auth_ok asks again.  For the same reason a reload waits
  // for the ``pong`` that confirms the batch flushed on this
  // connection.  A request that fails (the link, a proxy's 5xx while
  // the daemon restarts) is retried with a bounded backoff for as long
  // as the connection stays up, so one lost probe cannot leave the
  // stale page running; an answer without a token (a daemon without
  // the endpoint) is final.
  let _daemonInstance = '';
  // A token that differs from ``_daemonInstance``, seen while the
  // flushed batch was still unconfirmed: reloaded on the ``pong``.
  let _pendingDaemonInstance = '';
  let _daemonCheckTimer = null;
  let _daemonCheckDelayMs = 0;
  const _DAEMON_RETRY_MIN_MS = 5000;
  const _DAEMON_RETRY_MAX_MS = 60000;
  // A probe that gets no answer (a proxy holding the request while the
  // socket stays up) is a lost probe too: past this deadline it is
  // aborted, which fails it into the retry below.
  const _DAEMON_PROBE_TIMEOUT_MS = 12000;

  function _checkDaemonInstance() {
    if (typeof fetch !== 'function' || !_authenticated) return;
    const sock = _ws;
    const abort = new AbortController();
    const deadline = setTimeout(() => abort.abort(), _DAEMON_PROBE_TIMEOUT_MS);
    let req;
    try {
      req = fetch('/api/daemon', {cache: 'no-store', signal: abort.signal});
    } catch (_e) {
      _clearTimer(deadline);
      _retryDaemonCheck(sock);
      return;
    }
    req
      .then(res => {
        if (res.ok) return res.json();
        if (res.status >= 500) throw new Error('daemon probe ' + res.status);
        return null;
      })
      .then(info => {
        _clearTimer(deadline);
        if (sock !== _ws || !_authenticated) return;
        _daemonCheckDelayMs = 0;
        const instance =
          info && typeof info.instance === 'string' ? info.instance : '';
        if (!instance) return;
        if (!_daemonInstance) {
          _daemonInstance = instance;
          return;
        }
        if (instance === _daemonInstance) return;
        _reloadForDaemon(instance);
      })
      .catch(() => {
        _clearTimer(deadline);
        _retryDaemonCheck(sock);
      });
  }

  // Reload the page for the daemon process *instance*, once the batch
  // flushed on this connection (if any) has been confirmed.  A socket
  // that is CLOSING (its ``onclose`` has not fired) reloads nothing:
  // a frame posted meanwhile waits in ``_pending`` for the next
  // connection, whose auth_ok asks again.  On an OPEN authenticated
  // socket ``_pending`` is always empty.
  function _reloadForDaemon(instance) {
    if (_ws.readyState !== WebSocket.OPEN) return;
    if (_inflight.length > 0 || _held.length > 0) {
      _pendingDaemonInstance = instance;
      return;
    }
    _pendingDaemonInstance = '';
    _daemonInstance = instance;
    try {
      window.location.reload();
    } catch (_e) {}
  }

  function _retryDaemonCheck(sock) {
    if (sock !== _ws || !_authenticated) return;
    _daemonCheckDelayMs = Math.min(
      _DAEMON_RETRY_MAX_MS,
      _daemonCheckDelayMs > 0 ? _daemonCheckDelayMs * 2 : _DAEMON_RETRY_MIN_MS,
    );
    _clearDaemonCheckTimer();
    _daemonCheckTimer = setTimeout(() => {
      _daemonCheckTimer = null;
      _checkDaemonInstance();
    }, _daemonCheckDelayMs);
  }

  // Every timer cancel of the shim: tolerant of a clearTimeout that
  // throws, because a cancel must never break a reconnect.
  function _clearTimer(id) {
    try {
      clearTimeout(id);
    } catch (_e) {}
  }

  function _clearDaemonCheckTimer() {
    if (_daemonCheckTimer === null) return;
    _clearTimer(_daemonCheckTimer);
    _daemonCheckTimer = null;
  }

  // The connection is gone: its pending retry and deferred reload go
  // with it (the next auth_ok asks the daemon again).
  function _stopDaemonCheck() {
    _clearDaemonCheckTimer();
    _daemonCheckDelayMs = 0;
    _pendingDaemonInstance = '';
  }

  // Half-open sockets: when the network path dies silently (Wi-Fi to
  // cellular hand-over, a NAT entry expiring, the laptop lid closing)
  // the browser keeps reporting the socket OPEN and no ``onclose``
  // ever fires, so the app would sit "connected" while every frame
  // is lost.  The server sends a ``heartbeat`` frame to every client
  // right after each of its own keep-alive pings (every 15 s, see
  // ``RemoteAccessServer._ping_one_ws``); a socket that has been
  // silent for ``_STALE_AFTER_MS`` is therefore dead and is dropped
  // here so the regular reconnect path (banner, backoff, resync on
  // re-auth) takes over.  Any frame counts as life, so a slow server
  // command cannot cause a false alarm.  The check runs from the
  // socket's creation (``connect``), not from ``auth_ok``: the server
  // heartbeats every connection whether or not it has authenticated,
  // and a socket whose upgrade stalls (no ``open``, no ``close``) or
  // whose auth answer never comes (the path died right after the
  // upgrade, or the answer was lost) would otherwise sit CONNECTING or
  // OPEN for ever with nothing to retry it — ``_reconnectNowIfNeeded``
  // takes both as healthy, and a cold load has no outage clock for
  // "Retry now".
  const _STALE_CHECK_MS = 15000;
  const _STALE_AFTER_MS = 45000;
  let _lastFrameAt = 0;
  let _staleTimer = null;
  // The reconnect backoff is forgiven only once a session has stayed
  // up this long.  Forgiving it on ``auth_ok`` let a daemon that
  // accepts the socket and then stalls or drops it during the replay
  // be retried every half second for as long as it kept failing.
  const _STABLE_AFTER_MS = 30000;
  let _stableTimer = null;

  function _stopStaleCheck() {
    if (_staleTimer !== null) {
      _clearTimer(_staleTimer);
      _staleTimer = null;
    }
    if (_stableTimer !== null) {
      _clearTimer(_stableTimer);
      _stableTimer = null;
    }
  }

  // The parts of a big frame the server sends in pieces (its
  // ``frame_parts``: a replayed transcript of megabytes goes out as
  // separate ``part`` frames of 64 KiB, numbered ``seq``, every one
  // but the last flagged ``more``), joined here so the page sees the
  // frame whole.  Each part is a frame, so the stale check above
  // counts the transfer as life however long it takes; one fragmented
  // WebSocket message would be silence until it was complete.
  let _parts = [];

  /**
   * Return *data* when it is an ordinary frame, the joined frame when
   * it is the last part of one, else null (a part, more to come).  A
   * part out of sequence (the connection is fresh and the start was
   * never seen) is dropped with what was gathered.
   */
  function _joinPart(data) {
    if (typeof data !== 'string' || data.indexOf('{"type": "part"') !== 0)
      return data;
    const part = JSON.parse(data);
    if (part.seq !== _parts.length) {
      _parts = [];
      if (part.seq !== 0) return null;
    }
    _parts.push(part.data); // join() reads a missing one as ''
    if (part.more === true) return null;
    const whole = _parts.join('');
    _parts = [];
    return whole;
  }

  // What a frame that carries several frames starts with (the
  // server's ``bundle_frame``): the frames that queued for this page
  // behind a send come as one, each on a line of its own, in order.
  // Only a page that says ``bundle`` in its ``auth`` frame is sent one.
  const _BUNDLE_HEAD = '{"type": "bundle"}\n';

  /** Return the frames the received frame *text* carries: itself, or the lines of a bundle. */
  function _bundleFrames(text) {
    if (typeof text !== 'string' || !text.startsWith(_BUNDLE_HEAD))
      return [text];
    return text.slice(_BUNDLE_HEAD.length).split('\n');
  }

  // The slices of a transcript (the server's ``Transcript``): a frame
  // with a long ``events`` list comes to a page that says ``slices``
  // in its ``auth`` frame as ``slice`` frames, each with a run of the
  // events under the transcript's ``id``, then the frame itself with
  // the last events and that id as ``sliced``.  Each is parsed as it
  // arrives, where the parts of the whole text were joined and parsed
  // at once.  ``_sliced`` is the id whose events are gathered.
  let _sliced = null;
  let _events = [];

  /**
   * Return the frame *msg* when it is an ordinary one, the frame with
   * all its events (and no ``sliced``) when it is the one its slices
   * belong to, else null: a slice, or a frame whose slices were not
   * gathered.  The slices of another transcript are dropped (the
   * server gave that one up).
   */
  function _joinSlice(msg) {
    const last = msg.type !== 'slice';
    if (last && msg.sliced === undefined) return msg;
    const id = last ? msg.sliced : msg.id;
    if (id !== _sliced) {
      _sliced = last ? null : id;
      _events = [];
      if (last) return null;
    }
    if (Array.isArray(msg.events)) {
      for (const event of msg.events) _events.push(event);
    }
    if (!last) return null;
    delete msg.sliced;
    msg.events = _events;
    _sliced = null;
    _events = [];
    return msg;
  }

  function _checkStale() {
    _staleTimer = null;
    // CLOSING or CLOSED: its ``onclose`` takes over.
    if (_ws.readyState > WebSocket.OPEN) return;
    if (Date.now() - _lastFrameAt >= _STALE_AFTER_MS) {
      _dropSocket(_ws);
      _onSocketClosed();
      return;
    }
    _staleTimer = setTimeout(_checkStale, _STALE_CHECK_MS);
  }

  // Neutralise *ws* so none of its late events reach the shim, then
  // close it.  Shared by connect() (replacing a dead socket on
  // wake-up) and the stale check.
  function _dropSocket(ws) {
    try {
      ws.onopen = null;
      ws.onmessage = null;
      ws.onclose = null;
      ws.onerror = null;
    } catch (_e) {}
    try {
      ws.close();
    } catch (_e) {}
  }

  // @@singularity:probe-socket@@
  // Offline app shell: the service worker served at ``/sw.js`` (see
  // ``_build_service_worker``) caches this page and its ``/media``
  // assets, so the app still opens — and stays on screen — when the
  // connection is slow, flaky or gone; a page load is served
  // network-first.  Best effort: browsers refuse
  // a worker fetched over a self-signed certificate (the LAN URL),
  // and the app must keep working without one.
  if (
    typeof navigator !== 'undefined' &&
    navigator.serviceWorker &&
    typeof navigator.serviceWorker.register === 'function'
  ) {
    try {
      navigator.serviceWorker
        .register('/sw.js', {updateViaCache: 'none'})
        .catch(() => {});
    } catch (_e) {}
  }

  // Deliver a server frame (or a synthesised ``daemonStatus`` post) to
  // the app as a window ``message`` event.  This shim script runs at
  // the TOP of the body script list, so the WebSocket regularly
  // authenticates while the HTML parser is still fetching
  // ``media/main.js`` — whose ``message`` listener therefore is not
  // registered yet.  A MessageEvent dispatched in that gap is silently
  // lost; the observed symptom was the one-shot
  // ``daemonStatus connected:true`` falling into it, leaving the
  // "KISS Sorcar Server is starting ..." overlay covering ``#app``
  // forever.  Queue events while the document is still parsing and
  // flush once DOMContentLoaded fires: every body script (main.js
  // included) has run by then, so the listener exists and ordering is
  // preserved.  The queue is decided ONCE here, by whether the parser
  // is still running: the browser sets readyState 'interactive' and
  // then fires DOMContentLoaded from a LATER task (HTML "the end", step
  // 4), so a frame arriving in that gap must keep queueing behind the
  // frames already waiting, not jump ahead of them.  A copy of this
  // script evaluated in a finished document (the jsdom tests) never
  // sees a DOMContentLoaded, so it starts with no queue at all.
  //
  // The app is drawn before it is filled: DOMContentLoaded hands out
  // what this script itself said about the connection (the
  // `daemonStatus` that uncovers the app and its composer), up to the
  // daemon's first frame.  That frame and all behind it, those that
  // arrive meanwhile included, wait for the frame that draws the app:
  // a daemon on this machine answers the first requests of main.js
  // before the parse has ended, and the Chats list of a long history
  // alone takes longer to draw than the rest of the start.  A page
  // that draws no frame (a hidden tab) hands them out after a second.
  // A page with no frame of the daemon waiting when its parse ends
  // keeps nothing back.
  let _preParseQueue = document.readyState === 'loading' ? [] : null;
  // Handling one of the frames that waited took the app long from
  // this many ms on (the Chats list of a long history takes 50).
  const _LONG_FRAME_MS = 8;

  /**
   * Hand the app the events that wait, in order.  After one whose
   * handling took long, a page that draws is handed the rest from a
   * further timer, so that what the long one put there is drawn before
   * they are handled; a frame that arrives meanwhile waits behind them.
   * A hidden page draws nothing and runs its timers once a second: it
   * is handed all of them in one go.
   */
  function _deliverWaiting() {
    const q = _preParseQueue;
    if (!q) return;
    _preParseQueue = null;
    while (q.length) {
      const began = Date.now();
      _dispatchToApp(q.shift());
      if (
        q.length &&
        !document.hidden &&
        Date.now() - began >= _LONG_FRAME_MS
      ) {
        _preParseQueue = q;
        setTimeout(_deliverWaiting, 0);
        return;
      }
    }
  }

  /** The frame that draws the app has begun: what waits goes out behind it. */
  function _deliverAfterFrame() {
    setTimeout(_deliverWaiting, 0);
  }

  /**
   * The parse has ended and main.js listens: hand out what waited, the
   * daemon's frames once the app is drawn.
   */
  function _onParsed() {
    const q = _preParseQueue;
    if (!q) return;
    while (q.length && q[0].type === 'daemonStatus') {
      window.dispatchEvent(new MessageEvent('message', {data: q.shift()}));
    }
    if (q.length) {
      requestAnimationFrame(_deliverAfterFrame);
      setTimeout(_deliverWaiting, 1000);
    } else {
      _preParseQueue = null;
    }
    // A password view that opened while the page was still parsing sat
    // in a hidden #app (main.js shows it on the `daemonStatus` handed
    // out just now), where its field could not take the keyboard.
    if (_authModalOpen()) document.getElementById('auth-modal-input').focus();
  }
  document.addEventListener('DOMContentLoaded', _onParsed, {once: true});
  // A document the asset load guard gave up (assetLoadGuard.js: an
  // asset never arrived, so its parse has no end and main.js does not
  // run) has nobody to deliver to: what waits is dropped, and nothing
  // more is handed out.  A main.js that ran before the asset that
  // never arrived would take the `daemonStatus` of a later connection
  // for word that the page is up, and uncover it.
  let _abandoned = false;
  window.addEventListener('kiss-load-abandoned', () => {
    _abandoned = true;
    _preParseQueue = null;
  });
  function _dispatchToApp(data) {
    if (_abandoned) return;
    if (_preParseQueue !== null) {
      _preParseQueue.push(data);
      return;
    }
    window.dispatchEvent(new MessageEvent('message', {data: data}));
  }

  function _scheduleReconnect() {
    if (_reconnectTimer !== null) return;
    // Exponential backoff with full jitter: 0.5-1s, 1-2s, 2-4s, ...
    // capped at 30-60s.  The first attempt is quick so a blip heals
    // at once (visibilitychange / online reconnect immediately
    // anyway, see _reconnectNowIfNeeded); the cap is high so a daemon
    // that is busy or stalled is not hammered every few seconds by
    // every open browser, and the jitter keeps the browsers that one
    // outage disconnected together from reconnecting in one burst.
    // The standalone app's popup window (kiss-app on macOS) is capped
    // at 5-10 s instead: one window on loopback is no load, and the
    // daemon takes the popup for closed while it is not connected
    // (a start handed to the running browser opens a second window
    // then; a windowless browser is quit), so it must be back soon
    // after a daemon restart.
    const cap = window.name === 'kiss-app-window' ? 5000 : 30000;
    const base = Math.min(cap, 500 * Math.pow(2, _reconnectAttempt));
    _reconnectAttempt++;
    _scheduleReconnectIn(base + Math.floor(Math.random() * base));
  }

  /** Replace the pending reconnect (if any) with one in *delayMs*. */
  function _scheduleReconnectIn(delayMs) {
    _clearTimer(_reconnectTimer);
    _reconnectTimer = setTimeout(_reconnectTimerFired, delayMs);
  }

  function _reconnectTimerFired() {
    _reconnectTimer = null;
    connect();
  }

  function _reconnectNowIfNeeded() {
    // Called from visibilitychange / pageshow / online handlers so a
    // user who left Safari for another app does not wait the full
    // backoff after returning, and by the overlay's "Retry now"
    // button (the escalated text and the button stay, the tick keeps
    // the seconds current; auth_ok or auth_required clears them).  We
    // treat CONNECTING as "in flight, don't disturb": connect() closes
    // the current socket first, so restarting a slow handshake on
    // every click would keep it from ever finishing.  CLOSED / CLOSING
    // / null all warrant an immediate attempt.
    if (
      _ws &&
      (_ws.readyState === WebSocket.OPEN ||
        _ws.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }
    if (_reconnectTimer !== null) {
      _clearTimer(_reconnectTimer);
      _reconnectTimer = null;
    }
    _reconnectAttempt = 0;
    connect();
  }

  // The password view (``#auth-modal``, built by web_server.py; "the
  // dialog" in the comments below) asks for the remote password.  It
  // is no window over the app: while it is open it is the page
  // (``body.auth-view-open``, main.css, lays nothing of the app out
  // with it), and the gate that hides ``#app`` hides it too.  A page
  // without its nodes has nowhere to ask and stays gated, as after
  // Cancel; the browser's own prompt() is never used.
  //
  // The dialog stays open until the server accepts the password
  // (``auth_ok`` calls ``_hideAuthModal``) or the user cancels: a
  // wrong password is reported INSIDE the dialog, with the typed
  // text kept and selected, instead of the dialog vanishing and a
  // generic spinner taking its place.
  //
  // ``_authPrompt`` is the one pending prompt promise.  Every
  // ``auth_required`` (and every silent reconnect while the dialog is
  // open — the server drops an idle unauthenticated socket after
  // 60 s) goes through ``_promptForPassword``, which returns early
  // while a prompt is pending: no duplicate listeners, no duplicate
  // ``auth`` frames, and the value the user is typing is never
  // cleared under them.
  let _authPrompt = null;
  // Pending interactive submission, never populated from cached credentials.
  let _authPassword = '';
  // The typed password of the ``auth`` frame the current socket has
  // not answered yet ('' for the stored-password probe); null on a
  // new socket until ``onopen`` and once ``auth_ok`` or
  // ``auth_required`` answered the frame.  The server judges one
  // ``auth`` at a time and reads a frame that follows an accepted one
  // as a command, whose wrong password ends the session: a password
  // typed meanwhile waits in ``_authPassword`` for that answer.
  let _authInFlight = null;
  // The localStorage key of the password the server last accepted, kept
  // for the next page load and for the other tabs of this origin.
  const _PASSWORD_KEY = 'sorcar-remote-pwd';

  function _storePassword(pwd) {
    try {
      localStorage.setItem(_PASSWORD_KEY, pwd);
    } catch (_e) {}
  }

  function _forgetStoredPassword() {
    try {
      localStorage.removeItem(_PASSWORD_KEY);
    } catch (_e) {}
  }

  // The password the current socket's ``auth`` frame carried.  The
  // server checks the password on EVERY frame of a password-
  // authenticated client, so ``_sendFrame`` repeats it in each one.
  // A browser on the daemon's own machine (http://127.0.0.1:8787) is
  // admitted without a password and keeps this empty: its frames go
  // out bare.
  let _sessionPassword = '';

  // The sign-in the server knows this page by, as far as it has said:
  // at load what the browser holds (the first ``auth`` frame carries
  // it), from ``auth_ok`` on the password of the frame the server
  // accepted ('' on a page it lets in without one), and null once it
  // says that nobody is signed in: it refused the frame
  // (``auth_required``) or ended the session (``auth_failed``).  A
  // socket that drops leaves it as it is: the server judges the
  // reconnect.  It is never read back from localStorage, where
  // another tab of the browser may have stored another sign-in since.
  // main.js tells one sign-in's Chats list from the next one's by it
  // (``signedInWith``).
  let _signedInWith = '';
  try {
    _signedInWith = localStorage.getItem(_PASSWORD_KEY) || '';
  } catch (_e) {}

  /** Send the JSON text *data* of one frame with the session password added. */
  function _sendFrame(data) {
    if (!_sessionPassword) {
      _ws.send(data);
      return;
    }
    const pwd = JSON.stringify({password: _sessionPassword}).slice(1, -1);
    _ws.send('{' + pwd + (data.length > 2 ? ',' : '') + data.slice(1));
  }
  // Detaches the pending prompt's listeners without resolving it;
  // set while a prompt is pending, used by ``_hideAuthModal`` so a
  // dialog hidden from outside (``auth_ok`` won on a reconnect with
  // a password stored by another tab) never leaves a stale prompt
  // that would make the next ``_promptForPassword`` a no-op.
  let _authPromptCancel = null;

  // True after the user cancelled the password dialog: the overlay then
  // says a password is needed and offers "Enter password", and the
  // ``auth_required`` of every quiet reconnect underneath (the server
  // drops idle unauthenticated sockets after 60 s) must NOT pop the
  // dialog back up.  Cleared by that button and by ``auth_ok``.
  let _promptDeclined = false;

  // What the server said as it shut this page out of its session (the
  // ``text`` of a post-auth ``auth_failed``), when that is more than
  // "Wrong password.": why the session ended, which no later frame
  // repeats.  The dialog that the reconnect's ``auth_required`` opens
  // shows it in its alert line, once; ``auth_ok`` drops it unshown.
  let _shutOutNote = '';

  function _showAuthModal() {
    const pending = new Promise(_runAuthModal);
    // Only a dialog that is waiting for the user is "pending".  A
    // page without the view resolves inside the executor, so
    // remembering its promise would make every later
    // ``_promptForPassword`` a no-op and leave the revealed app
    // ungated (SECURITY: the frontend gate must always re-prompt or
    // re-gate).
    if (_authPromptCancel) _authPrompt = pending;
    return pending;
  }

  function _runAuthModal(resolve) {
    const modal = document.getElementById('auth-modal');
    const input = document.getElementById('auth-modal-input');
    const okBtn = document.getElementById('auth-modal-ok');
    const cnclBtn = document.getElementById('auth-modal-cancel');
    if (!modal || !input || !okBtn || !cnclBtn) {
      resolve(null);
      return;
    }
    const wasOpen = modal.style.display === 'flex';
    if (!wasOpen) {
      input.value = '';
      _setAuthError('');
      modal.style.display = 'flex';
      document.body.classList.add('auth-view-open');
    }
    setTimeout(() => {
      try {
        input.focus();
        if (wasOpen) input.select();
      } catch (_e) {}
    }, 0);

    function cleanup() {
      okBtn.removeEventListener('click', onOk);
      cnclBtn.removeEventListener('click', onCancel);
      input.removeEventListener('keydown', onKey);
      _authPrompt = null;
      _authPromptCancel = null;
    }
    function onOk() {
      const v = input.value;
      cleanup();
      resolve(v);
    }
    function onCancel() {
      cleanup();
      _hideAuthModal();
      resolve(null);
    }
    function onKey(e) {
      if (e.key === 'Enter') {
        e.preventDefault();
        onOk();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        onCancel();
      }
    }
    okBtn.addEventListener('click', onOk);
    cnclBtn.addEventListener('click', onCancel);
    input.addEventListener('keydown', onKey);
    _authPromptCancel = cleanup;
  }

  function _hideAuthModal() {
    _authPassword = '';
    // @@singularity:visitor-sign-in-stop@@
    if (_authPromptCancel) _authPromptCancel();
    const input = document.getElementById('auth-modal-input');
    if (input) input.value = '';
    const modal = document.getElementById('auth-modal');
    if (modal) modal.style.display = 'none';
    document.body.classList.remove('auth-view-open');
    _setAuthError('');
  }

  function _authModalOpen() {
    const modal = document.getElementById('auth-modal');
    return !!(modal && modal.style.display === 'flex');
  }

  /** Write ``text`` into the dialog's ``role="alert"`` line ('' clears). */
  function _setAuthError(text) {
    const err = document.getElementById('auth-modal-error');
    if (err) err.textContent = text;
  }

  // The dialog's line while the reconnect an Unlock started keeps failing.
  const _UNREACHABLE = 'Cannot reach the server; retrying ...';

  /** Clear the ``_UNREACHABLE`` line: the server has answered. */
  function _dropUnreachableNote() {
    const err = document.getElementById('auth-modal-error');
    if (err && err.textContent === _UNREACHABLE) err.textContent = '';
  }

  // @@singularity:account@@
  // @@singularity:visitor-sign-in@@

  /**
   * Ask for the password (once) and send it on the current socket.
   *
   * Idempotent: while a prompt is pending this is a no-op, so a
   * repeated ``auth_required`` (reconnect with the dialog open) or a
   * wrong-password ``error`` re-uses the open dialog.  On Cancel the
   * app is re-gated behind the overlay, which then explains that a
   * password is needed and offers "Enter password" to re-open the
   * dialog — never a spinner that pretends the server is starting.
   */
  function _promptForPassword() {
    if (_authPrompt) return;
    _showAuthModal().then(_onPasswordEntered);
  }

  /**
   * Gate the app behind the overlay after a cancelled password dialog.
   *
   * The overlay explains why (never a spinner that pretends the server
   * is starting) and offers "Enter password" to re-open the dialog.
   */
  function _showPasswordNeeded() {
    _promptDeclined = true;
    _dispatchDisconnected(false);
    const msg = document.getElementById('kiss-server-loading-msg');
    if (msg) msg.textContent = 'A password is needed to use this server.';
    _setOverlayAction('Enter password', _reopenPasswordPrompt);
  }

  function _onPasswordEntered(pwd) {
    if (pwd === null) {
      _showPasswordNeeded();
      return;
    }
    // Kept out of localStorage until ``auth_ok``: every other tab of
    // this origin probes with the stored password on its next
    // reconnect, and the server counts each non-empty wrong guess
    // against the device's lockout, so a typo stored here would be
    // replayed (and counted) once per open tab.
    _authPassword = pwd;
    if (_ws && _ws.readyState === WebSocket.OPEN) {
      // Behind a frame in flight it waits for the answer:
      // ``auth_required`` sends it then, ``auth_ok`` drops it.
      if (_authInFlight === null) _sendTypedAuth();
    } else {
      // The server dropped the idle socket while the user typed;
      // ``_authPassword`` goes out in ``onopen`` of the reconnect.
      _reconnectNowIfNeeded();
    }
  }

  /** Send the pending typed password as the open socket's ``auth`` frame. */
  function _sendTypedAuth() {
    _authInFlight = _authPassword;
    _sessionPassword = _authPassword;
    _ws.send(
      JSON.stringify({
        type: 'auth',
        password: _authPassword,
        parts: true,
        bundle: true,
        slices: true,
      }),
    );
  }

  /** "Enter password" on the overlay after a Cancel: show the dialog again. */
  function _reopenPasswordPrompt() {
    _promptDeclined = false;
    _setOverlayAction(null, null);
    _dispatchConnected();
    _promptForPassword();
    _reconnectNowIfNeeded();
  }

  // Tell main.js the daemon is reachable, naming the commands whose
  // delivery is still owed (``unconfirmed``): the ones queued for the
  // next flush, the flushed batch no ``pong`` has confirmed yet
  // (re-sent on the next connection if this one dies first) and the
  // frames held back behind it.  A reconnect settles the optimistic
  // state main.js keeps for a command (a new tab's shield, see its
  // ``pendingOpenTabs``) by the daemon's ``ready`` reply, unless the
  // command is among these: the daemon has not answered it because it
  // has not received it yet, and will.
  function _dispatchConnected() {
    _dispatchToApp({
      type: 'daemonStatus',
      connected: true,
      unconfirmed: _pending
        .concat(_inflight, _held)
        .map(data => JSON.parse(data)),
    });
  }

  // The requests main.js gives up the moment it hears that the daemon is
  // unreachable: a pending file save ("Save failed: the server connection
  // dropped"; it starts no other until the daemon is back), whatever
  // the Explorer or the Source Control view awaited a reply to ("the
  // pending Explorer/Git action was not completed. Try again once it
  // reconnects"; its reply would find no request any more), a
  // project's save ("The server connection dropped before this save was
  // confirmed"; the Projects page unlocks the form of a new project for
  // another try) and what the Machines pane
  // asked of a machine ("The daemon of this machine went away before it
  // answered.": the row is free for another try, and a restart sent
  // later would come on top of that one).  One still waiting here is
  // no longer owed: sent
  // later, it would write the file the user was told had not been saved
  // (their retry then refused as a conflict with it) or run the action
  // behind the user, whose retry would run it a second time (a second
  // project).  An action posted under the banner that
  // follows is held for the ``pong`` of the next connection
  // (``_ONCE_ONLY``) and is given up likewise if that one drops first.
  // Given up too, the check of a transcript's file links
  // (``checkPaths``): main.js forgets the unanswered ones and asks them
  // again on the next connection, where one still waiting here would
  // be answered as well, and it tells the answers apart by their order
  // alone.  So are the reads of a lazy panel's events and of a replayed
  // picture (``getTaskEvents``, ``getReplayImage``): main.js asks them
  // again under a new token at every drop, and a copy still waiting
  // here would go out beside it, once more for every drop.  So are the
  // edits of a task's tags and budget (``setTaskTags``,
  // ``setTaskBudget``): main.js frees their row at the drop for
  // another try, which a copy still waiting here would undo.  And the
  // app of KISS Office a tile asked for (``officeOpen``): main.js
  // forgets at a drop which apps it asked for, so that their tiles ask
  // again; one still waiting here would reach the daemon together with
  // the app pressed next, and the daemon opens one app at a time for a
  // page.  And a sync with Google (``googleSync``): main.js answers
  // every sync it asked for at a drop, as lost; one still waiting here
  // would run behind the user, whose next press would be refused while
  // it does.
  // @@singularity:given-up-note@@
  const _GIVEN_UP_AT_DROP = new Set([
    'saveFile',
    'fsAction',
    'gitAction',
    'gitShow',
    'saveProject',
    'checkPaths',
    'getTaskEvents',
    'getReplayImage',
    'setTaskTags',
    'setTaskBudget',
    'officeOpen',
    'googleSync',
    // @@singularity:given-up-private@@
    'machineAction',
  ]);

  function _stillOwed(data) {
    return !_GIVEN_UP_AT_DROP.has(JSON.parse(data).type);
  }

  // Tell main.js the daemon is unreachable; *reconnecting* when the app
  // was authenticated and on screen in this page, where it stays under
  // a banner.
  function _dispatchDisconnected(reconnecting) {
    _pending = _pending.filter(_stillOwed);
    _inflight = _inflight.filter(_stillOwed);
    _held = _held.filter(_stillOwed);
    _dispatchToApp({
      type: 'daemonStatus',
      connected: false,
      reconnecting: reconnecting,
    });
  }

  window.acquireTransport = function () {
    return {
      postMessage: function (msg) {
        const data = JSON.stringify(msg);
        // While a reconnect batch awaits its ``pong`` (on this
        // connection or, once re-sent, on a later one) the frame waits
        // behind it: it goes out once, when the batch is confirmed
        // (see ``pong``).
        if (_inflight.length > 0 || _held.length > 0) {
          _held.push(data);
        } else if (_ws && _ws.readyState === WebSocket.OPEN && _authenticated) {
          _sendFrame(data);
        } else if (_ONCE_ONLY.has(msg && msg.type)) {
          _held.push(data);
        } else {
          _pending.push(data);
        }
      },
      // Send *msg* now, on the connection that is up, or not at all
      // (false).  For what only that connection can use: a terminal's
      // keystrokes are for the shell attached to it (terminalTab.js).
      // In the queues above they would go out on a later connection.
      postLive: function (msg) {
        if (!_authenticated || _ws.readyState !== WebSocket.OPEN) return false;
        // @@singularity:live-pass@@
        _sendFrame(JSON.stringify(msg));
        return true;
      },
      getState: function () {
        return _state;
      },
      setState: function (s) {
        // @@singularity:account-left@@
        _state = s;
        try {
          sessionStorage.setItem('sorcar-state', JSON.stringify(s));
        } catch (_e) {}
      },
      // The sign-in the server knows this page by: a password or a
      // session token, '' when it asks for none, null when nobody is
      // signed in (``_signedInWith``).
      signedInWith: function () {
        return _signedInWith;
      },
      // @@singularity:probe@@
    };
  };

  // A connection that went away while its ``pong`` was still awaited
  // proves nothing about the batch flushed on it: the next connection
  // sends the batch again.  The frames held back behind it (never sent
  // yet) stay in ``_held`` until that re-sent batch is confirmed: a
  // ``submit`` among them is not replayable (``_ONCE_ONLY``), and a
  // second lost ``pong`` must not send it twice.
  function _requeueUnconfirmed() {
    // @@singularity:connection-gone@@
    if (_inflight.length === 0) return;
    _pending = _inflight.concat(_pending);
    _inflight = [];
  }

  // Shared by the socket's ``onclose`` and the stale-socket check
  // (``_checkStale``), which drops a half-open socket that will never
  // fire ``onclose`` on its own.
  function _onSocketClosed() {
    // Latch "we had a real session and then lost it": the status
    // surface below says "Reconnecting" rather than "starting", and
    // main.js keeps the app on screen under a banner.  Only a socket
    // that had completed its auth handshake counts — a fresh page
    // that never authenticated has nothing on screen to keep.
    if (_authenticated) _hadAuthThenClosed = true;
    _authenticated = false;
    _requeueUnconfirmed();
    _stopStaleCheck();
    _stopDaemonCheck();
    if (_lockedRetryMs > 0) {
      // This close follows an ``auth_locked`` frame: the server is
      // rate-limiting this IP after too many failed logins.  Keep
      // the lockout explanation on the overlay (do NOT overwrite it
      // with the generic label below) and hold off reconnecting
      // until the server-provided lockout expiry — the fast backoff
      // would only harvest more silent refusals.  The wake-up
      // listeners may still reconnect earlier; the server then just
      // re-sends ``auth_locked`` with a fresher ``retry_after``.
      const lockedDelay = _lockedRetryMs;
      _lockedRetryMs = 0;
      _dispatchDisconnected(false);
      _scheduleReconnectIn(lockedDelay);
      return;
    }
    if (_authPrompt || _authModalOpen()) {
      // The server drops an idle unauthenticated socket after 60 s.
      // The user is still typing the password: keep the dialog (and
      // the typed text) exactly as it is, say nothing on the overlay,
      // and reconnect underneath; the reconnect's ``auth_required``
      // is a no-op on the open dialog and the Unlock sends on the
      // new socket.  With no prompt pending the user already pressed
      // Unlock and the reconnect it started failed: re-arm the dialog
      // and say why, so Cancel, Escape and a second Unlock (which
      // reconnects at once) work while the server is unreachable.
      if (!_authPrompt) {
        _promptForPassword();
        _setAuthError(_UNREACHABLE);
      }
      _scheduleReconnect();
      return;
    }
    if (_preAuthErrorShown || _promptDeclined) {
      // The overlay already explains why the server refused us (or
      // that a password is needed); a spinner label would hide that.
      // Keep retrying quietly.
      _preAuthErrorShown = false;
      _scheduleReconnect();
      return;
    }
    if (!_outageSince) _outageSince = Date.now();
    _startOverlayTick();
    // Switch the overlay text BEFORE re-revealing it: once this page
    // has had a successful handshake (or came from the worker's cache,
    // which only exists because the server was reachable before) every
    // overlay appearance is a reconnect from the user's perspective.
    // Past OVERLAY_ESCALATE_MS the tick owns the text (elapsed time,
    // hint, "Retry now"); do not flip it back to the bare label.
    if (Date.now() - _outageSince < OVERLAY_ESCALATE_MS) {
      _updateLoadingMsg(_hadAuthThenClosed || _offlineShell);
    }
    // Tell the app the socket is down.  Symmetric to the ``auth_ok``
    // dispatch above.  ``reconnecting: true`` — the
    // app was authenticated and on screen in THIS page — makes
    // ``main.js`` keep ``#app`` visible under a slim "Reconnecting
    // ..." banner instead of covering it with the full-screen
    // overlay: a flaky link must not blank the app every few
    // seconds.  A page that never authenticated has nothing to show
    // and keeps the full overlay.  The banner also tells the user
    // that sending is on hold (``main.js`` holds prompts back while
    // the daemon is down); on the next ``auth_ok`` main.js sends
    // ``ready`` again and the server resyncs everything in place.
    _dispatchDisconnected(_hadAuthThenClosed);
    _scheduleReconnect();
  }

  function connect() {
    // @@singularity:account-dial@@
    // Neutralise the previous socket BEFORE we install a fresh one.
    // On iOS Safari the OS may kill the underlying WebSocket while
    // the tab is backgrounded; when JS resumes, the wake-up listeners
    // (visibilitychange / focus / pageshow) frequently fire BEFORE
    // the queued ``onclose`` of the dead socket.  If we don't clear
    // the old handlers, that late ``onclose`` will run against the
    // module-level ``_ws`` we just replaced -- it would call
    // ``_scheduleReconnect()`` (overwriting the in-flight new socket
    // after the backoff fires) and any late ``onopen``/``onmessage``
    // on the old socket would ``_ws.send(...)`` on the new one.
    // Nulling the handlers and closing the old socket here makes the
    // replacement atomic from the rest of the shim's perspective.
    if (_ws) {
      // Nulling ``onclose`` below also discards the latch it would
      // have taken: when the wake-up listeners win the race against
      // the dead socket's queued ``onclose`` (the common mobile Safari
      // case), an authenticated session is being replaced right here,
      // so record the loss now and tell the app, exactly as the
      // ``onclose`` would have: without the ``connected: false`` the
      // app never learns the session dropped, so it would not send
      // ``ready`` again on the replacement's ``auth_ok`` and miss the
      // resync.  (No reconnect is scheduled here: this IS the
      // reconnect.)
      if (_authenticated) {
        _hadAuthThenClosed = true;
        _updateLoadingMsg(true);
        _dispatchDisconnected(true);
      }
      _requeueUnconfirmed();
      _dropSocket(_ws);
    }
    _stopStaleCheck();
    _stopDaemonCheck();
    // Plain ``ws://`` on a plain ``http://`` page (the daemon's own
    // machine, http://127.0.0.1:PORT); ``wss://`` everywhere else.
    // The popup window of the macOS standalone app (kiss-app, named
    // by media/appWindow.html) marks its connection: the daemon quits
    // a browser whose popup closed (kiss.server.standalone_app).  It
    // names its window's bounds too, by which the daemon finds the
    // window among the browser's and sees it close: left, top, width
    // and height in screen points, as the window server has them.
    const scheme = location.protocol === 'https:' ? 'wss://' : 'ws://';
    const bounds = [
      window.screenX,
      window.screenY,
      window.outerWidth,
      window.outerHeight,
    ];
    const query =
      window.name === 'kiss-app-window'
        ? '?appWindow=1&bounds=' + bounds.join(',')
        : '';
    _ws = new WebSocket(scheme + location.host + '/ws' + query);
    _authenticated = false;
    _authInFlight = null;
    _lastFrameAt = Date.now();
    _staleTimer = setTimeout(_checkStale, _STALE_CHECK_MS);

    _ws.onopen = function () {
      // A password typed while the socket was down (still pending,
      // so not stored yet) wins over the stored one.
      _authInFlight = _authPassword;
      let pwd = _authInFlight;
      if (!pwd) {
        try {
          pwd = localStorage.getItem(_PASSWORD_KEY) || '';
        } catch (_e) {}
      }
      _sessionPassword = pwd;
      // `parts`: this page joins the parts of a big frame (_joinPart);
      // `bundle`: it takes several frames in one (_bundleFrames);
      // `slices`: it gathers the slices of a transcript (_joinSlice).
      _ws.send(
        JSON.stringify({
          type: 'auth',
          password: pwd,
          parts: true,
          bundle: true,
          slices: true,
        }),
      );
      _lastFrameAt = Date.now();
      _parts = [];
      _sliced = null;
      _events = [];
    };

    _ws.onmessage = function (event) {
      _lastFrameAt = Date.now();
      // @@singularity:probe-frame@@
      const text = _joinPart(event.data);
      if (text === null) return;
      const frames = _bundleFrames(text);
      const last = frames.length - 1;
      for (let i = 0; i < last; i++) {
        // A frame that cannot be handled is still reported, and does
        // not take the rest of its bundle with it.
        try {
          _onFrame(frames[i]);
        } catch (err) {
          setTimeout(() => {
            throw err;
          });
        }
      }
      _onFrame(frames[last]);
    };

    const _onFrame = function (text) {
      const msg = JSON.parse(text);
      if (msg.type === 'heartbeat') return;
      if (msg.type === 'auth_ok') {
        // The server accepted the frame in flight: a password typed
        // after it was never sent and gives way to the one accepted.
        if (_authPassword) _authPassword = _authInFlight || '';
        _authInFlight = null;
        // An interactive login the server accepted: store it for the
        // next page load (the offline-shell reload below included) and
        // for the other tabs of this origin.
        if (_authPassword) _storePassword(_authPassword);
        // @@singularity:account-moved@@
        if (_reloadOnFirstAuth) {
          // A page the service worker served from its offline cache
          // may run code older than the server's: reload it once, now
          // that the server is reachable.  Nothing posted so far
          // matters — the overlay kept the app off screen, so the
          // queue holds only the boot commands the fresh page repeats.
          // The guard is written first: a page that cannot record the
          // reload (storage quota) keeps running its cached code, as a
          // second cached load does, since the next load would find no
          // guard and reload again, for as long as the page fetch fails.
          _reloadOnFirstAuth = false;
          let guarded = false;
          try {
            sessionStorage.setItem(_OFFLINE_RELOADED_FLAG, '1');
            guarded = true;
          } catch (_e) {}
          if (guarded) {
            try {
              window.location.reload();
            } catch (_e) {}
            return;
          }
        }
        // Recover from a server restart / network blip in place: the
        // page keeps its state and main.js, on the ``daemonStatus``
        // dispatched below, sends ``ready`` again so the server pushes
        // what changed while the socket was down.  No reload — that
        // would repaint the whole app on every blip.
        _hadAuthThenClosed = false;
        _authenticated = true;
        _signedInWith = _sessionPassword;
        _stableTimer = setTimeout(() => {
          _stableTimer = null;
          _reconnectAttempt = 0;
        }, _STABLE_AFTER_MS);
        _endOutage();
        _promptDeclined = false;
        _shutOutNote = '';
        _setOverlayAction(null, null);
        // WebSocket auth is invisible to the browser's login heuristics.
        // Complete an interactive login explicitly; otherwise Terminal's
        // later xterm fetch looks like its successful form submission and
        // opens Save Password there. Never re-offer on silent reconnects.
        if (
          _authPassword &&
          window.PasswordCredential &&
          navigator.credentials
        ) {
          try {
            navigator.credentials
              .store(
                new PasswordCredential({
                  id: 'remote',
                  password: _authPassword,
                }),
              )
              .catch(() => {});
          } catch (_e) {
            /* Password saving must not block authentication. */
          }
        }
        _hideAuthModal();
        // Everything the page posted while the connection was down
        // (a settings save, a model change, a closed tab, ...) goes
        // out now, on the new connection, in the order it was posted.
        // The server handles a connection's commands one at a time, so
        // its ``pong`` proves it has taken every command sent before
        // the ``ping``; until then the batch stays in ``_inflight`` and
        // a connection that dies first re-sends it on the next one
        // (at-least-once: a settings save may be applied twice, never
        // silently lost).  A frame the page posts before the ``pong``
        // is held back behind the batch (see ``postMessage``) through
        // every reconnect until a ``pong`` confirms it: sent once,
        // after it, so a re-sent batch never overwrites a newer change
        // and a ``submit`` posted meanwhile never runs twice.  A
        // ``submit`` never sits in the batch itself (``_ONCE_ONLY``):
        // the ``ping`` goes out for the held frames alone as well.
        const batch = _pending;
        _pending = [];
        for (let i = 0; i < batch.length; i++) _sendFrame(batch[i]);
        if (batch.length > 0 || _held.length > 0) {
          _inflight = batch;
          _sendFrame(JSON.stringify({type: 'ping'}));
        }
        // Hide the "KISS Sorcar Server is starting ..." overlay now
        // that the WebSocket is authenticated: the ``daemonStatus``
        // post is synthesised here (the daemon is this WSS server) as
        // the window ``message`` event ``media/main.js`` listens for.
        // Without this the overlay covers ``#app`` forever and the
        // user only ever sees "KISS Sorcar Server is starting ...".
        // On a reconnect main.js answers this with a fresh ``ready``
        // (its ``daemonWasDown`` path), which is what resyncs the
        // page: it goes out after the batch above, so a queued change
        // is applied before the server replays state to this client.
        _dispatchConnected();
        _checkDaemonInstance();
        return;
      }
      if (msg.type === 'pong') {
        // The server has taken the whole batch flushed on this
        // connection; nothing is owed any more, and the frames held
        // back behind it go out now, in the order they were posted.
        // A reload that waited for this confirmation (a new daemon
        // process) goes ahead.
        _inflight = [];
        const held = _held;
        _held = [];
        for (let i = 0; i < held.length; i++) _sendFrame(held[i]);
        // @@singularity:confirmed@@
        if (_pendingDaemonInstance) _reloadForDaemon(_pendingDaemonInstance);
        return;
      }
      if (msg.type === 'auth_required') {
        // Only the frame in flight was judged: a password the user
        // typed after it (Unlock before this answer) stays pending.
        const refused = _authInFlight;
        _authInFlight = null;
        if (_authPassword === refused) _authPassword = '';
        // Stored password (if any) was rejected; drop it so a refresh
        // re-prompts instead of silently retrying the bad value.
        _forgetStoredPassword();
        _signedInWith = null;
        // @@singularity:account-refused@@
        // @@singularity:visitor-sign-in-buttons@@
        // Reveal ``#app`` so the auth modal (which lives INSIDE #app
        // in the chat.html template — see the ``AUTH_MODAL`` template
        // placeholder substituted by ``_build_html``) is no longer
        // hidden by its display:none parent.  Without this
        // dispatch a password-protected webapp shows the loading
        // overlay forever and the user can never enter their
        // password.  Symmetric to the auth_ok dispatch above — both
        // states prove the server is reachable.
        //
        // SECURITY — ``_onPasswordEntered`` re-gates the app
        // (``connected: false``) when the prompt is cancelled, so the
        // reveal never exposes the unauthenticated webapp.
        // The server answered, so any outage is over: stop the
        // overlay escalation / lockout countdown.
        _endOutage();
        if (_promptDeclined) {
          // The user closed the dialog earlier; the overlay still says
          // a password is needed and how to enter it.  Do not pop the
          // dialog back up on every reconnect.
          _showPasswordNeeded();
          return;
        }
        _setOverlayAction(null, null);
        _dispatchConnected();
        if (_authPassword) {
          // That pending password is this socket's second ``auth``;
          // the dialog waits for its answer, as after any Unlock.
          _sendTypedAuth();
          _dropUnreachableNote();
          return;
        }
        _promptForPassword();
        // The server answers a wrong FIRST ``auth`` with this frame, not
        // with ``error``: say so when that was a typed password.  A
        // page the server shut out reads why (``_shutOutNote``).
        if (refused) _setAuthError('That password is not correct. Try again.');
        else if (_shutOutNote) _setAuthError(_shutOutNote);
        else _dropUnreachableNote();
        _shutOutNote = '';
        return;
      }
      if (
        msg.type === 'error' &&
        msg.code === 'auth_failed' &&
        _authenticated
      ) {
        // The password was changed or cleared (Settings > Remote
        // password, or install.sh on a fresh install) after this
        // socket authenticated: the server shut the session out, at
        // its next frame or without one, and is closing the socket.
        // Forget the stale password so the reconnect probes with the
        // uncounted empty one and gets the password dialog (or, with
        // remote access off, the refusal), not a counted wrong guess.
        _forgetStoredPassword();
        _authPassword = '';
        _sessionPassword = '';
        _signedInWith = null;
        // A session the server ended for another reason: the text says
        // which, and the dialog of the reconnect shows it.
        _shutOutNote = msg.text === 'Wrong password.' ? '' : msg.text;
        // @@singularity:account-shut-out@@
        return;
      }
      if (
        msg.type === 'remotePasswordChanged' &&
        _sessionPassword &&
        typeof msg.password === 'string'
      ) {
        // This page saved a new remote password (Settings > Remote
        // password) and is the one client told it back.  Adopt it
        // before the page sends another frame: the server checks the
        // password on every frame of a page it admitted by password,
        // so the old one would be refused and this session shut out.
        // A page that holds no password (the browser on the daemon's
        // machine, served without one) keeps sending bare frames.
        // An EMPTY password (remote access turned off) is told only
        // to a page served without one; it gets here when that page
        // still holds a password in localStorage (typed before
        // loopback pages stopped being asked for one, say): forget
        // it, so that no later frame or page load repeats it.  A
        // page admitted by password is shut out with ``auth_failed``
        // (above) instead.
        _sessionPassword = msg.password;
        if (msg.password) {
          _storePassword(msg.password);
        } else {
          _authPassword = '';
          _forgetStoredPassword();
        }
      }
      if (msg.type === 'error' && !_authenticated) {
        // Pre-auth errors are the server's last word before it closes
        // the socket.  A wrong password (``code: 'auth_failed'``) is
        // reported inside the still-open dialog — the typed text is
        // kept and selected so the user can retype at once — and the
        // stored copy is dropped so the reconnect's probe is the
        // uncounted empty one, not a second wrong guess.  Any other
        // pre-auth error (e.g. remote access disabled) replaces the
        // overlay spinner text so the user is told why.  The server
        // answered, so any outage is over: stop the overlay escalation
        // / lockout countdown, else the next tick overwrites the
        // explanation with "Still trying to reach ..." and a stale
        // "Retry now" button.
        _endOutage();
        _setOverlayAction(null, null);
        const text = (msg.text && String(msg.text)) || 'Something went wrong.';
        if (msg.code === 'auth_failed') {
          _authPassword = '';
          _forgetStoredPassword();
          if (_authModalOpen()) {
            _setAuthError(text);
            _promptForPassword();
            return;
          }
        }
        const over = document.getElementById('kiss-server-loading-msg');
        if (over) over.textContent = text;
        _preAuthErrorShown = true;
        _dispatchDisconnected(false);
        return;
      }
      if (msg.type === 'auth_locked') {
        // The server refused the handshake because this source IP is
        // rate-limited after too many failed logins (behind the
        // cloudflared tunnel EVERY visitor shares one loopback IP, so
        // this can be someone else's guesses).  The server closes the
        // socket right after this frame.  Explain the wait on the
        // overlay and remember the retry delay so ``onclose`` waits
        // out the lockout instead of reconnecting on the fast backoff
        // — the eventual reconnect gets ``auth_required`` again and
        // the password modal finally appears.
        // The typed password may be the guess that tripped the lock, and
        // every wrong one is counted: never send it again unasked.
        _authPassword = '';
        let secs = Math.ceil(Number(msg.retry_after));
        if (!(secs > 0)) secs = 60;
        _lockedRetryMs = secs * 1000;
        _lockedUntil = Date.now() + _lockedRetryMs;
        _showLockedMsg(secs);
        _startOverlayTick();
        // Re-gate the app while we wait (idempotent when the loading
        // overlay is already up, e.g. on a fresh page load).
        _dispatchDisconnected(false);
        return;
      }
      // SECURITY — never forward server data frames to the app before
      // the connection is authenticated.  ``auth_ok`` / ``auth_required``
      // are handled above; any other frame that arrives while
      // ``_authenticated`` is false must be dropped so an unauthenticated
      // client can never act on backend data (defense in depth — the
      // server does not send data pre-auth, but a bug or a hostile proxy
      // must not be able to bypass the remote-password gate this way).
      if (!_authenticated) return;
      // @@singularity:account-named@@
      const whole = _joinSlice(msg);
      if (whole !== null) _dispatchToApp(whole);
    };

    _ws.onclose = _onSocketClosed;

    _ws.onerror = function () {};
  }

  // Wake-up listeners — mobile Safari pauses JS in backgrounded tabs,
  // so a scheduled ``setTimeout(connect, ...)`` may not fire until the
  // user returns.  These events fire AS SOON AS the user comes back,
  // triggering an immediate reconnect instead of waiting for the
  // backoff timer.  Without them the user would stare at the loading
  // overlay for the remainder of the (paused) backoff after every
  // app-switch round-trip.
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      _reconnectNowIfNeeded();
    }
  });
  // ``pageshow`` covers Safari's bfcache restore, which does not
  // fire ``visibilitychange``.
  window.addEventListener('pageshow', () => {
    _reconnectNowIfNeeded();
  });
  window.addEventListener('online', () => {
    _reconnectNowIfNeeded();
  });
  // ``focus`` is the universal fallback for older mobile browsers
  // that ignore visibilitychange/pageshow under certain conditions.
  window.addEventListener('focus', () => {
    _reconnectNowIfNeeded();
  });

  connect();
})();

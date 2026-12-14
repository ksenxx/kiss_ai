/* global sessionStorage */
// Reloads the remote webapp when one of its own page assets fails to
// load.  A page script that never arrives leaves the app half-booted
// (with api.js missing, main.js throws at ``createSorcarApi`` and the
// loading overlay covers #app for good while the WebSocket
// authenticates happily); a stylesheet that never arrives leaves it
// unstyled for its whole lifetime (without remote-codex.css the
// docked history panel is main.css's 90vw drawer, open on top of the
// chat).  Chromium aborts every in-flight request with
// ERR_NETWORK_CHANGED when the network path changes during the load
// (a Wi-Fi/cellular hand-over on a phone; on a busy CI host, the
// veth links of other jobs' containers), so this is a transient a
// reload fixes.  Load errors do not bubble, but a capture-phase
// listener on window still sees them.  The reload timestamps in
// sessionStorage stop a reload loop when an asset is really broken:
// up to three reloads per 30 s, then the failure stays visible.  (One
// change can outlast a single reload: in the full-suite run of
// 2026-10-11 the reloaded page's remote-codex.css was aborted too and
// a one-reload budget left the chat under the drawer.)  The reload is
// immediate, from inside the error event: a reload deferred to a
// timer lets the broken document go on booting (main.js runs, the
// WebSocket opens) with requests in flight that the reload then
// aborts, after which Chromium has failed the reloaded page's own
// assets with ERR_TOO_MANY_RETRIES.
//
// _build_html inlines this file as the first thing in <head> (the
// HEAD_SCRIPT placeholder of media/chat.html), before the stylesheet
// links: a stylesheet's error event is dispatched asynchronously once
// its fetch fails, so a listener installed by a later script could
// miss it, and a <script src> that itself fails to load could not
// guard anything.
//
// Only the page's own assets count: same-origin ``<script src>`` and
// ``<link rel=stylesheet>`` that fail while the document is still
// parsing.  Assets main.js adds later on demand (the Monaco editor
// from its CDN, the voice model, the swapped highlight theme sheet)
// have their own fallbacks and must not restart the app.
//
// An asset whose response stalls (a dead link the browser has not
// noticed: no error, no end) fires no event at all, and the parser
// waits for a script like that for good, the transport queueing
// every message for a parse that never ends.  A minute of parsing in
// which no asset arrives reloads the page too, at most twice in a
// row: that count is kept until a document has parsed.  The document
// after those, or the first one of a tab whose storage keeps no
// count, is given up: it is stopped, the transport is told to keep
// no more messages for it (``kiss-load-abandoned``), and the loading
// overlay says that the page did not load, with a Reload button in
// place of a spinner that would turn for good.
(function () {
  // A JSON list of the Date.now() stamps of this tab's recent reloads.
  const _RELOADS = 'sorcar-asset-reloads';
  const _WINDOW_MS = 30000;
  const _MAX_RELOADS = 3;
  // Set once this document reloads or is given up: the other assets
  // of the same document that fail too (it lives on until the reload
  // commits; one given up is stopped, which fails every asset it
  // still awaits) must not each take a stamp of the budget.
  let _done = false;
  // The URL of the failed asset ('' for anything else: an inline
  // script, an image, the window's own error events).  src / href /
  // rel read as '' when the attribute is missing.
  function _assetUrl(target) {
    const tag = target.tagName;
    if (tag === 'SCRIPT') return target.src;
    if (tag === 'LINK' && /\bstylesheet\b/.test(target.rel)) return target.href;
    return '';
  }
  function _reloadOnAssetLoadError(ev) {
    const url = _assetUrl(ev.target);
    if (!url) return;
    if (_done) return;
    if (document.readyState !== 'loading') return;
    if (url.indexOf(window.location.origin + '/') !== 0) return;
    try {
      const now = Date.now();
      const reloads = (
        JSON.parse(sessionStorage.getItem(_RELOADS)) || []
      ).filter(stamp => {
        return now - stamp < _WINDOW_MS;
      });
      if (reloads.length >= _MAX_RELOADS) return;
      reloads.push(now);
      sessionStorage.setItem(_RELOADS, JSON.stringify(reloads));
    } catch (_e) {
      // No storage means no loop guard: leave the failure visible.
      return;
    }
    _done = true;
    window.location.reload();
  }
  window.addEventListener('error', _reloadOnAssetLoadError, true);

  // How many documents in a row this tab reloaded for a stalled asset.
  const _STALLS = 'sorcar-asset-stalls';
  const _STALL_MS = 60000;
  const _MAX_STALLS = 2;
  let _stall = null;
  // Whether this document may reload for its stalled asset; a reload
  // that it may is counted here.
  function _stallReloadLeft() {
    try {
      const stalls = Number(sessionStorage.getItem(_STALLS)) || 0;
      if (stalls >= _MAX_STALLS) return false;
      sessionStorage.setItem(_STALLS, String(stalls + 1));
      return true;
    } catch (_e) {
      // As above: no storage, no loop guard.
      return false;
    }
  }
  // Stop this document, which will not load: the request that stalls
  // ends with it, and the parse (no later script runs).  The
  // transport, when it is there, was keeping every message for the end
  // of that parse and is told that there is none.  The overlay's
  // content is replaced, its message node included: what the transport
  // writes there of its connection is no word on this document.
  function _giveUp() {
    window.stop();
    window.dispatchEvent(new Event('kiss-load-abandoned'));
    const msg = document.getElementById('kiss-server-loading-msg');
    if (!msg) return;
    const said = document.createElement('div');
    said.className = msg.className;
    said.textContent = 'The page did not finish loading.';
    const reload = document.createElement('button');
    reload.type = 'button';
    reload.className = 'auth-modal-btn auth-modal-ok';
    reload.style.marginTop = '12px';
    reload.textContent = 'Reload';
    reload.onclick = () => window.location.reload();
    msg.parentNode.replaceChildren(said, reload);
  }
  function _reloadOnStall() {
    if (_done) return;
    _done = true;
    if (_stallReloadLeft()) window.location.reload();
    else _giveUp();
  }
  // Every asset that arrives (its load event, which stops at the
  // document) begins the wait again.
  function _awaitAsset() {
    clearTimeout(_stall);
    _stall = setTimeout(_reloadOnStall, _STALL_MS);
  }
  document.addEventListener('load', _awaitAsset, true);
  document.addEventListener('DOMContentLoaded', () => {
    document.removeEventListener('load', _awaitAsset, true);
    clearTimeout(_stall);
    try {
      sessionStorage.removeItem(_STALLS);
    } catch (_e) {}
  });
  _awaitAsset();
})();

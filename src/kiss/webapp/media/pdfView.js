// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The in-app PDF viewer of the content tabs (main.js
// renderBinaryContent).
//
// The browser's own PDF plugin cannot be relied on: iOS Safari renders a
// PDF inside an <iframe> as a static picture of its first page (nothing
// scrolls) and Android Chrome has no inline PDF plugin at all.  So the
// pages are drawn by
// pdf.js (pdfjs-dist, fetched from the same jsDelivr CDN that already
// serves the Monaco editor) onto <canvas> elements stacked in a plain
// scrollable box.  Every page box gets its final size up front, so the
// scrollbar is right before a single page is drawn; a page is rendered
// when it comes within a screen of the viewport, re-rendered when the
// zoom changes, and gives its bitmap back once it scrolls a screen away.
//
// Zoom: the initial scale fits the first page's width to the box ("fit
// width", kept across resizes until the user zooms); the toolbar's -/+
// step by a quarter, the percentage button returns to fit width; a
// two-finger pinch and Ctrl/Cmd + wheel zoom around the gesture's point.
//
// The toolbar also shows "Page N of M" for the page under the middle of
// the view (kept current while scrolling and zooming); N is a field, and
// typing a page number into it and pressing Enter jumps to that page.
// With a download URL there is a Download link as well.
//
// Keyboard, while the viewer is on screen and no field has the keys:
// PageDown / ArrowRight and PageUp / ArrowLeft move to the next and
// previous page, Home / End to the first and last, Ctrl/Cmd+0 fits the
// width and Ctrl/Cmd with + or - zooms.
//
// mountPdfViewer(holder, bytes, opts) is the only entry point; it returns
// {dispose} so the caller can stop pending renders and free the document.

/* global Worker, Element, AbortController */

(function () {
  'use strict';

  const PDFJS_ROOT = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@6.5.438/';
  const PDFJS_BUILD = PDFJS_ROOT + 'legacy/build/';
  const ZOOM_STEP = 1.25;
  const MIN_SCALE = 0.2;
  const MAX_SCALE = 8;
  // Canvas backing stores above this many pixels are refused or blank on
  // iOS, so the device-pixel oversampling shrinks for huge pages.
  const MAX_CANVAS_PIXELS = 16 * 1024 * 1024;
  // A CDN connection that stalls without dropping would otherwise keep
  // the tab on "Loading…" until the browser's own network timeout,
  // minutes later (terminalTab.js gives xterm.js the same 15 s).
  const LOAD_TIMEOUT_MS = 15000;
  // How long a closed viewer waits for its worker to free the document
  // (a message round trip) before stopping the worker regardless.
  const DESTROY_TIMEOUT_MS = 2000;
  // A worker that hangs (it spins on a malformed stream) sends no
  // `error` event: one that answers nothing of what it owes (the
  // document, a page, a draw) for this long is treated as dead.  Every
  // answer restarts the clock, so a long document is not cut short.
  const WORKER_TIMEOUT_MS = 60000;

  let pdfjsPromise = null;
  let pdfjsAttempts = 0;

  /**
   * Load pdf.js once: the library module, plus the worker script as a
   * blob: URL.  Every viewer starts its own worker from that URL (a
   * cross-origin worker URL is refused): pdf.js tears the
   * worker down with the document, so two documents must not share
   * one.  A fetch that got no HTTP reply (a TypeError: the connection
   * dropped or changed) is retried once after a moment, since one such
   * blip would otherwise leave the tab saying "Cannot display" until
   * the user reopens it; an HTTP error for the worker is final.  (A
   * failed import() is a TypeError whatever the cause, so a module
   * download the server refused gets the one retry too.)  A download
   * that has not finished after LOAD_TIMEOUT_MS fails (no retry: the
   * connection did not drop, it is slow).  A failed load is forgotten
   * so the next viewer retries.
   */
  function loadPdfJs() {
    if (pdfjsPromise) return pdfjsPromise;
    pdfjsPromise = fetchPdfJs()
      .catch(err => {
        if (!(err instanceof TypeError)) throw err;
        return new Promise(resolve => setTimeout(resolve, 500)).then(
          fetchPdfJs,
        );
      })
      .catch(err => {
        pdfjsPromise = null;
        throw err;
      });
    return pdfjsPromise;
  }

  function fetchPdfJs() {
    // The browser keeps a failed import() in its module map and fails
    // the same URL again without asking the network, so every attempt
    // after the first imports the module under its own URL (the CDN
    // ignores the query).
    pdfjsAttempts++;
    const retry = pdfjsAttempts > 1 ? '?retry=' + pdfjsAttempts : '';
    // Once the race is decided, a worker fetch still in flight is
    // aborted: nobody waits for it after the timeout, a failed
    // import() or a worker HTTP error (the retry starts its own).  The
    // import() cannot be aborted, so the timer's rejection wins the
    // race against it.  The worker's blob: URL is made only once the
    // race is won: an import that completes after the timeout must not
    // allocate a URL nobody will use or revoke.
    const ctl = new AbortController();
    let timer = 0;
    const timeout = new Promise((resolve, reject) => {
      timer = setTimeout(() => {
        reject(
          new Error(
            'pdf.js did not load within ' + LOAD_TIMEOUT_MS / 1000 + ' s',
          ),
        );
      }, LOAD_TIMEOUT_MS);
    });
    const load = Promise.all([
      import(PDFJS_BUILD + 'pdf.min.mjs' + retry),
      fetch(PDFJS_BUILD + 'pdf.worker.min.mjs', {signal: ctl.signal}).then(
        res => {
          if (!res.ok) throw new Error('pdf.js worker HTTP ' + res.status);
          return res.blob();
        },
      ),
    ]);
    return Promise.race([load, timeout])
      .finally(() => {
        clearTimeout(timer);
        ctl.abort();
      })
      .then(([lib, workerBlob]) => ({
        lib,
        workerUrl: URL.createObjectURL(
          new Blob([workerBlob], {type: 'text/javascript'}),
        ),
      }));
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  /**
   * *node* was just put on the page: it fades in where the page has
   * its presence helper (window.KissPresence of media/main.js).
   */
  function come(node) {
    if (window.KissPresence) window.KissPresence.come(node);
  }

  function clamp(value, lo, hi) {
    return Math.min(hi, Math.max(lo, value));
  }

  function touchDistance(touches) {
    const dx = touches[0].clientX - touches[1].clientX;
    const dy = touches[0].clientY - touches[1].clientY;
    return Math.hypot(dx, dy);
  }

  /** Whether a key pressed on *target* is being typed into a field. */
  function isEditable(target) {
    if (!(target instanceof Element)) return false;
    return (
      target.isContentEditable || target.matches('input, textarea, select')
    );
  }

  /**
   * Mount a viewer for the PDF *bytes* (a Uint8Array; pdf.js takes the
   * buffer over, so pass a copy if the bytes are needed afterwards) into
   * *holder*.  opts.name labels the document.  The toolbar offers a
   * Download link when opts.downloadUrl (a URL of the same bytes, saved
   * under opts.name) is given; the URL is also offered if the PDF
   * cannot be shown.
   * Returns {dispose} which cancels pending renders and frees the
   * document; disposing twice is harmless.
   */
  function mountPdfViewer(holder, bytes, opts) {
    opts = opts || {};
    const name = opts.name || 'file.pdf';
    const root = el('div', 'pdf-viewer');
    const toolbar = el('div', 'pdf-toolbar');
    const zoomOut = el('button', 'pdf-zoom-out', '\u2212');
    zoomOut.type = 'button';
    zoomOut.title = 'Zoom out (Ctrl/Cmd -)';
    const zoomLevel = el('button', 'pdf-zoom-level', '');
    zoomLevel.type = 'button';
    zoomLevel.title = 'Fit width (Ctrl/Cmd 0)';
    const zoomIn = el('button', 'pdf-zoom-in', '+');
    zoomIn.type = 'button';
    zoomIn.title = 'Zoom in (Ctrl/Cmd +)';
    // "Loading…", then "Page [N] of M", which fades in: N is the page
    // under the view's middle, in a field that jumps to the page typed
    // into it on Enter.
    const status = el('span', 'pdf-status', 'Loading\u2026');
    const pageInput = el('input', 'pdf-page-input');
    pageInput.type = 'text';
    pageInput.inputMode = 'numeric';
    pageInput.enterKeyHint = 'go';
    pageInput.autocomplete = 'off';
    pageInput.title = 'Type a page number and press Enter';
    pageInput.setAttribute('aria-label', 'Page number');
    toolbar.append(zoomOut, zoomLevel, zoomIn, status);
    if (opts.downloadUrl) {
      const download = el('a', 'pdf-download', 'Download');
      download.title = 'Download ' + name;
      download.href = opts.downloadUrl;
      download.download = name;
      toolbar.appendChild(download);
    }
    const scroller = el('div', 'pdf-scroller');
    const pagesBox = el('div', 'pdf-pages');
    scroller.appendChild(pagesBox);
    root.append(toolbar, scroller);
    holder.appendChild(root);

    const state = {
      worker: null, // this viewer's Worker
      pdfWorker: null, // pdf.js's PDFWorker over it
      loadingTask: null,
      // {page, base, box, canvas, visible, renderTask, renderScale,
      //  renderedScale}: renderScale is the scale of the draw in
      // flight, renderedScale that of the canvas on show.
      pages: [],
      scale: 1,
      fitWidth: true,
      stopped: false, // failed or disposed: nothing is drawn any more
      disposed: false,
      owed: 0, // requests the worker has not answered yet
      watchdog: 0, // timer of the worker's silence while it owes one
      observer: null,
      resizeObserver: null,
      pinch: null, // {startDistance, startScale, focusX, focusY}
      wheelTimer: 0,
      scrollFrame: 0, // requestAnimationFrame id of a pending indicator update
      // Whether the user last pointed (pressed, touched) outside the
      // viewer: its shortcuts then stand aside (see onKeyDown).
      pointedAway: false,
      hidden: false, // the scroller had no width at the last resize
    };

    /**
     * Nothing of the document is drawn or listened for from here on
     * (the viewer failed, or is disposed); harmless twice.
     */
    function stop() {
      state.stopped = true;
      document.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('pointerdown', onPointerDown, true);
      scroller.removeEventListener('scroll', onScroll);
      scroller.removeEventListener('wheel', onWheel);
      scroller.removeEventListener('touchstart', onTouchStart);
      scroller.removeEventListener('touchmove', onTouchMove);
      scroller.removeEventListener('touchend', onTouchEnd);
      scroller.removeEventListener('touchcancel', onTouchEnd);
      clearTimeout(state.wheelTimer);
      clearTimeout(state.watchdog);
      cancelAnimationFrame(state.scrollFrame);
      if (state.observer) state.observer.disconnect();
      if (state.resizeObserver) state.resizeObserver.disconnect();
      // A failed viewer stays on screen with its note: the bitmaps of
      // the pages that left it are not kept until it is closed.
      for (const entry of state.pages) dropCanvas(entry);
    }

    /**
     * The document cannot be shown: say why, in place of its pages.
     * The note stays until the tab is closed; the pages are let go of
     * now, with their boxes.
     */
    function fail(err) {
      stop();
      state.pages = [];
      pagesBox.replaceChildren();
      zoomOut.disabled = zoomLevel.disabled = zoomIn.disabled = true;
      status.textContent = '';
      const note = el(
        'div',
        'content-binary-note',
        'Cannot display ' + name + ': ' + String(err),
      );
      scroller.replaceChildren(note);
      come(note);
      if (opts.downloadUrl) {
        const link = el('a', 'content-binary-note', 'Download ' + name);
        link.href = opts.downloadUrl;
        link.download = name;
        scroller.appendChild(link);
        come(link);
      }
    }

    /**
     * The 1-based number of the page at content offset *y* (scroller
     * pixels from the top of the document): the first page whose bottom
     * edge lies below it (the next page when y falls in a gap; the last
     * page past the end).  A binary search over the page boxes keeps a
     * long document cheap.
     */
    function pageAt(y) {
      let lo = 0;
      let hi = state.pages.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        const entry = state.pages[mid];
        if (boxOffset(entry).top + entry.box.offsetHeight <= y) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      return lo + 1;
    }

    /** The page under the vertical middle of the view. */
    function currentPage() {
      return pageAt(scroller.scrollTop + scroller.clientHeight / 2);
    }

    /**
     * The page at the top edge of the view, under the margin goToPage
     * leaves above a page (one pixel of tolerance, since the browser
     * may round the scroll offset goToPage sets).
     */
    function topPage() {
      return pageAt(scroller.scrollTop + pagesPaddingTop() + 1);
    }

    function pagesPaddingTop() {
      return parseFloat(window.getComputedStyle(pagesBox).paddingTop);
    }

    /**
     * Show the page under the middle of the view in the page field,
     * unless the user is in the field (a number being typed must not be
     * overwritten by a scroll; the field catches up when it is left).
     */
    function updatePageIndicator() {
      // A direct call (a zoom, a resize) supersedes the frame a scroll
      // scheduled: cancel it, or it would run too and a later scroll
      // would stack a second pending frame dispose() cannot see.
      cancelAnimationFrame(state.scrollFrame);
      state.scrollFrame = 0;
      if (state.stopped || !state.pages.length) return;
      if (document.activeElement === pageInput) return;
      pageInput.value = String(currentPage());
    }

    /** Refresh the indicator once per frame however often it scrolls. */
    function onScroll() {
      if (state.scrollFrame) return;
      state.scrollFrame = requestAnimationFrame(updatePageIndicator);
    }

    /**
     * Scroll so that page *number* (1-based; out-of-range numbers go to
     * the first or last page) starts at the top of the view, with the
     * same margin above it as the first page has at scroll offset 0.
     */
    function goToPage(number) {
      const entry = state.pages[clamp(number, 1, state.pages.length) - 1];
      scroller.scrollTop = boxOffset(entry).top - pagesPaddingTop();
    }

    /**
     * Keyboard shortcuts.  The listener is on the document so the keys
     * work as soon as the viewer is on screen, without a click into
     * it; it stands aside while the viewer is hidden (another tab is
     * shown), while the key is typed into a field (the page field, a
     * search box), when the key is aimed at another element (one with
     * the focus), once the user pointed outside the viewer while it was
     * on screen (the chat transcript beside it, whose own scrolling
     * keys it would take otherwise; pointing back into the viewer or
     * showing it again makes the keys its own again), and for
     * combinations it does not define, so the browser keeps those.
     * PageDown / ArrowRight and PageUp / ArrowLeft go one page forward
     * and back from the page at the top of the view; the arrows are
     * left to the browser while the pages are wider than the view,
     * where they pan instead.
     * Home / End go to the first / last page.  Ctrl/Cmd+0 fits the
     * width, Ctrl/Cmd with + (or =, its unshifted key) or - zooms.
     */
    function onKeyDown(ev) {
      if (!state.pages.length || ev.defaultPrevented) return;
      if (!root.isConnected || root.getClientRects().length === 0) return;
      if (isEditable(ev.target)) return;
      if (!root.contains(ev.target)) {
        if (ev.target !== document.body || state.pointedAway) return;
      }
      if (ev.altKey) return;
      if (ev.ctrlKey || ev.metaKey) {
        if (ev.key === '0') onFitWidth();
        else if (ev.key === '+' || ev.key === '=') onZoomIn();
        else if (ev.key === '-') onZoomOut();
        else return;
      } else if (ev.shiftKey) {
        return;
      } else if (ev.key === 'Home') {
        goToPage(1);
      } else if (ev.key === 'End') {
        goToPage(state.pages.length);
      } else if (ev.key === 'PageDown' || ev.key === 'PageUp') {
        goToPage(topPage() + (ev.key === 'PageDown' ? 1 : -1));
      } else if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') {
        if (scroller.scrollWidth > scroller.clientWidth) return;
        goToPage(topPage() + (ev.key === 'ArrowRight' ? 1 : -1));
      } else {
        return;
      }
      ev.preventDefault();
    }

    /**
     * A press outside the viewer while it is on screen hands the keys
     * to the browser.  One while it is hidden (the viewer's own tab in
     * the tab row, bringing it back) is not a press away from it: the
     * keys are the viewer's as soon as it is shown, before the resize
     * that would also hand them back (onResize) is observed.
     */
    function onPointerDown(ev) {
      state.pointedAway =
        root.getClientRects().length > 0 && !root.contains(ev.target);
    }

    /** Select the whole number on focus so typing replaces it. */
    function onPageInputFocus() {
      pageInput.select();
    }

    /**
     * Enter jumps to the typed page (a non-number is ignored), Escape
     * abandons the edit; either leaves the field, which puts the page
     * under the middle of the view back into it.
     */
    function onPageInputKey(ev) {
      if (ev.key !== 'Enter' && ev.key !== 'Escape') return;
      ev.preventDefault();
      const number = parseInt(pageInput.value, 10);
      if (ev.key === 'Enter' && state.pages.length && !Number.isNaN(number)) {
        goToPage(number);
      }
      pageInput.blur();
    }

    /** The scale at which the first page's width fills the scroller. */
    function fitWidthScale() {
      const first = state.pages[0];
      const styles = window.getComputedStyle(pagesBox);
      const padding =
        parseFloat(styles.paddingLeft) + parseFloat(styles.paddingRight);
      const avail = scroller.clientWidth - padding;
      if (!first || avail <= 0) return 1;
      return clamp(avail / first.base.width, MIN_SCALE, MAX_SCALE);
    }

    /** Size every page box for state.scale (no drawing). */
    function layout() {
      for (const entry of state.pages) {
        entry.box.style.width =
          Math.floor(entry.base.width * state.scale) + 'px';
        entry.box.style.height =
          Math.floor(entry.base.height * state.scale) + 'px';
      }
      zoomLevel.textContent = Math.round(state.scale * 100) + '%';
    }

    function cancelRender(entry) {
      if (!entry.renderTask) return;
      entry.renderTask.cancel();
      entry.renderTask = null;
    }

    function dropCanvas(entry) {
      cancelRender(entry);
      if (entry.canvas) {
        entry.canvas.remove();
        entry.canvas = null;
      }
      entry.renderedScale = 0;
    }

    /**
     * *canvas*, just drawn, is *entry*'s picture from here on.  The
     * first picture of a page fades in; one that takes the place of
     * another (a zoom) is there at once, or goes on with the fade
     * that one was coming with.
     */
    function putCanvas(entry, canvas) {
      const before = entry.canvas;
      entry.canvas = canvas;
      entry.box.replaceChildren(canvas);
      if (!before) come(canvas);
      else if (window.KissPresence) window.KissPresence.follow(canvas, before);
    }

    /**
     * Draw *entry*'s page at the current scale unless a canvas or a
     * draw in flight already has it; a draw in flight at another scale
     * is cancelled first, so it cannot land after a newer zoom.
     */
    function renderPage(entry) {
      if (state.stopped) return;
      const scale = state.scale;
      if (entry.renderTask && entry.renderScale === scale) return;
      cancelRender(entry);
      if (entry.renderedScale === scale) return;
      const viewport = entry.page.getViewport({scale});
      const dpr = window.devicePixelRatio || 1;
      const outputScale = Math.min(
        dpr,
        Math.sqrt(MAX_CANVAS_PIXELS / (viewport.width * viewport.height)),
      );
      const canvas = document.createElement('canvas');
      canvas.width = Math.floor(viewport.width * outputScale);
      canvas.height = Math.floor(viewport.height * outputScale);
      const task = entry.page.render({
        canvasContext: canvas.getContext('2d'),
        viewport,
        transform:
          outputScale === 1 ? null : [outputScale, 0, 0, outputScale, 0, 0],
      });
      entry.renderTask = task;
      entry.renderScale = scale;
      awaitWorker(task.promise).then(
        () => {
          if (state.stopped || entry.renderTask !== task) return;
          entry.renderTask = null;
          entry.renderedScale = scale;
          putCanvas(entry, canvas);
        },
        err => {
          // Cancelled by a newer render or by dispose: nothing to show.
          if (state.stopped || entry.renderTask !== task) return;
          // The draw itself failed (a decoder error): say so in the
          // page's box, in place of a blank or an older zoom's canvas.
          // That canvas is gone with its scale: a return to that zoom
          // draws again rather than finding the note still there.
          entry.renderTask = null;
          entry.canvas = null;
          entry.renderedScale = 0;
          const note = el(
            'div',
            'content-binary-note',
            'Cannot display page ' +
              (Number(entry.box.dataset.pageIndex) + 1) +
              ': ' +
              String(err),
          );
          entry.box.replaceChildren(note);
          come(note);
        },
      );
    }

    /** Re-draw the pages currently within reach of the viewport. */
    function renderVisible() {
      for (const entry of state.pages) {
        if (entry.visible) renderPage(entry);
      }
    }

    /** A page box's top-left corner in scroller content coordinates. */
    function boxOffset(entry) {
      const rect = entry.box.getBoundingClientRect();
      const base = scroller.getBoundingClientRect();
      return {
        left: rect.left - base.left + scroller.scrollLeft,
        top: rect.top - base.top + scroller.scrollTop,
      };
    }

    /**
     * Zoom to *scale*, keeping the document point under (focusX, focusY)
     * (scroller-relative pixels) in place; *fitWidth* records whether the
     * scale still tracks the box width.  The point is anchored on the
     * page under it (the gaps and padding between pages do not scale,
     * so scaling the raw scroll offset would drift).  *draw* false only
     * re-sizes the boxes (a pinch in progress stretches the old
     * canvases; the final draw comes when the fingers lift).  Nothing
     * zooms before the pages are there: their arrival sets the scale
     * that fits the width.
     */
    function setScale(scale, fitWidth, focusX, focusY, draw) {
      if (state.stopped || !state.pages.length) return;
      scale = clamp(scale, MIN_SCALE, MAX_SCALE);
      const fx = focusX === undefined ? scroller.clientWidth / 2 : focusX;
      const fy = focusY === undefined ? scroller.clientHeight / 2 : focusY;
      const x = scroller.scrollLeft + fx;
      const y = scroller.scrollTop + fy;
      const entry = state.pages[pageAt(y) - 1];
      const before = boxOffset(entry);
      const dx = (x - before.left) / state.scale;
      const dy = (y - before.top) / state.scale;
      state.scale = scale;
      state.fitWidth = fitWidth;
      layout();
      const after = boxOffset(entry);
      scroller.scrollLeft = after.left + dx * scale - fx;
      scroller.scrollTop = after.top + dy * scale - fy;
      if (draw !== false) renderVisible();
      // The page under the middle can change without a scroll event
      // (the boxes grew or shrank around a clamped scroll offset).
      updatePageIndicator();
    }

    function onZoomOut() {
      setScale(state.scale / ZOOM_STEP, false);
    }

    function onZoomIn() {
      setScale(state.scale * ZOOM_STEP, false);
    }

    function onFitWidth() {
      setScale(fitWidthScale(), true);
    }

    function onWheel(ev) {
      if (!ev.ctrlKey && !ev.metaKey) return;
      ev.preventDefault();
      const rect = scroller.getBoundingClientRect();
      const factor = Math.exp(-ev.deltaY * 0.01);
      setScale(
        state.scale * factor,
        false,
        ev.clientX - rect.left,
        ev.clientY - rect.top,
        false,
      );
      // A trackpad pinch arrives as a burst of wheel events: draw once
      // the burst is over instead of on every tick.
      clearTimeout(state.wheelTimer);
      state.wheelTimer = setTimeout(renderVisible, 120);
    }

    function onTouchStart(ev) {
      // A pinch begun before the pages are there would scale from the
      // scale they replace (see setScale).
      if (ev.touches.length !== 2 || !state.pages.length) return;
      const rect = scroller.getBoundingClientRect();
      state.pinch = {
        startDistance: touchDistance(ev.touches),
        startScale: state.scale,
        focusX: (ev.touches[0].clientX + ev.touches[1].clientX) / 2 - rect.left,
        focusY: (ev.touches[0].clientY + ev.touches[1].clientY) / 2 - rect.top,
      };
    }

    function onTouchMove(ev) {
      if (!state.pinch || ev.touches.length !== 2) return;
      // Keep the browser from panning (or zooming the page) with the two
      // fingers that are zooming the document.
      ev.preventDefault();
      const pinch = state.pinch;
      const scale =
        (pinch.startScale * touchDistance(ev.touches)) / pinch.startDistance;
      setScale(scale, false, pinch.focusX, pinch.focusY, false);
    }

    function onTouchEnd(ev) {
      if (!state.pinch || ev.touches.length >= 2) return;
      state.pinch = null;
      renderVisible();
    }

    function onIntersect(entries) {
      for (const item of entries) {
        const entry = state.pages[Number(item.target.dataset.pageIndex)];
        if (!entry) continue;
        entry.visible = item.isIntersecting;
        // A page a screen or more away gives its canvas back: a long
        // document would otherwise hold hundreds of bitmaps.
        if (entry.visible) renderPage(entry);
        else dropCanvas(entry);
      }
    }

    function onResize() {
      // A viewer whose tab was swapped out (display: none) has no size
      // to fit: it keeps its scale and scroll offset for its return
      // (fitting a zero width would reset the scale, and the fit on
      // re-show would then re-anchor the view around the wrong page).
      if (!scroller.clientWidth) {
        state.hidden = true;
        return;
      }
      // Shown again: the keys are the viewer's until the user points
      // elsewhere (see onKeyDown).
      if (state.hidden) state.pointedAway = false;
      state.hidden = false;
      if (state.fitWidth && state.pages.length) onFitWidth();
      // Otherwise the pages stay put, but the view's middle moved with
      // its height (no scroll event for that).
      else updatePageIndicator();
    }

    /**
     * Drop pdf.js's handle on the port, stop the viewer's own worker
     * and let go of the loading task; harmless twice.
     *
     * pdf.js takes a document's fonts (document.fonts, a style sheet)
     * and the SVG of its filters out of the page only when the worker
     * has answered the document free, which a dead or hung worker never
     * does.  The loading task keeps its transport until then, so what
     * is still there is this document's and is removed here; the other
     * viewers have their own.  (Internals of the pinned pdf.js: check
     * `_transport`, `fontLoader` and `filterFactory` again when
     * PDFJS_ROOT names another version.)
     */
    function stopWorker() {
      if (state.pdfWorker) state.pdfWorker.destroy();
      if (state.worker) state.worker.terminate();
      state.pdfWorker = null;
      state.worker = null;
      const transport = state.loadingTask && state.loadingTask._transport;
      state.loadingTask = null;
      if (!transport) return;
      transport.fontLoader.clear();
      transport.filterFactory.destroy();
    }

    /**
     * The viewer's worker failed to start (its script did not run) or
     * died: it answers no request, so pdf.js's load would wait for
     * ever.  The load fails with the worker's reason and the worker is
     * stopped.
     */
    function onWorkerError(ev) {
      stopWorker();
      if (state.stopped) return;
      const detail = ev && ev.message ? ': ' + ev.message : '';
      fail(new Error('the PDF worker failed' + detail));
    }

    /** The worker hung: the viewer fails as it does when the worker dies. */
    function onWorkerSilent() {
      onWorkerError({
        message: 'no answer for ' + WORKER_TIMEOUT_MS / 1000 + ' s',
      });
    }

    /** (Re)start the clock of the worker's silence; none when nothing is owed. */
    function watchWorker() {
      clearTimeout(state.watchdog);
      if (state.stopped || !state.owed) return;
      state.watchdog = setTimeout(onWorkerSilent, WORKER_TIMEOUT_MS);
    }

    function workerAnswered() {
      state.owed--;
      watchWorker();
    }

    /** Count *promise* as owed by the worker until it settles; returns it. */
    function awaitWorker(promise) {
      state.owed++;
      watchWorker();
      promise.then(workerAnswered, workerAnswered);
      return promise;
    }

    function show(pdfjs) {
      if (state.stopped) return undefined;
      state.worker = new Worker(pdfjs.workerUrl, {type: 'module'});
      state.worker.addEventListener('error', onWorkerError);
      state.pdfWorker = pdfjs.lib.PDFWorker.create({port: state.worker});
      state.loadingTask = pdfjs.lib.getDocument({
        data: bytes,
        worker: state.pdfWorker,
        // Decoders and data pdf.js loads on demand: CJK character maps,
        // the 14 standard fonts, JPEG 2000 / JBIG2 decoders, ICC
        // profiles.  Without them such content renders blank.
        cMapUrl: PDFJS_ROOT + 'cmaps/',
        cMapPacked: true,
        standardFontDataUrl: PDFJS_ROOT + 'standard_fonts/',
        wasmUrl: PDFJS_ROOT + 'wasm/',
        iccUrl: PDFJS_ROOT + 'iccs/',
      });
      return awaitWorker(state.loadingTask.promise)
        .then(doc => {
          if (state.stopped) return;
          const gets = [];
          for (let i = 1; i <= doc.numPages; i++) {
            gets.push(awaitWorker(doc.getPage(i)));
          }
          return Promise.all(gets);
        })
        .then(pages => {
          if (!pages || state.stopped) return;
          state.observer = new IntersectionObserver(onIntersect, {
            root: scroller,
            rootMargin: '100% 0px',
          });
          pages.forEach((page, index) => {
            const box = el('div', 'pdf-page');
            box.dataset.pageIndex = String(index);
            pagesBox.appendChild(box);
            state.pages.push({
              page,
              base: page.getViewport({scale: 1}),
              box,
              canvas: null,
              visible: false,
              renderTask: null,
              renderScale: 0,
              renderedScale: 0,
            });
            state.observer.observe(box);
          });
          state.scale = fitWidthScale();
          layout();
          come(pagesBox);
          // Room for the largest page number plus the field's padding.
          pageInput.style.width = String(pages.length).length + 2 + 'ch';
          status.replaceChildren('Page ', pageInput, ' of ' + pages.length);
          come(status);
          updatePageIndicator();
          state.resizeObserver = new ResizeObserver(onResize);
          state.resizeObserver.observe(scroller);
        });
    }

    zoomOut.addEventListener('click', onZoomOut);
    zoomIn.addEventListener('click', onZoomIn);
    zoomLevel.addEventListener('click', onFitWidth);
    pageInput.addEventListener('focus', onPageInputFocus);
    pageInput.addEventListener('keydown', onPageInputKey);
    pageInput.addEventListener('blur', updatePageIndicator);
    scroller.addEventListener('scroll', onScroll, {passive: true});
    scroller.addEventListener('wheel', onWheel, {passive: false});
    scroller.addEventListener('touchstart', onTouchStart, {passive: true});
    scroller.addEventListener('touchmove', onTouchMove, {passive: false});
    scroller.addEventListener('touchend', onTouchEnd);
    scroller.addEventListener('touchcancel', onTouchEnd);
    document.addEventListener('keydown', onKeyDown);
    document.addEventListener('pointerdown', onPointerDown, true);

    loadPdfJs()
      .then(show)
      .catch(err => {
        if (state.stopped) return;
        fail(err);
        // Nothing of this document will be drawn: its worker is
        // stopped now, not when the tab is closed.
        stopWorker();
      });

    function dispose() {
      if (state.disposed) return;
      state.disposed = true;
      stop();
      // Free the document on both sides of the port, then drop pdf.js's
      // handle on the port and stop the viewer's own worker.  A worker
      // with no document to free (getDocument threw, the worker failed,
      // or the document never arrived: pdf.js's destroy waits for an
      // answer such a worker never gives) is stopped at once.  A worker
      // that hung after its pages arrived never answers either: it is
      // stopped DESTROY_TIMEOUT_MS later, not left spinning for good.
      if (state.loadingTask && state.worker && state.pages.length) {
        const giveUp = setTimeout(stopWorker, DESTROY_TIMEOUT_MS);
        state.loadingTask
          .destroy()
          .catch(() => {})
          .then(() => {
            clearTimeout(giveUp);
            stopWorker();
          });
      } else {
        stopWorker();
      }
      root.remove();
    }

    return {dispose};
  }

  window.mountPdfViewer = mountPdfViewer;
})();

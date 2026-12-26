// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

/* global self, caches, AbortController, Headers, Response, TextDecoder, __KISS_SW_SHELL__ */

// Service worker of the KISS Sorcar remote webapp.  It keeps the app
// shell — the page and the /media assets it loads — available when the
// connection to the server is slow, flaky or gone, so the app opens
// and stays on screen instead of the browser's "no internet" page.
//
// kiss.server.web_server serves this file at /sw.js after replacing
// __KISS_SW_SHELL__ with {"version": <hash>, "urls": [...]}: "/" plus
// every cache-busted "/media/<name>?v=<hash>" URL the rendered page
// references.  The manifest is part of the script, so any asset change
// yields a byte-different worker, a fresh install with a new cache
// name, and the old cache is dropped on activate.
//
// Strategies:
//   * /media/* (content-hashed URLs): cache first, network fallback.
//   * navigations to "/" (the app page): network first; when the
//     network fails, answers with a 5xx (the tunnel is down) or has not
//     delivered the whole page within NAV_TIMEOUT_MS, the cached page
//     is served instead (tagged with a <meta name="kiss-offline-shell">
//     so it reloads itself once the server answers again) and the
//     network answer, if it arrives within NAV_ABORT_MS, refreshes the
//     cache, unless a later navigation's answer is cached already or
//     the page names a /media asset this worker's shell lacks (a page
//     of an upgraded server: only the new worker's install, all or
//     nothing, may replace the shell it belongs to).
//   * everything else (/ws, /api/*, /trajectories, the voice model) is
//     not intercepted.
(function () {
  'use strict';

  const SHELL = __KISS_SW_SHELL__;
  const CACHE_PREFIX = 'kiss-shell-';
  const CACHE_NAME = CACHE_PREFIX + SHELL.version;
  const APP_PAGE = '/';
  const NAV_TIMEOUT_MS = 4000;
  const NAV_ABORT_MS = 30000;
  const MEDIA_URL_RE = /\/media\/[A-Za-z0-9_.-]+\?v=[0-9a-f]+/g;

  // Navigations to the app page, numbered as they start; the number of
  // the one whose answer the cache holds; and the last write of the
  // page, which the next one waits for.
  let navigations = 0;
  let cachedNavigation = 0;
  let pageWrite = Promise.resolve();

  function putInCache(key, response) {
    return caches.open(CACHE_NAME).then(cache => cache.put(key, response));
  }

  function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms, null));
  }

  // Whether every /media asset the page *html* names is in the shell.
  function fitsShell(html) {
    return (html.match(MEDIA_URL_RE) || []).every(
      url => SHELL.urls.indexOf(url) >= 0,
    );
  }

  // Cache *response*, the page of navigation number *navigation*, unless
  // the cache holds the page of a later one: the answer of a request
  // that stalled must not replace a newer page, but may fill a cache
  // emptied meanwhile.  Writes are made one after the other.
  function cachePage(navigation, response) {
    pageWrite = pageWrite
      .then(() => caches.open(CACHE_NAME))
      .then(cache =>
        cache.match(APP_PAGE).then(cached => {
          if (cached && navigation < cachedNavigation) return null;
          cachedNavigation = navigation;
          return cache.put(APP_PAGE, response);
        }),
      )
      .catch(() => null);
    return pageWrite;
  }

  function isStaleShellCache(name) {
    return name.indexOf(CACHE_PREFIX) === 0 && name !== CACHE_NAME;
  }

  // The cached page is served with this tag in its <head> so the page's
  // WebSocket transport (media/transport.js) knows it did not
  // come from the server and reloads once the server is reachable again.
  const OFFLINE_META = '<meta name="kiss-offline-shell" content="1">';

  function markOffline(cached) {
    const headers = new Headers(cached.headers);
    headers.delete('content-length');
    return cached.text().then(html => {
      const marked = html.replace(/<head[^>]*>/i, tag => tag + OFFLINE_META);
      return new Response(marked, {status: 200, headers});
    });
  }

  // The server's page as a response made of the bytes read from it:
  // the browser gets the page in one piece.  The server's own response,
  // read on a copy and then handed over, reached the page's parser as a
  // stream this worker had to pump, 30 ms behind its first byte.  The
  // body was decoded on the way in, so the length the server named for
  // its encoded form goes, as in markOffline.
  function wholePage(response, body) {
    const headers = new Headers(response.headers);
    headers.delete('content-length');
    return new Response(body, {
      status: 200,
      statusText: response.statusText,
      headers,
    });
  }

  // Network first for the app page.  `network` settles with the server's
  // response once its body is complete: a link that
  // stalls or breaks after the headers has delivered no page, and the
  // start of one, handed to the browser, never loads the scripts that
  // reconnect.  A page (status 200) is answered and cached as
  // wholePage; any other answer (an error page, a redirect, which
  // has no status to copy) is read on a copy and passed on as it came.
  // Only a page with something in it is cached: an empty 200 or a 204
  // in the cached page's place would be a blank screen the next time
  // the network is away.  And only one that fits this worker's shell,
  // by cachePage, which keeps the page of the latest navigation.
  // The race below gives up on it after NAV_TIMEOUT_MS (or
  // on error / 5xx) and serves the cached page.  The worker is kept alive
  // until the network answers so the cached page is refreshed even when
  // the timeout already answered the navigation.  A request that has
  // not delivered the page after NAV_ABORT_MS is aborted: a link that
  // stalled for good keeps neither the worker alive nor, with no cached
  // page to serve, the navigation waiting.  The request skips the
  // browser's HTTP cache (the server forbids storing the page anyway):
  // Chromium's lets one request per URL through at a time, so the reload
  // of the cached page would wait behind the request the worker gave up
  // on, time out as well, and leave the page on its cached copy.
  function networkFirstPage(event) {
    const navigation = ++navigations;
    let refresh = null;
    const stalled = new AbortController();
    const giveUp = setTimeout(() => stalled.abort(), NAV_ABORT_MS);
    const network = fetch(event.request, {
      cache: 'no-store',
      signal: stalled.signal,
    })
      .then(response => {
        if (response.status === 200) {
          return response.arrayBuffer().then(body => {
            if (body.byteLength && fitsShell(new TextDecoder().decode(body))) {
              refresh = cachePage(navigation, wholePage(response, body));
            }
            return wholePage(response, body);
          });
        }
        return response
          .clone()
          .arrayBuffer()
          .then(() => response);
      })
      .finally(() => clearTimeout(giveUp));
    event.waitUntil(network.then(() => refresh).catch(() => null));
    const usable = network
      .then(response => (response.status < 500 ? response : null))
      .catch(() => null);
    return Promise.race([usable, delay(NAV_TIMEOUT_MS)]).then(response => {
      if (response) return response;
      return caches
        .match(APP_PAGE)
        .then(cached => (cached ? markOffline(cached) : network));
    });
  }

  // Cache first for the content-hashed /media assets.  A URL that is not
  // in the precache (a brand-new asset) is fetched once and stored.
  function cacheFirstMedia(event) {
    return caches.match(event.request).then(cached => {
      if (cached) return cached;
      return fetch(event.request).then(response => {
        if (response.ok) {
          event.waitUntil(putInCache(event.request, response.clone()));
        }
        return response;
      });
    });
  }

  self.addEventListener('install', event => {
    event.waitUntil(
      caches
        .open(CACHE_NAME)
        .then(cache => cache.addAll(SHELL.urls))
        .then(() => self.skipWaiting()),
    );
  });

  self.addEventListener('activate', event => {
    event.waitUntil(
      caches
        .keys()
        .then(names =>
          Promise.all(
            names.filter(isStaleShellCache).map(name => caches.delete(name)),
          ),
        )
        .then(() => self.clients.claim()),
    );
  });

  self.addEventListener('fetch', event => {
    const request = event.request;
    if (request.method !== 'GET') return;
    const url = new URL(request.url);
    if (url.origin !== self.location.origin) return;
    if (request.mode === 'navigate') {
      if (url.pathname === APP_PAGE) event.respondWith(networkFirstPage(event));
      return;
    }
    if (url.pathname.indexOf('/media/') === 0) {
      event.respondWith(cacheFirstMedia(event));
    }
  });

  // @@singularity:notice-click@@
})();

// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end test of how media/sw.js, the service worker of the remote
// webapp, answers a navigation to the app page.  A page the network
// answers with 200 reaches the browser, and the cache, as a response
// made of the bytes read (wholePage), not as the stream the worker read
// a copy of.  Every other answer passes as it came, and a network that
// fails is answered with the cached page.
//
// The worker's script runs as the daemon serves it, in a context that
// holds what a service worker's scope has of what the script uses.  The
// network is a loopback HTTP server reached through Node's own fetch,
// and the responses are Node's.  Two things only a browser has are
// test scaffolding the worker cannot run without, not doubles of
// product code: the Cache API (cacheStorage below) and a request whose
// mode is 'navigate', which Node's Request refuses to be made with.

'use strict';

const assert = require('assert');
const fs = require('fs');
const http = require('http');
const path = require('path');
const vm = require('vm');
const zlib = require('zlib');

const WORKER_FILE = path.join(__dirname, '..', 'media', 'sw.js');
// As kiss.server.web_server._build_service_worker renders it.
const WORKER = fs
  .readFileSync(WORKER_FILE, 'utf8')
  .replaceAll('__KISS_SW_SHELL__', '{"version": "v1", "urls": ["/"]}');

// A page that decodes into several chunks, with text outside ASCII.
const PAGE_TEXT =
  '<!DOCTYPE html><html><head><title>app</title></head><body>' +
  'h\u00e9llo \u4e16\u754c '.repeat(8192) +
  '</body></html>';
const PAGE = Buffer.from(PAGE_TEXT);
// The page as the worker serves its cached copy: tagged for transport.js.
const OFFLINE_PAGE = Buffer.from(
  PAGE_TEXT.replace(
    '<head>',
    '<head><meta name="kiss-offline-shell" content="1">',
  ),
);

/** The page as the daemon sends it: gzip, naming the length of that form. */
function page(res) {
  const encoded = zlib.gzipSync(PAGE);
  res.writeHead(200, 'Fine', {
    'Content-Type': 'text/html; charset=utf-8',
    'Content-Encoding': 'gzip',
    'Content-Length': encoded.length,
    'Cache-Control': 'no-store',
  });
  res.end(encoded);
}

/** Half of the page the headers promise, then a broken connection. */
function cutOff(res) {
  res.writeHead(200, {
    'Content-Type': 'text/html; charset=utf-8',
    'Content-Length': PAGE.length,
  });
  res.write(PAGE.subarray(0, PAGE.length >> 1), () => res.socket.destroy());
}

/** An answer of `status` with `headers` and `body`. */
function answer(status, headers, body) {
  return res => {
    res.writeHead(status, headers);
    res.end(body);
  };
}

/**
 * The network of one test: a loopback server that answers every request
 * with `network.answer(res)`, which the test sets, until `close()`, after
 * which a connection to it is refused.
 */
async function startNetwork() {
  const network = {answer: null};
  const server = http.createServer((_req, res) => {
    // Two requests a second apart are answered with the same headers.
    res.sendDate = false;
    network.answer(res);
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  network.origin = 'http://127.0.0.1:' + server.address().port;
  network.close = () =>
    new Promise(resolve => {
      server.close(resolve);
      server.closeAllConnections();
    });
  return network;
}

/**
 * The Cache API as far as the worker uses it for the page, which Node
 * does not have: one map of what was put, by key.  As the browser's
 * cache does, `put` reads the response it is given to its end and
 * `match` answers with a response of its own every time.
 */
function cacheStorage() {
  const stored = new Map();
  async function put(key, response) {
    const {status, statusText} = response;
    const init = {status, statusText, headers: [...response.headers]};
    stored.set(key, {init, body: await response.arrayBuffer()});
  }
  async function match(key) {
    const entry = stored.get(key);
    // A status that has no body (204) refuses even an empty one.
    const body = entry && entry.body.byteLength ? entry.body : null;
    return entry && new Response(body, entry.init);
  }
  return {open: async () => ({put, match}), match};
}

/** Run the worker for the pages of `origin`, with an empty cache. */
function startWorker(origin) {
  const worker = {origin, caches: cacheStorage(), onfetch: null};
  const self = {
    location: {origin},
    addEventListener(type, handler) {
      if (type === 'fetch') worker.onfetch = handler;
    },
  };
  vm.runInNewContext(
    WORKER,
    {
      self,
      caches: worker.caches,
      fetch,
      Headers,
      Response,
      AbortController,
      TextDecoder,
      URL,
      setTimeout,
      clearTimeout,
    },
    {filename: WORKER_FILE},
  );
  return worker;
}

/**
 * Hand the worker a navigation to the app page, as the browser does.
 * `answer` is the response the worker gives the browser (a rejection
 * where it gives none), `kept` the work it asked to be kept alive for.
 */
function navigate(worker) {
  // A navigation never follows a redirect itself: the browser does.
  const request = new Request(worker.origin + '/', {redirect: 'manual'});
  Object.defineProperty(request, 'mode', {value: 'navigate'});
  const navigation = {answer: null, kept: null};
  worker.onfetch({
    request,
    respondWith(response) {
      navigation.answer = response;
    },
    waitUntil(work) {
      navigation.kept = work;
    },
  });
  return navigation;
}

/** What `response` holds for its reader: status, headers and body bytes. */
async function seen(response) {
  return {
    status: response.status,
    headers: Object.fromEntries(response.headers),
    body: Buffer.from(await response.arrayBuffer()),
  };
}

/** A navigation is answered with the network's own answer, as it came. */
async function assertPassedThrough(network, worker) {
  const navigation = navigate(worker);
  const passed = await seen(await navigation.answer);
  await navigation.kept;
  const direct = await fetch(network.origin + '/', {redirect: 'manual'});
  assert.deepStrictEqual(passed, await seen(direct));
}

/**
 * A navigation is answered with the page the cache holds (`cached`),
 * tagged as the offline shell, and the cache keeps that page.
 */
async function assertAnsweredFromCache(worker, cached) {
  const navigation = navigate(worker);
  const served = await seen(await navigation.answer);
  await navigation.kept;
  assert.deepStrictEqual(
    [served.status, served.headers['content-type'], served.body],
    [200, cached.headers['content-type'], OFFLINE_PAGE],
  );
  assert.deepStrictEqual(await seen(await worker.caches.match('/')), cached);
}

/** Have the worker fetch the page; returns its cached copy, as `seen`. */
async function cachePage(network, worker) {
  network.answer = page;
  await navigate(worker).kept;
  return seen(await worker.caches.match('/'));
}

const tests = [];

/**
 * Register `body(network, worker)`, which `main` runs on a network and
 * a worker of its own.
 */
function test(name, body) {
  tests.push({name, body});
}

test('a page answered 200 reaches the browser whole and is cached whole', async (network, worker) => {
  network.answer = page;
  const navigation = navigate(worker);
  const answered = await navigation.answer;
  await navigation.kept;
  // Read after the worker stored its copy.
  const whole = await seen(answered);
  const direct = await seen(await fetch(network.origin + '/'));
  // Node decoded the body, as a browser does: the length the server
  // named is that of the gzip form.
  delete direct.headers['content-length'];
  assert.deepStrictEqual(whole, direct);
  assert.ok(whole.body.equals(PAGE), 'the bytes of the page');
  assert.deepStrictEqual(await seen(await worker.caches.match('/')), whole);
});

test("the whole page has the status text of the network's answer", async (network, worker) => {
  network.answer = page;
  assert.strictEqual((await navigate(worker).answer).statusText, 'Fine');
});

test('a network that fails is answered with the cached page, which stays', async (network, worker) => {
  const cached = await cachePage(network, worker);
  for (const failure of [answer(500), cutOff]) {
    network.answer = failure;
    await assertAnsweredFromCache(worker, cached);
  }
  await network.close();
  await assertAnsweredFromCache(worker, cached);
});

test('an answer that is not the page passes as it came and is not cached', async (network, worker) => {
  const cached = await cachePage(network, worker);
  const others = [
    answer(404, {'Content-Type': 'text/plain'}, 'no such page'),
    answer(302, {Location: '/elsewhere'}),
    answer(304),
  ];
  for (const other of others) {
    network.answer = other;
    await assertPassedThrough(network, worker);
    assert.deepStrictEqual(await seen(await worker.caches.match('/')), cached);
  }
});

test('an answer with nothing in it does not take the place of the cached page', async (network, worker) => {
  const cached = await cachePage(network, worker);
  const empties = [
    answer(204),
    answer(200, {'Content-Type': 'text/html; charset=utf-8'}, ''),
  ];
  for (const empty of empties) {
    network.answer = empty;
    const navigation = navigate(worker);
    const answered = await seen(await navigation.answer);
    await navigation.kept;
    assert.strictEqual(answered.body.length, 0, 'the browser gets what the network said');
    assert.deepStrictEqual(await seen(await worker.caches.match('/')), cached);
  }
  await network.close();
  await assertAnsweredFromCache(worker, cached);
});

test('with nothing cached, an error answer and one without a body pass as they came', async (network, worker) => {
  network.answer = answer(500, {'Content-Type': 'text/plain'}, 'boom');
  await assertPassedThrough(network, worker);
  assert.strictEqual(await worker.caches.match('/'), undefined);
  network.answer = answer(204);
  await assertPassedThrough(network, worker);
});

test('with nothing cached, a network that fails fails the navigation', async (network, worker) => {
  network.answer = cutOff;
  const cut = navigate(worker);
  await assert.rejects(cut.answer, TypeError);
  await cut.kept;
  await network.close();
  const refused = navigate(worker);
  await assert.rejects(refused.answer, TypeError);
  await refused.kept;
  assert.strictEqual(await worker.caches.match('/'), undefined);
});

async function main() {
  let failed = 0;
  for (const {name, body} of tests) {
    const network = await startNetwork();
    try {
      await body(network, startWorker(network.origin));
      console.log(`ok - ${name}`);
    } catch (err) {
      failed += 1;
      console.log(`not ok - ${name}\n${err.stack}`);
    } finally {
      await network.close();
    }
  }
  const passed = tests.length - failed;
  console.log(`serviceWorkerWholePage: ${passed}/${tests.length} tests passed`);
  // The deadline timers of the worker's navigations are still pending.
  process.exit(failed ? 1 : 0);
}

main();

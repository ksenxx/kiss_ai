// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Shared body of every `*.coverage.js` gate in this directory.
//
// A gate runs one functional jsdom suite under NODE_V8_COVERAGE and then
// requires 100% line coverage of the code fenced by
// `// <mark>-coverage:start` / `// <mark>-coverage:end` comments in one or
// more media/*.js files, keyed on the `//# sourceURL` pragma the suite
// appends when it evals each file.  The gates differ only in their suite,
// mark, targets and report label, so the spawn, V8-report painting and
// region accounting live here once.

'use strict';

const assert = require('assert');
const {spawn, spawnSync} = require('child_process');
const fs = require('fs');
const net = require('net');
const os = require('os');
const path = require('path');

const MEDIA = path.join(__dirname, '..', 'media');
// The apps of the side panel's Apps grid, whose files the page loads
// as it loads media/'s.
const APPS = path.join(__dirname, '..', '..', 'apps');
// Below run-all.js's 10 min suite limit, so a hung suite is killed and
// reported here (and its coverage directory removed) first.  A limit
// for a slow machine that also runs other tests: the heaviest suite,
// historyProjects.test.js, takes 33 s under coverage alone on an idle
// 80-core box and 78 s on a 10-core laptop under load (2026-11), where
// a full test run made suites of 20 s to 35 s take over 90 s.
const CHILD_TIMEOUT_MS = 8 * 60 * 1000;
// How long the cleanup of the guard's group (`removeCoverageOnceGone`)
// waits for the group to be gone, and how much longer than the guard's
// own timeout the gate waits before it kills a guard that never acted.
const CLEANUP_TIMEOUT_MS = 5 * 1000;
// What the guard reports on fd 3 when it killed a suite at its timeout.
const TIMED_OUT = 'T';

// Node 24+ enables the Maglev compiler and background Sparkplug compilation;
// either can hang `process.exit()` (nodejs/node#64274), which is why
// run-all.js passes these flags to every suite.  The child gets them even
// when the gate itself was started without them.
const V8_FLAGS = ['--no-maglev', '--no-concurrent-sparkplug'];

// Windows has no process groups to lead or kill, and a pipe handed to a
// child as fd 3 is not readable through `net.Socket({fd: 3})` there
// (`read ENOTCONN`): the suite runs without the guard below, and the
// timeout kills the suite itself.
const WINDOWS = process.platform === 'win32';

// The `identity` of every file under media/ when this gate's first suite
// started, by path (`runCovered` notes them, `measure` compares).
let mediaAtStart;

/**
 * What changes whenever `file`'s text does: its inode, size and
 * timestamps; undefined when there is no such file.
 */
function identity(file) {
  const s = fs.statSync(file, {throwIfNoEntry: false});
  return s && `${s.ino}:${s.size}:${s.mtimeMs}:${s.ctimeMs}`;
}

/**
 * The `identity` of every file under media/ and the apps' folders, by
 * path.  A copy of this file run from a scratch directory (the gate's
 * own tests) has neither beside it and nothing to measure: none then.
 */
function mediaIdentities() {
  const ids = {};
  for (const dir of [MEDIA, APPS]) {
    if (!fs.existsSync(dir)) continue;
    for (const name of fs.readdirSync(dir, {recursive: true})) {
      const file = path.join(dir, name);
      ids[file] = identity(file);
    }
  }
  return ids;
}

/**
 * SIGKILL process group `pgid`; a group already gone is fine.  Anything
 * but a safe integer above 1 is refused: `process.kill(-0)` (0, '',
 * null, false, an empty pid file read as a number) would signal the
 * caller's own group, `process.kill(-1)` (init's pid, as an orphan reads
 * its parent) every process the caller may signal, and a negative
 * number the process it negates to.
 */
function killGroup(pgid) {
  if (!Number.isSafeInteger(pgid) || pgid <= 1) return;
  try {
    process.kill(-pgid, 'SIGKILL');
  } catch {
    // ESRCH: every process of the group has exited.
  }
}

/**
 * Run `testFile` (a path relative to this directory) under NODE_V8_COVERAGE
 * and return the parsed V8 coverage reports it produced.
 *
 * The suite runs under a guard (`guardSuite`, this file run as a script)
 * that leads a new process group, so the suite and everything it starts
 * are killed together, whether or not they hold this process's output (a
 * worker started with stdio 'ignore' does not).  When the suite exits the
 * guard reports its status on fd 3 and SIGKILLs the group, itself
 * included; after `timeoutMs` (CHILD_TIMEOUT_MS unless a test lowers it)
 * it reports TIMED_OUT instead and does the same.  Either way it leaves
 * a cleanup that removes the coverage directory should this process die
 * before it could (`retireGroup`), as it does when this process is killed
 * while the suite runs.  So nothing the suite started outlives the gate,
 * run by run-all.js or on its own.  A guard that never acts is SIGKILLed
 * CLEANUP_TIMEOUT_MS after its timeout and this process kills the group.
 *
 * The child runs with V8_FLAGS only.  This process's own flags are not
 * passed on: a `node -e` / `-p` gate would make the child run that code
 * again (and recurse) instead of the suite, and `--watch` or `--inspect`
 * do not belong to it either; a preload in NODE_OPTIONS still reaches it
 * through the environment.  The suite writes straight to this process's
 * stdout and stderr, so what it printed survives a kill of the whole
 * process group.  When it fails or times out the coverage directory is
 * removed and the process exits with the suite's status.  The directory
 * is removed as well when a report cannot be read (one cut short does
 * not parse), which throws.
 *
 * Before the gate's first suite the identity of every media file is
 * noted, for `measure` to refuse one that changed since.
 */
function runCovered(testFile, mark, timeoutMs = CHILD_TIMEOUT_MS) {
  mediaAtStart = mediaAtStart || mediaIdentities();
  const covDir = fs.mkdtempSync(path.join(os.tmpdir(), `${mark}-cov-`));
  const suite = path.join(__dirname, testFile);
  const res = spawnSync(
    process.execPath,
    WINDOWS
      ? [...V8_FLAGS, suite]
      : [
          ...V8_FLAGS,
          __filename,
          suite,
          String(timeoutMs),
          String(process.pid),
        ],
    {
      env: Object.assign({}, process.env, {NODE_V8_COVERAGE: covDir}),
      // fd 3: the guard's lifeline to this process (see guardSuite).
      stdio: WINDOWS
        ? ['ignore', 'inherit', 'inherit']
        : ['ignore', 'inherit', 'inherit', 'pipe'],
      detached: !WINDOWS,
      timeout: WINDOWS ? timeoutMs : timeoutMs + CLEANUP_TIMEOUT_MS,
      killSignal: 'SIGKILL',
    },
  );
  // pid 0: the guard never started, and -0 would name our own group.
  if (res.pid && !WINDOWS) killGroup(res.pid);
  // A guard that saw its suite exit or time out wrote that on fd 3 and
  // then died of its own SIGKILL; one that died otherwise wrote nothing.
  const reported = WINDOWS ? '' : String(res.output ? res.output[3] : '');
  const timedOut =
    reported === TIMED_OUT || (res.error && res.error.code === 'ETIMEDOUT');
  const status = timedOut ? 1 : reported ? Number(reported) : res.status;
  if (status !== 0) {
    fs.rmSync(covDir, {recursive: true, force: true});
    let why = 'the functional test itself FAILED';
    if (timedOut) {
      why =
        'the functional test did not exit within ' +
        `${timeoutMs / 1000}s, killed`;
    } else if (res.error) {
      why = `could not run the functional test: ${res.error}`;
    }
    console.error(`coverage gate: ${why}`);
    process.exit(status || 1);
  }
  try {
    return fs
      .readdirSync(covDir)
      .map(f => JSON.parse(fs.readFileSync(path.join(covDir, f), 'utf-8')));
  } finally {
    fs.rmSync(covDir, {recursive: true, force: true});
  }
}

/**
 * Paint one script's V8 block-coverage ranges onto a byte array of `length`
 * (1 = executed, 0 = not).  Outer ranges are painted first so that an inner
 * zero-count range overrides its executed parent.
 */
function paintInstance(functions, length) {
  const painted = new Uint8Array(length);
  const ranges = [];
  for (const fn of functions) for (const r of fn.ranges) ranges.push(r);
  ranges.sort(
    (a, b) => a.startOffset - b.startOffset || b.endOffset - a.endOffset,
  );
  for (const r of ranges) {
    const v = r.count > 0 ? 1 : 0;
    const end = Math.min(r.endOffset, length);
    for (let i = Math.max(0, r.startOffset); i < end; i++) painted[i] = v;
  }
  return painted;
}

/**
 * Union the coverage of every eval instance whose url ends with `sourceUrl`
 * across `reports`; returns the covered byte array and the instance count.
 */
function collectCoverage(reports, sourceUrl, length) {
  const covered = new Uint8Array(length);
  let instances = 0;
  for (const report of reports) {
    for (const script of report.result || []) {
      if (!script.url || !script.url.endsWith(sourceUrl)) continue;
      instances++;
      const painted = paintInstance(script.functions, length);
      for (let i = 0; i < length; i++) if (painted[i]) covered[i] = 1;
    }
  }
  return {covered, instances};
}

/**
 * The interior of every `mark` region of `lines` as zero-based half-open
 * [start, end) line intervals: `start` is the line after the opening fence,
 * `end` the index of the closing fence.  `target.regions` pins the exact
 * number of regions (so deleting a fence cannot silently shrink the gate),
 * `target.minRegions` (default 1) only a lower bound.
 */
function findRegions(lines, mark, name, target) {
  const startMark = `// ${mark}-coverage:start`;
  const endMark = `// ${mark}-coverage:end`;
  const regions = [];
  let start = -1;
  for (let i = 0; i < lines.length; i++) {
    const t = lines[i].trim();
    if (t === startMark) {
      assert.strictEqual(start, -1, `nested ${startMark} in ${name}`);
      start = i + 1;
    } else if (t === endMark) {
      assert.ok(start >= 0, `${endMark} without start in ${name}`);
      regions.push([start, i]);
      start = -1;
    }
  }
  assert.strictEqual(start, -1, `unclosed ${mark}-coverage region in ${name}`);
  if (target.regions !== undefined) {
    assert.strictEqual(
      regions.length,
      target.regions,
      `${name} must contain exactly ${target.regions} ${mark} regions`,
    );
  } else {
    assert.ok(
      regions.length >= (target.minRegions || 1),
      `expected at least ${target.minRegions || 1} ${mark} region(s) in ${name}`,
    );
  }
  return regions;
}

/** Blank lines and comment lines carry no code and are never counted. */
function isCodeLine(line) {
  const t = line.trim();
  return !(t === '' || t.startsWith('//') || t.startsWith('*') || t === '/**');
}

/**
 * Line coverage of every `mark` region of one target file, or of the
 * whole file when `target.wholeFile` is set.  A line counts as hit when
 * any of its non-whitespace bytes executed, or, with `everyByte`, only
 * when all of them did (V8 gives an untaken `return;` or `||` operand a
 * zero count even when it shares a line with run code).  Returns the
 * counts, the missed lines, and the file's text with its covered-byte
 * map for gates that also inspect branches.
 *
 * `reports` hold byte offsets into the text the suites eval'd, so they
 * fit the file only while it is the one the suites read: a file that
 * changed since `runCovered` started the first of them is refused by
 * name (exit 1) instead of measured, which would report lines the
 * suites ran as uncovered.
 */
function measure(target, mark, reports, everyByte) {
  const name = target.file;
  const file = path.join(target.app ? APPS : MEDIA, name);
  const src = fs.readFileSync(file, 'utf-8');
  if (identity(file) !== mediaAtStart[file]) {
    console.error(
      `coverage gate: media/${name} changed while its suite ran, so the ` +
        'coverage cannot be mapped onto it; run the gate again',
    );
    process.exit(1);
  }
  const lines = src.split('\n');
  const regions = target.wholeFile
    ? [[0, lines.length]]
    : findRegions(lines, mark, name, target);
  const {covered, instances} = collectCoverage(
    reports,
    target.sourceUrl,
    src.length,
  );
  assert.ok(
    instances > 0,
    `no ${target.sourceUrl} coverage entries found -- did the test stop ` +
      'eval-ing it with the sourceURL pragma?',
  );
  const starts = new Array(lines.length);
  let offset = 0;
  for (let n = 0; n < lines.length; n++) {
    starts[n] = offset;
    offset += lines[n].length + 1;
  }
  let total = 0;
  let hit = 0;
  const missed = [];
  for (const [a, b] of regions) {
    for (let n = a; n < b; n++) {
      const line = lines[n];
      if (!isCodeLine(line)) continue;
      total++;
      let hitBytes = 0;
      let codeBytes = 0;
      for (let i = 0; i < line.length; i++) {
        if (/\s/.test(line[i])) continue;
        codeBytes++;
        if (covered[starts[n] + i]) hitBytes++;
      }
      if (everyByte ? hitBytes === codeBytes : hitBytes > 0) hit++;
      else missed.push({n: n + 1, line});
    }
  }
  assert.ok(total > 0, `${name} ${mark} regions must not be empty`);
  return {
    name,
    total,
    hit,
    missed,
    instances,
    regions: regions.length,
    src,
    covered,
  };
}

/**
 * Run the gate: spawn `opts.testFile` (one suite, or a list of suites run
 * in turn) under coverage and require 100% line coverage of every
 * `opts.mark` region in each of `opts.targets`
 * (`{file, sourceUrl, regions | minRegions | wholeFile, app}`; `file`
 * is relative to media/, or with `app` to src/kiss/apps/).
 * `opts.label` names the feature in the report; `opts.everyByte`
 * demands that every non-whitespace byte of each line ran, not just
 * one.  Exits 1 on any miss.
 */
function gateRegions(opts) {
  let reports = [];
  for (const testFile of [].concat(opts.testFile)) {
    reports = reports.concat(runCovered(testFile, opts.mark));
  }
  const results = opts.targets.map(t =>
    measure(t, opts.mark, reports, opts.everyByte),
  );
  let failed = false;
  console.log('');
  for (const r of results) {
    const pct = ((100 * r.hit) / r.total).toFixed(1);
    console.log(
      `${opts.label} line coverage ${r.name}: ${r.hit}/${r.total} ` +
        `(${pct}%) over ${r.regions} regions, ${r.instances} eval instances`,
    );
    if (!r.missed.length) continue;
    failed = true;
    console.error(
      `\nUNCOVERED ${opts.label.toUpperCase()} LINES in ${r.name}:`,
    );
    for (const m of r.missed) {
      console.error(`  ${String(m.n).padStart(5)}: ${m.line}`);
    }
  }
  if (failed) {
    console.error('\ncoverage gate FAILED: 100% line coverage required');
    process.exit(1);
  }
  console.log(
    `coverage gate passed: 100% line coverage of the ${opts.label} code.`,
  );
}

/**
 * The guard `runCovered` starts as `node coverage_gate.js <suite>
 * <timeoutMs> <gatePid>`, the leader of a new process group: run `suite`
 * in that group and, once it exits or `timeoutMs` have passed, write its
 * status (TIMED_OUT for the latter) on fd 3 and retire the group
 * (`retireGroup`; `process.ppid` is read when asked, so once the gate is
 * gone it names whoever adopted the guard, hence `gatePid`).  Leaving
 * either to the gate let a gate killed between the guard's end and its
 * own kill of the group (nothing was left to notice) leave what the suite
 * started running.  Fd 3 is a pipe from the
 * gate, which never writes to it, so its end means the gate is gone
 * before the suite ended (killed with its own process group, as
 * run-all.js stops a gate, or by a terminal's Ctrl-C, which reaches only
 * the gate's group); the guard then retires the group as well.
 */
function guardSuite(suite, timeoutMs, gatePid) {
  const child = spawn(process.execPath, [...V8_FLAGS, suite], {
    stdio: ['ignore', 'inherit', 'inherit'],
  });
  child.on('exit', code =>
    reportAndRetire(gatePid, String(code === null ? 1 : code)),
  );
  setTimeout(reportAndRetire, timeoutMs, gatePid, TIMED_OUT);
  const gate = new net.Socket({fd: 3, readable: true, writable: false});
  gate.on('close', retireGroup.bind(null, gatePid));
  gate.resume();
}

/**
 * The guard: write `status` on fd 3 for the gate `gatePid`, then retire
 * the group.  A write failing with the gate gone (EPIPE) retires it all
 * the same.
 */
function reportAndRetire(gatePid, status) {
  try {
    fs.writeSync(3, status);
  } finally {
    retireGroup(gatePid);
  }
}

/**
 * The guard: SIGKILL the group, itself, the suite and what it started
 * included (the kill of one's own group writes this process's coverage
 * first).  The gate removes the coverage directory, but may die before it
 * does, and the guard cannot, dying with the group, so it first starts a
 * cleanup (`removeCoverageOnceGone`, this file run as a script) outside
 * the group that waits for the gate `gatePid`: in a session of its
 * own, holding none of the gate's output, and without NODE_V8_COVERAGE,
 * or it would write a report of its own into the directory it removes
 * (the variable is named with no value: `spawn` copies it into an
 * environment that does not name it).  `spawn` returns once the cleanup
 * runs there, and the group is killed whether or not it could be started.
 */
function retireGroup(gatePid) {
  const covDir = process.env.NODE_V8_COVERAGE;
  try {
    spawn(
      process.execPath,
      [
        ...V8_FLAGS,
        __filename,
        '--cleanup',
        String(process.pid),
        covDir,
        String(gatePid),
      ],
      {
        env: Object.assign({}, process.env, {NODE_V8_COVERAGE: undefined}),
        stdio: 'ignore',
        detached: true,
      },
    );
  } finally {
    killGroup(process.pid);
  }
}

/**
 * The cleanup `retireGroup` starts as `node coverage_gate.js --cleanup
 * <pgid> <covDir> <gatePid>`: once no process of group `pgid` is left to
 * write a report into `covDir` (the guard writes its own as it kills the
 * group: node flushes coverage before a process signals itself), or after
 * CLEANUP_TIMEOUT_MS (a zombie nobody reaps stays in its group), wait
 * while the gate `gatePid` lives and has not removed `covDir` itself (it
 * reads the reports first), then remove `covDir`.  It kills nothing: the
 * guard has, and a group whose processes are all gone may be another's
 * by now.  A dead gate its parent has not reaped yet is gone too
 * (`isRunning`); a pid reused after the gate died only makes it wait
 * longer.
 */
function removeCoverageOnceGone(pgid, covDir, gatePid) {
  const pause = new Int32Array(new SharedArrayBuffer(4));
  const deadline = Date.now() + CLEANUP_TIMEOUT_MS;
  while (Date.now() < deadline && isAlive(-pgid)) {
    Atomics.wait(pause, 0, 0, 20);
  }
  while (fs.existsSync(covDir) && gatePid > 1 && isRunning(gatePid)) {
    Atomics.wait(pause, 0, 0, 20);
  }
  fs.rmSync(covDir, {recursive: true, force: true});
}

/** Whether process (or, negative, process group) `pid` still exists. */
function isAlive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false; // ESRCH: gone; EPERM: the pid is another user's now.
  }
}

/**
 * Whether process `pid` exists and is no zombie: a process that ended
 * keeps its pid until its parent reaps it, which may wait on what waits
 * here.  Its state is in /proc on Linux and from `ps` elsewhere.
 */
function isRunning(pid) {
  if (!isAlive(pid)) return false;
  let state;
  try {
    const stat = fs.readFileSync(`/proc/${pid}/stat`, 'utf8');
    state = stat.slice(stat.lastIndexOf(')') + 2, stat.lastIndexOf(')') + 3);
  } catch {
    const ps = ['-o', 'stat=', '-p', String(pid)];
    state = (spawnSync('ps', ps, {encoding: 'utf8'}).stdout || '').trim();
  }
  return !state.startsWith('Z');
}

module.exports = {runCovered, measure, gateRegions, killGroup};

if (require.main === module) {
  if (process.argv[2] === '--cleanup') {
    removeCoverageOnceGone(
      Number(process.argv[3]),
      process.argv[4],
      Number(process.argv[5]),
    );
    // Exit rather than wait for the event loop to empty: a NODE_OPTIONS
    // preload may keep a timer on it, and nothing is left to kill this
    // process.
    process.exit(0);
  } else {
    guardSuite(process.argv[2], Number(process.argv[3]), process.argv[4]);
  }
}

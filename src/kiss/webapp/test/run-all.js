// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Runs every test in this directory. The list is discovered from disk rather
// than hand-maintained in package.json, which silently drifted and left 32
// suites unrun. Each suite runs in its own node process so a suite cannot
// leak globals, timers or listeners into the next; the suites share no
// port, file or global state, so a pool of them runs at once (one per CPU,
// capped) and `npm test` takes about the longest suite instead of the sum
// of all of them (~25 s instead of ~700 s on an 80-core machine). Suites
// are started in sorted order and each one's output is printed in one
// piece when it ends, so the log stays grouped by suite. `--serial` runs
// them one at a time, for debugging, and an argument that is no option
// (`node test/run-all.js <filter>`) runs only the suites whose file name
// holds it.

/* global require, __dirname, console, process, setTimeout, clearTimeout */

'use strict';

const fs = require('fs');
const os = require('os');
const path = require('path');
const {spawn} = require('child_process');

const TEST_DIR = __dirname;

// V8 flags for every suite process.  Node 24+ enables the Maglev optimizing
// compiler and background ("concurrent") Sparkplug compilation.  Either can
// leave a V8 worker thread parked waiting for a main-thread GC at the moment
// `process.exit()` joins the worker pool, and the join then never returns
// (nodejs/node#64274, fix PR #66171 unmerged as of Node 25.8.1).  One suite
// in ~700 runs hung this way after printing its final "passed" line.  The
// flags must be passed on the command line: NODE_OPTIONS rejects V8 flags,
// and `v8.setFlagsFromString` inside the suite leaves code compiled before
// the call eligible for the background compilers.  Spelled out here rather
// than required from coverage_gate.js: conc1018_m_runall_grandchild copies
// this file alone into a scratch directory and runs it there.
const V8_FLAGS = ['--no-maglev', '--no-concurrent-sparkplug'];

// Upper bound on one suite's wall-clock time, so that a hang (in a suite,
// or in the runtime at exit) is reported as a failure naming the suite
// instead of stalling `npm test` until someone kills it.  A bound for a
// slow machine that also runs other tests, not for the fastest one idle
// (2026-11): the slowest suite, projects.coverage.js, takes 45 s alone
// on an 80-core box and 95 s on a 10-core laptop under load, where a
// full test run made coverage gates of 20 s to 35 s take over 90 s.
// The two minutes this was before killed such suites.  Ten minutes is
// above what a gate allows one suite of its own (CHILD_TIMEOUT_MS in
// coverage_gate.js).  KISS_SUITE_TIMEOUT_MS overrides it: the test of
// this runner (conc1018_m_runall_grandchild) runs it with a cap of seconds.
const SUITE_TIMEOUT_MS =
  Number(process.env.KISS_SUITE_TIMEOUT_MS) || 10 * 60 * 1000;
// When KISS_SUITE_DRAIN_MS is set, the pipes of a suite that has exited
// are waited for that long from its exit instead of until SUITE_TIMEOUT_MS
// (the same test sets it, so that its exited suite cannot lose a race
// with a cap counted from the spawn).
const DRAIN_MS = Number(process.env.KISS_SUITE_DRAIN_MS) || 0;

// Suites running at once: one per CPU, capped (each is a node + jsdom
// process of a few hundred MB, and the *.coverage.js gates spawn a child
// suite of their own).
const MAX_JOBS = 32;

// What a suite's report keeps of its output: its first and its last
// OUTPUT_KEPT bytes, so that a suite flooding its pipes until its timeout
// cannot use up this process's memory (see Spool).  A chunk to the
// same stream as the one before is merged into it while the two come to
// at most MERGE_MAX bytes, and each chunk kept otherwise also counts
// ENTRY_COST bytes, about what its Buffer and its record take, so that a
// flood of tiny writes is bounded too, even one alternating streams.
const OUTPUT_KEPT = 4 * 1024 * 1024;
const MERGE_MAX = 4096;
const ENTRY_COST = 1024;

// What the reports of finished suites may queue in this process's
// stdout and stderr for a slow reader, each write costing its length
// plus ENTRY_COST: past it, no further suite starts until it has been
// written (see emit).
const QUEUED_MAX = 4 * OUTPUT_KEPT;

// Where there are process groups, each suite has a watcher: a child of
// this process, in a process group of its own, started first, that reads
// the suite's pid (its process group) from its stdin, a pipe from this
// process, and SIGKILLs that group once the pipe ends.  The suite runs
// as `sh -c SUITE_SHELL sh <command> <args>`: its shell writes its own pid
// to the watcher on descriptor 3, closes it and execs the command (which
// keeps the pid).  The kernel closes the pipe however this process ends,
// so no suite outlives it, not even where it could not kill the suites
// itself (stopped, then SIGKILLed), and not one it had only just spawned:
// the pipe stays open until the suite has written its pid.  Reporting
// the suite SIGKILLs its watcher, and this process reaps both: a watcher
// left to outlive its parent would go to an init or subreaper that may
// reap nothing.  The shell closes descriptor 3 in a command of its own:
// closed in the redirections of the `exec` of the command, the /bin/sh
// of macOS (bash 3.2) would hand the command a copy of it, saved for a
// restore that never comes, and the pipe would last as long as the suite.
const WATCHER =
  process.platform === 'win32'
    ? null
    : ['-c', 'read p || exit; read _; kill -KILL -"$p"', 'sh'];
const SUITE_SHELL = ['-c', 'echo $$ >&3; exec 3>&-; exec "$@"', 'sh'];

// The words after which a '/' starts a regular expression literal.
const OPERAND_KEYWORDS = new Set([
  'await', 'case', 'delete', 'do', 'else', 'in', 'instanceof', 'new',
  'of', 'return', 'throw', 'typeof', 'void', 'yield',
]);

/**
 * The texts of the string literals (template literals included, whole)
 * of the JavaScript source `src`, skipping comments and regular
 * expression literals.  A '/' starts a regular expression where an
 * operand may: at the start, after an operator or an opening bracket, or
 * after a word of OPERAND_KEYWORDS; after a name, a number, a literal or
 * a closing bracket, it divides (so `if (x) /re/` reads as a division).
 * Only a template literal may span lines.
 */
function stringLiterals(src) {
  const texts = [];
  let operand = true;
  let i = 0;
  while (i < src.length) {
    const c = src[i];
    if (src.startsWith('//', i)) {
      const end = src.indexOf('\n', i);
      i = end < 0 ? src.length : end;
    } else if (src.startsWith('/*', i)) {
      const end = src.indexOf('*/', i + 2);
      i = end < 0 ? src.length : end + 2;
    } else if (c === "'" || c === '"' || c === '`' || (c === '/' && operand)) {
      let j = i + 1;
      let inClass = false;
      while (
        j < src.length &&
        (src[j] !== c || inClass) &&
        (c === '`' || src[j] !== '\n')
      ) {
        if (src[j] === '\\') j += 1;
        else if (c === '/' && src[j] === '[') inClass = true;
        else if (c === '/' && src[j] === ']') inClass = false;
        j += 1;
      }
      if (c !== '/') texts.push(src.slice(i + 1, j));
      i = j + 1;
      operand = false;
    } else if (/[\w$]/.test(c)) {
      const word = /^[\w$]+/.exec(src.slice(i, i + 64))[0];
      operand = OPERAND_KEYWORDS.has(word);
      i += word.length;
    } else {
      if (!/\s/.test(c)) operand = !')]}'.includes(c);
      i += 1;
    }
  }
  return texts;
}

// The filter of the suites to run, if any (see the top of this file).
const FILTER = process.argv.slice(2).find(arg => !arg.startsWith('--'));

// Every *.test.js and *.coverage.js suite.  A *.coverage.js gate runs its
// *.test.js suites as children (under NODE_V8_COVERAGE) and fails when one
// of them fails, so a suite a gate runs is run through the gate only.  A
// gate names each suite it runs in a quoted '*.test.js' string (its
// `testFile`, or an entry of its SUITES list), which is how they are
// found here.  Only string literals count: a suite a gate merely
// mentions in a comment is not run by it, and must not be dropped from
// the run on that account.  With a filter, only the files that hold it
// count: a suite it names runs, through a gate only where the filter
// names that gate too.
function testFiles() {
  const files = fs
    .readdirSync(TEST_DIR)
    .filter(f => FILTER === undefined || f.includes(FILTER));
  const gated = new Set();
  for (const gate of files.filter(f => f.endsWith('.coverage.js'))) {
    const src = fs.readFileSync(path.join(TEST_DIR, gate), 'utf-8');
    for (const text of stringLiterals(src)) {
      if (/^[\w.-]+\.test\.js$/.test(text)) gated.add(text);
    }
  }
  return files
    .filter(
      f =>
        f.endsWith('.coverage.js') || (f.endsWith('.test.js') && !gated.has(f)),
    )
    .sort();
}

/** Suites to run at once: one per CPU this process may use, capped. */
function poolSize() {
  if (process.argv.includes('--serial')) return 1;
  const cpus = Math.min(os.availableParallelism(), cgroupCpus());
  return Math.max(1, Math.min(cpus, MAX_JOBS));
}

/**
 * The CPUs the CPU quota of this process's cgroup (v2) allows, as
 * `docker run --cpus` sets it; Infinity without one.  The affinity mask
 * (taskset, a cpuset) is os.availableParallelism()'s.
 */
function cgroupCpus() {
  try {
    const cgroup = fs.readFileSync('/proc/self/cgroup', 'utf8');
    const dir = path.join('/sys/fs/cgroup', cgroup.match(/^0::(.*)$/m)[1]);
    const max = fs.readFileSync(path.join(dir, 'cpu.max'), 'utf8');
    const [quota, period] = max.split(' ').map(Number);
    if (quota > 0 && period > 0) return Math.ceil(quota / period);
  } catch {
    // No cgroup v2 (macOS, Windows, cgroup v1) or no cpu controller.
  }
  return Infinity;
}

// The suite processes not yet reported.  Where there are process groups
// each leads its own (spawned `detached`), so that killing a suite also
// kills whatever it spawned, and has a watcher (`child.watcher`, see
// WATCHER).
const children = new Set();

// The watchers that have not exited yet, reported suites' included.
const watchers = new Set();

// Set by SIGINT/SIGTERM: no further suite is started.
let stopping = false;

/** SIGKILL `child`'s whole process group and its watcher (on Windows,
 * which has neither, `child` alone); a group already gone is fine. */
function killGroup(child) {
  try {
    if (WATCHER) process.kill(-child.pid, 'SIGKILL');
    else child.kill('SIGKILL');
  } catch {
    // ESRCH: the group exited before the kill.  Or the child was never
    // started: process.kill() throws on its missing pid, signalling none.
  }
  child.watcher?.kill('SIGKILL');
}

/** Start a suite's watcher (see WATCHER).  One that could not be
 * started has no pid and emits 'error', never 'exit'. */
function watch() {
  const watcher = spawn('/bin/sh', WATCHER, {
    stdio: ['pipe', 'ignore', 'ignore'],
    detached: true,
  });
  if (watcher.pid) {
    watchers.add(watcher);
    watcher.once('exit', () => watchers.delete(watcher));
  }
  return watcher;
}

/**
 * One suite's output, in order, for its report: all of it up to
 * 2 * OUTPUT_KEPT bytes; past that, its first and its last OUTPUT_KEPT
 * bytes (in whole chunks) and a line saying how much lay between them.
 */
class Spool {
  constructor() {
    this.head = []; // {stream, chunk}, the first OUTPUT_KEPT bytes
    this.headBytes = 0;
    this.tail = []; // what came after them, from index `start` on
    this.start = 0;
    this.tailBytes = 0;
    this.dropped = 0;
  }

  /** Keep `chunk`, written to `stream`, dropping the oldest tail.  An
   * entry costs its length plus ENTRY_COST. */
  push(stream, chunk) {
    const entries = this.headBytes < OUTPUT_KEPT ? this.head : this.tail;
    const last = entries[entries.length - 1];
    let cost = chunk.length;
    if (
      last?.stream === stream &&
      last.chunk.length + chunk.length <= MERGE_MAX
    ) {
      last.chunk = Buffer.concat([last.chunk, chunk]);
    } else {
      entries.push({stream, chunk});
      cost += ENTRY_COST;
    }
    if (entries === this.head) {
      this.headBytes += cost;
      return;
    }
    this.tailBytes += cost;
    while (
      this.tailBytes - this.tail[this.start].chunk.length - ENTRY_COST >=
      OUTPUT_KEPT
    ) {
      const old = this.tail[this.start].chunk.length;
      this.start += 1;
      this.tailBytes -= old + ENTRY_COST;
      this.dropped += old;
    }
    if (this.start * 2 > this.tail.length) {
      this.tail = this.tail.slice(this.start);
      this.start = 0;
    }
  }

  /** Write what was kept to the streams it was written to. */
  replay() {
    emitRuns(this.head);
    if (this.dropped > 0) {
      emit(
        process.stderr,
        Buffer.from(`[... ${this.dropped} bytes of output dropped ...]\n`),
      );
    }
    emitRuns(this.tail.slice(this.start));
  }
}

/** Write `entries` ({stream, chunk}), in order, one write per run of
 * entries to the same stream. */
function emitRuns(entries) {
  let i = 0;
  while (i < entries.length) {
    let j = i + 1;
    while (j < entries.length && entries[j].stream === entries[i].stream) j += 1;
    const chunks = entries.slice(i, j).map(entry => entry.chunk);
    emit(entries[i].stream, Buffer.concat(chunks));
    i = j;
  }
}

// What the writes of reports to this process's stdout and stderr cost
// (see QUEUED_MAX) until those streams have written them, and what to
// call once that is at most QUEUED_MAX again (main's startSuites).
let queued = 0;
let onQueueWritten = null;

/** Write `chunk` to `stream`, counted in `queued` until written. */
function emit(stream, chunk) {
  const cost = chunk.length + ENTRY_COST;
  queued += cost;
  stream.write(chunk, () => written(cost));
}

/** A write of `cost` by emit() is done: call onQueueWritten once the
 * queue is short enough. */
function written(cost) {
  queued -= cost;
  if (queued > QUEUED_MAX || !onQueueWritten) return;
  const resume = onQueueWritten;
  onQueueWritten = null;
  resume();
}

/** Whether the suite process has exited (been reaped), whether or not
 * its stdio pipes have closed yet. */
function exited(child) {
  return child.exitCode !== null || child.signalCode !== null;
}

/**
 * Run one suite in its own node process and call `done(file, passed)`
 * when it ends.  Its stdout and stderr are buffered and replayed to
 * this process's streams in one piece, under a header, so the output
 * of suites running at once does not interleave.  Normally the suite is
 * reported once it has exited and its output pipes have closed, so that
 * no trailing output is lost.  Reporting it SIGKILLs its process group, which
 * ends whatever it left running there without holding its pipes (stdio
 * 'ignore'), such as a worker of a suite a *.coverage.js gate killed at
 * the gate's own timeout.  After SUITE_TIMEOUT_MS the group is
 * SIGKILLed at once and the suite is reported as failed, with the
 * output so far, as soon as its process has exited, which may be long
 * before the timeout: a process the suite started can inherit its pipes
 * and outlive it (even the kill, when it left the suite's process
 * group), so the pipes are not waited for and the runner's ends of them
 * are dropped.
 */
function runSuite(file, index, total, done) {
  const command = [process.execPath, ...V8_FLAGS, path.join(TEST_DIR, file)];
  const watcher = WATCHER ? watch() : null;
  const child = spawn(
    WATCHER ? '/bin/sh' : command[0],
    WATCHER ? [...SUITE_SHELL, ...command] : command.slice(1),
    {
      // A watcher that could not be started has no stdin: the suite's
      // shell then fails to write its pid, and runs unwatched until the
      // watcher's 'error' fails it.
      stdio: WATCHER
        ? ['ignore', 'pipe', 'pipe', watcher.stdin ?? 'ignore']
        : ['ignore', 'pipe', 'pipe'],
      cwd: path.dirname(TEST_DIR),
      detached: WATCHER !== null,
    },
  );
  child.watcher = watcher;
  watcher?.on('error', failToStart);
  // A child that could not be started (no pid) is not a process to kill
  // or to wait for: it emits 'error', never 'exit'.  It has no pipes
  // either when it was descriptors that ran out (EMFILE, ENFILE).
  if (child.pid) children.add(child);
  const output = new Spool();
  child.stdout?.on('data', chunk => output.push(process.stdout, chunk));
  child.stderr?.on('data', chunk => output.push(process.stderr, chunk));
  let timedOut = false;
  let exitedBeforeTimeout = false;
  let reported = false;
  let waitedMs = SUITE_TIMEOUT_MS;
  let timer = setTimeout(onTimeout, waitedMs);
  function onTimeout() {
    timedOut = true;
    exitedBeforeTimeout = exited(child);
    killGroup(child);
    if (exitedBeforeTimeout) report(child.exitCode);
  }
  function report(code) {
    if (reported || stopping) return;
    reported = true;
    clearTimeout(timer);
    children.delete(child);
    killGroup(child);
    child.watcher?.stdin?.destroy();
    child.stdout?.destroy();
    child.stderr?.destroy();
    console.log(`\n[${index + 1}/${total}] ${file}`);
    output.replay();
    if (timedOut) {
      const seconds = waitedMs / 1000;
      console.error(
        exitedBeforeTimeout
          ? `${file}: exited, but a process it started still held its ` +
              `output ${seconds}s later, killed`
          : `${file}: no exit after ${seconds}s, killed`,
      );
    }
    done(file, code === 0 && !timedOut);
  }
  let openOutputs = 2;
  function outputClosed() {
    openOutputs -= 1;
    if (openOutputs === 0 && exited(child)) report(child.exitCode);
  }
  child.stdout?.on('close', outputClosed);
  child.stderr?.on('close', outputClosed);
  child.on('exit', code => {
    if (timedOut || openOutputs === 0) report(code);
    else if (DRAIN_MS) {
      clearTimeout(timer);
      waitedMs = DRAIN_MS;
      timer = setTimeout(onTimeout, waitedMs);
    }
  });
  // The process could not be started (EAGAIN, EMFILE, ...): a failure of
  // this suite, not of the runner.  So is a watcher that could not be,
  // which leaves the suite unwatched.
  function failToStart(err) {
    output.push(process.stderr, Buffer.from(`${file}: ${err}\n`));
    report(1);
  }
  child.on('error', failToStart);
}

/**
 * SIGINT/SIGTERM: start no more suites, SIGKILL every unreported suite's
 * process group and watcher (in process groups of their own, so the
 * terminal's Ctrl-C does not reach them) and exit with 128 + signal once
 * every one of those processes has exited, so that none is handed to our
 * parent as a zombie.  A SIGKILLed child exits promptly, so this is bounded.
 * The exit is process.exit(), though it drops output a slow reader has
 * not taken yet: the interrupted run is over, and the timers and pipes
 * of its unreported suites would keep the process alive.
 */
function killAllAndExit(signal) {
  stopping = true;
  let alive = 0;
  function onSuiteExit() {
    alive -= 1;
    if (alive === 0) process.exit(128 + os.constants.signals[signal]);
  }
  for (const child of children) killGroup(child);
  for (const proc of [...children, ...watchers]) {
    if (exited(proc)) continue;
    alive += 1;
    proc.once('exit', onSuiteExit);
  }
  if (alive === 0) process.exit(128 + os.constants.signals[signal]);
}

function main() {
  const files = testFiles();
  if (files.length === 0) {
    console.error(
      FILTER === undefined
        ? 'no test files found in ' + TEST_DIR
        : `no suite has "${FILTER}" in its file name`,
    );
    // Not process.exit(1): it drops what the reader of a piped stdout or
    // stderr has not taken yet.  Nothing else keeps the process alive.
    process.exitCode = 1;
    return;
  }
  const jobs = poolSize();
  const failed = [];
  let next = 0;
  let running = 0;

  function suiteDone(file, passed) {
    if (!passed) failed.push(file);
    running -= 1;
    if (next < files.length) startSuites();
    else if (running === 0) report();
  }

  function startSuites() {
    if (queued > QUEUED_MAX) {
      onQueueWritten = startSuites;
      return;
    }
    while (!stopping && running < jobs && next < files.length) {
      running += 1;
      runSuite(files[next], next, files.length, suiteDone);
      next += 1;
    }
  }

  function report() {
    console.log(
      `\n${files.length - failed.length}/${files.length} suites passed`,
    );
    if (failed.length > 0) {
      console.error('FAILED SUITES:');
      failed.sort().forEach(f => console.error('  ' + f));
      // As above, not process.exit(1): every suite is reported, so only
      // the output still to be written keeps the process alive.
      process.exitCode = 1;
    }
  }

  console.log(`running ${files.length} suites, ${jobs} at a time`);
  process.on('SIGINT', killAllAndExit);
  process.on('SIGTERM', killAllAndExit);
  // A runner bug must not leave the detached suites running as orphans.
  process.on('uncaughtException', err => {
    console.error(err);
    killAllAndExit('SIGTERM');
  });
  startSuites();
}

main();

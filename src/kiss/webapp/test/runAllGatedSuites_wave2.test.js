// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end test for test/run-all.js's choice of suites: a suite that a
// *.coverage.js gate runs is run through that gate only, whether it is
// the gate's own X.test.js or another suite the gate names, as
// remotePasswordBypass.coverage.js names the transport* suites of its
// SUITES list.  The runner used to skip only X.test.js, so every other
// suite of a multi-suite gate ran twice per `npm test`.
//
// The runner is copied into a scratch directory holding a gate,
// a.coverage.js, that runs a.test.js and b.test.js the way
// coverage_gate.runCovered does (one child process each), and a lone
// c.test.js.  Every suite appends its name to a log, so the log lists
// the suite runs.

'use strict';

const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const {spawn, spawnSync} = require('child_process');

const RUNNER = path.join(__dirname, 'run-all.js');

/** Write the suite `name` into `dir`: it appends its name to `log`. */
function writeSuite(dir, name, log) {
  fs.writeFileSync(
    path.join(dir, name),
    `require('fs').appendFileSync(${JSON.stringify(log)}, '${name}\\n');\n`,
  );
}

/**
 * Write the gate a.coverage.js into `dir`: it runs `suites`, in order.
 * Its comments name c.test.js, which it does not run: a suite named in
 * a comment only must still be run by the runner itself, whatever the
 * comment follows (a ':' here), and a quote in a regular expression
 * before it on its line opens no string (which the apostrophe in the
 * comment would close, leaving its suite name as the gate's), whatever
 * precedes the expression (a comment, `typeof`).  A '//'
 * inside a string starts no comment: the SUITES after it on its line are
 * still found, and neither does a '/' that divides.
 */
function writeGate(dir, suites) {
  fs.writeFileSync(
    path.join(dir, 'a.coverage.js'),
    [
      "'use strict';",
      "// Compare with 'c.test.js', which this gate does not run.",
      "/* Nor does it run 'c.test.js' from a block comment. */",
      "const opts = {testFile:// nor from this one: 'c.test.js'",
      "  'unused'};",
      "const re = /'/; // don't run \"c.test.js\" from this gate",
      "const re2 = /* see */ /'/; // don't run \"c.test.js\" either",
      "const re3 = typeof /'/; // nor \"c.test.js\"",
      "const half = 4 / 2; const RE2 = /\"/;",
      "const path = require('path');",
      "const {execFileSync} = require('child_process');",
      "const SEP = '//'; " +
        `const SUITES = [${suites.map(s => `'${s}'`).join(', ')}];`,
      'for (const suite of SUITES) {',
      '  execFileSync(process.execPath, [path.join(__dirname, suite)]);',
      '}',
      '',
    ].join('\n'),
  );
}

function testGatedSuitesRunOnce() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'runall-gated-'));
  try {
    const log = path.join(dir, 'runs.log');
    fs.copyFileSync(RUNNER, path.join(dir, 'run-all.js'));
    for (const name of ['a.test.js', 'b.test.js', 'c.test.js']) {
      writeSuite(dir, name, log);
    }
    writeGate(dir, ['a.test.js', 'b.test.js']);
    const res = spawnSync(process.execPath, [path.join(dir, 'run-all.js')], {
      encoding: 'utf8',
      timeout: 60000,
      killSignal: 'SIGKILL',
    });
    const out = (res.stdout || '') + (res.stderr || '');
    assert.strictEqual(res.status, 0, out);
    assert.match(out, /\n2\/2 suites passed/, 'the gate and c.test.js only');
    const runs = fs.readFileSync(log, 'utf8').split('\n').filter(Boolean);
    assert.deepStrictEqual(
      runs.sort(),
      ['a.test.js', 'b.test.js', 'c.test.js'],
      'every suite ran exactly once',
    );
  } finally {
    fs.rmSync(dir, {recursive: true, force: true});
  }
  console.log('ok - a suite a gate names runs through the gate only');
}

// A failing suite that a gate names only in a comment fails the run: the
// runner must run it itself, not trust the gate with it.
function testASuiteNamedInAGateCommentStillRunsAndFails() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'runall-gated-'));
  try {
    const log = path.join(dir, 'runs.log');
    fs.copyFileSync(RUNNER, path.join(dir, 'run-all.js'));
    writeSuite(dir, 'a.test.js', log);
    fs.writeFileSync(
      path.join(dir, 'c.test.js'),
      "throw new Error('THIS SUITE MUST FAIL');\n",
    );
    writeGate(dir, ['a.test.js']);
    const res = spawnSync(process.execPath, [path.join(dir, 'run-all.js')], {
      encoding: 'utf8',
      timeout: 60000,
      killSignal: 'SIGKILL',
    });
    const out = (res.stdout || '') + (res.stderr || '');
    assert.notStrictEqual(res.status, 0, `the failing suite fails the run\n${out}`);
    assert.match(out, /THIS SUITE MUST FAIL/, 'c.test.js ran');
    assert.match(out, /\n1\/2 suites passed/, 'the gate and c.test.js');
  } finally {
    fs.rmSync(dir, {recursive: true, force: true});
  }
  console.log('ok - a suite a gate only mentions in a comment is run');
}

// A suite flooding its output keeps its report bounded: its first and
// last 4 MB, and a line saying how much was dropped between them.
function testAFloodingSuitesReportKeepsHeadAndTail() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'runall-flood-'));
  try {
    fs.copyFileSync(RUNNER, path.join(dir, 'run-all.js'));
    fs.writeFileSync(
      path.join(dir, 'flood.test.js'),
      [
        "process.stdout.write('FIRST LINE\\n');",
        "const block = 'x'.repeat(1 << 16) + '\\n';",
        'for (let i = 0; i < 200; i++) process.stdout.write(block);',
        "process.stdout.write('LAST LINE\\n');",
        '',
      ].join('\n'),
    );
    const res = spawnSync(process.execPath, [path.join(dir, 'run-all.js')], {
      encoding: 'utf8',
      timeout: 60000,
      killSignal: 'SIGKILL',
      maxBuffer: 64 * 1024 * 1024,
    });
    const out = (res.stdout || '') + (res.stderr || '');
    assert.strictEqual(res.status, 0, out.slice(-2000));
    assert.ok(out.includes('FIRST LINE\n'), 'the head is kept');
    assert.ok(out.includes('LAST LINE\n'), 'the tail is kept');
    const dropped = /\[\.\.\. (\d+) bytes of output dropped \.\.\.\]/.exec(out);
    assert.ok(dropped, 'the cut is marked');
    const total = 200 * ((1 << 16) + 1) + 'FIRST LINE\nLAST LINE\n'.length;
    const kept = res.stdout.length - '1/1 suites passed\n'.length;
    assert.ok(
      Number(dropped[1]) > 0 && kept < total - Number(dropped[1]) + 1000,
      `what was dropped is not printed (${kept} of ${total} bytes)`,
    );
  } finally {
    fs.rmSync(dir, {recursive: true, force: true});
  }
  console.log("ok - a flooding suite's report keeps its head and tail");
}

// A suite writing its output one byte per read of the runner's, to stdout
// and stderr in turn, keeps its report bounded too: such chunks cannot be
// merged, and each costs ENTRY_COST (1024) bytes on top of its own, so
// 30000 of them, 30 kB, overflow the 2 * 4 MB kept (8184 chunks).  Each
// byte is written once the runner has taken the one before (TIOCOUTQ:
// node's stdio pipes are Unix sockets), so nearly every one is a read,
// and a chunk, of its own.
function testTinyWritesKeepTheReportBounded() {
  if (process.platform !== 'linux') return;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'runall-tiny-'));
  try {
    fs.copyFileSync(RUNNER, path.join(dir, 'run-all.js'));
    const writer = [
      'import fcntl, os, struct, termios',
      'for i in range(30000):',
      '    fd = 1 + i % 2',
      '    os.write(fd, b"YZ"[i % 2:i % 2 + 1])',
      '    while struct.unpack("i", fcntl.ioctl(fd, termios.TIOCOUTQ, b"0000"))[0]:',
      '        pass',
    ].join('\n');
    fs.writeFileSync(
      path.join(dir, 'bit.test.js'),
      `require('child_process').execFileSync('python3', ['-c', ${JSON.stringify(writer)}], {stdio: 'inherit'});\n`,
    );
    const res = spawnSync(process.execPath, [path.join(dir, 'run-all.js')], {
      encoding: 'utf8',
      timeout: 120000,
      killSignal: 'SIGKILL',
    });
    const out = (res.stdout || '') + (res.stderr || '');
    assert.strictEqual(res.status, 0, out.slice(-2000));
    const dropped = /\[\.\.\. (\d+) bytes of output dropped \.\.\.\]/.exec(out);
    assert.ok(dropped, `the cut is marked\n${out.slice(-2000)}`);
    const kept = (out.match(/[YZ]/g) || []).length;
    assert.strictEqual(kept + Number(dropped[1]), 30000, 'every byte is kept or counted');
  } finally {
    fs.rmSync(dir, {recursive: true, force: true});
  }
  console.log('ok - a suite writing a byte at a time keeps its report bounded');
}

// A suite that does not exit is killed at the suite timeout and fails the
// run, named (KISS_SUITE_TIMEOUT_MS shortens the timeout to 0.3 s; the
// suite would exit by itself after 20 s).  On Windows this is the kill of
// the child itself, where there are no process groups to kill.
function testAHungSuiteIsKilledAtItsTimeout() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'runall-hung-'));
  try {
    fs.copyFileSync(RUNNER, path.join(dir, 'run-all.js'));
    fs.writeFileSync(
      path.join(dir, 'hang.test.js'),
      'setInterval(() => {}, 1000);\nsetTimeout(() => process.exit(0), 20000);\n',
    );
    const began = Date.now();
    const res = spawnSync(process.execPath, [path.join(dir, 'run-all.js')], {
      encoding: 'utf8',
      timeout: 60000,
      killSignal: 'SIGKILL',
      env: {...process.env, KISS_SUITE_TIMEOUT_MS: '300'},
    });
    const out = (res.stdout || '') + (res.stderr || '');
    assert.strictEqual(res.status, 1, out);
    assert.match(out, /hang\.test\.js: no exit after 0\.3s, killed/);
    assert.match(out, /FAILED SUITES:\n {2}hang\.test\.js/);
    assert.ok(Date.now() - began < 15000, 'killed, not waited for');
  } finally {
    fs.rmSync(dir, {recursive: true, force: true});
  }
  console.log('ok - a hung suite is killed at its timeout');
}

// Reports of suites writing a byte at a time, which a slow reader has not
// taken, cost the runner little: each report is one write per run of its
// output to one stream, not one per chunk the suite wrote.  Sixteen
// suites of 18000 one-byte chunks each grew the runner by over 150 MB
// when every chunk was a write of its own.
function testTinyWriteReportsQueueCheaply() {
  if (process.platform !== 'linux') return;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'runall-tinyq-'));
  const log = path.join(dir, 'done.log');
  fs.copyFileSync(RUNNER, path.join(dir, 'run-all.js'));
  const writer = [
    'import fcntl, os, struct, termios',
    'for _ in range(18000):',
    '    os.write(1, b"q")',
    '    while struct.unpack("i", fcntl.ioctl(1, termios.TIOCOUTQ, b"0000"))[0]:',
    '        pass',
  ].join('\n');
  for (let i = 1; i <= 16; i++) {
    fs.writeFileSync(
      path.join(dir, `t${i}.test.js`),
      `require('child_process').execFileSync('python3', ['-c', ${JSON.stringify(writer)}], {stdio: 'inherit'});\n` +
        `require('fs').appendFileSync(${JSON.stringify(log)}, 't${i}\\n');\n`,
    );
  }
  const child = spawn(process.execPath, [path.join(dir, 'run-all.js')], {
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  child.stdout.pause();
  child.stderr.resume();
  const rss = () =>
    Number(/VmRSS:\s*(\d+)/.exec(fs.readFileSync(`/proc/${child.pid}/status`, 'utf8'))[1]);
  const done = () =>
    fs.existsSync(log) ? fs.readFileSync(log, 'utf8').split('\n').length - 1 : 0;
  return new Promise((resolve, reject) => {
    let before = null;
    let grew = null;
    const killer = setTimeout(() => child.kill('SIGKILL'), 120000);
    const poll = setInterval(() => {
      if (before === null) before = rss();
      if (done() < 16) return;
      clearInterval(poll);
      setTimeout(() => {
        grew = rss() - before;
        child.stdout.resume();
      }, 1000);
    }, 20);
    child.on('close', code => {
      clearTimeout(killer);
      clearInterval(poll);
      fs.rmSync(dir, {recursive: true, force: true});
      try {
        assert.strictEqual(code, 0, 'the run passed');
        assert.ok(grew < 80 * 1024, `the runner grew by ${grew} kB queueing 16 reports`);
        console.log('ok - reports of byte-at-a-time suites queue cheaply');
        resolve();
      } catch (e) {
        reject(e);
      }
    });
  });
}

// Reports a slow reader has not taken yet hold up the next suite: with
// the runner's stdout unread, eight suites of 8.5 MB each (8 MB of which
// a report keeps) stop starting once the reports queued pass 16 MB,
// after the second or the third, and all run once the reader reads again.
function testASlowReaderHoldsUpTheNextSuite() {
  // On Windows a pipe write blocks (node writes stdout to a pipe
  // synchronously there): no report queues, and the paused reader would
  // stop the runner at its first report.
  if (process.platform === 'win32') return Promise.resolve();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'runall-drain-'));
  const log = path.join(dir, 'started.log');
  fs.copyFileSync(RUNNER, path.join(dir, 'run-all.js'));
  for (let i = 1; i <= 8; i++) {
    fs.writeFileSync(
      path.join(dir, `s${i}.test.js`),
      `require('fs').appendFileSync(${JSON.stringify(log)}, 's${i}\\n');\n` +
        "process.stdout.write('z'.repeat(8.5 * 1024 * 1024));\n",
    );
  }
  const started = () =>
    fs.existsSync(log) ? fs.readFileSync(log, 'utf8').split('\n').length - 1 : 0;
  const child = spawn(process.execPath, [path.join(dir, 'run-all.js'), '--serial'], {
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  child.stdout.pause();
  let err = '';
  let tail = '';
  child.stderr.on('data', chunk => (err += chunk));
  return new Promise((resolve, reject) => {
    const killer = setTimeout(() => child.kill('SIGKILL'), 120000);
    const poll = setInterval(() => {
      if (started() < 2) return;
      clearInterval(poll);
      setTimeout(() => {
        try {
          assert.ok(started() <= 4, `suites waited for the reader (${started()} started)`);
        } catch (e) {
          child.kill('SIGKILL');
          reject(e);
          return;
        }
        child.stdout.on('data', chunk => (tail = (tail + chunk).slice(-200)));
        child.stdout.resume();
      }, 2000);
    }, 50);
    child.on('close', code => {
      clearTimeout(killer);
      clearInterval(poll);
      fs.rmSync(dir, {recursive: true, force: true});
      try {
        assert.strictEqual(code, 0, err);
        assert.ok(tail.endsWith('\n8/8 suites passed\n'), tail);
        console.log('ok - a slow reader holds up the next suite');
        resolve();
      } catch (e) {
        reject(e);
      }
    });
  });
}

// The pool is as large as the CPUs the runner may run on: pinned to one
// (taskset, the first CPU this process may use), it runs its suites one
// at a time.
function testThePoolFollowsTheAffinityMask() {
  if (process.platform !== 'linux') return;
  const status = fs.readFileSync('/proc/self/status', 'utf8');
  const cpu = /^Cpus_allowed_list:\s*(\d+)/m.exec(status)[1];
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'runall-pool-'));
  try {
    fs.copyFileSync(RUNNER, path.join(dir, 'run-all.js'));
    const busy = path.join(dir, 'busy');
    for (const name of ['a.test.js', 'b.test.js', 'c.test.js']) {
      fs.writeFileSync(
        path.join(dir, name),
        [
          "const fs = require('fs');",
          `fs.writeFileSync(${JSON.stringify(busy)}, '', {flag: 'wx'});`,
          'Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 300);',
          `fs.unlinkSync(${JSON.stringify(busy)});`,
          '',
        ].join('\n'),
      );
    }
    const res = spawnSync(
      'taskset',
      ['-c', cpu, process.execPath, path.join(dir, 'run-all.js')],
      {encoding: 'utf8', timeout: 60000, killSignal: 'SIGKILL'},
    );
    if (res.error && res.error.code === 'ENOENT') {
      console.log('skip - the pool test needs taskset (util-linux)');
      return;
    }
    const out = (res.stdout || '') + (res.stderr || '');
    assert.strictEqual(res.status, 0, `no two suites ran at once\n${out}`);
    assert.match(out, /\n3\/3 suites passed/, out);
  } finally {
    fs.rmSync(dir, {recursive: true, force: true});
  }
  console.log('ok - the pool follows the CPU affinity mask');
}

testGatedSuitesRunOnce();
testASuiteNamedInAGateCommentStillRunsAndFails();
testAFloodingSuitesReportKeepsHeadAndTail();
testTinyWritesKeepTheReportBounded();
testAHungSuiteIsKilledAtItsTimeout();
testThePoolFollowsTheAffinityMask();
testASlowReaderHoldsUpTheNextSuite()
  .then(testTinyWriteReportsQueueCheaply)
  .then(
    () => console.log('runAllGatedSuites_wave2: all tests passed'),
    e => {
      console.error(e);
      process.exitCode = 1;
    },
  );

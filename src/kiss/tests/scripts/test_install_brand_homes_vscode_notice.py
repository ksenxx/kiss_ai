# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the ROOT ``install.sh``'s brand-home passes, the
VS Code notice and the password box text.

Every test runs the real ``install.sh`` from a seeded fake checkout with
a fake HOME, the whitelisted PATH and the stubs of
``test_install_update_lock`` (git/curl fail offline, ``uv sync`` lays
out a fake venv).  This module's ``uv`` stub also answers the
remote-password command (it writes ``remote_password`` into the home's
config.json and prints it) so the password box can be checked, and its
``kiss-web`` stub records the KISS_HOME and the app it was started from.

Covered:

* a ``$HOME/.<brand>/post-install.d/<hook>`` is discovered and gets a
  nested install (``KISS_HOME`` = that home), its hook runs with that
  home, and the daemon restart uses the brand app when the existing
  service unit runs from that home (with that home's password in the box
  and its remote-url.json for the webapp step);
* the ``_KISS_BRAND_PASS=1`` recursion guard (two brand homes get exactly
  one pass each; a guarded run discovers nothing and prints no box);
* a service unit a remote deploy wrote without ``KISS_HOME`` (the stock
  app out of the checkout's venv) next to a brand home: the install from
  that checkout rewrites the unit for the brand app with
  ``Environment=KISS_HOME=<brand home>`` and starts it, with and without
  ``KISS_HOME`` exported by the shell (a ``systemctl`` stub starts the
  daemon from the unit install.sh wrote);
* the VS Code notice with ``TERM_PROGRAM=vscode``, with an installed
  ``ksenxx.kiss-sorcar-*`` extension directory, and absent otherwise;
* the new second line of the password box.
"""

import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import pytest

import kiss
from kiss.tests.scripts.test_install_update_lock import (
    STUB_CLOUDFLARED,
    STUB_CURL,
    STUB_GIT,
    STUB_UNAME,
    WHITELISTED_TOOLS,
    _seed_project,
)

fcntl = pytest.importorskip("fcntl", reason="POSIX-only: bash install.sh and flock")

# ``python`` answers the runtime-home import with KISS_HOME (what the
# real kiss.core.config does), keeps the remote password of KISS_HOME's
# config.json or sets it as ``pw-<home name>`` when there is none (the
# keep-unless-empty rule of the real module) and otherwise runs the real
# interpreter.  ``kiss-web`` records how it was started and lingers like
# a daemon until its gate opens (KISS_TEST_STOP, or the ``stop`` mark;
# see :func:`stop_daemons`), its folder is removed or a minute is over.
STUB_UV = """#!/bin/bash
case "$1" in
    --version) echo "uv 0.9.0 (test stub)" ;;
    sync)
        app="$3"
        mkdir -p "$app/.venv/bin"
        cat > "$app/.venv/bin/python" <<EOF
#!/bin/bash
home="\\${KISS_HOME:-\\$HOME/.kiss}"
case "\\$2" in
    "from kiss.core.config import kiss_home; print(kiss_home())") echo "\\$home" ;;
    kiss.core.remote_password)
        pw="\\$(sed -n 's/^[[:space:]]*"remote_password":[[:space:]]*"\\([^"]*\\)".*/\\1/p' \\
            "\\$home/config.json" 2>/dev/null | head -n 1)"
        if [ -z "\\$pw" ] && [ "\\$3" != --show ]; then
            pw="pw-\\$(basename "\\$home")"
            mkdir -p "\\$home"
            printf '{\\n  "remote_password": "%s"\\n}\\n' "\\$pw" > "\\$home/config.json"
        fi
        echo "\\$pw" ;;
    *) exec "$KISS_TEST_PYTHON" "\\$@" ;;
esac
EOF
        cat > "$app/.venv/bin/kiss-web" <<'EOF'
#!/bin/bash
echo "$$" >> "$KISS_TEST_MARK_DIR/daemon"
echo "KISS_HOME=${KISS_HOME:-unset} APP=$0" >> "$KISS_TEST_MARK_DIR/daemon-start"
pwd >> "$KISS_TEST_MARK_DIR/daemon-pwd"
stop="${KISS_TEST_STOP:-$KISS_TEST_MARK_DIR/stop}" n=0
trap 'stop=/' TERM
while [ ! -e "$stop" ] && [ -d "$KISS_TEST_MARK_DIR" ] && [ $((n += 1)) -le 1200 ]; do
    sleep 0.05
done
echo "$$" >> "$KISS_TEST_MARK_DIR/daemon-exited"
EOF
        chmod 755 "$app/.venv/bin/python" "$app/.venv/bin/kiss-web"
        ;;
esac
exit 0
"""

HOOK = """#!/bin/bash
echo "KISS_HOME=$KISS_HOME APP=$KISS_APP_DIR" >> "$KISS_TEST_MARK_DIR/hooks"
"""

# The editor CLI (``KISS_CODE_CLI``): records every call (in ``code``, and
# which editor made it in ``editors``); an uninstall
# succeeds, removing the extension directories, unless the test leaves a
# ``code-fails`` mark, when it fails like a CLI with no window to talk to.
STUB_CODE = """#!/bin/bash
echo "$*" >> "$KISS_TEST_MARK_DIR/code"
echo "${0##*/} $1" >> "$KISS_TEST_MARK_DIR/editors"
[ ! -e "$KISS_TEST_MARK_DIR/code-fails" ] || exit 1
if [ "$1" = --uninstall-extension ]; then
    /bin/rm -rf "$HOME"/.vscode/extensions/"$2"-* "$HOME"/.vscode-server/extensions/"$2"-*
fi
exit 0
"""

# ``systemctl --user`` for the deploy-unit test only: records every call
# and, on ``start``, launches the unit's ExecStart with the unit's
# Environment=KISS_HOME and WorkingDirectory, as systemd would, so the
# daemon-start mark reflects what install.sh wrote into the unit.
STUB_SYSTEMCTL = """#!/bin/bash
echo "$*" >> "$KISS_TEST_MARK_DIR/systemctl"
unit="$HOME/.config/systemd/user/kiss-web.service"
case " $* " in
    *" start "*)
        exec_start="$(sed -n 's/^ExecStart=//p' "$unit")"
        workdir="$(sed -n 's/^WorkingDirectory=//p' "$unit")"
        kiss_home="$(sed -n 's/^Environment=KISS_HOME=//p' "$unit")"
        if [ -n "$kiss_home" ]; then export KISS_HOME="$kiss_home"; else unset KISS_HOME; fi
        # systemd hands the daemon none of the caller's descriptors: not
        # the installer's saved terminal (fd 3) nor its update lock (fd 9).
        (cd "$workdir" && exec 3>&- 9>&- && exec nohup $exec_start) >/dev/null 2>&1 </dev/null &
        ;;
esac
exit 0
"""

NESTED_PASS = "Installing into brand home "
NOTICE = "VS Code is no longer supported by KISS Sorcar."
NOTICE_REMOVED = "The VS Code extension has been removed and will never be updated."
NOTICE_UNINSTALL = "Uninstall it from the Extensions view of VS Code (ksenxx.kiss-sorcar)."
NOTICE_URL = "Use the web app instead: http://127.0.0.1:8787"
NOTICE_FILE = "VSCODE-EXTENSION-REMOVED.txt"
PASSWORD_HINT = "Type it in the web app on another device; it is also shown in Settings."


def wait_for_records(path: Path, count: int) -> list[str]:
    """The records (newline-ended lines) of *path* once it has *count* of them, within 10 s.

    A call the installer detaches lands a moment after the run exits, and
    its ``echo >> file`` makes the file before it writes the line: a line
    without its newline yet is not a record.
    """
    deadline = time.monotonic() + 10.0
    while True:
        records = (path.read_text() if path.exists() else "").split("\n")[:-1]
        if len(records) >= count:
            return records
        assert time.monotonic() < deadline, f"{path} never had {count} records: {records}"
        time.sleep(0.05)


def _pids(path: Path) -> set[str]:
    """The pids recorded in mark *path* (none when it is missing)."""
    return set(path.read_text().split()) if path.exists() else set()


def stop_daemons(marks: Path, gate: Path) -> None:
    """Open *gate* to STUB_UV's daemons; wait, 30 s at most, until each has said it exited.

    A daemon records its pid in the ``daemon`` mark and, on its way out,
    in ``daemon-exited``.  None is signalled: the pid of one that has
    exited may be a stranger's.  One that has not recorded its pid yet
    finds the gate open when it gets there.
    """
    gate.touch()
    deadline = time.monotonic() + 30.0
    while not _pids(marks / "daemon") <= _pids(marks / "daemon-exited"):
        assert time.monotonic() < deadline, "a stub daemon did not leave at its gate"
        time.sleep(0.05)


class BrandHomesAndVscodeNoticeTest(unittest.TestCase):
    """install.sh installs into every brand home, restarts the brand's daemon.

    It also warns VS Code users.
    """

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-install-brand-"))
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.marks = self.tmp / "marks"
        self.marks.mkdir()
        tools = self.tmp / "tools"
        tools.mkdir()
        for name in (*WHITELISTED_TOOLS, "nohup", "chmod", "id", "cp", "mv", "env", "basename"):
            real = shutil.which(name)
            self.assertIsNotNone(real, f"{name} is required by this test")
            assert real is not None
            os.symlink(real, tools / name)
        self.stubs = self.tmp / "stubs"
        self.stubs.mkdir()
        for name, body in (
            ("git", STUB_GIT),
            ("curl", STUB_CURL),
            ("uv", STUB_UV),
            ("uname", STUB_UNAME),
            ("cloudflared", STUB_CLOUDFLARED),
            ("code", STUB_CODE),
        ):
            (self.stubs / name).write_text(body)
            (self.stubs / name).chmod(0o755)
        self.project = self.tmp / "project"
        _seed_project(self.project)
        (self.project / "src" / "kiss" / "core" / "models").mkdir(parents=True)
        (self.project / "src" / "kiss" / "core" / "models" / "MODEL_INFO.json").write_text("{}\n")
        # The git/curl stubs hold until these exist; nothing here waits.
        (self.tmp / "release").touch()
        (self.tmp / "release2").touch()
        # The interpreter running the tests (the project's venv, with the
        # ``websockets`` install.sh's active-tasks probe imports), not a
        # ``python3`` found on PATH.  PYTHONPATH: it imports the ``kiss``
        # these tests run, which a git worktree's shared environment does
        # not name.
        python = sys.executable
        # No DISPLAY and no systemctl: a remote Linux box whose daemon is a
        # detached process; the webapp step prints the tunnel URL instead
        # of opening a browser.  KISS_WEB_START_TIMEOUT=0: the stub daemon
        # never opens the port.
        self.env = {
            "PATH": f"{self.stubs}:{tools}",
            "HOME": str(self.home),
            "PYTHONPATH": str(Path(kiss.__file__).parents[1]),
            "KISS_TEST_MARK_DIR": str(self.marks),
            "KISS_TEST_RELEASE": str(self.tmp / "release"),
            "KISS_TEST_RELEASE2": str(self.tmp / "release2"),
            "KISS_TEST_PYTHON": python,
            "KISS_WEB_START_TIMEOUT": "0",
            "LANG": "C",
        }
        self.log = self.home / ".kiss" / "install.log"

    def tearDown(self) -> None:
        try:
            stop_daemons(self.marks, self.marks / "stop")
        finally:
            shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(
        self,
        extra_env: dict[str, str] | None = None,
        cwd: Path | None = None,
        pass_fds: tuple[int, ...] = (),
    ) -> str:
        """Run install.sh non-interactively, as a developer's install, from
        *cwd* (the scratch directory by default), handing it *pass_fds*;
        return its combined output."""
        proc = subprocess.run(
            ["bash", str(self.project / "install.sh"), "--non-interactive", "--dev"],
            cwd=cwd or self.tmp,
            env={**self.env, **(extra_env or {})},
            pass_fds=pass_fds,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return proc.stdout + proc.stderr

    def _brand_home(self, name: str) -> Path:
        """Create ``$HOME/.<name>/post-install.d/hook`` (executable) and return the home."""
        home = self.home / f".{name}"
        (home / "post-install.d").mkdir(parents=True)
        (home / "post-install.d" / "hook").write_text(HOOK)
        (home / "post-install.d" / "hook").chmod(0o755)
        return home

    def _write_service_unit(self, kiss_home: Path) -> None:
        unit = self.home / ".config" / "systemd" / "user" / "kiss-web.service"
        unit.parent.mkdir(parents=True)
        unit.write_text(
            "[Service]\n"
            f"Environment=KISS_HOME={kiss_home}\n"
            f"ExecStart={kiss_home}/{kiss_home.name[1:]}/.venv/bin/kiss-web\n"
        )

    def _marks(self, name: str) -> list[str]:
        path = self.marks / name
        return path.read_text().splitlines() if path.exists() else []

    def _daemon_starts(self) -> list[str]:
        """The ``daemon-start`` marks, once the detached daemon has written one.

        install.sh backgrounds ``nohup kiss-web`` and returns without
        waiting for it, so the stub's mark can land a moment after
        ``_run`` (macOS spawns it visibly later than Linux does).
        """
        return self._wait_mark("daemon-start", 1)

    def test_brand_homes_get_a_nested_pass_and_the_branded_daemon_is_restarted(self) -> None:
        brandx = self._brand_home("brandx")
        brandy = self._brand_home("brandy")
        # A directory with a hook that is not executable is not a brand home.
        (self.home / ".notabrand" / "post-install.d").mkdir(parents=True)
        (self.home / ".notabrand" / "post-install.d" / "hook").write_text(HOOK)
        # Where an install from before 2026-11-29 left the Chrome extension.
        (brandy / "chrome_extension").mkdir()
        self._write_service_unit(brandx)
        # The brand daemon's URL file, so the webapp step reads the brand
        # home's tunnel rather than waiting on ~/.kiss/remote-url.json.
        (brandx / "remote-url.json").write_text(
            '{\n  "loopback": "http://127.0.0.1:8787",\n'
            '  "tunnel": "https://brandx.trycloudflare.com"\n}\n'
        )

        out = self._run()

        # One nested pass per brand home, none for ~/.notabrand or ~/.kiss,
        # and none from inside a nested pass (the recursion guard).
        self.assertEqual(out.count(NESTED_PASS), 2, out)
        self.assertIn(f"{NESTED_PASS}~/.brandx...", out)
        self.assertIn(f"{NESTED_PASS}~/.brandy...", out)
        self.assertNotIn(".notabrand", out)
        for home in (brandx, brandy):
            self.assertIn(f"   Installed into brand home {home}", out)
            # The app is named after its home: ~/.brandx/brandx.
            self.assertTrue((home / home.name[1:] / "src" / "kiss" / "__init__.pyc").exists(), home)
            self.assertFalse((home / "kiss").exists(), home)
            self.assertTrue((home / "MODEL_INFO.json").exists(), home)
            self.assertIn(
                f'"remote_password": "pw-{home.name}"', (home / "config.json").read_text()
            )
        self.assertIn(
            '"remote_password": "pw-.kiss"', (self.home / ".kiss" / "config.json").read_text()
        )
        # Every home has its Chrome extension folder once the install is
        # over, whichever daemon is restarted and whatever its settings say:
        # a folder of the home directory named after the home (Chrome's
        # "Load unpacked" dialog shows no hidden folder).
        for home in (brandx, brandy, self.home / ".kiss"):
            folder = self.home / f"{home.name[1:]}_chrome_extension"
            manifest = json.loads((folder / "manifest.json").read_text())
            worker = folder / manifest["background"]["service_worker"]
            self.assertTrue(worker.is_file(), worker)
        # The earlier install's folder leads there (Chrome may have loaded
        # the extension from it); a home that had none gets none.
        self.assertEqual(
            Path(os.readlink(brandy / "chrome_extension")), self.home / "brandy_chrome_extension"
        )
        self.assertFalse((brandx / "chrome_extension").exists())
        self.assertEqual(
            sorted(self._marks("hooks")),
            sorted([
                f"KISS_HOME={brandx} APP={brandx / 'brandx'}",
                f"KISS_HOME={brandy} APP={brandy / 'brandy'}",
            ]),
        )
        # The service runs from ~/.brandx: that app is restarted, with its
        # home, and the box shows that home's password.
        self.assertIn(
            f"The kiss-web service runs from brand home {brandx}; restarting that app.", out
        )
        self.assertEqual(
            self._daemon_starts(),
            [f"KISS_HOME={brandx} APP={brandx / 'brandx' / '.venv' / 'bin' / 'kiss-web'}"],
        )
        self.assertIn("https://brandx.trycloudflare.com", out)
        self.assertIn("*  Remote access password:  pw-.brandx", out)
        final = out.split("=== App install complete ===")[-1]
        self.assertNotIn("pw-.kiss", final)
        # The closing summary names the app the daemon runs from.
        self.assertIn(f"\nApp directory: {brandx / 'brandx'}\n", final)
        self.assertIn(f"*  {PASSWORD_HINT}  *", out)
        self.assertEqual(out.count("Remote access password:"), 1, "a nested pass printed a box")
        self.assertEqual(out.count("=== App install complete ==="), 1, out)
        self.assertIn(f"=== Brand home {brandx}: app install complete ===", out)
        self.assertEqual(out.count("Log saved to"), 1, out)
        # Nested passes write to the outer tee: every line is logged once.
        log = self.log.read_text()
        self.assertEqual(log.count(">>> [5/5] Finishing the setup..."), 3, log)
        self.assertNotIn("pw-", log)
        self.assertNotIn(NOTICE, out)

    def test_without_brand_homes_the_stock_app_is_restarted(self) -> None:
        (self.home / ".kiss").mkdir()
        (self.home / ".kiss" / "remote-url.json").write_text(
            '{\n  "loopback": "http://127.0.0.1:8787",\n'
            '  "tunnel": "https://stock.trycloudflare.com"\n}\n'
        )
        out = self._run()
        self.assertNotIn(NESTED_PASS, out)
        self.assertNotIn("runs from brand home", out)
        app = self.home / ".kiss" / "kiss"
        self.assertEqual(
            self._daemon_starts(),
            [f"KISS_HOME=unset APP={app / '.venv' / 'bin' / 'kiss-web'}"],
        )
        self.assertIn("https://stock.trycloudflare.com", out)
        self.assertIn(
            f"\nApp directory: {app}\n", out.split("=== App install complete ===")[-1]
        )
        self.assertIn("   Set a new remote-access password (shown at the end).", out)
        self.assertIn("*  Remote access password:  pw-.kiss", out)
        self.assertIn(f"*  {PASSWORD_HINT}  *", out)

        # An update: the password the user's devices know is kept, and
        # the box at the end still shows it.
        config = self.home / ".kiss" / "config.json"
        config.write_text('{\n  "max_budget": 9,\n  "remote_password": "kept-by-user"\n}\n')
        out = self._run()
        self.assertIn("   Kept the existing remote-access password (shown at the end).", out)
        self.assertNotIn("Set a new remote-access password", out)
        self.assertIn("*  Remote access password:  kept-by-user", out)
        self.assertIn('"remote_password": "kept-by-user"', config.read_text())

    def test_service_home_without_hooks_is_a_brand_home_too(self) -> None:
        # The existing service runs from a home that has no hooks (its
        # brand layer was removed): it is still installed into and kept
        # as the daemon's home, so the restart does not switch apps.
        plain = self.home / ".plain"
        plain.mkdir()
        self._write_service_unit(plain)
        (plain / "remote-url.json").write_text('{\n  "tunnel": "https://plain.trycloudflare.com"\n}\n')
        out = self._run()
        self.assertEqual(out.count(NESTED_PASS), 1, out)
        self.assertIn(f"{NESTED_PASS}~/.plain...", out)
        self.assertEqual(
            self._daemon_starts(),
            [f"KISS_HOME={plain} APP={plain / 'plain' / '.venv' / 'bin' / 'kiss-web'}"],
        )

    def test_brand_home_the_service_does_not_name_becomes_the_daemon(self) -> None:
        # No service definition names a brand home (a dev daemon, or a
        # brand installed with --no-restart): a stock install still ends
        # with the brand's daemon, the first brand home installed, so the
        # brand the user put on the machine is what runs after the hook
        # has branded its app.
        brandx = self._brand_home("brandx")
        brandy = self._brand_home("brandy")
        (brandx / "remote-url.json").write_text(
            '{\n  "loopback": "http://127.0.0.1:8787",\n'
            '  "tunnel": "https://brandx.trycloudflare.com"\n}\n'
        )
        out = self._run()
        self.assertEqual(out.count(NESTED_PASS), 2, out)
        self.assertIn(
            f"   Brand home {brandx} is installed and branded; starting the daemon from that app,"
            f" not from {self.home / '.kiss' / 'kiss'}.",
            out,
        )
        self.assertNotIn("The kiss-web service runs from brand home", out)
        self.assertEqual(
            self._daemon_starts(),
            [f"KISS_HOME={brandx} APP={brandx / 'brandx' / '.venv' / 'bin' / 'kiss-web'}"],
        )
        self.assertTrue((brandy / "brandy" / "src" / "kiss" / "__init__.pyc").exists())
        self.assertTrue((self.home / ".kiss" / "kiss" / "src" / "kiss" / "__init__.pyc").exists())
        self.assertIn("https://brandx.trycloudflare.com", out)
        self.assertIn("*  Remote access password:  pw-.brandx", out)
        self.assertEqual(out.count("Remote access password:"), 1, out)

    def test_install_into_a_custom_home_starts_its_own_daemon(self) -> None:
        # An install into a home that is not the stock ~/.kiss (a brand's
        # own installer, KISS_HOME set by hand) installs into the other
        # brand homes too but the daemon is its own (no service names
        # another brand home here).
        brandx = self._brand_home("brandx")
        custom = self.home / ".custom"
        custom.mkdir()
        (custom / "remote-url.json").write_text(
            '{\n  "tunnel": "https://custom.trycloudflare.com"\n}\n'
        )
        out = self._run({"KISS_HOME": str(custom)})
        self.assertEqual(out.count(NESTED_PASS), 1, out)
        self.assertIn(f"{NESTED_PASS}~/.brandx...", out)
        self.assertTrue((brandx / "brandx" / "src" / "kiss" / "__init__.pyc").exists())
        self.assertNotIn("is installed and branded", out)
        self.assertEqual(
            self._daemon_starts(),
            [f"KISS_HOME={custom} APP={custom / 'custom' / '.venv' / 'bin' / 'kiss-web'}"],
        )
        self.assertIn("https://custom.trycloudflare.com", out)
        self.assertIn("*  Remote access password:  pw-.custom", out)

    def test_deploy_unit_without_kiss_home_still_yields_the_brand_daemon(self) -> None:
        # The machine a remote deploy (rsorcar) last touched: the brand
        # home ~/.s10s with its hook, and a kiss-web unit the deploy wrote
        # with no KISS_HOME line, running the stock app out of the
        # checkout's venv.  ./install.sh from that checkout must end with
        # the brand's daemon on ~/.s10s -- whether the shell exports
        # KISS_HOME=~/.s10s (the brand's rc line) or not (ssh command,
        # the daemon's own update) -- and the unit rewritten to say so.
        # A systemctl stub makes install.sh take its systemd branch and
        # starts the daemon from the unit it wrote.
        (self.stubs / "systemctl").write_text(STUB_SYSTEMCTL)
        (self.stubs / "systemctl").chmod(0o755)
        s10s = self._brand_home("s10s")
        (s10s / "remote-url.json").write_text(
            '{\n  "loopback": "http://127.0.0.1:8787",\n'
            '  "tunnel": "https://s10s.trycloudflare.com"\n}\n'
        )
        checkout = self.home / "kiss"
        checkout.mkdir()
        unit = self.home / ".config" / "systemd" / "user" / "kiss-web.service"
        unit.parent.mkdir(parents=True)
        unit.write_text(
            "[Service]\n"
            f"ExecStart={checkout}/.venv/bin/kiss-web --workdir {checkout}\n"
            f"WorkingDirectory={checkout}\n"
            "StandardOutput=append:%h/.kiss/kiss-web-stdout.log\n"
        )
        brand_app = s10s / "s10s" / ".venv" / "bin" / "kiss-web"
        # install.sh records the checkout's physical path (macOS: /var -> /private/var)
        physical_checkout = checkout.resolve()
        rewritten_unit = (
            f"ExecStart={brand_app}\n"
            f"WorkingDirectory={physical_checkout}\n",
            f"Environment=KISS_HOME={s10s}\n"
            f"StandardOutput=append:{s10s}/kiss-web-stdout.log\n"
            f"StandardError=append:{s10s}/kiss-web-stderr.log\n",
        )

        # KISS_HOME unset: the stock pass installs ~/.kiss/kiss, the nested
        # pass installs and brands ~/.s10s/s10s, and that is the daemon.
        out = self._run(cwd=checkout)
        self.assertEqual(out.count(NESTED_PASS), 1, out)
        self.assertIn(f"{NESTED_PASS}~/.s10s...", out)
        self.assertNotIn("The kiss-web service runs from brand home", out)
        self.assertIn(
            f"   Brand home {s10s} is installed and branded; starting the daemon from that app,"
            f" not from {self.home / '.kiss' / 'kiss'}.",
            out,
        )
        self.assertEqual(self._marks("hooks"), [f"KISS_HOME={s10s} APP={s10s / 's10s'}"])
        self.assertIn("   Restarting the kiss-web systemd user service...", out)
        self.assertEqual(
            self._marks("systemctl")[-2:],
            ["--user stop kiss-web.service", "--user start kiss-web.service"],
        )
        for part in rewritten_unit:
            self.assertIn(part, unit.read_text())
        # The daemon the stub started from that unit: the brand app, with
        # the brand home, serving the checkout.
        self.assertEqual(self._wait_mark("daemon-start", 1), [f"KISS_HOME={s10s} APP={brand_app}"])
        self.assertEqual(self._wait_mark("daemon-pwd", 1), [str(physical_checkout)])
        self.assertIn("https://s10s.trycloudflare.com", out)
        self.assertIn("*  Remote access password:  pw-.s10s", out)

        # KISS_HOME=~/.s10s exported by the shell: a direct brand-home
        # install, no nested pass, the same unit and daemon.
        unit.write_text(f"[Service]\nExecStart={checkout}/.venv/bin/kiss-web\n")
        out = self._run({"KISS_HOME": str(s10s)}, cwd=checkout)
        self.assertNotIn(NESTED_PASS, out)
        self.assertEqual(
            self._marks("hooks"),
            [f"KISS_HOME={s10s} APP={s10s / 's10s'}"] * 2,
        )
        for part in rewritten_unit:
            self.assertIn(part, unit.read_text())
        self.assertEqual(
            self._wait_mark("daemon-start", 2),
            [f"KISS_HOME={s10s} APP={brand_app}"] * 2,
        )
        self.assertEqual(self._wait_mark("daemon-pwd", 2), [str(physical_checkout)] * 2)
        self.assertIn("*  Remote access password:  pw-.s10s", out)

    def test_failing_nested_pass_is_a_warning(self) -> None:
        brandx = self._brand_home("brandx")
        # The nested pass fails at its app-files step: the brand home's
        # app directory is a file, so the copy into it cannot succeed.
        (brandx / "brandx").write_text("not a directory\n")
        out = self._run({"KISS_SKIP_LAUNCH": "1"})
        self.assertIn(f"{NESTED_PASS}~/.brandx...", out)
        self.assertIn(f"WARNING: the install into brand home {brandx} failed (status ", out)
        self.assertIn("=== App install complete ===", out)
        self.assertIn("*  Remote access password:  pw-.kiss", out)

        # A brand home whose pass failed has no app to run: the stock
        # app is the daemon.
        (self.home / ".kiss" / "remote-url.json").write_text(
            '{\n  "tunnel": "https://stock.trycloudflare.com"\n}\n'
        )
        out = self._run()
        self.assertIn(f"WARNING: the install into brand home {brandx} failed (status ", out)
        self.assertNotIn("is installed and branded", out)
        app = self.home / ".kiss" / "kiss"
        self.assertEqual(
            self._daemon_starts(),
            [f"KISS_HOME=unset APP={app / '.venv' / 'bin' / 'kiss-web'}"],
        )
        self.assertIn("*  Remote access password:  pw-.kiss", out)

    def test_guarded_run_discovers_no_brand_home_and_prints_no_box(self) -> None:
        brandx = self._brand_home("brandx")
        self._brand_home("brandy")
        out = self._run({
            "KISS_HOME": str(brandx),
            "KISS_SKIP_LAUNCH": "1",
            "KISS_UPDATE_LOCK_HELD": "1",
            "_KISS_BRAND_PASS": "1",
            "TERM_PROGRAM": "vscode",
        })
        self.assertNotIn(NESTED_PASS, out)
        self.assertNotIn("brandy", out)
        self.assertEqual(self._marks("hooks"), [f"KISS_HOME={brandx} APP={brandx / 'brandx'}"])
        self.assertIn(
            f"Set a new remote-access password for {brandx} (shown in its Settings).", out
        )
        self.assertNotIn("Remote access password:", out)
        self.assertNotIn("pw-.brandx", out)
        self.assertNotIn(NOTICE, out)
        self.assertNotIn("=== App install complete ===", out)
        self.assertIn(f"=== Brand home {brandx}: app install complete ===", out)
        self.assertNotIn("Log saved to", out)
        # The brand home's second pass (an update) keeps its password.
        out = self._run({
            "KISS_HOME": str(brandx),
            "KISS_SKIP_LAUNCH": "1",
            "KISS_UPDATE_LOCK_HELD": "1",
            "_KISS_BRAND_PASS": "1",
        })
        self.assertIn(
            f"Kept the remote-access password of {brandx} (shown in its Settings).", out
        )
        self.assertNotIn("Set a new remote-access password", out)
        self.assertIn('"remote_password": "pw-.brandx"', (brandx / "config.json").read_text())

    def test_vscode_notice_for_a_vscode_terminal(self) -> None:
        out = self._run({"KISS_SKIP_LAUNCH": "1", "TERM_PROGRAM": "vscode"})
        self.assertIn(f"*  {NOTICE}", out)
        self.assertIn(f"*  {NOTICE_URL}", out)
        self.assertLess(
            out.index("Remote access password:"), out.index(NOTICE), "the notice is last"
        )
        log = self.log.read_text()
        self.assertIn(f"*  {NOTICE}", log)
        self.assertIn(f"*  {NOTICE_URL}", log)
        self.assertEqual(out.count(NOTICE), 1)

    def test_vscode_notice_for_an_ipc_variable(self) -> None:
        out = self._run(
            {"KISS_SKIP_LAUNCH": "1", "VSCODE_GIT_IPC_HANDLE": "/tmp/vscode-git-1.sock"}
        )
        self.assertIn(NOTICE, out)
        out = self._run({"KISS_SKIP_LAUNCH": "1", "VSCODE_IPC_HOOK_CLI": "/tmp/vscode-ipc-1.sock"})
        self.assertIn(NOTICE, out)

    def test_vscode_notice_for_an_installed_extension(self) -> None:
        (self.home / ".vscode" / "extensions" / "ksenxx.kiss-sorcar-1.0.0").mkdir(parents=True)
        out = self._run({"KISS_SKIP_LAUNCH": "1", "KISS_WEB_PORT": "9999"})
        self.assertIn(f"*  {NOTICE}", out)
        self.assertIn(f"*  {NOTICE_REMOVED}", out)
        self.assertIn("*  Use the web app instead: http://127.0.0.1:9999", out)

    def test_vscode_notice_for_code_server_extension(self) -> None:
        (self.home / ".local" / "share" / "code-server" / "extensions"
         / "ksenxx.kiss-sorcar-2.3.4").mkdir(parents=True)
        out = self._run({"KISS_SKIP_LAUNCH": "1"})
        self.assertIn(NOTICE, out)

    def _daemon_pwd(self) -> Path:
        """The resolved directory the detached daemon was started in."""
        return Path(self._wait_mark("daemon-pwd", 1)[0]).resolve()

    def _wait_mark(self, name: str, count: int) -> list[str]:
        """The lines of mark *name* once it has *count* of them (a call the
        installer detaches lands a moment after it exits)."""
        return wait_for_records(self.marks / name, count)

    def test_installed_extension_is_uninstalled_and_the_web_app_told(self) -> None:
        # The retired extension's own Update button: a VS Code terminal
        # with two copies of the extension on the machine.
        local = self.home / ".vscode" / "extensions" / "ksenxx.kiss-sorcar-2026.10.12"
        remote = self.home / ".vscode-server" / "extensions" / "ksenxx.kiss-sorcar-2026.10.12"
        local.mkdir(parents=True)
        remote.mkdir(parents=True)
        out = self._run({"KISS_SKIP_LAUNCH": "1", "TERM_PROGRAM": "vscode"})
        self.assertIn(f"*  {NOTICE_REMOVED}", out)
        self.assertNotIn(NOTICE_UNINSTALL, out)
        self.assertFalse(local.exists())
        self.assertFalse(remote.exists())
        notice_file = self.home / ".kiss" / NOTICE_FILE
        calls = self._wait_mark("code", 2)
        self.assertEqual(calls[0], "--uninstall-extension ksenxx.kiss-sorcar")
        self.assertEqual(calls[1], f"--reuse-window {notice_file}")
        notice = notice_file.read_text()
        self.assertIn("KISS Sorcar has left VS Code.", notice)
        self.assertIn(NOTICE_REMOVED.replace("The VS Code", "The KISS Sorcar VS Code"), notice)
        self.assertIn("This update uninstalled it", notice)
        self.assertIn(NOTICE_URL, notice)
        # The web app's notice flag and the old extension's reload marker.
        self.assertTrue((self.home / ".kiss" / ".vscode-retired").is_file())
        self.assertTrue((self.home / ".kiss" / ".extension-updated").is_file())
        # The progress step carried the whole notice for the old toast.
        log = self.log.read_text()
        self.assertIn(f"*  {NOTICE_REMOVED}", log)

    def test_failed_uninstall_tells_the_user_to_do_it(self) -> None:
        # No VS Code terminal, no running editor: the daemon ran this
        # update for an extension user, and the CLI cannot uninstall.
        ext = self.home / ".vscode" / "extensions" / "ksenxx.kiss-sorcar-2026.10.12"
        ext.mkdir(parents=True)
        (self.marks / "code-fails").touch()
        out = self._run({"KISS_SKIP_LAUNCH": "1"})
        self.assertIn(f"*  {NOTICE_REMOVED}", out)
        self.assertIn(f"*  {NOTICE_UNINSTALL}", out)
        self.assertTrue(ext.is_dir())
        self.assertEqual(self._marks("code"), ["--uninstall-extension ksenxx.kiss-sorcar"])
        notice = (self.home / ".kiss" / NOTICE_FILE).read_text()
        self.assertIn(NOTICE_UNINSTALL, notice)
        self.assertNotIn("This update uninstalled it", notice)
        self.assertTrue((self.home / ".kiss" / ".vscode-retired").is_file())
        self.assertTrue((self.home / ".kiss" / ".extension-updated").is_file())

    def test_vscode_terminal_without_the_extension_only_gets_the_notice(self) -> None:
        out = self._run({"KISS_SKIP_LAUNCH": "1", "TERM_PROGRAM": "vscode"})
        self.assertIn(f"*  {NOTICE_REMOVED}", out)
        self.assertNotIn(NOTICE_UNINSTALL, out)
        notice_file = self.home / ".kiss" / NOTICE_FILE
        self.assertEqual(self._wait_mark("code", 1), [f"--reuse-window {notice_file}"])
        notice = notice_file.read_text()
        self.assertNotIn("uninstall", notice.lower())
        # A developer's VS Code shell is not an extension user: no web
        # app notice, nothing for an old extension to reload on.
        self.assertFalse((self.home / ".kiss" / ".vscode-retired").exists())
        self.assertFalse((self.home / ".kiss" / ".extension-updated").exists())

    def test_every_editor_cli_uninstalls_and_the_first_opens_the_notice(self) -> None:
        # Four editors on PATH: each uninstalls; the first alone opens
        # the notice (picking it must not SIGPIPE the list under pipefail).
        for name in ("code-insiders", "cursor", "code-server"):
            os.symlink(self.stubs / "code", self.stubs / name)
        ext = self.home / ".vscode" / "extensions" / "ksenxx.kiss-sorcar-2026.10.12"
        ext.mkdir(parents=True)
        # Every process of the run, the detached opens too, inherits the
        # write end of a pipe (above fds 3 and 9, which install.sh uses):
        # its EOF says they have all exited, so every record is written.
        done, inherited = os.pipe()
        writer = fcntl.fcntl(inherited, fcntl.F_DUPFD, 20)
        os.close(inherited)
        try:
            out = self._run(
                {"KISS_SKIP_LAUNCH": "1", "TERM_PROGRAM": "vscode"}, pass_fds=(writer,)
            )
        finally:
            os.close(writer)
        try:
            ready = select.select([done], [], [], 10.0)[0]
            self.assertTrue(ready and os.read(done, 1) == b"", "a detached editor did not exit")
        finally:
            os.close(done)
        self.assertIn(f"*  {NOTICE_REMOVED}", out)
        # The uninstalls run in order before the one detached open: the
        # whole lists, so a second open fails.
        calls = self._marks("code")
        self.assertEqual(
            calls,
            ["--uninstall-extension ksenxx.kiss-sorcar"] * 4
            + [f"--reuse-window {self.home / '.kiss' / NOTICE_FILE}"],
        )
        editors = self._marks("editors")
        every_editor = ("code", "code-insiders", "cursor", "code-server")
        self.assertEqual(
            sorted(editors[:4]), sorted(f"{name} --uninstall-extension" for name in every_editor)
        )
        self.assertEqual(editors[4:], ["code --reuse-window"])
        self.assertTrue((self.home / ".kiss" / ".extension-updated").is_file())

    def test_no_editor_cli_leaves_the_notice_file_and_flag(self) -> None:
        ext = self.home / ".vscode" / "extensions" / "ksenxx.kiss-sorcar-2026.10.12"
        ext.mkdir(parents=True)
        out = self._run({"KISS_SKIP_LAUNCH": "1", "TERM_PROGRAM": "vscode", "KISS_CODE_CLI": ""})
        self.assertIn(f"*  {NOTICE_UNINSTALL}", out)
        self.assertEqual(self._marks("code"), [])
        self.assertTrue(ext.is_dir())
        self.assertTrue((self.home / ".kiss" / NOTICE_FILE).is_file())
        self.assertTrue((self.home / ".kiss" / ".vscode-retired").is_file())

    def test_the_notice_flag_lands_in_the_restarted_brand_daemons_home(self) -> None:
        brandx = self._brand_home("brandx")
        (self.home / ".vscode" / "extensions" / "ksenxx.kiss-sorcar-2026.10.12").mkdir(parents=True)
        self._write_service_unit(brandx)
        self._run({"KISS_SKIP_LAUNCH": "1"})
        self.assertTrue((brandx / ".vscode-retired").is_file())
        self.assertFalse((self.home / ".kiss" / ".vscode-retired").exists())

    def test_the_notice_names_the_brand_whose_daemon_is_restarted(self) -> None:
        # The brand's hook brands the app the nested pass installed; the
        # stock clone's run then restarts that daemon, so the terminal box
        # and the VS Code notice file name the brand, as the web app will.
        brandx = self._brand_home("brandx")
        hook = brandx / "post-install.d" / "hook"
        hook.write_text(
            HOOK + 'media="$KISS_APP_DIR/src/kiss/webapp/media"\n'
            'mkdir -p "$media"\n'
            'echo \'{"product_name": "Brand X"}\' > "$media/brand.json"\n'
        )
        (self.home / ".vscode" / "extensions" / "ksenxx.kiss-sorcar-2026.10.12").mkdir(parents=True)
        self._write_service_unit(brandx)
        out = self._run({"KISS_SKIP_LAUNCH": "1", "TERM_PROGRAM": "vscode"})
        self.assertIn("*  VS Code is no longer supported by Brand X.", out)
        self.assertNotIn(NOTICE, out)
        notice = (self.home / ".kiss" / NOTICE_FILE).read_text()
        self.assertIn("Brand X has left VS Code.", notice)
        self.assertIn("The Brand X VS Code extension has been removed", notice)
        self.assertNotIn("KISS Sorcar", notice)

    def test_daemon_serves_the_directory_the_installer_ran_from(self) -> None:
        self._run({"KISS_WEBAPP_WAIT_SECS": "0"})
        self.assertEqual(self._daemon_pwd(), self.tmp.resolve())

    def test_daemon_serves_home_when_run_from_the_bootstrap_clone(self) -> None:
        # The daemon's update and the old extension's Update button run
        # the installer from ~/.kiss/kiss_ai; that clone must not become
        # the user's work dir.
        clone = self.home / ".kiss" / "kiss_ai"
        clone.mkdir(parents=True)
        self._run({"KISS_WEBAPP_WAIT_SECS": "0"}, cwd=clone)
        self.assertEqual(self._daemon_pwd(), self.home.resolve())

    def test_daemon_serves_home_when_run_from_a_symlinked_stock_clone(self) -> None:
        # ~/.kiss is a symlink and the install goes into another home:
        # the clone under the stock directory is still not a work dir.
        stock = self.tmp / "stock-state"
        (stock / "kiss_ai").mkdir(parents=True)
        os.symlink(stock, self.home / ".kiss")
        brand = self.tmp / "brand-state"
        brand.mkdir()
        self._run(
            {"KISS_HOME": str(brand), "KISS_WEBAPP_WAIT_SECS": "0"},
            cwd=self.home / ".kiss" / "kiss_ai",
        )
        self.assertEqual(self._daemon_pwd(), self.home.resolve())

    def test_daemon_serves_home_when_run_from_a_custom_kiss_home(self) -> None:
        state = self.tmp / "state"
        inside = state / "kiss_ai"
        inside.mkdir(parents=True)
        self._run({"KISS_HOME": str(state), "KISS_WEBAPP_WAIT_SECS": "0"}, cwd=inside)
        self.assertEqual(self._daemon_pwd(), self.home.resolve())

    def test_no_vscode_notice_otherwise(self) -> None:
        # Another extension, and a file (not a directory) with the name,
        # do not make a VS Code user.
        (self.home / ".vscode" / "extensions" / "ms-python.python-1.0.0").mkdir(parents=True)
        (self.home / ".cursor" / "extensions").mkdir(parents=True)
        (self.home / ".cursor" / "extensions" / "ksenxx.kiss-sorcar-1.0.0").write_text("")
        out = self._run({"KISS_SKIP_LAUNCH": "1"})
        self.assertNotIn("VS Code", out)
        self.assertNotIn("VS Code", self.log.read_text())
        self.assertIn("*  Remote access password:  pw-.kiss", out)


if __name__ == "__main__":
    unittest.main()

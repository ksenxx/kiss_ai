// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Window bounds of the standalone app window on macOS (kiss-app).
// There kiss-app opens media/appWindow.html as the browser's "app"
// window, and that page opens this webapp as a popup window named
// "kiss-app-window" (why: see appWindow.html).  Chromium remembers
// the bounds of app windows between launches but not those of
// popups, so this script keeps the popup's bounds in localStorage
// under kissAppWindowBounds, the key appWindow.html reads on the
// next launch: screen position and outer size, the values
// window.open takes.  They are saved when they change: on resize
// events, when the page is hidden (the window closing), and, as a
// move raises no event, by looking four times a second.  When the
// page is hidden the popup also takes back the note that it is being
// opened (kissAppWindowOpening, which appWindow.html wrote and for
// which the next start of the app would wait): a popup that is
// closing will not connect.  A popup that reloads notes it anew.
// Outside that popup (a browser tab, the
// Linux app window) nothing happens: the browser keeps the bounds
// itself.  (Whether the popup is open the daemon learns from its
// WebSocket connection, see transport.js.)
//
// The same look keeps the window where the browser believes it to be.
// Chrome 159 loses a window that the window server moves to another
// display by itself (its title bar dragged while another app was in
// front): Chromium's window drops AppKit's adjustment to the new
// screen (fixed upstream on 2026-12-04, commit 5da4a48926e3).  From
// then on the browser holds the position the window had as it left
// its display.  screenX and screenY read it; an edge dragged or the
// title bar double-clicked resizes the window from it, across both
// displays or back on the old one; and no move on the new display
// puts it right.  The page cannot see any of this, so it asks the
// daemon where the window server has the window
// (/api/app-window-position, app_window_position in
// kiss.server.standalone_app): once the bounds rest after a change,
// when the window comes to the front or into view, and every five
// seconds while it has the focus on a desktop of several displays.
// An answer that differs from the position the page reads is the
// true one when it comes twice in a row for bounds that did not
// change meanwhile, the second time after they have rested for
// another look (a window dragged the ordinary way reports every
// step, one that is lost reports none), and window.moveTo there
// hands the window back to the browser without moving it, also while
// it is still being dragged.  A window larger than its screen is
// moved to where it is as well (one that came from a larger display,
// or that was resized from a lost position before this script could
// help): the browser fits a window it is asked to place into the work
// area of the display it is on.  That only where each display has its own
// desktops, which the daemon's answer tells (fit): there the part of
// a window beyond its display is cut off, elsewhere the user may
// have laid the window across two displays.  moveTo reaches another
// display only with the browser's window-management permission,
// which kiss-app grants the daemon's pages in the app's profile
// (allow_window_management in kiss.server.standalone_app); without
// it the browser would take the window back to the display it
// believes it to be on, so nothing is asked or moved.  Nor is
// anything in full screen, which moveTo ends, or while the page is
// not in view.
(function () {
  'use strict';

  const KEY = 'kissAppWindowBounds';
  // The note that a popup is being opened (appWindow.html's OPENING).
  const OPENING = 'kissAppWindowOpening';
  // The page reloads (see navigating()).
  let leaving = false;
  const POSITION_API = '/api/app-window-position';
  const LOOK_MS = 250;
  // Looks without a change between two questions to the daemon (5 s).
  const RELOOK = 20;
  let last = '';
  // The bounds are to rest for a look before the daemon is asked: they
  // changed since the last look, or an answer found them wrong once.
  let moved = false;
  // The window moved, came to the front or into view since it was
  // last compared with the window server's.
  let unchecked = true;
  // The browser's word on whether this page may move its window to
  // any display: its PermissionStatus, which follows a change.
  let permission = {state: ''};
  // A question to the daemon is under way.
  let asking = false;
  // The bounds an answer found wrong once, for as long as every read
  // of the bounds finds the same.
  let doubted = '';
  let looks = 0;

  /** The window's screen position and outer size, in screen points. */
  function bounds() {
    return [
      window.screenX,
      window.screenY,
      window.outerWidth,
      window.outerHeight,
    ];
  }

  /**
   * Save the window's current bounds when they differ from the last
   * saved ones.  Storage that is unavailable (denied, full) is left
   * alone: the next launch then opens the window where the app page
   * was, as before.  Every read of the bounds between two answers of
   * the daemon is this one (the look, a resize, the page being
   * hidden), so bounds found wrong once stop being in doubt here, as
   * soon as they read anything else.
   */
  function save() {
    const now = bounds();
    if (doubted !== now.join(',')) doubted = '';
    const [left, top, width, height] = now;
    if (!(width > 0) || !(height > 0)) return;
    const saving = JSON.stringify({left, top, width, height});
    if (saving === last) return;
    last = saving;
    moved = true;
    try {
      window.localStorage.setItem(KEY, saving);
    } catch {
      // no storage: see above
    }
  }

  /**
   * The listener of `pageswap` and of the Navigation API's `navigate`
   * and `navigateerror` (Chromium, the only browser kiss-app runs): a
   * reload is the page leaving while the popup stays.  `navigate`
   * tells of one the page makes (of a failed asset, of the offline
   * shell) as it starts, until it is called off (a stop, a navigation
   * that replaces it); `pageswap` of every one as the next page takes
   * over, also of one the browser makes by itself (the user's), which
   * raises no `navigate`.  A window that closes raises none.
   */
  function navigating(event) {
    const navigation = event.activation || event;
    leaving =
      event.type !== 'navigateerror' && navigation.navigationType === 'reload';
  }

  /**
   * As the page is hidden: take back the note that this popup is being
   * opened when the window closes, for a start page that waits on it
   * to open the next popup at once; note it anew when the page
   * reloads, for no start page to open a second popup while the next
   * page connects.  A window closed before the next page ran this
   * script leaves the note to run out.
   */
  function hideOpening() {
    try {
      if (leaving) {
        window.localStorage.setItem(OPENING, String(Date.now()));
      } else {
        window.localStorage.removeItem(OPENING);
      }
    } catch {
      // no storage: there is no note
    }
  }

  /**
   * Whether the window may be compared with the window server's and
   * moved now: the browser lets this page move its window to any
   * display, the page is in view, and the window is not in full
   * screen (the browser's or a page's).
   */
  function movable() {
    return (
      permission.state === 'granted' &&
      document.visibilityState === 'visible' &&
      !window.matchMedia('(display-mode: fullscreen)').matches
    );
  }

  /** Have the window compared with the window server's at the next look. */
  function recheck() {
    unchecked = true;
  }

  /**
   * Save the bounds, and ask the daemon about them once they rest:
   * after a change, an answer that found them wrong, a recheck() or
   * RELOOK looks on an extended desktop.
   */
  function look() {
    save();
    looks += 1;
    if (moved) {
      moved = false;
      unchecked = true;
      return;
    }
    if (asking || !movable()) return;
    if (
      unchecked ||
      (window.screen.isExtended && document.hasFocus() && looks >= RELOOK)
    ) {
      unchecked = false;
      looks = 0;
      asking = true;
      ask();
    }
  }

  /** Ask the daemon where the window server has this window. */
  function ask() {
    const asked = bounds().join(',');
    window
      .fetch(POSITION_API + '?bounds=' + asked, {
        cache: 'no-store',
        signal: window.AbortSignal.timeout(2000),
      })
      .then(response => (response.ok ? response.json() : null))
      .catch(() => null)
      .then(answer => {
        settle(asked, answer || {});
      });
  }

  /**
   * Act on the daemon's `answer` to the bounds `asked`: `position`,
   * the window's left and top on the window server (none when the
   * daemon could not tell), and `fit`, whether a window larger than
   * its screen is to be fitted into it.  Bounds that are wrong (a
   * position the window is not at, or a size to be fitted) rest for a
   * look, as changed ones do, before look() asks about them once
   * more, and the window is moved to its position when the second
   * answer finds the same bounds wrong.  Nothing is wrong about
   * bounds that changed meanwhile or a window that is not movable().
   */
  function settle(asked, answer) {
    const position = answer.position;
    const now = bounds();
    const wrong =
      Array.isArray(position) &&
      now.join(',') === asked &&
      movable() &&
      (position[0] !== now[0] ||
        position[1] !== now[1] ||
        (answer.fit &&
          (now[2] > window.screen.width || now[3] > window.screen.height)));
    if (wrong && doubted === asked) {
      window.moveTo(position[0], position[1]);
    }
    doubted = wrong && doubted !== asked ? asked : '';
    moved = moved || doubted !== '';
    asking = false;
  }

  if (window.name !== 'kiss-app-window') return;
  save();
  window.addEventListener('resize', save);
  window.addEventListener('pagehide', save);
  window.addEventListener('pagehide', hideOpening);
  window.addEventListener('pageswap', navigating);
  window.navigation.addEventListener('navigate', navigating);
  window.navigation.addEventListener('navigateerror', navigating);
  window.addEventListener('focus', recheck);
  document.addEventListener('visibilitychange', recheck);
  window.setInterval(look, LOOK_MS);
  if (navigator.permissions) {
    navigator.permissions.query({name: 'window-management'}).then(
      status => {
        permission = status;
      },
      () => {
        // a browser that knows no such permission: nothing is moved
      },
    );
  }
})();

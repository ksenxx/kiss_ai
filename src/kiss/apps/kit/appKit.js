// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The kit of the apps of the Apps panel (window.KissApps).  An app is
// a window that opens in a tab of the content pane when its icon in
// the right sidebar's Apps panel (#meta-launcher) is pressed.  The
// script of each app (src/kiss/apps/<app>/) gives define() what the
// app is: its id, its name, the colour of its icon, the drawing on
// the icon, the tools of its bar and the markup of its window.
// define() builds both at once, the icon at the end of the Apps grid
// and the window in the page's dock (#app-dock), which holds the
// windows that are in no tab; main.js moves a window into its tab
// when the app opens and back into the dock when the tab closes, and
// fills it with the data of the chat's machine by the ids of its
// elements.  The scripts load before main.js, so every element of an
// app is on the page when main.js looks it up.
//
// A window is a bar (the app's icon, its name, an optional line under
// the name and the tools) over the app's own markup:
//
//   <section class="kapp kapp-tint-<tint>" id="<id>-app" data-app="<id>">
//     <header class="kapp-bar">
//       <span class="kapp-bar-icon"><svg/></span>
//       <div class="kapp-heading"><h2 class="kapp-title">Name</h2>sub</div>
//       <div class="kapp-tools">tools</div>
//     </header>
//     <div class="kapp-main">body</div>
//   </section>
//
// and an icon is a button of the grid:
//
//   <button class="launcher-tile kapp-tile" id="<id>-app-btn" data-app="<id>">
//     <svg/><span class="launcher-tile-name">Name</span>
//     <span class="kapp-badge" hidden></span>
//   </button>
(function () {
  'use strict';

  // The apps in the order they were defined, which is the order of
  // their icons.
  const apps = [];

  /**
   * The element that the markup *html* stands for.
   *
   * @param {string} html The markup of one element.
   * @returns {HTMLElement} The element.
   */
  function element(html) {
    const holder = document.createElement('template');
    holder.innerHTML = html.trim();
    return holder.content.firstElementChild;
  }

  /**
   * The drawing of an app: line art of a 24px box, which the icon
   * paints white on the app's colour.
   *
   * @param {string} paths The SVG shapes.
   * @param {number} size The drawing's width and height in px.
   * @returns {string} The `<svg>` markup.
   */
  function iconSvg(paths, size) {
    return (
      '<svg viewBox="0 0 24 24" width="' +
      size +
      '" height="' +
      size +
      '" fill="none" stroke="currentColor" stroke-width="1.8" ' +
      'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      paths +
      '</svg>'
    );
  }

  /**
   * The window of an app, as it stands in the dock.
   *
   * @param {Object} spec What define() was given.
   * @returns {HTMLElement} The window.
   */
  function buildWindow(spec) {
    return element(
      '<section class="kapp kapp-tint-' +
        spec.tint +
        '" id="' +
        spec.id +
        '-app" data-app="' +
        spec.id +
        '" aria-label="' +
        spec.name +
        '">' +
        '<header class="kapp-bar">' +
        '<span class="kapp-bar-icon">' +
        iconSvg(spec.icon, 18) +
        '</span>' +
        '<div class="kapp-heading"><h2 class="kapp-title">' +
        (spec.title || spec.name) +
        '</h2>' +
        (spec.sub || '') +
        '</div>' +
        '<div class="kapp-tools">' +
        (spec.tools || '') +
        '</div>' +
        '</header>' +
        '<div class="kapp-main">' +
        spec.body +
        '</div>' +
        '</section>',
    );
  }

  /**
   * The icon of an app in the Apps grid.
   *
   * @param {Object} spec What define() was given.
   * @returns {HTMLElement} The button.
   */
  function buildTile(spec) {
    return element(
      '<button type="button" class="launcher-tile kapp-tile kapp-tint-' +
        spec.tint +
        '" id="' +
        spec.id +
        '-app-btn" data-app="' +
        spec.id +
        '" data-tooltip="' +
        spec.about +
        '" aria-label="Open ' +
        spec.name +
        '">' +
        iconSvg(spec.icon, 32) +
        '<span class="launcher-tile-name">' +
        spec.name +
        '</span><span class="kapp-badge" aria-hidden="true" hidden></span>' +
        '</button>',
    );
  }

  /**
   * Add an app: its icon at the end of the Apps grid, its window in
   * the dock.
   *
   * @param {{id: string, name: string, about: string, tint: string,
   *     icon: string, body: string, title?: string, tools?: string,
   *     sub?: string}} spec
   *     The app.  `id` names it in the ids of its icon (`<id>-app-btn`)
   *     and of its window (`<id>-app`); `name` is the name under the
   *     icon and on the tab, `title` the one of the window's bar where
   *     it is longer; `about` is the icon's tooltip;
   *     `tint` names its colour (a `kapp-tint-*` of appKit.css);
   *     `icon` is the SVG shapes of its drawing; `body` is the markup
   *     under the bar, `tools` that of the bar's buttons and `sub`
   *     that of a line under the name.
   */
  function define(spec) {
    const app = {
      id: spec.id,
      name: spec.name,
      title: spec.title || spec.name,
      tint: spec.tint,
      icon: spec.icon,
      window: buildWindow(spec),
      tile: buildTile(spec),
    };
    document.getElementById('app-dock').appendChild(app.window);
    document.getElementById('meta-launcher').appendChild(app.tile);
    apps.push(app);
  }

  /**
   * An app by its id.
   *
   * @param {string} id The app's id.
   * @returns {{id: string, name: string, title: string, tint: string,
   *     icon: string, window: HTMLElement, tile: HTMLElement}|undefined}
   *     The app, if there is one: what define() was given of it (the
   *     title is the name where none was given), its window and its
   *     icon's button.
   */
  function get(id) {
    return apps.find(app => app.id === id);
  }

  /**
   * Every app, in the order of their icons.
   *
   * @returns {Object[]} The apps, as get() returns them.
   */
  function list() {
    return apps.slice();
  }

  /**
   * The app whose window holds *el*.
   *
   * @param {Node} el An element of the page.
   * @returns {Object|undefined} The app, if *el* is in a window.
   */
  function appOf(el) {
    const win = el.closest('.kapp');
    return win ? get(win.dataset.app) : undefined;
  }

  /**
   * Put a count on an app's icon, as a phone puts the number of what
   * is new on the icon of its app; '' takes it off.
   *
   * @param {string} id The app's id.
   * @param {string} text The count.
   */
  function setBadge(id, text) {
    const badge = get(id).tile.querySelector('.kapp-badge');
    badge.textContent = text;
    badge.hidden = !text;
  }

  /**
   * The markup of a tool of an app's bar that loads the app's data
   * again: main.js turns it (class `spinning`) and disables it while
   * the load is under way.
   *
   * @param {string} id The button's id.
   * @param {string} label What it reloads, for its tooltip.
   * @returns {string} The `<button>` markup.
   */
  function refreshTool(id, label) {
    return (
      '<button type="button" id="' +
      id +
      '" class="kapp-tool" data-tooltip="' +
      label +
      '" aria-label="' +
      label +
      '">' +
      iconSvg(
        '<path d="M21 12a9 9 0 1 1-2.6-6.4"/><path d="M21 3v6h-6"/>',
        16,
      ) +
      '</button>'
    );
  }

  window.KissApps = {
    define: define,
    refreshTool: refreshTool,
    iconSvg: iconSvg,
    get: get,
    appOf: appOf,
    list: list,
    setBadge: setBadge,
  };
})();

// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// What the suites of "no modal dialog" share (noModalDialogs.test.js and
// noModalDialogsLater.test.js): what is a dialog in a page that runs,
// what a script, a page and a stylesheet have of one in their source,
// and what makes a piece that opened inline (assertInline).
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
// The parser under ESLint's (espree): it comes with the lint tools.
const acorn = require('acorn');
const {JSDOM} = require('jsdom');
const h = require('./ui_antipattern_harness');

const MEDIA = path.join(__dirname, '..', 'media');
const VENDORED = ['marked.min.js', 'highlight.min.js', 'vosk.js'];
const NATIVE_DIALOGS = ['alert', 'confirm', 'prompt'];
const GLOBAL_OBJECTS = ['window', 'globalThis', 'self', 'top', 'parent'];
// A string that is the name of a dialog (the element to create, the
// role or the aria-haspopup to set), and one that lists it (a role may
// list several).
const DIALOG_NAME = /^\s*(alert)?dialog\s*$/i;
const DIALOG_LISTED = /(^|\s)(alert)?dialog(\s|$)/i;
// Markup of a dialog in a string a script builds.
const MODAL_MARKUP =
  /aria-modal|<dialog[\s>]|\b(role|aria-haspopup)=["']?(alert)?dialog\b/i;
// What a stylesheet draws the backdrop of a dialog with.
const BACKDROP_CSS = /::backdrop|:modal\b/;

/**
 * What is a dialog under *root*, the shadow roots under it included:
 * an open <dialog>, an aria-modal element, and an element with the
 * role of a dialog whether it is on show or not (one that waits opens
 * as one).
 * @param {Document|ShadowRoot} root
 * @returns {string[]} A name for each of them.
 */
function modalUnder(root) {
  const found = Array.from(
    root.querySelectorAll(
      'dialog[open], [aria-modal="true"], [role~="dialog" i], [role~="alertdialog" i]',
    ),
    el => el.id || el.className || el.tagName,
  );
  for (const el of root.querySelectorAll('*')) {
    if (el.shadowRoot) found.push(...modalUnder(el.shadowRoot));
  }
  return found;
}

/**
 * Call *visit* on every node of the syntax tree under *node*.
 * @param {object} node An acorn node.
 * @param {function(object): void} visit
 */
function walk(node, visit) {
  visit(node);
  for (const child of Object.values(node)) {
    for (const item of Array.isArray(child) ? child : [child]) {
      if (item && typeof item.type === 'string') walk(item, visit);
    }
  }
}

/**
 * The name a call's callee asks a native dialog by, or ''.
 * @param {object} callee The callee of a CallExpression.
 * @returns {string} `alert`, `window.confirm`, `.showModal`, ... or ''.
 */
function dialogCallee(callee) {
  if (callee.type === 'Identifier') {
    return NATIVE_DIALOGS.includes(callee.name) ? callee.name : '';
  }
  if (callee.type !== 'MemberExpression') return '';
  const name = callee.computed ? callee.property.value : callee.property.name;
  if (name === 'showModal') return '.showModal';
  const onGlobal =
    callee.object.type === 'Identifier' &&
    GLOBAL_OBJECTS.includes(callee.object.name);
  return onGlobal && NATIVE_DIALOGS.includes(name)
    ? callee.object.name + '.' + name
    : '';
}

/**
 * Whether a string of a script says a dialog: it is the name of one,
 * or carries the markup of one.
 * @param {string} text
 * @returns {boolean}
 */
function saysDialog(text) {
  return DIALOG_NAME.test(text) || MODAL_MARKUP.test(text);
}

/**
 * What a script has of a modal dialog.
 * @param {string} name The file the script is in.
 * @param {string} source The script's text.
 * @param {number} firstLine The line of *name* the text starts on.
 * @returns {string[]} One `name:line what` per finding.
 */
function sourceFindings(name, source, firstLine) {
  const tree = acorn.parse(source, {
    ecmaVersion: 'latest',
    locations: true,
    // The body of an on* attribute may return.
    allowReturnOutsideFunction: true,
  });
  const found = [];
  walk(tree, node => {
    let what = '';
    if (node.type === 'CallExpression') {
      what = dialogCallee(node.callee);
      if (what) what += '()';
    } else if (node.type === 'Literal' && typeof node.value === 'string') {
      if (saysDialog(node.value)) what = JSON.stringify(node.value);
    } else if (node.type === 'TemplateElement') {
      if (saysDialog(node.value.raw)) what = '`' + node.value.raw + '`';
    }
    const line = firstLine + node.loc.start.line - 1;
    if (what) found.push(`${name}:${line} ${what.slice(0, 60)}`);
  });
  return found;
}

/**
 * What a script of media/ has of a modal dialog.
 * @param {string} file The script's name in media/.
 * @returns {string[]} One `file:line what` per finding.
 */
function scriptFindings(file) {
  const source = fs.readFileSync(path.join(MEDIA, file), 'utf8');
  return sourceFindings(file, source, 1);
}

/**
 * Every element under *root*, those in its <template>s included.
 * @param {Document|DocumentFragment} root
 * @returns {Element[]} The elements, in the order of the page.
 */
function elementsUnder(root) {
  const all = [];
  for (const el of root.querySelectorAll('*')) {
    all.push(el);
    if (el.localName === 'template') all.push(...elementsUnder(el.content));
  }
  return all;
}

/**
 * What a stylesheet has of a backdrop: a rule for the ::backdrop of a
 * dialog or of a popover, or for what is :modal.  A comment has none.
 * @param {string} name The stylesheet's name.
 * @param {string} css Its text.
 * @returns {string[]} One `name:line what` per finding.
 */
function styleFindings(name, css) {
  // A comment keeps its line breaks, so that what follows it keeps its line.
  const rules = css.replace(/\/\*[\s\S]*?\*\//g, c => c.replace(/[^\n]/g, ' '));
  return rules.split('\n').flatMap((text, i) => {
    const what = BACKDROP_CSS.exec(text);
    return what ? [`${name}:${i + 1} ${what[0]}`] : [];
  });
}

/**
 * What a page has of a modal dialog: an element that is one (a
 * <dialog>, an aria-modal, the role of a dialog) or says that it opens
 * one (aria-haspopup), and what the scripts written into it have
 * (the <script> blocks without a src, the on* attributes, the
 * javascript: URLs).  The page is read as a browser parses it: an
 * attribute counts however it is quoted or spelled, a comment does
 * not.  A `{{PLACEHOLDER}}` the server fills in reads as a value.
 * @param {string} page The page's name.
 * @param {string} html Its text.
 * @returns {string[]} One `page:line what` per finding.
 */
function pageFindings(page, html) {
  const dom = new JSDOM(html.replace(/\{\{\w+\}\}/g, 'null'), {
    includeNodeLocations: true,
  });
  const found = [];
  for (const el of elementsUnder(dom.window.document)) {
    // An element the parser added (<html>, <head>, <body>) has no place.
    const at = dom.nodeLocation(el);
    if (!at) continue;
    if (el.localName === 'dialog') found.push(`${page}:${at.startLine} <dialog>`);
    for (const {name, value} of el.attributes) {
      // An SVG attribute is filed under its lowercase name (viewBox).
      const line = (at.attrs[name] || at).startLine;
      const url = /^\s*javascript:/i.exec(value);
      if (name === 'aria-modal') found.push(`${page}:${line} aria-modal`);
      if (['role', 'aria-haspopup'].includes(name) && DIALOG_LISTED.test(value)) {
        found.push(`${page}:${line} ${name}="${value}"`);
      }
      if (name.startsWith('on')) {
        found.push(...sourceFindings(page, value, line));
      } else if (url) {
        found.push(...sourceFindings(page, value.slice(url[0].length), line));
      }
    }
    if (el.localName === 'script' && !el.hasAttribute('src')) {
      found.push(...sourceFindings(page, el.textContent, at.startTag.endLine));
    }
  }
  return found;
}

/** The app's own scripts in media/, by name. */
function ownScripts() {
  return fs
    .readdirSync(MEDIA)
    .filter(f => f.endsWith('.js') && !VENDORED.includes(f))
    .sort();
}

/**
 * The controls the Tab key stops at in *root*, *root* itself included,
 * in order: those that are enabled and on show, a group of radio
 * buttons being one stop, at the chosen one.
 * @param {Element} root
 * @returns {Element[]}
 */
function tabStops(root) {
  const controls = 'a[href], button, input, select, textarea, [tabindex]';
  return [root, ...root.querySelectorAll(controls)].filter(
    el =>
      el.matches(controls) &&
      !el.disabled &&
      el.tabIndex >= 0 &&
      !el.closest('[hidden]') &&
      (el.type !== 'radio' || el.checked),
  );
}

/**
 * The selectors of the rules among *rules*, and of those under them,
 * that make an element fixed.
 * @param {CSSRuleList} rules
 * @returns {string[]}
 */
function fixedSelectors(rules) {
  return Array.from(rules).flatMap(rule => [
    ...(rule.style && rule.style.position === 'fixed' ? [rule.selectorText] : []),
    ...(rule.cssRules ? fixedSelectors(rule.cssRules) : []),
  ]);
}

/**
 * The layers over the window of *win*, as the backdrop of a dialog is
 * one: each element pinned to its four sides (position: fixed, inset
 * 0) that is displayed and takes the pointer.  jsdom computes a style
 * slowly, so only what can be fixed is asked for its own: what a rule
 * of the stylesheets, or its own style attribute, makes so.
 * @param {Window} win A page styled as it is served.
 * @returns {string[]} A name for each of them.
 */
function layersOver(win) {
  const doc = win.document;
  const fixed = Array.from(doc.styleSheets).flatMap(sheet =>
    fixedSelectors(sheet.cssRules),
  );
  const zero = sides => /^(0(px)?\s*)+$/.test(sides);
  const found = [];
  for (const el of doc.querySelectorAll(['[style*="fixed"]', ...fixed].join(', '))) {
    const style = win.getComputedStyle(el);
    const pinned =
      style.position === 'fixed' &&
      (zero(style.inset) ||
        [style.top, style.right, style.bottom, style.left].every(zero));
    if (!pinned || style.pointerEvents === 'none') continue;
    let around = el;
    while (around && win.getComputedStyle(around).display !== 'none') {
      around = around.parentElement;
    }
    if (!around) found.push(el.id || el.className || el.localName);
  }
  return found;
}

/**
 * Fail unless *piece*, which just opened on *page*, is inline: it is on
 * show inside *home*, where it was asked for; nothing in the page is a
 * dialog, and no native one was asked; no layer lies over the window;
 * the keyboard is not kept in it (Tab on its last control and Shift+Tab
 * on its first are left to the browser, which moves on); and the page
 * beside it is in reach: the text box of the chat is not inert, and
 * takes the keyboard.
 * @param {{win: Window, wrong: string[]}} page
 * @param {string} what The name of the piece, for the failure.
 * @param {Element} piece
 * @param {Element} home
 */
function assertInline(page, what, piece, home) {
  const {win} = page;
  const doc = win.document;
  assert.ok(piece && !piece.closest('[hidden]'), `${what}: not on show`);
  assert.ok(home.contains(piece), `${what}: not where it was asked for`);
  assert.deepStrictEqual(modalUnder(doc), [], `${what}: something is a dialog`);
  assert.deepStrictEqual(page.wrong, [], `${what}: a native dialog, or an exception`);
  assert.deepStrictEqual(layersOver(win), [], `${what}: a layer lies over the window`);
  const stops = tabStops(piece);
  assert.ok(stops.length > 0, `${what}: no control in it`);
  for (const shiftKey of [false, true]) {
    const end = stops[shiftKey ? 0 : stops.length - 1];
    end.focus();
    assert.ok(
      doc.activeElement === end && h.key(win, end, 'Tab', {shiftKey}),
      `${what}: ${shiftKey ? 'Shift+Tab on its first' : 'Tab on its last'} control is kept in it`,
    );
  }
  const box = h.byId(win, 'task-input');
  assert.strictEqual(box.closest('[inert]'), null, `${what}: the text box is inert`);
  box.focus();
  assert.strictEqual(doc.activeElement, box, `${what}: the text box takes no keyboard`);
}

module.exports = {
  MEDIA,
  modalUnder,
  scriptFindings,
  styleFindings,
  pageFindings,
  ownScripts,
  layersOver,
  assertInline,
};

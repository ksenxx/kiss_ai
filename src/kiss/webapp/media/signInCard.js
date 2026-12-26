// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
'use strict';

// Google and Okta sign-ins in Settings and the visitor password dialog.
// A browser sign-in opens automatically and the card offers a link if
// the browser blocked it. Older relays provide a device page and code.
(function () {
  /**
   * Reserve a tab during the click, before the asynchronous reply.
   * `noopener` would hide the handle we need to navigate the tab, so
   * detach its opener while it still holds only our blank document.
   * @returns {Window|null} No tab when popups are blocked.
   */
  function reserveTab() {
    try {
      const tab = window.open('about:blank', '_blank');
      return Object.assign(tab, {opener: null});
    } catch (_e) {
      // A popup blocker can throw or return null, which cannot be detached.
      return null;
    }
  }

  /**
   * Send a reserved tab to the relay, or close it on failure, cancel
   * or a device-code reply. A closed tab leaves the card's link.
   * @param {Window|null} tab
   * @param {string} [browserUrl] A checked browser sign-in URL.
   */
  function finishTab(tab, browserUrl) {
    if (!tab || tab.closed) return;
    try {
      if (browserUrl) tab.location.replace(browserUrl);
      else tab.close();
    } catch (_e) {
      // A tab that became inaccessible must not prevent the fallback link.
    }
  }

  /**
   * Only the relay's HTTPS launch endpoint can open automatically.
   * A device reply instead needs both the page and the code.
   * @param {{browserUrl?: string, url?: string, code?: string, error?: string}} reply
   * @returns {boolean}
   */
  function validPrompt(reply) {
    if (reply.error) return false;
    const url = reply.browserUrl;
    if (!url) return !!(reply.url && reply.code);
    return (
      typeof url === 'string' &&
      /^https:\/\/[^@/?#\\\s]+\/v1\/login\/browser\?ticket=[A-Za-z0-9_-]+$/.test(
        url,
      ) &&
      parsable(url)
    );
  }

  /**
   * Whether the browser's own URL parser accepts *url*.
   * @param {string} url
   * @returns {boolean}
   */
  function parsable(url) {
    try {
      new URL(url);
      return true;
    } catch {
      return false;
    }
  }

  /**
   * `ms` as minutes and seconds (`9:05`); no time left is `0:00`.
   * @param {number} ms
   * @returns {string}
   */
  function minutesAndSeconds(ms) {
    const seconds = Math.max(0, Math.ceil(ms / 1000));
    const rest = String(seconds % 60).padStart(2, '0');
    return Math.floor(seconds / 60) + ':' + rest;
  }

  /**
   * How long the sign-in or device code is still good.
   * @param {{expiresAt: number, label: string}} countdown
   * @returns {string}
   */
  function expiryText(countdown) {
    const left = minutesAndSeconds(countdown.expiresAt - Date.now());
    return countdown.label + ' expires in ' + left;
  }

  /**
   * One second of a card's countdown.  The timer ends itself once its
   * card has left the page: whoever takes the card away has nothing
   * to stop.
   * @param {{node: HTMLElement, expiresAt: number, label: string, timer: number}} countdown
   */
  function tickExpiry(countdown) {
    if (countdown.node.isConnected) {
      countdown.node.textContent = expiryText(countdown);
    } else {
      clearInterval(countdown.timer);
    }
  }

  /**
   * The line that counts down to `expiresAt`.  A timer, which a screen
   * reader does not read out every second.
   * @param {number} expiresAt When the sign-in expires (epoch ms).
   * @param {string} label What expires.
   * @returns {HTMLElement}
   */
  function expiryLine(expiresAt, label) {
    const node = document.createElement('span');
    node.className = 'sign-in-card-expiry';
    node.setAttribute('role', 'timer');
    const countdown = {node, expiresAt, label, timer: 0};
    node.textContent = expiryText(countdown);
    countdown.timer = setInterval(tickExpiry, 1000, countdown);
    return node;
  }

  /**
   * One step of the card: what to do, the thing to do it with and the
   * button that copies it.
   * @param {string} step What the user does ("Open this page").
   * @param {HTMLElement} node The page's address or the code.
   * @param {string} text What the button copies.
   * @param {string} label What the button says it copies.
   * @returns {HTMLElement[]}
   */
  function stepRows(step, node, text, label) {
    const title = document.createElement('div');
    title.className = 'sign-in-card-step';
    title.textContent = step;
    const copy = document.createElement('button');
    copy.type = 'button';
    copy.className = 'sign-in-card-copy';
    copy.title = label;
    copy.setAttribute('aria-label', label);
    window.PanelCopy.wireCopyButton(copy, text);
    const row = document.createElement('div');
    row.className = 'sign-in-card-field';
    row.append(node, copy);
    return [title, row];
  }

  // Google's own "Use another account" inside its device page answers
  // Error 400 in a browser that already holds a Google account.  Its
  // plain sign-in page adds the account to the browser instead and then
  // goes on to the device page, where the new account can be picked.
  const GOOGLE_ADD_ACCOUNT_URL =
    'https://accounts.google.com/AddSession?continue=' +
    encodeURIComponent('https://www.google.com/device');

  /**
   * A link that the browser itself opens in a new tab.  No script
   * opens it: iOS Safari drops a `window.open` that a page's click
   * handler makes, while it always follows a link the user tapped.
   * @param {string} href An https address.
   * @param {string} className
   * @param {string} text
   * @returns {HTMLAnchorElement}
   */
  function newTabLink(href, className, text) {
    const link = document.createElement('a');
    link.className = className;
    link.textContent = text;
    link.href = href;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.dataset.nativeLink = '';
    return link;
  }

  /**
   * Whether `href` is Google's device page (`https://www.google.com/device`).
   * @param {string} href An https address.
   * @returns {boolean}
   */
  function isGoogleDevicePage(href) {
    try {
      const page = new URL(href);
      return page.hostname === 'www.google.com' && page.pathname === '/device';
    } catch (_e) {
      return false;
    }
  }

  /**
   * The line of a Google sign-in for an account the browser does not
   * hold yet: a link to Google's page that adds it first.
   * @returns {HTMLElement}
   */
  function googleAddAccountLine() {
    const line = document.createElement('div');
    line.className = 'sign-in-card-step sign-in-card-add-account';
    line.append(
      'Signing in with an account this browser does not have yet? ',
      newTabLink(GOOGLE_ADD_ACCOUNT_URL, 'sign-in-card-url', 'Add it first'),
      ', then open the page above.',
    );
    return line;
  }

  /**
   * Add the legacy device page and code. Link only an HTTPS page,
   * preferring the one with the code already filled in.
   * @param {HTMLElement} card
   * @param {{url: string, completeUrl?: string, code: string}} prompt
   */
  function addDeviceSteps(card, prompt) {
    const url = String(prompt.url);
    const href = prompt.completeUrl || url;
    const linked = /^https:\/\//i.test(href);
    let page;
    if (linked) {
      page = newTabLink(href, 'sign-in-card-url', url);
    } else {
      page = document.createElement('span');
      page.className = 'sign-in-card-url';
      page.textContent = url;
    }
    const code = document.createElement('code');
    code.className = 'sign-in-card-code';
    code.textContent = prompt.code;
    card.append(
      ...stepRows(
        '1. Open this page',
        page,
        linked ? href : url,
        'Copy the address of the sign-in page',
      ),
      ...stepRows(
        '2. Enter this code there',
        code,
        String(prompt.code),
        'Copy the code',
      ),
    );
    if (linked && isGoogleDevicePage(href)) card.append(googleAddAccountLine());
  }

  /**
   * Check the reply before building a waiting card or opening a browser.
   * The card fades in where its page puts it right away (the presence
   * helper of main.js, which loads after this file; a page without
   * the helper shows the card at once).
   * @param {{browserUrl?: string, url?: string, completeUrl?: string,
   *     code?: string, error?: string, expiresAt?: number}} prompt Expiry is in epoch ms.
   * @param {function(): void} onCancel Ends the sign-in and removes the card.
   * @returns {HTMLElement|null} No card for a failed or invalid start.
   */
  function build(prompt, onCancel) {
    if (!validPrompt(prompt)) return null;
    const card = document.createElement('div');
    card.className = 'sign-in-card';
    if (prompt.browserUrl) {
      card.append(
        newTabLink(prompt.browserUrl, 'sign-in-card-url', 'Open sign-in page'),
      );
    } else {
      addDeviceSteps(card, prompt);
    }
    const wait = document.createElement('span');
    wait.className = 'sign-in-card-wait';
    wait.textContent = prompt.browserUrl
      ? 'Waiting for sign-in\u2026'
      : 'Waiting for your approval\u2026';
    const cancel = document.createElement('button');
    cancel.type = 'button';
    cancel.className = 'sign-in-card-cancel';
    cancel.textContent = 'Cancel';
    cancel.addEventListener('click', onCancel);
    const foot = document.createElement('div');
    foot.className = 'sign-in-card-foot';
    foot.append(wait);
    if (prompt.expiresAt) {
      const what = prompt.browserUrl ? 'Sign-in' : 'The code';
      foot.append(expiryLine(prompt.expiresAt, what));
    }
    foot.append(cancel);
    card.append(foot);
    if (window.KissPresence) window.KissPresence.come(card);
    return card;
  }

  window.SignInCard = {reserveTab, finishTab, build};
})();

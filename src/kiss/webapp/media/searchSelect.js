// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// A drop-down whose list is the page's own and has a search box
// (window.SearchSelect).
//
// `SearchSelect.attach(select, button, name, onOpen)` is given a
// <select> that is never shown and the button that stands for it.  The
// select stays what the page works with: its options are the entries,
// its selected option is the entry in use, and a pick sets it and
// dispatches the `change` a native list would.  The button opens a
// list under itself: a search box and, under it, an entry for every
// option.  Typing narrows the entries to those whose text contains
// what is typed, whatever its case, and the first of them is marked;
// Up and Down move the mark, Enter picks the marked entry and a press
// picks the entry pressed.  Escape closes the list and gives the
// keyboard back to the button; Tab and a press outside close it, a
// press in an app's frame or in another window too (the window loses
// the keyboard then, and no click of it reaches the page), and so
// does a page that hides the drop-down.
//
// An option that is disabled is listed and cannot be picked.  An
// option with a `data-action` is no entry to search for but something
// to do ("Choose ..."): it stays listed whatever is typed.  The list
// follows its select: the entries are painted again when the options
// change under an open list or the page paints the button again (it
// shows the pick, and a pick the page makes changes nothing else to
// see), and a select that is disabled disables the button and closes
// the list.
//
// The list is a fixed box (main.css gives it its width) that this
// file hangs under the button, inside what of the window is in sight:
// it opens downward, as tall as the room under the button allows, and
// scrolls when it holds more.  On a phone the keyboard that the search
// box brings up covers the bottom of the window: the list then ends
// over the keyboard.  It keeps the room the page keeps under every
// drop-down over the window's own lower edge (main.css
// --dropdown-gap: a phone's home indicator lies there).
(function () {
  'use strict';

  // The room kept between the list and the edges of what is in sight,
  // and between the list and its button, in px.
  const MARGIN = 8;
  const GAP = 4;

  /**
   * A new element.
   *
   * @param {string} tag Its tag.
   * @param {string} className Its class.
   * @returns {HTMLElement} The element.
   */
  function make(tag, className) {
    const el = document.createElement(tag);
    el.className = className;
    return el;
  }

  /**
   * Give `select` its list, which `button` opens.
   *
   * @param {HTMLSelectElement} select The drop-down, never shown: its
   *     options and its pick.
   * @param {HTMLButtonElement} button What stands for it on the page;
   *     the list is inserted after it.
   * @param {string} name What the list is called ("Machine"), for a
   *     screen reader.
   * @param {function(): void} [onOpen] Called each time the list
   *     opens (the page may ask for fresh options then).
   */
  function attach(select, button, name, onOpen) {
    const popup = make('div', 'search-select');
    const search = make('input', 'search-select-search');
    const list = make('div', 'search-select-list');
    const none = make('div', 'search-select-none');
    // What is in sight changes with a phone's keyboard, which resizes
    // and scrolls the visual viewport and not the window.
    const sight = window.visualViewport || window;
    // Tells whether the open list is on the page (onListBox).  It is
    // asked each time the list opens and answers once for what it
    // finds then, so it tells of a list that never came on the page
    // too: one that the page hid in the instant it opened.
    const watch =
      typeof IntersectionObserver === 'function'
        ? new IntersectionObserver(onListBox)
        : null;
    // The entry the keyboard is on, null for none.
    let marked = null;

    /**
     * The entry of an option: what the option shows, whether it is the
     * one in use and whether it can be picked.  `key` names the option
     * across a repaint (paint): its action and its value, as two
     * options may show the same text (two projects of one name).
     *
     * @param {HTMLOptionElement} option The option.
     * @returns {HTMLElement} Its entry.
     */
    function entry(option) {
      const item = make('div', 'search-select-item');
      item.id = list.id + '-' + option.index;
      item.dataset.index = option.index;
      item.dataset.key = (option.dataset.action || '') + '\n' + option.value;
      item.setAttribute('role', 'option');
      item.setAttribute('aria-selected', String(option.selected));
      if (option.disabled) item.setAttribute('aria-disabled', 'true');
      item.textContent = option.label;
      return item;
    }

    /**
     * Put the mark on `item` and bring it into view.
     *
     * @param {?HTMLElement} item The entry, null to mark none.
     */
    function mark(item) {
      if (marked) marked.classList.remove('marked');
      marked = item;
      if (!item) {
        search.removeAttribute('aria-activedescendant');
        return;
      }
      item.classList.add('marked');
      search.setAttribute('aria-activedescendant', item.id);
      showMarked();
    }

    /**
     * Scroll the list, and nothing else, until the marked entry is in
     * it: up by what of the entry lies over the list's top edge, down
     * by what lies under its bottom edge.
     */
    function showMarked() {
      if (!marked) return;
      const view = list.getBoundingClientRect();
      const at = marked.getBoundingClientRect();
      list.scrollTop +=
        Math.min(0, at.top - view.top) + Math.max(0, at.bottom - view.bottom);
    }

    /**
     * The entries that can be picked, in order.
     *
     * @returns {HTMLElement[]} The entries.
     */
    function pickable() {
      return Array.from(
        list.querySelectorAll('.search-select-item:not([aria-disabled])'),
      );
    }

    /**
     * Paint the entries the search leaves: every option whose text
     * contains what is typed, and every action.  The mark stays on its
     * entry when the list only follows its select (`keep`); else it
     * goes to the entry in use while nothing is typed, and to the
     * first match that can be picked once something is.
     *
     * @param {boolean} keep Whether the mark stays where it is.
     */
    function paint(keep) {
      const typed = search.value.trim().toLowerCase();
      const was = keep && marked ? marked.dataset.key : null;
      const found = [];
      let matches = 0;
      list.textContent = '';
      for (const option of select.options) {
        const match = option.label.toLowerCase().includes(typed);
        if (!match && !('action' in option.dataset)) continue;
        const item = list.appendChild(entry(option));
        if (!match) continue;
        matches++;
        if (!option.disabled) found.push(item);
      }
      none.hidden = matches > 0;
      const inUse = typed
        ? undefined
        : found.find(item => item.getAttribute('aria-selected') === 'true');
      mark(
        pickable().find(item => item.dataset.key === was) ||
          inUse ||
          found[0] ||
          null,
      );
    }

    /**
     * Move the mark by `by` entries that can be picked; the first and
     * the last hold it.
     *
     * @param {number} by 1 for down, -1 for up.
     */
    function step(by) {
      const items = pickable();
      const at = items.indexOf(marked) + by;
      mark(items[Math.max(0, Math.min(at, items.length - 1))] || null);
    }

    /**
     * Hang the list under the button, inside what of the window is in
     * sight (the visual viewport, where the browser has one): its top
     * edge under the button; as tall as the room from there down to
     * the lower edge of what is in sight (a keyboard's top, where one
     * is up) and to the page's room under a drop-down (--dropdown-gap,
     * which the page registers as a length: 16px where it is not) at
     * most; its left edge on the button's, or as far left as its width
     * asks.
     */
    function place() {
      const box = button.getBoundingClientRect();
      const page = document.documentElement;
      const view = window.visualViewport || {
        offsetTop: 0,
        height: window.innerHeight,
      };
      const gap =
        parseFloat(
          window.getComputedStyle(popup).getPropertyValue('--dropdown-gap'),
        ) || 16;
      const top = box.bottom + GAP;
      const floor = Math.min(
        view.offsetTop + view.height - MARGIN,
        window.innerHeight - gap,
      );
      popup.style.top = top + 'px';
      popup.style.maxHeight = Math.max(0, floor - top) + 'px';
      popup.style.left =
        Math.max(
          MARGIN,
          Math.min(box.left, page.clientWidth - popup.offsetWidth - MARGIN),
        ) + 'px';
    }

    /**
     * What is in sight changed its size (the window, a phone's
     * keyboard): the list is hung under the button again, as tall as
     * the room is now, and the marked entry is brought back into it.
     */
    function onSightResize() {
      place();
      showMarked();
    }

    /** Close the list. */
    function close() {
      popup.hidden = true;
      button.setAttribute('aria-expanded', 'false');
      document.removeEventListener('click', onOutsideClick, true);
      window.removeEventListener('blur', close);
      sight.removeEventListener('resize', onSightResize);
      sight.removeEventListener('scroll', place);
      if (watch) watch.unobserve(popup);
    }

    /**
     * Open the list: every entry, the one in use marked, the keyboard
     * in the search box.
     */
    function open() {
      search.value = '';
      popup.hidden = false;
      button.setAttribute('aria-expanded', 'true');
      place();
      paint(false);
      search.focus();
      document.addEventListener('click', onOutsideClick, true);
      window.addEventListener('blur', close);
      sight.addEventListener('resize', onSightResize);
      sight.addEventListener('scroll', place);
      if (watch) watch.observe(popup);
      if (onOpen) onOpen();
    }

    /**
     * Pick the option of `item`: the list closes, the keyboard goes
     * back to the button and, unless the entry is the one in use
     * already, the select is set and says so as a native one does.
     *
     * @param {HTMLElement} item The entry.
     */
    function pick(item) {
      const index = Number(item.dataset.index);
      close();
      button.focus();
      if (index === select.selectedIndex) return;
      select.selectedIndex = index;
      select.dispatchEvent(new Event('change', {bubbles: true}));
    }

    /** A press on the button opens the list, or closes the open one. */
    function onButtonClick() {
      if (popup.hidden) open();
      else close();
    }

    /**
     * A press anywhere but in the list and on its button closes the
     * list, before the press does its own work (capture): the button
     * of another list then opens that one alone.
     *
     * @param {MouseEvent} e The click.
     */
    function onOutsideClick(e) {
      if (!popup.contains(e.target) && !button.contains(e.target)) close();
    }

    /**
     * A press on an entry picks it, unless it cannot be picked.
     *
     * @param {MouseEvent} e The click.
     */
    function onListClick(e) {
      const item = e.target.closest('.search-select-item:not([aria-disabled])');
      if (item) pick(item);
    }

    /**
     * A press in the list leaves the keyboard in the search box.
     *
     * @param {MouseEvent} e The mousedown.
     */
    function onListMouseDown(e) {
      e.preventDefault();
    }

    /** What is typed narrows the entries. */
    function onSearchInput() {
      paint(false);
    }

    /**
     * The keys of the search box: Up and Down move the mark, Enter
     * picks the marked entry, Escape closes the list and gives the
     * keyboard back to the button (the key is used up: nothing else on
     * the page closes with it), Tab closes it and moves on.
     *
     * @param {KeyboardEvent} e The keydown.
     */
    function onSearchKeyDown(e) {
      // Keys inside an IME composition belong to the IME.
      if (e.isComposing || e.keyCode === 229) return;
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        step(e.key === 'ArrowDown' ? 1 : -1);
      } else if (e.key === 'Enter') {
        e.preventDefault();
        if (marked) pick(marked);
      } else if (e.key === 'Escape') {
        e.preventDefault();
        close();
        button.focus();
      } else if (e.key === 'Tab') {
        close();
      }
    }

    /**
     * The browser's word on the open list (watch): it comes once after
     * the list opened, and when the list comes on the page or leaves
     * it.  An open list that has no box is not on the page: the page
     * hid the drop-down, or what holds it.  The list then closes, so
     * that it is not open when they show again.
     */
    function onListBox() {
      if (!popup.hidden && !popup.getClientRects().length) close();
    }

    /**
     * The page changed the select (its options, its lock) or painted
     * the button again (its pick): the button is locked as the select
     * is, and an open list closes with the lock, or is put over the
     * button as it stands now and shows the options as they are now.
     */
    function onPageChange() {
      button.disabled = select.disabled;
      if (popup.hidden) return;
      if (select.disabled) {
        close();
        return;
      }
      place();
      paint(true);
    }

    list.id = select.id + '-list';
    list.setAttribute('role', 'listbox');
    list.setAttribute('aria-label', name);
    search.type = 'text';
    search.placeholder = 'Search...';
    search.autocomplete = 'off';
    search.spellcheck = false;
    // No ghost text in the box (media/textAutocomplete.js): its Tab
    // closes the list.
    search.dataset.autocomplete = 'off';
    search.setAttribute('role', 'combobox');
    search.setAttribute('aria-autocomplete', 'list');
    search.setAttribute('aria-expanded', 'true');
    search.setAttribute('aria-controls', list.id);
    search.setAttribute('aria-label', name);
    none.textContent = 'No match';
    popup.hidden = true;
    popup.append(search, list, none);
    button.setAttribute('aria-haspopup', 'listbox');
    button.setAttribute('aria-expanded', 'false');
    button.setAttribute('aria-controls', list.id);
    button.disabled = select.disabled;
    button.after(popup);

    button.addEventListener('click', onButtonClick);
    search.addEventListener('input', onSearchInput);
    search.addEventListener('keydown', onSearchKeyDown);
    list.addEventListener('click', onListClick);
    list.addEventListener('mousedown', onListMouseDown);
    const observer = new MutationObserver(onPageChange);
    observer.observe(select, {
      attributes: true,
      childList: true,
      subtree: true,
      characterData: true,
    });
    observer.observe(button, {
      childList: true,
      subtree: true,
      characterData: true,
    });
  }

  window.SearchSelect = {attach};
})();
